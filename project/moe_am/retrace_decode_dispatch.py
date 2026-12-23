"""Opt-in DeepSeek decode scheduler. Keep the original cache and score policies."""
from math import isfinite
from time import perf_counter_ns
from unittest.mock import patch

from .deepseek_grouped_13g import rebind
from .finemoe_residual_copies import replace_once

MODES = ('original', 'wake', 'direct', 'both')


def instrument(name, text):
    """Extend the verified Prefill B source in a separate build directory."""
    def sub(before, after):
        nonlocal text
        text = replace_once(text, before, after)

    if name == 'cuda_runtime.h':
        sub('    int (*query)(void*);', '    int (*query)(void*);\n    int (*join_event)(void*);')
        sub('            query = bind<decltype(query)>("cudaEventQuery");',
            '            query = bind<decltype(query)>("cudaEventQuery");\n'
            '            join_event = bind<decltype(join_event)>("cudaEventSynchronize");')
    elif name == 'cache.h':
        sub('busy, present, started, rejected, expired };',
            'busy, present, started, rejected, expired, retry };')
        sub('    int speculative_slot_ = -1;', '''    int speculative_slot_ = -1;
    // One scheduler submits decode prefetches. Demand cannot re-record this event.
    void* speculative_done_ = nullptr;
    bool wake_armed_ = false;''')
        sub('int iteration = -1, bool prompt = false);',
            'int iteration = -1, bool prompt = false, bool wake = false);')
    elif name == 'cache.cpp':
        sub('        for (void* destination : destinations) {',
            '''        // cudaEventBlockingSync | cudaEventDisableTiming
        cuda_.check(cuda_.create_event(&speculative_done_, 3));
        for (void* destination : destinations) {''')
        sub('void ExpertCache::destroy_events() noexcept {',
            '''void ExpertCache::destroy_events() noexcept {
    if (speculative_done_) cuda_.destroy_event(speculative_done_);''')
        sub('''int iteration, bool prompt) {
    if (demand_.load()) return PrefetchResult::busy;
    DeviceGuard guard(cuda_, device_);
    std::lock_guard<std::mutex> lock(mutex_);''',
            '''int iteration, bool prompt, bool wake) {
    if (demand_.load()) return PrefetchResult::busy;
    DeviceGuard guard(cuda_, device_);
    std::unique_lock<std::mutex> lock(mutex_);''')
        sub('''} else if (speculative_slot_ >= 0 && !cuda_.complete(slots_[speculative_slot_].ready)) {
        return PrefetchResult::busy;''',
            '''} else if (speculative_slot_ >= 0 && !cuda_.complete(slots_[speculative_slot_].ready)) {
        if (wake && wake_armed_ && !prompt) {
            // Neither the cache mutex nor the GIL is held while the scheduler sleeps.
            // Never use the old priority or deadline after the wait.
            wake_armed_ = false;
            lock.unlock();
            cuda_.check(cuda_.join_event(speculative_done_));
            return PrefetchResult::retry;
        }
        return PrefetchResult::busy;''')
        sub('    if (prompt) transfer_tail_ = slots_[slot].ready;', '''    wake_armed_ = wake && !prompt;
    if (wake_armed_) cuda_.check(cuda_.record(speculative_done_, transfer_stream_));
    if (prompt) transfer_tail_ = slots_[slot].ready;''')
        sub('    speculative_slot_ = -1;\n    pending_demand_ids_ = 0;',
            '    speculative_slot_ = -1;\n    wake_armed_ = false;\n    pending_demand_ids_ = 0;')
    elif name == 'bindings.cpp':
        sub('''int iteration;
        if (!PyArg_ParseTuple(args, "OOOKOi", &capsule, &value, &payload, &mask, &admission, &iteration))''',
            '''int iteration, wake = 0;
        if (!PyArg_ParseTuple(args, "OOOKOi|p", &capsule, &value, &payload, &mask, &admission, &iteration, &wake))''')
        sub('length ? scores.data() : nullptr, mask, iteration); }',
            'length ? scores.data() : nullptr, mask, iteration, false, wake); }')
    return text


def make_scheduler(parent, extension):
    """The forecast producer can publish six entries directly, never submit a copy."""
    class Scheduler(parent):
        direct = wake = False
        handoffs = 0

        def select(self, mode):
            if mode not in MODES:
                raise ValueError(mode)
            self.drain()
            with self._cv:
                if self._queue or self._pending or self._busy or self._closed:
                    raise RuntimeError('Policy changes require a drained scheduler')
                self.direct = mode in ('direct', 'both')
                self.wake = mode in ('wake', 'both')
                self.handoffs = self.native.event_wakes = 0
                self._scheduled_iteration = self._scheduled_layer = -1
                self.native.event_retry = False

        def offer(self, iteration, layer, experts, scores):
            if not self.direct:
                return super().offer(iteration, layer, experts, scores)
            if not experts:
                return False
            top, payload, mask = scores
            target = layer + 1
            if target in self.model.policy['boundary_layers']:
                t = iteration - self.first_decode
                self.events[t, target] = dict(step=t, target=target, ranked_prediction_ids=experts,
                    cpu_ready_ns=perf_counter_ns(), states_at_owner_ingest={})
            weights = dict(top)
            if len(weights) != 6 or len(experts) != 6 or weights.keys() != set(experts) or any(
                    not 0 <= e < 64 or not isfinite(p) or not 0 <= p <= 1 for e,p in weights.items()):
                raise ValueError('Invalid Top-6 score packet')
            with self._cv:
                self.check_error()
                if self._closed or iteration != self._iteration or layer <= self._layer:
                    return False
                self.forecast_scores[layer] = iteration, payload, mask
                # Same membership observation and same probabilities as _process.
                # No separate per-layer message and no expansion to 64 Python scores.
                self.observe_residency(iteration, layer, experts)
                for e in experts:
                    self._pending[layer,e] = iteration, weights[e]
                self.handoffs += 1
                self._cv.notify_all()
            return True

        def _dispatch(self):
            if not self.direct:
                worked = super()._dispatch()
                if self.wake and self.native.event_retry:
                    self.native.event_retry = False
                    return True
                return worked
            with self._cv:
                if self._external_scheduler:
                    return False
                it, layer = self._iteration, self._layer
                self._pending = {k:v for k,v in self._pending.items()
                                 if v[0] == it and k[0] > layer and not self.cache.contains(k)}
                if (it,layer) != (self._scheduled_iteration,self._scheduled_layer):
                    self.cache.expire_prefetches(layer, it != self._scheduled_iteration)
                    self._scheduled_iteration, self._scheduled_layer = it, layer
                if not self._pending:
                    return False
                keys = sorted(self._pending, key=lambda k:(-self._pending[k][1]/(k[0]-layer), *k))
            progressed = False
            for key in keys[:64]:
                with self._cv:
                    if it != self._iteration or self._external_scheduler:
                        return True
                    if key[0] <= self._layer:
                        self._pending.pop(key, None)
                        continue
                if not self.submit_candidate(it, key):
                    if self.native.event_retry:
                        self.native.event_retry = False
                        return True  # recheck epochs, residency, priority, admission and deadline
                    return progressed  # original bounded fallback for non-copy blockers
                with self._cv:
                    # Submission releases the GIL. Never remove a newer Token's offer.
                    if self._pending.get(key, (None,))[0] == it:
                        self._pending.pop(key)
                progressed = True
            return progressed

        def submit_candidate(self, iteration, key):
            if not self.wake:
                return super().submit_candidate(iteration, key)
            return submit_wake(self, iteration, key)

    def submit(native, cache, key, payload, mask, rule, iteration):
        result = extension.prefetch_probability(cache._native, cache._indices[key], payload,
                                                mask, rule, iteration, True)
        if result == 5:
            native.event_wakes += 1
            native.event_retry = True
            return 0  # keep the candidate pending, including its original admission timestamp
        return result

    submit_wake = rebind(parent.submit_candidate, submit=submit)
    return Scheduler


def install(lifetime, extension):
    from .finemoe_timing_nodes_runtime import FineMoETimingNodes
    init = FineMoETimingNodes._initialize
    base = init.__globals__['GateCutoffScheduler']
    if 'submit' not in base.submit_candidate.__globals__:
        raise RuntimeError('Expected unified ReTrace scheduler')
    lifetime.enter_context(patch.object(FineMoETimingNodes, '_initialize',
        rebind(init, GateCutoffScheduler=make_scheduler(base, extension))))
