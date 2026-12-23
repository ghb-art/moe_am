"""Physical layer partitions and strict five-expert admission for paired prefetch."""

from contextlib import ExitStack, contextmanager
from functools import partial
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import prefetch_fused_grid_cache as layout
from . import paper1600_cache as retained
from .cpu_special_scheduler import CompletionWaitArbiter
from .layer_lru_13g_cache import LayerScopedLRU
from .shared_during_copy import SharedDuringCopies

COUNTS = {layer: 35 if layer <= 11 else 34 for layer in range(1, 27)}
MIN_READY = 5
SECONDARY_CAP = 3


def slot_counts(depth=0):
    if depth != 0:
        raise ValueError('All MoE layers must use ordinary slots')
    return dict(COUNTS)


@contextmanager
def installed():
    """Use the common arena with cold metadata and no initial expert copies."""
    from . import cpu_fast_runtime as fast, cpu_pooled_fences as pooled
    from . import gamma_13g_experiment_v2 as gamma, layer_lru_13g_cache as layer
    from . import local_prefetch_13g_runtime_v2 as runtime

    count = sum(COUNTS.values())
    slots = lambda depth: sum(slot_counts(depth).values())
    prepared = _derive(retained.prepare, (), slot_counts=slot_counts)()
    allocator = prepared['allocator']
    initialize = _derive(layout._initialize, (), slots=slots,
                         validate_plan=lambda plan, depth: bool(slots(depth)) and retained.validate_plan(plan))
    request = contextmanager(_derive(layout._request.__wrapped__, (
        ('@contextmanager\n', ''),
        ('set(cache._by_key)!=expected_resident_keys(depth)', 'cache._by_key'),
        ("cache.verify_resident();state['remaining_layers_cold']=True",
         "state['remaining_layers_cold']=True"),
    ), slots=slots))
    factory = layer.cache_class

    def cache_class(base, policy='layer'):
        ordinary = factory(base, policy)
        if hasattr(base, 'begin_demand'):
            return type('Paired67LayerCache', (TwoQueueLRU, ordinary), {'__module__': __name__})
        return ordinary

    with ExitStack() as stack:
        stack.enter_context(patch.multiple(gamma, memory_plan=retained.memory_plan, validate_plan=retained.validate_plan))
        stack.enter_context(patch.object(fast, 'checked_context', partial(layout._checked_context, count)))
        stack.enter_context(patch.multiple(runtime, initialize_persistent_slots=partial(initialize, 0, allocator),
                                           install_persistent_lru=partial(request, 0)))
        stack.enter_context(patch.multiple(layer, allocate_expert_cache=allocator, SLOT_COUNT=count,
                                           LAYER_SLOT_COUNTS=slot_counts(), cache_class=cache_class))
        stack.enter_context(patch.object(pooled, 'MAX_SLOTS', count))
        yield


class TwoQueueLRU:
    """Keep probationary entries in the same layer slots as confirmed entries."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.secondary = {layer: {} for layer in COUNTS}
        self.stats.update(secondary_promoted=0, secondary_trimmed=0,
                          secondary_evicted=0, secondary_peak=0)

    def _secondary(self, slot):
        if slot.key is None:
            return False
        entry = self.secondary[slot.key[0]].get(slot.key)
        return entry is not None and entry[0] is slot and entry[1] == slot.generation

    def _victim_rank(self, slot):
        return (0 if slot.key is None else 1 if self._secondary(slot) else 2, slot.touched)

    _layer_best_victims = _derive(LayerScopedLRU._layer_best_victims, (
        ('slot.touched < fallback.touched', 'self._victim_rank(slot) < self._victim_rank(fallback)'),
        ('(slot.key is not None, slot.touched)', 'self._victim_rank(slot)'),
    ))

    def begin_demand(self, keys):
        super().begin_demand(keys)
        with self._metadata_lock:
            for key in keys:
                entry = self.secondary[key[0]].pop(key, None)
                slot = self._by_key.get(key)
                if entry is not None and slot is entry[0] and slot.generation == entry[1]:
                    self.stats['secondary_promoted'] += 1

    def _batch_ready_locked(self):
        coordinator = getattr(self, 'coordinator', None)
        return (coordinator is not None and coordinator.forced(coordinator._admitted)
                or super()._batch_ready_locked())

    def evicted(self, key, generation):
        with self._metadata_lock:
            entries = self.secondary[key[0]]
            entry = entries.get(key)
            if entry is not None and entry[1] == generation and not self._secondary_live(key, entry):
                del entries[key]
                self.stats['secondary_evicted'] += 1

    def _secondary_live(self, key, entry):
        slot, generation = entry
        return self._by_key.get(key) is slot and slot.generation == generation

    def classify(self, layer, actual, started):
        with self._metadata_lock:
            entries = self.secondary[layer]
            for key in tuple(entries):
                if not self._secondary_live(key, entries[key]):
                    del entries[key]
            for expert, generation in started.items():
                key = layer, expert
                slot = self._by_key.get(key)
                if expert not in actual and slot is not None and slot.generation == generation:
                    entries[key] = slot, generation
            while len(entries) > SECONDARY_CAP:
                key = min(entries, key=lambda key: entries[key][0].touched)
                slot, _ = entries.pop(key)
                if slot.pins or id(slot) in self._busy_slots or key in self._active_demand:
                    raise RuntimeError('An unneeded prediction still has a live reader or reservation')
                del self._by_key[key]
                # A copy for rank 6 or 7 can still be running. Keep its transfer
                # token on the now unmapped slot until the existing drain permits reuse.
                slot.key = None
                self.stats['secondary_trimmed'] += 1
            self.stats['secondary_peak'] = max(self.stats['secondary_peak'], len(entries))


def observe(cache, layer, experts):
    """Observe current mappings and actual copy completion without waiting."""
    lock = getattr(cache, '_metadata_lock', None)
    if lock is None:
        return _observe_unlocked(cache, layer, experts)
    with lock:
        return _observe_unlocked(cache, layer, experts)


def _observe_unlocked(cache, layer, experts):
    starting = getattr(cache, '_starting', {})
    busy = getattr(cache, '_busy_slots', {})
    result = {}
    for expert in experts:
        key = layer, expert
        slot = cache._by_key.get(key)
        if key in starting or (slot is not None and id(slot) in busy):
            result[expert] = 'reserved', None
        elif slot is None:
            result[expert] = 'missing', None
        elif slot.transfer is not None and not slot.transfer.query():
            result[expert] = 'copying', slot.transfer
        else:
            result[expert] = 'ready', None
    return result


class PairedArbiter(CompletionWaitArbiter):
    def __init__(self, *args, **kwargs):
        kwargs['targets'] = range(1, 27)
        self.checkpoint = None
        self.last_gate = None
        self.native = {}
        self.max_prefetch_inflight = 0
        super().__init__(*args, **kwargs)
        self.cache.eviction_callback = self.cache.evicted

    def submit(self, metadata, ids):
        step, layer = metadata['decode_step'], metadata['target_layer']
        order = tuple(metadata['schedule_ids'])
        width = 6 if layer % 2 else 7
        if (metadata['request_id'] != self.request_id or not 0 <= step < self.max_steps
                or layer not in self.targets or len(ids) != 6 or set(order[:6]) != set(ids)
                or len(order) != width or len(set(order)) != width
                or any(type(e) is not int or not 0 <= e < 64 for e in order)):
            raise ValueError('Invalid paired forecast')
        key = step, layer
        ready = perf_counter_ns()
        with self.condition:
            if self.closed or key in self.events or self.error is not None:
                raise RuntimeError('Closed, duplicate or failed forecast')
            record = dict(step=step, target=layer, cpu_ready_ns=ready,
                          predicted_ids=tuple(ids), ranked_prediction_ids=order,
                          schedule_ids=order, prefetch_ids=order, horizon=1 if layer % 2 else 2,
                          prefetch_top_k=width, candidate=metadata.get('candidate'),
                          fallback_reason=metadata.get('fallback_reason'),
                          scores=tuple(metadata['prediction_scores']),
                          actions={}, started_generations={}, forced_copies={},
                          deadline_passed=key in self.closed_gates)
            self.events[key] = record
            if key not in self.closed_gates and not self.stopping:
                self.pending.update(((*key, e), record) for e in order)
            self.condition.notify_all()

    def close_early(self, step, layer):
        super().close_early(step, layer)
        self.last_gate = step, layer

    def forced(self, intent):
        checkpoint = self.checkpoint
        return (checkpoint is not None and not checkpoint['done'] and intent is not None
                and intent[:2] == checkpoint['key'] and intent[2] in checkpoint['prefix'])

    def permits(self, intent):
        return (not self.stopping and intent is not None
                and (self.forced(intent) or
                     (self.checkpoint is None and intent[:2] not in self.closed_gates)))

    def begin_native(self, layer, actual):
        key = self.last_gate
        now = perf_counter_ns()
        with self.condition:
            if key is None or key[1] != layer or self.checkpoint is not None or key in self.native:
                raise RuntimeError('True demand escaped the active target layer')
            record = self.events.get(key)
            launch_states = observe(self.cache, layer, (*actual, *(record['schedule_ids'][:MIN_READY] if record else ())))
            true_ready = tuple(e for e in actual if launch_states[e][0] == 'ready')
            prefix = record['schedule_ids'][:MIN_READY] if record else ()
            natural = sum(launch_states[e][0] == 'ready' for e in prefix)
            native = dict(key=key, actual=tuple(actual), true_ready=true_ready, ids_ns=now,
                          prefix=prefix, natural_ready=natural, natural_forecast=record is not None,
                          done=False, finish_ns=None, wait_start_ns=None, wait_end_ns=None,
                          prefix_submitted_ns=None, forced_shared=False)
            self.native[key] = native
            # Only an admitted copy of this layer can add another entry to this
            # checkpoint. All later normal admissions see the closed Gate.
            if natural == MIN_READY and (self._admitted is None or self._admitted[:2] != key):
                self._finish_checkpoint(native, record)
            else:
                self.checkpoint = native
                self.condition.notify_all()
            return native

    def wait_native(self, native, check):
        if native['done']:
            return
        native['wait_start_ns'] = perf_counter_ns()
        deadline = native['wait_start_ns'] + 15_000_000_000
        while True:
            with self.condition:
                if self.error is not None or self.stopping:
                    raise RuntimeError('Prefetch stopped while completing the ranked five') from self.error
                if native['done']:
                    break
                self.condition.wait(timeout=.025)
            check()
            if perf_counter_ns() >= deadline:
                raise RuntimeError(f"Timed out completing the ranked five at {native['key']}")
        native['wait_end_ns'] = perf_counter_ns()

    def _finish_checkpoint(self, native, record):
        self.cache.classify(native['key'][1], native['actual'], record['started_generations'])
        native['finish_ns'] = perf_counter_ns()
        native['done'] = True
        if self.checkpoint is native:
            self.checkpoint = None
            self.condition.notify_all()

    def _run(self):
        inflight = []
        try:
            while True:
                with self.condition:
                    if self.stopping:
                        return
                    while inflight and inflight[0].query():
                        del inflight[0]
                    self.inflight = inflight[-1] if inflight else None
                    native = self.checkpoint
                    if native is None:
                        if not self.pending:
                            self.condition.wait()
                            continue
                        intent = next(iter(self.pending))
                        record = self.pending[intent]
                        step, layer, expert = intent
                        if not self.permits(intent):
                            record['actions'][expert] = 'deadline_before_start'
                            del self.pending[intent]
                            continue
                    else:
                        step, layer = native['key']
                        record = self.events.get(native['key'])
                        if record is None:
                            self.condition.wait()
                            continue
                        native['prefix'] = prefix = record['schedule_ids'][:MIN_READY]
                        states = observe(self.cache, layer, prefix)
                        if all(state == 'ready' for state, _ in states.values()):
                            self._finish_checkpoint(native, record)
                            continue
                        expert = next((e for e in prefix if states[e][0] == 'missing'), None)
                        if expert is None:
                            if native['prefix_submitted_ns'] is None:
                                native['prefix_submitted_ns'] = perf_counter_ns()
                            token = next((tok for _, tok in states.values() if tok is not None), None)
                            if token is None:
                                self.condition.wait(self.RETRY_SECONDS)
                                continue
                        else:
                            intent = step, layer, expert
                    if native is not None and expert is None:
                        wait = token
                    else:
                        wait = inflight[0] if len(inflight) >= 2 else None
                if wait is not None:
                    self._wait_copy_completion(wait)
                    continue
                if not self.permits(intent):
                    continue
                if native is None:
                    state = self.cache.resident((layer, expert))
                    if state != 'missing':
                        with self.condition:
                            record['actions'][expert] = 'merged_' + state
                            del self.pending[intent]
                        continue
                with self.condition:
                    if not self.permits(intent):
                        continue
                    self._admitted = intent
                submitted = self.cache.prefetch((layer, expert),
                    protected=tuple((layer, e) for e in record['schedule_ids']))
                with self.condition:
                    if submitted:
                        key, generation, token = self.cache.last_prefetch_submission
                        if key != (layer, expert):
                            raise RuntimeError('Prefetch submission lost its expert identity')
                        inflight.append(token)
                        self.inflight = token
                        self.max_prefetch_inflight = max(self.max_prefetch_inflight, len(inflight))
                        record['actions'][expert] = 'started'
                        record['started_generations'][expert] = generation
                        if native is not None:
                            record['forced_copies'][expert] = expert in native['actual']
                        self.pending.pop(intent, None)
                    self._admitted = None
                    if not submitted:
                        self.condition.wait(self.RETRY_SECONDS)
        except BaseException as error:
            with self.condition:
                self.error = error
                self.stopping = True
                self.condition.notify_all()

    def finish(self, *, expected_predictions):
        rows = super().finish(expected_predictions=expected_predictions)
        if self.checkpoint is not None or len(self.native) != expected_predictions:
            raise RuntimeError('Missing true demand or uncompleted prefetch checkpoint')
        for record in rows:
            point = self.native[record['step'], record['target']]
            if not point['done'] or len(point['prefix']) != MIN_READY:
                raise RuntimeError('A native layer did not complete the top-five contract')
            record.update(point)
        return rows


def scheduler_deadline(cache, key):
    arbiter = cache.coordinator
    intent = arbiter._admitted
    if intent is None or intent[1:] != key:
        raise RuntimeError('Speculative copy was not admitted for this key')
    return not arbiter.permits(intent)


@contextmanager
def scheduler():
    from . import cpu_background_runtime as runtime, prefetch_two_copy as two

    # The native copy pipeline supplies physical reservations and event-based
    # waits. Only the admitted target can bypass a closed Gate during the quota.
    with two.installed(), patch.object(two, 'deadline_passed', scheduler_deadline), \
            patch.object(runtime, 'BackgroundArbiter', PairedArbiter):
        yield


class SharedAndQuota(SharedDuringCopies):
    """Reuse shared expert work while waiting for the quota, then use normal demand."""

    def _root(self, module, args, kwargs):
        super()._root(module, args, kwargs)
        if self.calls == 2:
            cache = self.model._gamma_13g_lru_context.cache
            self.prefill = tuple(tuple(sorted((s.key[1], s.touched) for s in group if s.key is not None))
                                 for group in cache._layer_slots.values())

    def _quota(self, base, layer, cpu_ids):
        coordinator = getattr(base, 'coordinator', None)
        if isinstance(coordinator, PairedArbiter):
            return coordinator.begin_native(layer, cpu_ids)
        if self.probe is not None:
            self.probe.observe_native(base, layer, cpu_ids)
        return None

    def _await_quota(self, base, point):
        start = perf_counter_ns()
        if self.probe is not None:
            self.probe.quota_stamp(point, 'quota_enter')
        base.coordinator.wait_native(point, self.check_actor)
        if self.probe is not None:
            self.probe.quota_stamp(point, 'quota_exit')
        point['quota_call_ns'] = perf_counter_ns() - start

    def _shared(self, layer, module, x, point):
        if self.probe is not None:
            self.probe.quota_stamp(point, 'shared_enter')
        value = module(x)
        if self.probe is not None:
            self.probe.quota_stamp(point, 'shared_exit')
        self._return_once(layer, module, x, value)
        point['forced_shared'] = True
        self.stats['shared_moved_before_wait'] += 1

    _decode = _derive(SharedDuringCopies._decode, (
        ('    if hidden.ndim', "    self._stamp(layer, 'native_ids')\n    if hidden.ndim"),
        ('    try:\n        # Existing acquire',
         '    try:\n'
         '        point = self._quota(base, layer, cpu_ids)\n'
         "        early_route = point is not None and len(point['true_ready']) == 6\n"
         "        if point is not None and not point['done']:\n"
         '            self._shared(layer, module, x, point)\n'
         '            if not early_route:\n'
         '                self._await_quota(base, point)\n'
         '        # Existing acquire'),
        ("        self.stats['prepared_leases']", "        self._stamp(layer, 'leases')\n        self.stats['prepared_leases']"),
        ('        if outstanding:\n', '        if outstanding and layer not in self.oneshots:\n'),
        ('        prepared=PreparedLeases', "        self._stamp(layer, 'routed_start')\n        prepared=PreparedLeases"),
        ('        if prepared.offset', "        self._stamp(layer, 'routed_end')\n        if prepared.offset"),
        ("        self.stats['post_shared_dependency_events']+=prepared.dependency_events",
         "        self.stats['post_shared_dependency_events']+=prepared.dependency_events\n"
         "        if early_route and not point['done']:\n"
         "            self._await_quota(base, point)"),
    ))

    probe = None

    def _stamp(self, layer, name):
        if self.probe is not None:
            self.probe.stamp(layer, name)
