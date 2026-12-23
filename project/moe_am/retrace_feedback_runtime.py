"""Integrate residual feedback without moving model tensors or waiting for revisions."""

from collections import Counter
from contextlib import contextmanager
from queue import Queue
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import retrace_review_runtime as review
from .retrace_feedback_core import initial_group, track_neighbors


MODES = ('static3', 'progressive', 'joint')
PRIOR_STRENGTH = 16
RANK_PRIOR = (.92, .86, .80, .70, .60, .4474)
REUSE_MEMORY = .75


class DemandEstimates:
    """Estimates used for a new Token are updated only after a completed Token."""

    def __init__(self):
        import numpy as np

        self.np = np
        self.prior = np.asarray(RANK_PRIOR, dtype=np.float32)
        self.layers = np.arange(26, dtype=np.int64)[:, None]
        self.reset()

    def reset(self):
        self.hits = self.np.zeros((26, 6), dtype=self.np.float32)
        self.samples = self.np.zeros_like(self.hits)
        self.reuse = self.np.full((26, 64), 6 / 64, dtype=self.np.float32)

    def complete(self, step, engine):
        native = engine.native[step]
        self.reuse *= REUSE_MEMORY
        self.reuse[self.layers, self.np.asarray(list(native.values()), dtype=self.np.int64)] += 1. - REUSE_MEMORY
        for layer, ids in native.items():
            forecast = engine.in_time.get((step, layer), ())
            if forecast:
                actual = set(ids)
                self.hits[layer - 1] += [expert in actual for expert in forecast]
                self.samples[layer - 1] += 1

    def payload(self, layer):
        probability = ((self.hits[layer] + PRIOR_STRENGTH * self.prior)
                       / (self.samples[layer] + PRIOR_STRENGTH))
        return probability.tolist(), self.reuse[layer].tobytes()


def scheduler_type():
    from .finemoe_probability_runtime import ProbabilityScheduler
    from .finemoe_timing_nodes_runtime import GateCutoffScheduler
    from .native_finemoe_13g import MapPredictor

    class Scheduler(GateCutoffScheduler):
        def __init__(self, cache, options, policy, native, windows):
            self.windows = windows
            self.gains = Counter()
            self.estimates = DemandEstimates() if windows else None
            self.active = {}
            self.issued = set()
            self.first_ready = {}
            super().__init__(cache, options, policy, native)

        def begin_request(self, first_decode):
            super().begin_request(first_decode)
            self.active.clear()
            self.issued.clear()
            self.first_ready.clear()
            self.gains.clear()
            if self.estimates is not None:
                self.estimates.reset()

        def advance(self, iteration, layer):
            with self._cv:
                self.native.mark_gate(self.cache._native, iteration, layer)
                if self._iteration != iteration:
                    self.active.clear()
                    self.issued.clear()
                    self.first_ready.clear()
                self._iteration, self._layer = iteration, layer

        def remaining(self, iteration, targets):
            with self._cv:
                return tuple(t for t in targets if t - 1 > self._layer) if iteration == self._iteration else ()

        def offer(self, iteration, layer, experts, packet):
            if not experts:
                return False
            top, scores, mask = packet
            values = dict(top)
            estimate = self.estimates.payload(layer) if self.estimates is not None else None
            with self._cv:
                self.check_error()
                if self._closed or iteration != self._iteration or layer <= self._layer:
                    return False
                if len(self._queue) >= self.options.queue_capacity:
                    raise RuntimeError('The forecast replacement queue is full')
                ready = self.first_ready.setdefault(layer, perf_counter_ns())
                self._queue.append((iteration, layer, experts, values, scores, mask, ready, estimate))
                self._cv.notify_all()
                return True

        def _process(self, forecast):
            iteration, layer, experts, values, scores, mask, ready, estimate = forecast
            with self._cv:
                if iteration != self._iteration or layer <= self._layer:
                    return
                previous = self.active.get(layer)
                if previous is not None:
                    for expert in previous[0]:
                        self._pending.pop((layer, expert), None)
                self.active[layer] = (experts, ready, mask, estimate)
                self.forecast_scores[layer] = (iteration, scores, mask)
                target = layer + 1
                if target in self.scored_layers and len(experts) == 6:
                    point = iteration - self.first_decode, target
                    self.events[point] = dict(step=point[0], target=target,
                        ranked_prediction_ids=experts, cpu_ready_ns=ready, states_at_owner_ingest={})
                    self.observe_residency(iteration, layer, experts)
                for expert in experts:
                    if (layer, expert) not in self.issued:
                        self._pending[layer, expert] = iteration, values[expert]

        submit_candidate = _derive(ProbabilityScheduler.submit_candidate, (
            ('payload, mask, rule)', 'payload, mask, rule, iteration)'),
            ('    return outcome != 0',
             '    if outcome == 2:\n'
             '        with self._cv:\n'
             '            if iteration == self._iteration:\n'
             '                self.issued.add(key)\n'
             '    return outcome != 0'),
        ))

        _dispatch_ranked = _derive(MapPredictor._dispatch, (
            ('        submitted = self.cache.prefetch(key)',
             '        submitted = self.submit_candidate(iteration, key)'),
        ))

        def _dispatch(self):
            if self.estimates is None:
                return self._dispatch_ranked()
            with self._cv:
                iteration, progress = self._iteration, self._layer
                for key, (epoch, _) in tuple(self._pending.items()):
                    if epoch != iteration or key[0] <= progress or self.cache.contains(key):
                        del self._pending[key]
                if (iteration, progress) != (self._scheduled_iteration, self._scheduled_layer):
                    self.cache.expire_prefetches(progress, iteration != self._scheduled_iteration)
                    self._scheduled_iteration, self._scheduled_layer = iteration, progress
                offers, keys = [], {}
                for layer, (experts, ready, mask, estimate) in self.active.items():
                    chance, reuse = estimate
                    pending = []
                    for rank, expert in enumerate(experts):
                        key = layer, expert
                        if key in self._pending:
                            expert_index = self.cache._indices[key]
                            keys[expert_index] = key
                            pending.append((expert_index, chance[rank]))
                    if pending:
                        offers.append((layer, ready, self.windows[str(layer + 1)], mask, reuse, pending))
            if not offers:
                return False
            expert_index, gain, evaluated = self.native.prefetch_joint(
                self.cache._native, offers, iteration, self.model.policy['copy_ns'])
            self.gains['pairs_evaluated'] += evaluated
            if expert_index < 0:
                return False
            with self._cv:
                key = keys[expert_index]
                self._pending.pop(key, None)
                if iteration == self._iteration:
                    self.issued.add(key)
            self.gains['copies_started'] += 1
            self.gains['estimated_positive_gain_ns'] += gain
            return True

    return Scheduler


def configure(engine, lifetime, mode):
    if mode in MODES:
        from paper80_v2 import matcher

        original = matcher._bank_winner

        def bank_winner(state, source, index, qa, qm, legal, previous):
            result = original(state, source, index, qa, qm, legal, previous)
            if getattr(state, 'feedback_candidates', None) is not None:
                track_neighbors(state, source, state._work[source]['score'], legal)
            return result

        lifetime.enter_context(patch.object(matcher, '_bank_winner', bank_winner))

    summarize = engine.summarize

    def summarize_revisions(steps):
        from .grouped_budget_compare import forecast_quality
        from .deepseek_shifted_groups import TARGETS

        data = summarize(steps)
        if engine.enabled:
            visible = {(step, layer): engine.in_time.get((step, layer), ())
                       for step in range(steps) for layer in TARGETS}
            data['cutoff_layers'] = forecast_quality(visible, engine.native, TARGETS, 6)['layers']
            data['initial_layers'] = data['layers']
        return data

    engine.summarize = summarize_revisions


def capture_handoff(original, mode):
    from .residual_anchor_capture import make_capture

    incremental = mode in ('progressive', 'joint')

    @contextmanager
    def handoff(base):
        with original(base) as parent:
            class Request(parent.request_type):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.engine = self.publish.__self__
                    self.feedback_group = None
                    self.feedback_counts = Counter()
                    self.feedback_ns = 0

                def _anchor(self, head):
                    if self.feedback_group is not None and len(self.feedback_group.remaining) != 1:
                        raise ValueError('The next group arrived before the previous route feedback')
                    initial_group(self, head, incremental)

                def observe_route(self, step, layer, ids):
                    group = self.feedback_group
                    self.feedback_counts['real_routes'] += 1
                    if group is None:
                        return
                    from .wildchat_ready_cpu import scheduling_order

                    started = perf_counter_ns()
                    group.reveal(step, layer)
                    remaining = self.engine.predictor.remaining(self.engine.first_decode + step, group.remaining)
                    self.feedback_counts['past_gate_before_rank'] += len(group.remaining) - len(remaining)
                    if remaining:
                        group.weights.observe(group.candidate_sets(layer), ids)
                    for target in remaining:
                        keys, probabilities, payload = self.engine.feedback_rank(
                            group.bases[target], group.correction(target), group.scale)
                        if keys is None:
                            self.feedback_counts['nonfinite'] += 1
                            continue
                        keys, probabilities = keys.tolist(), probabilities.tolist()
                        ranked = tuple(scheduling_order(keys, probabilities))
                        previous = self.engine.in_time.get((step, target), ())
                        if self.engine.revise(step, target, ranked, zip(keys, probabilities), payload):
                            self.feedback_counts['accepted'] += 1
                            self.feedback_counts['changed_set'] += set(ranked) != set(previous)
                        else:
                            self.feedback_counts['past_gate_after_rank'] += 1
                    self.feedback_ns += perf_counter_ns() - started

                def commit_prepared(self, step):
                    if self.feedback_group is not None and len(self.feedback_group.remaining) != 1:
                        raise ValueError('A Token commit arrived before its final group feedback')
                    if mode == 'joint':
                        self.engine.predictor.estimates.complete(step, self.engine)
                    self.feedback_group = None
                    return super().commit_prepared(step)

            class Capture(parent):
                request_type = Request

                def finish(self, steps=None):
                    result = super().finish(steps)
                    if result is not None:
                        result.update(feedback_counts=dict(self.request.feedback_counts),
                                      feedback_ns=self.request.feedback_ns)
                    return result

            if not incremental:
                yield Capture
                return

            class FeedbackCapture(Capture):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.feedback_layers = frozenset(layer for _, group in self.request.plan.groups
                                                     for layer in group[:-1])
                    self.messages = Queue(maxsize=64 * (10 + len(self.feedback_layers)) + 1)

                _consume = _derive(make_capture(True)._consume, (
                    ('            while (message := self.messages.get()) is not None:\n',
                     '            while (message := self.messages.get()) is not None:\n'
                     '                if len(message) == 3:\n'
                     '                    self.request.observe_route(*message)\n'
                     '                    continue\n'
                     '                if len(message) == 2:\n'
                     '                    step, finished = message\n'
                     '                    finished.synchronize()\n'
                     '                    self.request.commit_prepared(step)\n'
                     '                    continue\n'),
                    ('ANCHORS.index(target)', 'self.request.plan.anchors.index(target)'),
                    ('                    stream.wait_event(producer)',
                     '                    if producer is not None:\n'
                     '                        stream.wait_event(producer)'),
                    ('                        for field, value, _ in source:\n'
                     '                            result[field].copy_(value.reshape(2048), non_blocking=True)\n'
                     '                            if value.is_cuda:\n'
                     '                                self.d2h_bytes += 4096\n',
                     '                        self.pack_history(torch, result, source)\n'),
                ))

                def finish(self, steps=None):
                    result = super().finish(steps)
                    if steps is not None and self.request.feedback_counts['real_routes'] != steps * len(self.feedback_layers):
                        raise ValueError('Incomplete true route feedback stream')
                    return result

            yield FeedbackCapture

    return handoff


def enabled_engine(parent, mode, windows):
    from .finemoe_residual_runtime import FineMoEResidual
    from .shifted_probability_eviction_80 import load_native

    scheduler = scheduler_type()

    class Engine(parent):
        def _initialize(self, model, config):
            from . import shifted_rank6_score_13g_80 as rank6
            from .deepseek_grouped_13g import rebind

            def make(cache, options):
                self.timing_nodes = config['timing_nodes']
                self.counters.set_timing_nodes(cache._native, self.timing_nodes)
                s = scheduler(cache, options, config['rank6_score'], self.counters, windows)
                s.scored_layers = frozenset(rank6.LAYERS)
                return s

            self.feedback_rank = load_native().rank_with_probabilities
            rebind(FineMoEResidual._initialize, ResidualScheduler=make)(self, model, config)

        def readback(self, layer, ids):
            super().readback(layer, ids)
            if mode != 'static3' and self.phase == 'decode' and layer in self.request.feedback_layers:
                self.request.messages.put_nowait((self.calls - 2, layer, ids))

        def revise(self, step, target, ranked, scores, payload):
            offered = ranked[:self.residual_predictor.plan.width(target)]
            mask = sum(1 << expert for expert in ranked)
            if self.predictor.offer(self.first_decode + step, target - 1, offered, (scores, payload, mask)):
                self.in_time[step, target] = ranked
                return True
            return False

        def summarize(self, steps):
            data = super().summarize(steps)
            if windows:
                data['utility'] = dict(self.predictor.gains)
            return data

    return Engine


def build_engine(run, lifetime, budget):
    mode = run.cfg['feedback_mode']

    def select_engine(parent, cfg):
        if mode in ('progressive', 'joint'):
            return enabled_engine(parent, mode, cfg.get('utility_windows'))
        return parent

    def derive_engine(original, edits, **scope):
        # The cache frontend imports its binary at module import. Install the
        # assigned native build before constructing the feedback subclass.
        return _derive(original, (*edits, (
            '    from .finemoe_timing_nodes_runtime import FineMoETimingNodes',
            '    from .finemoe_timing_nodes_runtime import FineMoETimingNodes\n'
            '    FineMoETimingNodes = select_engine(FineMoETimingNodes, cfg)'),
        ), select_engine=select_engine, **scope)

    def handoff(cfg):
        original = review.prepared_handoff(cfg)
        return capture_handoff(original, mode) if mode in MODES else original

    def api(native, **options):
        original = review.cache_api(native, **options)
        if mode == 'joint':
            original.prefetch_joint = native.prefetch_joint
        return original

    engine_builder = _derive(review.build_engine, (
        ('        attach_pressure(engine, cfg)', '        configure_feedback(engine, lifetime, cfg["feedback_mode"])'),
    ), _derive=derive_engine, prepared_handoff=handoff, cache_api=api, configure_feedback=configure)
    engine_builder(run, lifetime, budget)
