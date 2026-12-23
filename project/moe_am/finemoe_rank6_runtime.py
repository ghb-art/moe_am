"""Connect the calibrated rank-six policy to FineMoE's existing dispatch."""

from collections import Counter
from time import perf_counter_ns

from paper80_v2.resident import _derive

from . import shifted_rank6_score_13g_80 as original
from .finemoe_residual_runtime import FineMoEResidual, ResidualScheduler


# Native submission checks the clock after acquiring the copy lock. Reuse the
# historical gate window, smoothing and cold-start rule from the 1,600 run.
copy_window = _derive(original.RankSix.admit, (
    ('def admit(self, arbiter, row, expert, now):', 'def admit(self, arbiter, row):'),
    ("    if not samples:\n"
     '        allowed = layer not in STATIC_TOP5\n'
     "        row['rank6_decision'] = 'fallback_allow' if allowed else 'fallback_skip'\n"
     '        return allowed\n'
     "    remaining = max(0, median(samples) - (now - row['cpu_ready_ns']))\n"
     "    score = self.probability(layer, expert) * min(remaining, self.policy['copy_ns'])\n"
     "    allowed = score >= self.policy['threshold_ns']\n"
     "    row['rank6_decision'] = 'score_allow' if allowed else 'score_skip'\n"
     '    return allowed',
     '    return (median(samples), -1) if samples else (0., int(layer not in STATIC_TOP5))'),
))


class RankSixScheduler(ResidualScheduler):
    def __init__(self, cache, options, policy, native):
        self.model = original.RankSix(policy, {})
        self.native = native
        self.events = {}
        super().__init__(cache, options)

    def begin_request(self, first_decode):
        self.first_decode = first_decode
        self.events.clear()
        self.model.native_ready.clear()

    def offer(self, iteration, layer, experts, scores):
        if layer + 1 in original.LAYERS and len(experts) == 6:
            step, target = iteration - self.first_decode, layer + 1
            self.events[step, target] = dict(step=step, target=target, ranked_prediction_ids=experts,
                                            cpu_ready_ns=perf_counter_ns(), states_at_owner_ingest={})
        return super().offer(iteration, layer, experts, scores)

    _process = _derive(ResidualScheduler._process, (
        ('            self.cache.update_layer_probabilities(layer, probabilities)',
         '            self.observe_residency(iteration, layer, experts)\n'
         '            self.cache.update_layer_probabilities(layer, probabilities)'),
    ))

    def observe_residency(self, iteration, layer, experts):
        row = self.events.get((iteration - self.first_decode, layer + 1))
        if row is not None:
            expert = experts[5]
            if not self.cache.contains((layer, expert)):
                row['states_at_owner_ingest'][expert] = 'missing'

    _dispatch = _derive(ResidualScheduler._dispatch, (
        ('        submitted = self.cache.prefetch(key)', '        submitted = self.submit_candidate(iteration, key)'),
    ))

    def submit_candidate(self, iteration, key):
        layer, expert = key
        row = self.events.get((iteration - self.first_decode, layer + 1))
        if row is None or expert != row['ranked_prediction_ids'][5]:
            return self.cache.prefetch(key)
        if 'admission' not in row:
            window, fallback = copy_window(self.model, self, row)
            probability = self.model.probability(layer + 1, expert) if fallback < 0 else 0.
            row['admission'] = (window, probability, fallback)
        window, probability, fallback = row['admission']
        with self._cv:
            if iteration != self._iteration or layer <= self._layer:
                return True
        outcome = self.native.prefetch_rank6(self.cache._native, self.cache._indices[key], row['cpu_ready_ns'],
                                            window, probability, self.model.policy['copy_ns'],
                                            self.model.policy['threshold_ns'], fallback)
        if outcome in (2, 3):
            decision = 'score' if fallback < 0 else 'fallback'
            row['rank6_decision'] = decision + ('_allow' if outcome == 2 else '_skip')
            row['started'] = outcome == 2
        return outcome != 0

    def finish(self, native_ids, *, learn):
        if len(self.model.native_ready) != len(native_ids) * len(original.LAYERS):
            raise ValueError('The FineMoE native-ID clock did not cover the scored layers')
        counts = {str(layer): Counter() for layer in original.LAYERS}
        for (step, target), row in self.events.items():
            expert = row['ranked_prediction_ids'][5]
            selected = expert in native_ids[step][target]
            missing = self.model.record(row, selected, learn=learn)
            started = row.get('started', False)
            counter = counts[str(target)]
            counter.update(observed_missing=missing, selected_when_missing=missing and selected,
                           started=started, started_and_selected=started and selected)
            if 'rank6_decision' in row:
                counter[row['rank6_decision']] += 1
        return {layer: dict(count) for layer, count in counts.items()}


class FineMoERankSix(FineMoEResidual):
    def _initialize(self, model, config):
        def scheduler(cache, options):
            return RankSixScheduler(cache, options, config['rank6_score'], self.counters)

        initialize = original.rebind(FineMoEResidual._initialize, ResidualScheduler=scheduler)
        initialize(self, model, config)

    def begin_request(self, row):
        self.predictor.begin_request(self.iteration + 2)
        super().begin_request(row)

    def readback(self, layer, ids):
        if self.enabled and self.phase == 'decode' and layer in original.LAYERS:
            self.predictor.model.native_ready[self.calls - 2, layer] = perf_counter_ns()
        super().readback(layer, ids)

    def summarize(self, steps):
        result = super().summarize(steps)
        if self.enabled:
            result['rank6_by_layer'] = self.predictor.finish(self.native, learn=not self.smoke)
        return result
