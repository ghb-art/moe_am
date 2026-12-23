"""Q7 only. All 26 layers and original six ranks share one admission policy.

The Python scheduler captures the first still-live owner snapshot and prepares
immutable per-request probability tables. The native cache evaluates the clock
under its submission lock. All labels and all joins are processed after drain.
This module can be imported without PyTorch, CUDA, or the model.
"""

from dataclasses import dataclass, field
from math import isfinite
from statistics import median
from struct import Struct
from time import perf_counter_ns

LAYERS = 26
RANKS = 6
EXPERTS = 64
HISTORY = 3
THRESHOLD_NS = 200_000
COPY_NS = 700_000
LAMBDA_L, LAMBDA_E = 32, 16
# In (step, physical_layer) order. Bit zero is original rank one.
# missing=-2: no prediction, -1: owner did not receive a live prediction.
# remaining=-1: no time sample or no terminal decision (check both masks).
ROW = Struct('<qqbBB6B6B6d')
UNAVAILABLE = (255,) * RANKS
FIELDS = ('predicted', 'ingested', 'valid', 'hits', 'passed', 'rejected',
          'no_sample', 'short', 'started', 'invalid', 'undecided', 'no_sample_valid')


def config(enabled, priors=None):
    """Calibration may omit priors only with admission disabled."""
    if not isinstance(enabled, bool) or (enabled and priors is None):
        raise ValueError('Admission requires the frozen six-rank calibration')
    if priors is not None:
        priors = list(priors)
        if len(priors) != RANKS or not all(isfinite(p) and 0 <= p <= 1 for p in priors):
            raise ValueError('Expected six rank-specific probabilities in [0,1]')
    return dict(enabled=enabled, priors=priors, history_steps=HISTORY, layer_strength=LAMBDA_L,
                expert_strength=LAMBDA_E, copy_ns=COPY_NS, threshold_ns=THRESHOLD_NS)


@dataclass(slots=True)
class Forecast:
    ready: int
    experts: tuple
    missing: int = -1
    window: float | None = None
    started: int = 0
    rejected: int = 0
    remaining: list = field(default_factory=lambda: [-1.] * RANKS)
    rules: dict = field(default_factory=dict)

    def decision(self, rank, outcome, remaining):
        """A busy retry is not a new observation or a final decision."""
        bit = 1 << (rank - 1)
        if outcome not in (2, 3) or self.missing < 0 or not (self.missing & bit):
            raise ValueError('No corresponding original missing candidate')
        if (self.started | self.rejected) & bit:
            raise ValueError('Duplicate final prefetch decision')
        if self.window is None:
            if remaining != -1 or outcome == 3:
                raise ValueError('Missing window must bypass the threshold')
        elif not (0 <= remaining <= self.window):
            raise ValueError('Native clock result outside the forecast window')
        self.remaining[rank-1] = remaining
        if outcome == 2:
            self.started |= bit
        else:
            self.rejected |= bit


def estimate(events, ids_ready, step, layer):
    """Use the preceding three positions, not the last three valid samples."""
    samples = []
    for past in range(max(0, step-HISTORY), step):
        point = past, layer
        prior = events.get(point)
        if prior is not None and prior.missing >= 0:
            received = ids_ready.get(point)
            if received is not None and received >= prior.ready:
                samples.append(received - prior.ready)
    return median(samples) if samples else None


class Admission:
    def __init__(self, policy, native_ready):
        if policy != config(policy['enabled'], policy['priors']):
            raise ValueError('Unexpected Q7 parameters or legacy rule')
        self.policy = policy
        self.native_ready = native_ready
        self.requests = 0
        self.layer_count = [0] * (LAYERS * RANKS)
        self.layer_hits = [0] * (LAYERS * RANKS)
        self.expert_count = [0] * (LAYERS * RANKS * EXPERTS)
        self.expert_hits = [0] * (LAYERS * RANKS * EXPERTS)
        self._refresh()

    def _refresh(self):
        # Rebuild between requests. No current-request label is available in flight.
        self.probabilities = []
        priors = self.policy['priors']
        if priors is None:
            return
        for i, (n, h) in enumerate(zip(self.layer_count, self.layer_hits)):
            parent = (h + LAMBDA_L * priors[i % RANKS]) / (n + LAMBDA_L)
            self.probabilities.extend((self.expert_hits[j] + LAMBDA_E * parent)
                                      / (self.expert_count[j] + LAMBDA_E)
                                      for j in range(i * EXPERTS, (i+1) * EXPERTS))

    def probability(self, layer, expert, rank):
        if not self.probabilities:
            raise ValueError('Calibration has no prior and may not use scores')
        return self.probabilities[((layer-1)*RANKS+rank-1)*EXPERTS+expert]

    def receive(self, events, step, layer, mask):
        row = events[step, layer]
        if row.missing != -1 or not 0 <= mask < 1 << RANKS:
            raise ValueError('Duplicate observation or invalid occupancy mask')
        row.missing = mask
        row.window = estimate(events, self.native_ready, step, layer)
        # The cache accepts fallback=1 (no sample), 2 (disabled), -1 (score).
        mode = 1 if row.window is None else (-1 if self.policy['enabled'] else 2)
        for rank, expert in enumerate(row.experts, 1):
            if mask & (1 << (rank-1)):
                # In calibration mode with mode=1 or 2, the probability argument is unused.
                p = self.probability(layer, expert, rank) if self.probabilities else 0.
                rule = row.ready, row.window or 0., p, COPY_NS, THRESHOLD_NS, mode
                row.rules[expert] = rank, rule

    def finish(self, events, native_ids, forecasts, submitted, *, learn):
        """Count each missing candidate once, including expired and blocked experts."""
        steps = len(native_ids)
        if len(self.native_ready) != steps * LAYERS or len(forecasts) != steps * LAYERS:
            raise ValueError('Native or predicted layer timeline is incomplete')
        totals = [dict(layer=i//RANKS+1, rank=i%RANKS+1, **dict.fromkeys(FIELDS, 0))
                  for i in range(LAYERS*RANKS)]
        payload = bytearray(steps * LAYERS * ROW.size)
        updates = []
        for step, routes in enumerate(native_ids):
            for layer in range(1, LAYERS+1):
                point = step, layer
                ids_ns = self.native_ready[point]
                actual = routes[layer]
                if len(actual) != RANKS or len(set(actual)) != RANKS or min(actual) < 0 or max(actual) >= EXPERTS:
                    raise ValueError('Expected six distinct true experts')
                offset = (step*LAYERS + layer-1) * ROW.size
                event = events.get(point)
                if event is None:
                    if forecasts[point]:
                        raise ValueError('A full forecast disappeared')
                    ROW.pack_into(payload, offset, 0, ids_ns, -2, 0, 0, *UNAVAILABLE, *actual, *([-1.]*RANKS))
                    continue
                if tuple(forecasts[point]) != event.experts:
                    raise ValueError('Observed ranks differ from complete predictions')
                mask = event.missing
                if mask >= 0 and (ids_ns < event.ready or
                                  event.window != estimate(events, self.native_ready, step, layer)):
                    raise ValueError('Noncausal window or invalid forecast-delivery clock')
                if (event.started & event.rejected or
                        (event.started | event.rejected) & ~(max(0, mask))):
                    raise ValueError('Decision with no prior missing observation')
                ROW.pack_into(payload, offset, event.ready, ids_ns, mask, event.started, event.rejected,
                              *event.experts, *actual, *event.remaining)
                for r, expert in enumerate(event.experts):
                    i = (layer-1) * RANKS + r
                    count = totals[i]
                    count['predicted'] += 1
                    if mask < 0:
                        continue
                    count['ingested'] += 1
                    bit = 1 << r
                    if not (mask & bit):
                        continue
                    hit = expert in actual
                    count['valid'] += 1
                    count['hits'] += hit
                    count['no_sample_valid'] += event.window is None
                    updates.append((i, i*EXPERTS+expert, hit))
                    if not ((event.started | event.rejected) & bit):
                        count['undecided'] += 1
                        continue
                    started = bool(event.started & bit)
                    if event.window is not None:
                        remaining = event.remaining[r]
                        count['short'] += remaining < THRESHOLD_NS
                        if self.policy['enabled']:
                            p = self.probability(layer, expert, r+1)
                            if started != (p * min(remaining, COPY_NS) >= THRESHOLD_NS):
                                raise ValueError('Native admission differs from the frozen formula')
                    else:
                        count['no_sample'] += 1
                    if not started and (not self.policy['enabled'] or event.window is None):
                        raise ValueError('Disabled or cold admission rejected a candidate')
                    count['passed'] += started
                    count['rejected'] += not started
                    count['started'] += started
                    count['invalid'] += started and not hit
        if sum(row['started'] for row in totals) != submitted:
            raise ValueError('Started masks do not reconcile with actual prefetch copies')
        if learn:
            for i, j, hit in updates:
                self.layer_count[i] += 1
                self.layer_hits[i] += hit
                self.expert_count[j] += 1
                self.expert_hits[j] += hit
            self.requests += 1
            self._refresh()
        return dict(by_layer_rank=totals, completed_requests=self.requests), bytes(payload)


def install_deep(lifetime):
    """Replace the old rank-six gate only inside this experiment's runtime."""
    from unittest.mock import patch
    from paper80_v2.resident import _derive
    from .deepseek_grouped_13g import rebind
    from .finemoe_rank6_runtime import FineMoERankSix
    from .finemoe_residual_runtime import FineMoEResidual, ResidualScheduler
    from . import finemoe_timing_nodes_runtime as runtime
    from .retrace_unified_prefetch import priority

    dispatch = _derive(ResidualScheduler._dispatch, (
        ('(-self._pending[k][1] / (k[0] - layer), k)', 'priority(*k, self._pending[k][1], layer)'),
        ('submitted = self.cache.prefetch(key)', 'submitted = self.submit_candidate(iteration, key)'),
    ), priority=priority)

    class Scheduler(runtime.GateCutoffScheduler):
        def __init__(self, cache, options, policy, native):
            self.model = Admission(policy, {})
            self.native = native
            self.events = {}
            self.forecast_scores = {}
            ResidualScheduler.__init__(self, cache, options)

        def offer(self, iteration, layer, experts, scores):
            ready = perf_counter_ns()
            if not experts:
                return False
            point = iteration-self.first_decode, layer+1
            if len(experts) != RANKS or point in self.events:
                raise ValueError('Expected one full six-expert forecast per point')
            top_scores, payload, mask = scores
            if mask != sum(1 << e for e in experts):
                raise ValueError('The predicted protection set must contain all six experts')
            self.events[point] = Forecast(ready, tuple(experts))
            self.forecast_scores[layer] = iteration, payload, mask
            return ResidualScheduler.offer(self, iteration, layer, experts, top_scores)

        def _process(self, forecast):
            iteration, layer, experts, probabilities = forecast
            with self._cv:
                if iteration != self._iteration or layer <= self._layer:
                    return
                indices = tuple(self.cache._indices[layer, e] for e in experts)
                missing = self.native.q7_missing(self.cache._native, indices, iteration)
                if missing == -1:
                    return
                self.model.receive(self.events, iteration-self.first_decode, layer+1, missing)
                for r, expert in enumerate(experts):
                    if missing & (1 << r):
                        self._pending[layer, expert] = iteration, probabilities[expert]

        def submit_candidate(self, iteration, key):
            layer, expert = key
            with self._cv:
                if iteration != self._iteration or layer <= self._layer:
                    return True
                epoch, payload, mask = self.forecast_scores[layer]
                if epoch != iteration:
                    raise ValueError('Eviction scores escaped the forecast step')
            row = self.events[iteration-self.first_decode, layer+1]
            rank, rule = row.rules[expert]
            outcome, remaining = self.native.q7_submit(
                self.cache._native, self.cache._indices[key], payload, mask, rule, iteration)
            if outcome in (2, 3):
                row.decision(rank, outcome, remaining)
            elif outcome not in (0, 1, 4):
                raise ValueError('Unrecognized native submission result')
            return outcome != 0

        _dispatch = dispatch

    def readback(self, layer, ids):
        if self.enabled and self.phase == 'decode':
            self.predictor.model.native_ready[self.calls-2, layer] = perf_counter_ns()
        FineMoEResidual.readback(self, layer, ids)

    def summarize(self, steps):
        result = FineMoEResidual.summarize(self, steps)
        if self.enabled:
            scheduler = self.predictor
            result['q7'], result['q7_bytes'] = scheduler.model.finish(
                scheduler.events, self.native, self.forecasts, result['decode_prefetch_copies'],
                learn=not self.smoke)
            result['rank6_by_layer'] = {}
        return result

    initialize = rebind(runtime.FineMoETimingNodes._initialize, GateCutoffScheduler=Scheduler)
    lifetime.enter_context(patch.object(runtime.FineMoETimingNodes, '_initialize', initialize))
    lifetime.enter_context(patch.multiple(FineMoERankSix, readback=readback, summarize=summarize))
