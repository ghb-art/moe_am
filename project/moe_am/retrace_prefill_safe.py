"""Prefill D. One real residual per eligible group, with prompt-wide victim protection."""

from array import array
from collections import Counter
from math import isfinite
from time import perf_counter_ns
from unittest.mock import patch

from .deepseek_grouped_13g import rebind
from . import retrace_prefill_runtime as runtime

LAYERS = 26
EXPERTS = 64
MAX_COPIES = 3
ALL = (1 << EXPERTS) - 1


def bucket(length):
    """Powers of two, pooling prompts up to 16 tokens."""
    if not 1 <= length <= 512:
        raise ValueError('Expected a real prompt of 1–512 tokens')
    return 1 << max(4, (length - 1).bit_length())


class PromptHistory:
    """Per-prompt inclusion, once per expert, irrespective of how many rows use it."""

    def __init__(self):
        self.bins = {}

    def observe(self, length, active):
        if len(active) != LAYERS:
            raise ValueError('Incomplete prompt routes')
        n, counts = self.bins.get(bucket(length), (0, [Counter() for _ in active]))
        for counter, experts in zip(counts, active, strict=True):
            counter.update(set(experts))
        self.bins[bucket(length)] = n + 1, counts

    def plan(self, length, residents, capacities):
        """No eviction on a tie or with no history. Free slots can always be used."""
        if len(residents) != LAYERS or len(capacities) != LAYERS:
            raise ValueError('Wrong number of cache masks')
        if length == 1:
            return {}
        n, counts = self.bins.get(bucket(length), (0, None))
        plans = {}
        for layer, (mask, capacity) in enumerate(zip(residents, capacities, strict=True)):
            free = capacity - mask.bit_count()
            if mask < 0 or mask > ALL or free < 0:
                raise ValueError('Invalid layer occupancy')
            cold = 0
            if n:
                remaining = mask
                while remaining:
                    bit = remaining & -remaining
                    if 2 * counts[layer][bit.bit_length() - 1] < n:
                        cold |= bit
                    remaining ^= bit
            if free or cold:
                plans[layer] = (mask, cold, free, n, counts[layer] if n else {})
        return plans


def offer(plan, probabilities, ranking):
    """Return a frozen eviction score, mask, and the ordered nonresident prefix."""
    resident, cold, free, seen, counts = plan
    p = array('f')
    p.frombytes(probabilities)
    if len(p) != EXPERTS or not all(0 <= score <= 1 and isfinite(score) for score in p):
        raise ValueError('Expected 64 finite expert probabilities')
    if len(ranking) != 6 or len(set(ranking)) != 6 or any(not 0 <= e < EXPERTS for e in ranking):
        raise ValueError('Expected a unique native Top-6 prediction')
    # For an unprotected victim, lower empirical prompt use dominates the
    # current probability. Ties in both are broken by ordinary native LRU.
    protected = (resident & ~cold) | sum(1 << e for e in ranking)
    limit = min(MAX_COPIES, free + (cold & ~protected).bit_count())
    candidates = [(e, float(p[e])) for e in ranking if not (resident >> e) & 1][:limit]
    if not candidates:
        return None
    scores = array('f', ((counts.get(e, 0) + p[e]) / (seen + 1) for e in range(EXPERTS)))
    return scores.tobytes(), protected, candidates


def account(started, active):
    """Count actual H2D, wrong copies and displaced real demand separately."""
    hits = reloads = victims = 0
    per_layer = Counter()
    for (layer, expert), victim in started.items():
        per_layer[layer] += 1
        if per_layer[layer] > MAX_COPIES or (layer, victim) in started:
            raise ValueError('A predicted copy was recycled or the layer cap was exceeded')
        hits += expert in active[layer]
        victims += victim >= 0
        reloads += victim >= 0 and victim in active[layer]
    return dict(started=len(started), used=hits, unused=len(started) - hits, victims=victims,
                reloaded=reloads, net_demand_avoided_at_same_entry=hits - reloads)


def scheduler_type(base, native):
    class Scheduler(base):
        def begin_request(self, first_decode):
            super().begin_request(first_decode)
            self.prompt_started, self.heads, self.plans = {}, {}, {}
            self.diag = Counter()

        def offer_prompt(self, iteration, layer, candidates):
            if not candidates or layer not in self.plans or not self.prompt_live(iteration, layer):
                return False
            payload, ranked = candidates
            batch = offer(self.plans[layer], payload, ranked)
            if batch is None:
                return False
            scores, protected, order = batch
            with self._cv:
                if self._closed or self._iteration != iteration or layer <= self._layer:
                    return False
                if layer in self.heads:
                    raise ValueError('Duplicate prompt forecast')
                self.heads[layer] = scores, protected, iter(order)
                self._next(iteration, layer)
                self._cv.notify_all()
            return True

        def _next(self, iteration, layer):
            # At most one pending head per layer. This also bounds contains()
            # traffic in the shared FineMoE dispatcher.
            if iteration == self._iteration and layer > self._layer:
                item = next(self.heads[layer][2], None)
                if item is not None:
                    expert, probability = item
                    self._pending[layer, expert] = iteration, probability

        def submit_candidate(self, iteration, key):
            if iteration != self.first_decode - 1:
                return super().submit_candidate(iteration, key)
            layer, _ = key
            scores, mask, _ = self.heads[layer]
            result, victim = native.prefetch_prompt_safe(
                self.cache._native, self.cache._indices[key], scores, mask, iteration)
            if result == 0:
                return False
            if result == 2:
                if key in self.prompt_started or (victim >= 0 and mask & (1 << victim)):
                    raise ValueError('Duplicate copy or protected victim')
                self.prompt_started[key] = victim
            elif result == 3:
                self.diag['no_victim'] += 1
            elif result not in (1, 4):
                raise ValueError('Unknown Prefill submission result')
            if result in (1, 2):
                with self._cv:
                    self._next(iteration, layer)
            return True

    return Scheduler


def capture_type(base, rank):
    from .finemoe_prompt_predict import PromptPacket

    class Capture(base):
        def __init__(self, *args):
            super().__init__(*args)
            # Reuse C's private, read-only-at-query history and one exact
            # nearest neighbour per group. Keep the full distribution as in Decode.
            self.prompt.positions = (self.prompt_length - 1,)
            payloads = {}

            def score(target, anchor, delta, scale):
                ids, top, payload = rank(anchor, delta, scale)
                if ids is not None:
                    payloads[target] = payload
                return ids, top, ()

            self.prompt.request.predictor.rank = score
            self.payloads = payloads

        def issue_prompt(self, slot, anchor, _module, args, kwargs):
            scheduler = self.observer.predictor
            if not any(t - 1 in scheduler.plans for t in self.prompt.plan.targets(anchor)):
                return
            if self.observer.phase != 'prefill' or self.error is not None:
                raise RuntimeError('Invalid prompt dispatch lifetime') from self.error
            residual = args[0] if args else kwargs['hidden_states']
            if residual.shape != (1, self.prompt_length, 2048) or residual.dtype != self.torch.bfloat16:
                raise ValueError('Expected a native BF16 source residual')
            source = residual[0, -1:]
            produced, _ = self.pool.prompt_events[slot]
            produced.record(self.torch.cuda.current_stream())
            self.messages.put_nowait(PromptPacket(self.observer.iteration, slot, anchor, source, perf_counter_ns()))
            scheduler.diag['issued_groups'] += 1

        def consume_prompt(self, packet):
            scheduler = self.observer.predictor
            layers = [t - 1 for t in self.prompt.plan.targets(packet.anchor) if t - 1 in scheduler.plans]
            if not layers or not scheduler.prompt_live(packet.iteration, layers[-1]):
                return
            producer, ready = self.pool.prompt_events[packet.slot]
            rows = self.pool.prompt_rows[packet.slot, :1]
            with self.torch.cuda.stream(self.pool.stream):
                self.pool.stream.wait_event(producer)
                rows.copy_(packet.source, non_blocking=True)
                ready.record(self.pool.stream)
            ready.synchronize()
            if not scheduler.prompt_live(packet.iteration, layers[-1]):
                return
            self.prompt.match(packet.anchor, rows)
            scheduler.diag['scored_groups'] += 1
            for layer in layers:
                target = layer + 1
                ranked = self.prompt.ranked[target][-1]
                if ranked and target in self.payloads:
                    scheduler.offer_prompt(packet.iteration, layer, (self.payloads[target], ranked))

    return Capture


def install(lifetime, native, arm):
    """Opt in only for D. All decode methods are inherited unchanged."""
    from . import finemoe_timing_nodes_runtime as timing
    from .finemoe_probability_runtime import reference
    from .retrace_prefill_runtime import install_engine

    install_engine(lifetime, native, 'C' if arm == 'D' else arm)
    if arm != 'D':
        return
    parent = timing.FineMoETimingNodes
    scheduler = scheduler_type(parent._initialize.__globals__['GateCutoffScheduler'], native)

    class Engine(parent):
        _initialize = rebind(parent._initialize, GateCutoffScheduler=scheduler)

        def __init__(self, model, config, scorer, counters, guard, smoke, lifetime):
            super().__init__(model, config, scorer, counters, guard, smoke, lifetime)
            self.history = PromptHistory()
            self.capacities = tuple(config['layer_slots'][str(i)] for i in range(1, LAYERS + 1))
            self.capture = capture_type(self.capture, reference.load_native().rank_with_probabilities)

        def begin_iteration(self, module, args, embedding):
            super().begin_iteration(module, args, embedding)
            if self.prefill:
                self.length = embedding.shape[1]
                self.entry_masks = native.prompt_residents(self.cache._native)
                self.predictor.plans = self.history.plan(self.length, self.entry_masks, self.capacities)

        def summarize(self, steps):
            result = super().summarize(steps)
            active = [set(ids) for ids in self.prompt_routes]
            if any(len(ids) != 6 * self.length for ids in self.prompt_routes):
                raise ValueError('Incomplete real prompt Gate trace')
            diag = account(self.predictor.prompt_started, active)
            missing = sum(not (mask >> e) & 1 for mask, experts in zip(self.entry_masks, active, strict=True)
                          for e in experts)
            # The single-row case takes the original decode-shaped FFN path.
            if (diag['started'] != result['prefill_prefetch_copies'] or
                    (self.length > 1 and missing - diag['net_demand_avoided_at_same_entry']
                     != result['prefill_demand_copies'])):
                raise ValueError('Prefill physical copies do not reconcile')
            result['prefill_detail'] = dict(diag, entry_missing=missing, **self.predictor.diag)
            self.history.observe(self.length, active)
            return result

    lifetime.enter_context(patch.object(timing, 'FineMoETimingNodes', Engine))


def smoke(run, engine, measure):
    runtime.smoke(run, engine, measure)
    if run.method == 'D':
        engine.history = PromptHistory()


def engine(run, lifetime, budget):
    rebind(runtime.engine, install_engine=install, smoke=smoke)(run, lifetime, budget)
