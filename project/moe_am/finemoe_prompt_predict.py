"""Run the existing eight-group residual predictor on sampled prompt rows."""

from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from functools import partial
from inspect import unwrap
from time import perf_counter_ns
from types import SimpleNamespace

from paper80_v2.resident import _derive

from .finemoe_prefill_overlap import optimized_forward, route_prompt
from .shifted_phase_runtime import input_consumer
from .shifted_rank6_cost import rebind


SAMPLE_TOKENS = 4


def sample_positions(length):
    if length <= SAMPLE_TOKENS:
        return tuple(range(length))
    return tuple(index * (length - 1) // (SAMPLE_TOKENS - 1) for index in range(SAMPLE_TOKENS))


def rank_candidates(offers):
    counts = Counter(expert for offer in offers for expert, _ in offer)
    scores = defaultdict(float)
    for offer in offers:
        for expert, score in offer:
            scores[expert] += score
    return [(expert, scores[expert] / len(offers))
            for expert in sorted(counts, key=lambda expert: (-counts[expert], -scores[expert], expert))]


@dataclass(frozen=True)
class PromptPacket:
    iteration: int
    slot: int
    anchor: int
    source: object
    started: int


class PromptMatch:
    def __init__(self, decoder, row, native_rank):
        predictor = copy(decoder.request.predictor)
        # The same CPU actor owns all history reads and decode commits. Borrow the
        # immutable-at-this-point rows and give the prompt lookup its own metadata.
        state = copy(predictor.state)
        state._lru = state._lru.copy()
        state._prediction_uses = state._prediction_uses.copy()
        state.counters = state.counters.copy()
        predictor.state = state
        predictor.source_projections = {}

        def rank(_target, base, delta, scale):
            ids, scores, _ = native_rank(base, delta, scale)
            return ids, scores, ()

        predictor.rank = rank
        self.request = SimpleNamespace(predictor=predictor, state=state)
        self.plan = decoder.plan
        self.anchor = type(decoder)._anchor
        self.anchor_core_ns = []
        self.rid, self.group, self.cutoff = row['id'], row['document_group'], state.sequence
        self.positions = sample_positions(len(row['input_ids']))
        self.offers = defaultdict(list)
        self.ranked = defaultdict(list)

    def _evaluate(self, target):
        answer = self.request.predictor.predict(target, self.z, None, None, request_id=self.rid,
                                                group=self.group, step=self.position, cutoff=self.cutoff)
        if target in self.plan.earlier and answer['projected_fallback']:
            answer.update(ids=(), schedule_ids=(), prediction_scores=(), extra_ids=())
        return answer

    def _publish(self, target, order, _extra, scores):
        order, weights = tuple(order), dict(scores)
        self.ranked[target].append(order)
        self.offers[target].append(tuple((expert, weights[expert]) for expert in order[:self.plan.width(target)]))

    def match(self, anchor, rows):
        for position, residual in zip(self.positions, rows, strict=True):
            self.position, self.z = position, residual
            self.request.predictor.source_projections.clear()
            self.anchor(self, anchor)
        self.request.predictor.source_projections.clear()
        self.z = None
        return {layer: rank_candidates(self.offers.pop(layer)) for layer in self.plan.targets(anchor)}


def with_prompt_messages(original, edits, **bindings):
    return _derive(original, (*edits, (
        '                if len(message) == 2:',
        '                if isinstance(message, PromptPacket):\n'
        '                    self.consume_prompt(message)\n'
        '                    continue\n'
        '                if len(message) == 2:',
    )), PromptPacket=PromptPacket, **bindings)


consume = rebind(unwrap(input_consumer), _derive=with_prompt_messages)(readback=True)


def prompt_capture(base, native_rank):
    class Capture(base):
        _consume = consume

        def __init__(self, model, observer, buffers, predictor, row, transport, guard, smoke):
            super().__init__(model, observer, buffers, predictor, row, transport, guard, smoke)
            self.prompt = PromptMatch(self.request, row, native_rank)
            self.prompt_length = len(row['input_ids'])
            self.messages.maxsize += len(self.prompt.plan.anchors)
            self.prompt_count = Counter()
            self.prompt_native = {}
            self.prompt_index = None

        def install(self, stack):
            super().install(stack)
            hooks = type(stack)()
            stack.callback(hooks.close)
            for slot, (source, targets) in enumerate(self.prompt.plan.groups):
                norm = self.model.model.layers[source].post_attention_layernorm
                hook = norm.register_forward_pre_hook(partial(self.issue_prompt, slot, targets[0]), with_kwargs=True)
                hooks.callback(hook.remove)
            hooks.callback(self.model.register_forward_hook(lambda *_: hooks.close()).remove)

        def issue_prompt(self, slot, anchor, _module, args, kwargs):
            if self.observer.phase != 'prefill':
                raise ValueError('Prompt source hook survived the first model forward')
            if self.error is not None:
                raise RuntimeError('Residual worker failed') from self.error
            started = perf_counter_ns()
            residual = args[0] if args else kwargs['hidden_states']
            if residual.shape != (1, self.prompt_length, 2048) or residual.dtype != self.torch.bfloat16:
                raise ValueError('Prompt residual differs from the native BF16 query shape')
            source = residual[0]
            if self.prompt_length > SAMPLE_TOKENS:
                if self.prompt_index is None:
                    self.prompt_index = self.torch.tensor(self.prompt.positions, device=residual.device)
                source = source.index_select(0, self.prompt_index)
            produced, _ = self.pool.prompt_events[slot]
            produced.record(self.torch.cuda.current_stream())
            self.messages.put_nowait(PromptPacket(self.observer.iteration, slot, anchor, source, started))
            self.prompt_count['packets'] += 1

        def consume_prompt(self, packet):
            targets = self.prompt.plan.targets(packet.anchor)
            scheduler = self.observer.predictor
            if not scheduler.prompt_live(packet.iteration, targets[-1] - 1):
                self.prompt_count['expired_before_input'] += 1
                return
            producer, ready = self.pool.prompt_events[packet.slot]
            rows = self.pool.prompt_rows[packet.slot, :len(self.prompt.positions)]
            stream = self.pool.stream
            with self.torch.cuda.stream(stream):
                stream.wait_event(producer)
                rows.copy_(packet.source, non_blocking=True)
                ready.record(stream)
            ready.synchronize()
            self.prompt_count['input_bytes'] += rows.numel() * rows.element_size()
            self.prompt_count['input_ns'] += perf_counter_ns() - packet.started
            if not scheduler.prompt_live(packet.iteration, targets[-1] - 1):
                self.prompt_count['expired_after_input'] += 1
                return
            started = perf_counter_ns()
            ranking = self.prompt.match(packet.anchor, rows)
            self.prompt_count['scored_groups'] += 1
            self.prompt_count['compute_ns'] += perf_counter_ns() - started
            for target, candidates in ranking.items():
                if scheduler.offer_prompt(packet.iteration, target - 1, candidates):
                    self.prompt_count['queued'] += 1

        def native_prompt(self, layer, ids):
            if layer in self.prompt_native or len(ids) != self.prompt_length * 6:
                raise ValueError('Replicated or incomplete true prompt routing')
            selected = tuple(set(ids[pos * 6:pos * 6 + 6]) for pos in self.prompt.positions)
            self.prompt_native[layer] = set(ids), selected

        def prompt_summary(self, started):
            if self.prompt_count['packets'] != len(self.prompt.plan.anchors) or len(self.prompt_native) != 26:
                raise ValueError('Missing source residual or native prompt Gate records')
            valid = hits = exact = 0
            for layer, ranked in self.prompt.ranked.items():
                for guess, label in zip(ranked, self.prompt_native[layer][1], strict=True):
                    if guess:
                        valid += 1
                        hits += len(label.intersection(guess))
                        exact += set(guess) == label
            return dict(self.prompt_count, sample_positions=self.prompt.positions,
                        sampled_events=len(self.prompt.positions) * 26, predicted_events=valid,
                        hits=hits, exact=exact, started=len(started),
                        started_selected=sum(expert in self.prompt_native[layer + 1][0]
                                             for layer, expert in started.items()))

    return Capture


def runtime_types():
    from .finemoe_probability_runtime import reference
    from .finemoe_timing_nodes_runtime import FineMoETimingNodes, GateCutoffScheduler

    class PromptScheduler(GateCutoffScheduler):
        def begin_request(self, first_decode):
            super().begin_request(first_decode)
            self.prompt_started = {}

        def prompt_live(self, iteration, layer):
            with self._cv:
                return self._iteration == iteration == self.first_decode - 1 and layer > self._layer

        def offer_prompt(self, iteration, layer, candidates):
            if not self.prompt_live(iteration, layer):
                return False
            for expert, score in candidates:
                key = layer, expert
                if self.cache.contains(key):
                    continue
                with self._cv:
                    if self._iteration != iteration or layer <= self._layer:
                        return False
                    self._pending[key] = (iteration, score)
                    self._cv.notify_all()
                return True
            return False

        def submit_candidate(self, iteration, key):
            if iteration != self.first_decode - 1:
                return super().submit_candidate(iteration, key)
            outcome = self.native.prefetch_prompt(self.cache._native, self.cache._indices[key], iteration)
            if outcome == 2:
                layer, expert = key
                if layer in self.prompt_started:
                    raise ValueError('Prompt speculation exceeded one copy per target layer')
                self.prompt_started[layer] = expert
            return outcome != 0

    class FineMoEPrompt(FineMoETimingNodes):
        _initialize = rebind(FineMoETimingNodes._initialize, GateCutoffScheduler=PromptScheduler)

        def __init__(self, model, config, predictor, counters, guard, smoke, lifetime):
            super().__init__(model, config, predictor, counters, guard, smoke, lifetime)
            torch = self.torch
            slots = len(predictor.plan.anchors)
            self.buffers.prompt_rows = torch.empty((slots, SAMPLE_TOKENS, 2048), dtype=torch.bfloat16, pin_memory=True)
            self.buffers.prompt_events = [(torch.cuda.Event(), torch.cuda.Event(blocking=True)) for _ in range(slots)]
            self.capture = prompt_capture(self.capture, reference.load_native().rank_with_probabilities)

        def readback(self, layer, ids):
            if self.phase == 'prefill':
                self.request.native_prompt(layer, ids)
            return super().readback(layer, ids)

        def end_request(self, steps):
            capture = self.request
            super().end_request(steps)
            if steps is not None:
                self.prompt_stats = capture.prompt_summary(self.predictor.prompt_started)

        def summarize(self, steps):
            result = super().summarize(steps)
            if self.prompt_stats['started'] != result['prefill_prefetch_copies']:
                raise ValueError('Prompt launches disagree with real physical copy counts')
            return dict(result, prompt_prediction=self.prompt_stats)

    return FineMoEPrompt


prompt_route = _derive(route_prompt, (
    ('shared_ffn, *, gather, first_expert)', 'shared_ffn, engine, *, gather, first_expert)'),
    ('    groups = sorted(Counter(flat_ids.tolist()).items())',
     '    ids = flat_ids.tolist()\n'
     '    engine.request.native_prompt(layer + 1, ids)\n'
     '    groups = sorted(Counter(ids).items())'),
))
prompt_forward = _derive(optimized_forward, (
    ('self.top_k, self.shared)\'),', 'self.top_k, self.shared, self.engine)\'),'),
), route_prompt=prompt_route)
