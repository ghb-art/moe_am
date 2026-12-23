"""Feed the existing residual predictor into FineMoE's author scheduler and cache."""

from contextlib import ExitStack
from math import isfinite
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import deepseek_shifted_groups as shifted
from . import native_finemoe_13g as author
from . import shifted_phase_runtime as handoff
from .grouped_budget_compare import forecast_quality
from .residual_group_sweep_core import Request
from .shifted_readback_first import SOURCE_LAYERS


class ResidualScheduler(author.MapPredictor):
    """Replace map search with CPU forecasts while retaining FineMoE dispatch."""

    def __init__(self, cache, options):
        super().__init__(SimpleNamespace(num_layers=26), cache, 6, options)

    def offer(self, iteration, layer, experts, scores):
        if not experts:
            return False
        weights = dict(scores)
        if (len(weights) != 6 or not set(experts) <= weights.keys()
                or any(not 0 <= k < 64 or not isfinite(v) or not 0 <= v <= 1
                       for k, v in weights.items())):
            raise ValueError('Invalid residual Top-6 and corresponding probabilities')
        # The residual interface already returns the six exact softmax scores.
        # Give the remaining experts an equal share of the unused probability mass.
        remainder = max(0., 1. - sum(weights.values())) / (64 - len(weights))
        probabilities = [weights.get(expert, remainder) for expert in range(64)]
        with self._cv:
            self.check_error()
            if self._closed or iteration != self._iteration or layer <= self._layer:
                return False
            if len(self._queue) >= self.options.queue_capacity:
                raise RuntimeError('FineMoE forecast queue is full')
            self._queue.append((iteration, layer, experts, probabilities))
            self._cv.notify_all()
        return True

    def _process(self, forecast):
        iteration, layer, experts, probabilities = forecast
        with self._cv:
            if iteration == self._iteration and layer > self._layer:
                self.cache.update_layer_probabilities(layer, probabilities)
                for expert in experts:
                    self._pending[layer, expert] = (iteration, probabilities[expert])


def scored_capture(base):
    """Export existing Gate scores at the publication boundary."""

    class ScoredRequest(base.request_type):
        _anchor = _derive(Request._anchor, (
            ("self._publish(anchor, first['schedule_ids'], first['extra_ids'])",
             "self._publish(anchor, first['schedule_ids'], first['extra_ids'],\n"
             "                  zip(first['ids'], first['prediction_scores'], strict=True))"),
            ('order, extra = (), ()', 'order, extra, scores = (), (), ()'),
            ('base = predictor.projections[target].base(self.z)',
             'base = predictor.source_projection(target, self.z)'),
            ('order = scheduling_order(ids.tolist(), probabilities.tolist())',
             'cpu_ids, cpu_scores = ids.tolist(), probabilities.tolist()\n'
             '                order = scheduling_order(cpu_ids, cpu_scores)\n'
             '                scores = zip(cpu_ids, cpu_scores, strict=True)'),
            ('self._publish(target, order, extra)', 'self._publish(target, order, extra, scores)'),
        ))

        _publish = _derive(Request._publish, (
            ('def _publish(self, target, order, extra):', 'def _publish(self, target, order, extra, scores):'),
            ('self.publish(step, target, offered)', 'self.publish(step, target, ranked, offered, scores)'),
        ))

    class Capture(base):
        request_type = ScoredRequest

    return Capture


class ResidualLayer(author.DeepSeekMoE):
    # The author graph writes into this buffer during torch.no_grad decode.
    warmup = author.torch.no_grad()(author.DeepSeekMoE.warmup.__wrapped__)
    forward = _derive(author.DeepSeekMoE.forward, (
        ('logits, weights, selected = self.gate(hidden)\n'
         '    probabilities = logits.softmax(-1, dtype=torch.float32)\n'
         '    self.engine.observe(self.index, probabilities.view(b, n, -1), selected.view(b, n, -1))',
         '_, weights, selected = self.gate(hidden)'),
        ('ids = selected[0].tolist()', 'ids = selected[0].tolist()\n'
         '        self.engine.readback(self.index + 1, ids)'),
    ))


class FineMoEResidual(author.DeepSeekFineMoE):
    torch = author.torch
    _initialize = _derive(author.DeepSeekFineMoE.__init__, (
        ('collect_maps=True', 'collect_maps=False'),
        ('    self.maps = ExpertMapStore(1000, 26, 64, model.config.hidden_size, 3)\n'
         '    self.tracer = ExpertTracer(26, 64, self.maps, self.options.trace_capacity)\n', ''),
        ("    budget = config['allocator_bytes'] - torch.cuda.memory_reserved() - self.options.reserve_bytes\n"
         '    slots = min(budget // expert_bytes, len(weights))',
         "    slots = config['expert_slots']\n"
         "    if (slots * expert_bytes != config['expert_slot_bytes'] or\n"
         "            slots * expert_bytes + torch.cuda.memory_reserved() > config['allocator_bytes']):\n"
         "        raise ValueError('The author cache allocation differs from the frozen layout or budget')"),
        ('MapPredictor(self.maps, self.cache, 6, self.options)', 'ResidualScheduler(self.cache, self.options)'),
    ), DeepSeekMoE=ResidualLayer, ResidualScheduler=ResidualScheduler)

    def __init__(self, model, config, predictor, counters, guard, smoke, lifetime):
        buffer_type, trial_capture = shifted.current.base.accepted.previous.existing.mixed_capture(shifted.PLAN)
        self.buffers = buffer_type(self.torch, smoke)
        self.buffers.history_completion = [self.torch.cuda.Event(blocking=True) for _ in range(64)]
        stream = self.torch.cuda.current_stream()
        for event in self.buffers.history_completion:
            event.record(stream)
        stream.synchronize()
        self.capture = lifetime.enter_context(handoff.readback_handoff(
            scored_capture(shifted.capture_type(trial_capture))))
        self.residual_predictor = predictor
        self.counters = counters
        self.guard = guard
        self.smoke = smoke
        self.enabled = True
        self.request = None
        self._initialize(model, config)

    def begin_iteration(self, _module, _args, _output):
        self.iteration += 1
        self.calls += 1
        self.prefill, self.first = self.first, False
        self.phase = 'prefill' if self.prefill else 'decode'
        if self.prefill:
            self.cache.reset_probabilities(1.0 / 64)
        elif self.calls == 2:
            self.decode_start_copies = self.copy_counts()
        self.predictor.advance(self.iteration, -1)

    def readback(self, layer, ids):
        if self.phase != 'decode':
            return
        step = self.calls - 2
        if layer == 1:
            self.native.append({})
        self.native[step][layer] = ids
        if self.request is not None and layer in SOURCE_LAYERS:
            self.request.release_residual(step, layer)

    def publish(self, step, target, ranked, offered, scores):
        point = step, target
        if (point in self.forecasts or offered != ranked[:shifted.PLAN.width(target)]
                or len(ranked) not in (0, 6) or len(set(ranked)) != len(ranked)):
            raise ValueError('The native engine changed the residual candidate prefix')
        self.forecasts[point] = ranked
        if self.predictor.offer(self.first_decode + step, target - 1, offered, scores):
            self.in_time[point] = ranked

    def copy_counts(self):
        return self.counters.copies(self.cache._native)

    def begin_request(self, row):
        self.cache.synchronize()
        self.first = True
        self.phase = None
        self.calls = 0
        self.first_decode = self.iteration + 2
        self.native, self.forecasts, self.in_time = [], {}, {}
        self.start_copies, self.decode_start_copies = self.copy_counts(), None
        self.hooks = ExitStack()
        if self.enabled:
            self.request = self.capture(self.model, self, self.buffers, self.residual_predictor,
                                        row, self, self.guard, self.smoke)
            self.request.install(self.hooks)
            self.request.start()

    def end_request(self, steps):
        self.predictor.advance(-1, 26)
        capture, self.request = self.request, None
        try:
            self.delivery = capture.finish(steps) if capture is not None else None
            self.predictor.drain()
            self.cache.expire_prefetches(26, True)
            self.cache.synchronize()
            self.end_copies = self.copy_counts()
        finally:
            self.hooks.close()

    def summarize(self, steps):
        points = [(step, layer) for step in range(steps) for layer in shifted.TARGETS]
        if len(self.native) != steps or any(tuple(row) != shifted.TARGETS for row in self.native):
            raise ValueError('Incomplete FineMoE native route trace')
        before = self.decode_start_copies if steps else self.end_copies
        prefill = [end - start for end, start in zip(before, self.start_copies, strict=True)]
        decode = [end - start for end, start in zip(self.end_copies, before, strict=True)]
        if prefill[1] or min(*prefill, *decode) < 0:
            raise ValueError('Invalid FineMoE native copy accounting')
        result = dict(native_ids=[tuple(row.values()) for row in self.native],
                      prefill_demand_copies=prefill[0], decode_demand_copies=decode[0],
                      decode_prefetch_copies=decode[1], decode_copy_bytes=sum(decode) * self.cache.expert_bytes)
        if self.enabled:
            all_scores = forecast_quality(self.forecasts, self.native, shifted.TARGETS, 6)
            timely = forecast_quality({p: self.in_time.get(p, ()) for p in points}, self.native, shifted.TARGETS, 6)
            result.update(all_scores, gate_eligible_recall=timely['recall'],
                          on_time_forecasts=len(self.in_time), forecast_events=len(points),
                          ranked_ids=list(self.forecasts.values()), delivery=self.delivery)
        return result

    def receipt(self):
        from .shifted_compact_history import payload_sizes

        stats = self.cache.stats
        return dict(capacity=self.cache.capacity, weight_bytes=self.cache.weight_bytes,
                    cache_hits=stats.hits, cache_misses=stats.misses,
                    **payload_sizes(self.residual_predictor.state))
