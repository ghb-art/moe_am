"""Same-backend DeepSeek controls with independent replacement and pressure switches."""

from contextlib import contextmanager
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_wildchat_ablation_runtime as base
from . import native_author_workload as workload
from . import token_endpoint_timing as endpoints
from .deepseek_grouped_13g import rebind
from .retrace_review_pressure import LAYER_SLOTS, PressureGate, ShadowLRU


def cache_api(native, *, protect, probabilities):
    api = base.prefetch_api(native, True)

    def submit(cache, expert, scores, mask, admission, iteration):
        return native.prefetch_probability(cache, expert, scores if probabilities else b'',
                                           mask if protect else 0, admission, iteration)

    api.prefetch_probability = submit
    for name in ('resident_lru', 'prepare_trace', 'begin_trace', 'mark_trace', 'read_trace'):
        if hasattr(native, name):
            setattr(api, name, getattr(native, name))
    return api


class AnchorWithProbabilities(base.AnchorRequest):
    consume = _derive(base.AnchorRequest.consume, (
        ('ids, values, _ = self.predictor.rank(base, base, 0.)',
         'ids, values, payload = self.predictor.rank(base, base, 0.)'),
        ('            scores = zip(ids, values, strict=True)',
         '            scores = zip(ids, values, strict=True)\n'
         '            self.publish.__self__.pending_scores = target, payload'),
    ))


anchor_engine = rebind(base.anchor_engine, AnchorRequest=AnchorWithProbabilities)


measure_original = _derive(workload.measure, (
    ('    engine.begin_request()', '    request_start = perf_counter_ns()\n'
     '    engine.begin_request(row)\n    reset_done = perf_counter_ns()'),
    ('    calls, first_decode = 0, None', '    calls, first_decode, done = 0, None, None'),
    ('        engine.end_request()', '        engine.end_request(calls - 1 if done is not None else None)'),
    ('    total = len(sequence)', '    output_ready = perf_counter_ns()\n    total = len(sequence)'),
    ('                request_ms=(done - started) / 1e6, drain_ms=(perf_counter_ns() - done) / 1e6)',
     '                request_ms=(done - started) / 1e6, drain_ms=(output_ready - done) / 1e6,\n'
     '                service_start_ns=request_start, service_ns=output_ready - request_start,\n'
     '                reset_ms=(reset_done - request_start) / 1e6,\n'
     '                setup_ms=(started - request_start) / 1e6)'),
))

timed_measure = _derive(endpoints.timed_measure, (
    ('        row.update(clock.metrics(row["generated_ids"], perf_counter_ns()))',
     '        row.update(clock.metrics(row["generated_ids"], perf_counter_ns()))\n'
     '        row["service_ttft_ms"] = (clock.first[0] - row.pop("service_start_ns")) / 1e6\n'
     '        row["service_ms"] = row.pop("service_ns") / 1e6'),
))


def attach_pressure(engine, cfg):
    mode = cfg['pressure_mode']
    if mode == 'off':
        return
    gate_settings = cfg.get('pressure_thresholds')
    probe_demand = mode == 'calibrate'
    cache = engine.cache._native
    begin, turn, readback = engine.begin_request, engine.begin_iteration, engine.readback
    end, summarize = engine.end_request, engine.summarize
    shadow, gate, copies = None, None, None
    engine.pressure_active = True

    def start(row):
        nonlocal shadow, gate, copies
        shadow, copies = None, None
        gate = (PressureGate(gate_settings['low'], gate_settings['high'], window=gate_settings['window'])
                if gate_settings else None)
        engine.pressure_steps, engine.shadow_misses, engine.actual_misses = [], [], []
        engine.pressure_active = True
        begin(row)

    def complete():
        nonlocal copies
        misses = shadow.finish_token()
        engine.shadow_misses.append(misses)
        if gate is not None:
            gate.finish_token(misses)
        if probe_demand:
            after = engine.copy_counts()[0]
            engine.actual_misses.append(after - copies)
            copies = after

    def iteration(module, args, output):
        nonlocal shadow, copies
        turn(module, args, output)
        if engine.phase != 'decode':
            return
        if shadow is None:
            shadow = ShadowLRU(engine.counters.resident_lru(cache))
            if probe_demand:
                copies = engine.copy_counts()[0]
        else:
            complete()
        engine.pressure_active = mode != 'adaptive' or gate.enabled
        engine.pressure_steps.append(engine.pressure_active)

    def observe(layer, ids):
        readback(layer, ids)
        if engine.phase == 'decode':
            shadow.readback(layer, ids)

    def finish(steps):
        if steps:
            complete()
        end(steps)

    def stats(steps):
        if len(engine.shadow_misses) != steps or len(engine.pressure_steps) != steps:
            raise ValueError('Incomplete shadow Token stream')
        if mode == 'adaptive':
            expected = [(step, layer) for step, use in enumerate(engine.pressure_steps) if use
                        for layer in range(1, 27)]
            if list(engine.forecasts) != expected:
                raise ValueError('Forecast coverage differs from the active Token schedule')
            engine.forecasts = {(step, layer): engine.forecasts.get((step, layer), ())
                                for step in range(steps) for layer in range(1, 27)}
        result = summarize(steps)
        if probe_demand and (sum(engine.actual_misses) != result['decode_demand_copies']
                             or len(engine.actual_misses) != steps):
            raise ValueError('Calibration copies do not match the native counters')
        result['pressure'] = dict(misses=engine.shadow_misses, actual=engine.actual_misses,
                                  prediction_steps=engine.pressure_steps if engine.enabled else [])
        return result

    engine.hook.remove()
    engine.hook = engine.model.get_input_embeddings().register_forward_hook(iteration)
    engine.begin_request, engine.readback, engine.end_request, engine.summarize = start, observe, finish, stats


def adaptive_capture(parent, slots):
    from .residual_anchor_capture import make_capture

    class Request(parent.request_type):
        def skip(self, step):
            req = self.request
            if req.step is not None or self.prepared is not None or self.anchors or req.last + 1 != step:
                raise ValueError('Cannot skip while a true Token is staged')
            req.last = step

    class Capture(parent):
        request_type = Request
        _consume = _derive(make_capture(True)._consume, (
            ('            while (message := self.messages.get()) is not None:\n',
             '            while (message := self.messages.get()) is not None:\n'
             '                if len(message) == 1:\n'
             '                    self.request.skip(message[0])\n'
             '                    continue\n'
             '                if len(message) == 2:\n'
             '                    step, finished = message\n'
             '                    finished.synchronize()\n'
             '                    self.request.commit_prepared(step)\n'
             '                    continue\n'),
            ('ANCHORS.index(target)', 'slots[target]'),
            ('                    stream.wait_event(producer)',
             '                    if producer is not None:\n'
             '                        stream.wait_event(producer)'),
        ), slots=slots)

        def _out(self, field, attention=False):
            hook = super()._out(field, attention)

            def capture(*args):
                if self.observer.pressure_active:
                    return hook(*args)
            return capture

        def _before_norm(self, layer):
            hook = super()._before_norm(layer)

            def capture(*args):
                if self.observer.pressure_active:
                    return hook(*args)
            return capture

        def release_residual(self, step, layer):
            if self.observer.pressure_active:
                super().release_residual(step, layer)

        def _complete(self, *args):
            if self.observer.phase != 'decode':
                return
            if self.observer.pressure_active:
                super()._complete(*args)
            else:
                self.messages.put_nowait((self.observer.calls - 2,))

        def finish(self, steps=None):
            super().finish(None)
            if steps is None:
                return None
            active = sum(self.observer.pressure_steps)
            heads = len(self.request.plan.anchors)
            if (self.request.request.last != steps - 1 or self.held is not None or self.fields
                    or self.request.commits != active or self.published != active * (heads + 1)
                    or self.readback_packets != active * (heads - 1)
                    or self.d2h_bytes != active * (heads + 54) * 4096):
                raise ValueError('Inactive Tokens touched the predictor or left a partial fine record')
            return dict(input_d2h_bytes=self.d2h_bytes, anchor_queries=active * heads,
                        history_commit_ns=self.request.commit_ns, active_tokens=active)

    return Capture


def prepared_handoff(cfg):
    from . import shifted_phase_runtime as phase

    original = phase.readback_handoff

    @contextmanager
    def handoff(base_capture):
        import torch

        count = cfg['history_pack_slots']
        slots = [torch.empty((54, 2048), dtype=torch.bfloat16, device='cuda:0')
                 for _ in range(count)]
        with original(base_capture, packed_slot=slots[0] if slots else None) as capture:
            if count == 2:
                methods = [phase.packed_capture(base_capture, slot).pack_history for slot in slots]

                class Alternating(capture):
                    def pack_history(self, torch, result, source):
                        index = getattr(self, 'pack_index', 0)
                        methods[index](self, torch, result, source)
                        self.pack_index = 1 - index

                capture = Alternating
            if cfg['pressure_mode'] == 'adaptive':
                heads = (entry['targets'][0] for entry in cfg['groups'])
                capture = adaptive_capture(capture, {head: i for i, head in enumerate(heads)})
            yield capture

    return handoff


def install_wakeup(lifetime):
    from .finemoe_timing_nodes_runtime import GateCutoffScheduler

    original = GateCutoffScheduler.advance

    def advance(self, iteration, layer):
        original(self, iteration, layer)
        with self._cv:
            if self._pending:
                self._cv.notify()

    lifetime.enter_context(patch.object(GateCutoffScheduler, 'advance', advance))


def attach_observation(engine):
    offers, gates, ids = {}, {}, {}
    begin, readback = engine.begin_request, engine.readback

    def begin_request(row):
        offers.clear()
        gates.clear()
        ids.clear()
        return begin(row)

    def native_ids(layer, selected):
        if engine.phase == 'decode':
            ids[engine.calls - 2, layer] = perf_counter_ns()
        return readback(layer, selected)

    engine.begin_request, engine.readback = begin_request, native_ids
    if engine.enabled:
        offer, advance = engine.predictor.offer, engine.predictor.advance

        def timed_offer(iteration, layer, experts, scores):
            step = iteration - engine.first_decode
            stamp = perf_counter_ns()
            accepted = offer(iteration, layer, experts, scores)
            offers[step, layer + 1] = stamp, accepted, tuple(experts)
            return accepted

        def timed_advance(iteration, layer):
            advance(iteration, layer)
            if engine.phase == 'decode' and layer >= 0:
                gates[iteration - engine.first_decode, layer + 1] = perf_counter_ns()

        engine.predictor.offer, engine.predictor.advance = timed_offer, timed_advance
    return offers, gates, ids


def observed_measure(measure, run):
    from .finemoe_428_trace import Trace

    trace, clocks = None, None

    def observe(engine, row, maximum):
        nonlocal trace, clocks
        if trace is None:
            trace = Trace(engine, maximum - 1)
            clocks = attach_observation(engine)
        with trace.installed():
            item = measure(engine, row, maximum)
        copies = (0, 0) if not item['decode_steps'] else tuple(
            end - start for start, end in zip(engine.decode_start_copies, engine.end_copies, strict=True))
        item['trace'], item['cpu_clocks'] = trace.resolve(item, copies), clocks
        return item
    return observe


def build_engine(run, lifetime, budget):
    from . import deepseek_oneahead_groups_80 as one
    from . import shifted_phase_runtime as handoff, shifted_rank6_score_13g_80 as rank6
    from .retrace_hyperparam_system import TimingLayout

    cfg = run.cfg
    groups = tuple((g['source'], tuple(g['targets'])) for g in cfg['groups'])
    layout = TimingLayout(groups, tuple(cfg['caps']))
    resident_geometry = tuple(cfg['layer_slots'][str(layer)] for layer in range(1, 27))
    if layout.groups != one.PLAN.groups or cfg['token_local_weights'] or resident_geometry != LAYER_SLOTS:
        raise ValueError('The warm 428-slot comparison changed its layout')
    lifetime.enter_context(patch.object(one, 'PLAN', layout))
    lifetime.enter_context(patch.object(rank6, 'LAYERS', tuple(cfg['rank6_layers'])))
    if cfg['history_enabled'] and (cfg['pressure_mode'] == 'adaptive' or cfg['history_pack_slots']):
        lifetime.enter_context(patch.object(handoff, 'readback_handoff', prepared_handoff(cfg)))

    def configure(engine):
        attach_pressure(engine, cfg)

    def api(native, _probability):
        if cfg['wake_on_gate']:
            install_wakeup(lifetime)
        return cache_api(native, protect=cfg['forecast_protection'], probabilities=cfg['probability_eviction'])

    run_timed = _derive(base.run_engine, (
        ('    from .token_endpoint_timing import hf_endpoints, timed_measure',
         '    from .token_endpoint_timing import hf_endpoints'),
        ('    measure = timed_measure(fine.measure)',
         '    configure(engine)\n    measure = timed_measure(measure_original)'),
        ("    run.progress('measuring')\n    for row in run.pending:",
         "    run.replay_prefix(engine, measure)\n"
         "    if run.job['policy'] == 'diagnostic':\n"
         "        measure = observed_measure(measure, run)\n"
         "    run.progress('measuring')\n    for row in run.pending:"),
    ), prefetch_api=api, anchor_engine=anchor_engine, configure=configure,
       timed_measure=timed_measure, measure_original=measure_original,
       observed_measure=observed_measure, smoke=run.smoke)
    run_timed(run, lifetime, budget)

