"""Paired delivery, scoring and history controls for the current shifted groups."""

from contextlib import ExitStack, nullcontext
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from . import deepseek_shifted_handoff as handoff
from . import residual_tail_rank6_probe as waits
from . import shifted_phase_runtime as runtime
from . import shifted_rank6_score_13g_80 as score
from .residual_anchor_core import reconstruct
from .residual_fine_cost_runtime import FixedHistoryRequest
from .warm_block_native_ids import NativeIds


CACHE, INPUTS, COARSE, HISTORY, FULL = METHODS = ('cache', 'inputs', 'coarse', 'history', 'rank6')
CONTROLS = (CACHE, INPUTS)
WAIT_METHODS = (HISTORY, FULL)


def summarize_trial(row, result, method, *_):
    return handoff.summarize(row, result, method)


summarize_rank6 = score.rebind(score.summarize, pair=SimpleNamespace(
    BASELINE=SimpleNamespace(summarize_case=summarize_trial)))


def frozen_history(base):
    """Keep the same input packets and scoring while leaving the fine bank empty."""

    class FixedRequest(base.request_type):
        def consume(self, step, anchor, buffer, audit=None):
            if anchor is not None:
                return super().consume(step, anchor, buffer, audit)
            if self.prepared is not None or self.request.step != step or tuple(self.anchors) != self.plan.anchors:
                raise ValueError('The coarse-only control missed its history packet')
            if self.smoke:
                phases = tuple(reconstruct(buffer))
                for anchor, residual in self.anchors.items():
                    self._check_z_against(residual, phases[self.plan.source(anchor)])
            self.request.predictor.source_projections.clear()
            self.prepare_done_ns[step] = perf_counter_ns()
            self.prepared = step

        def commit_prepared(self, step):
            if self.prepared != step:
                raise ValueError('The coarse-only control crossed a Token boundary')
            FixedHistoryRequest._close_token(self, step)
            self.prepared = None

    class FixedCapture(base):
        request_type = FixedRequest

    return FixedCapture


def deliver_only(method, ctx, components, record, metadata, *, maximum, buffers, predictor):
    pool, _ = buffers
    capture = runtime.capture_base(pool)
    with ExitStack() as stack:
        if method == INPUTS:
            capture = stack.enter_context(runtime.readback_handoff(capture))
        capture = runtime.delivery_capture(capture, method == INPUTS)
        stack.enter_context(patch.object(pool, 'shifted_capture', capture))
        stack.enter_context(runtime.shifted.current.installed())
        result = runtime.readback.REPLAY.measure_forecast(ctx, (*components[:-1], runtime.control_runner()),
            record, metadata, record['expert_ids'], maximum=maximum, buffers=(pool, capture),
            predictor=predictor, smoke=False, method='prediction_only')
    if method == INPUTS:
        actor = ctx.last_gpu_actor
        if actor.held is not None or actor.readback_packets != result['decode_steps'] * (len(runtime.shifted.GROUPS) - 1):
            raise ValueError('The input-only control did not use the current delayed handoff')
    return result


def measure(method, ctx, components, record, metadata, *, maximum, buffers, predictor, smoke, model):
    if method in CONTROLS:
        return deliver_only(method, ctx, components, record, metadata, maximum=maximum,
                            buffers=buffers, predictor=predictor)
    replay = runtime.readback.REPLAY.measure_forecast

    def score_only(*args, **kwargs):
        return replay(*args, **dict(kwargs, method='prediction_only'))

    observe = NativeIds.observe

    def observe_ready(reader, layer, tensor, cpu_ids):
        observe(reader, layer, tensor, cpu_ids)
        if layer in score.LAYERS and reader.observer.phase == 'decode':
            model.native_ready[(len(reader.rows) - 1) // 26, layer] = perf_counter_ns()

    with ExitStack() as stack:
        if method == FULL:
            stack.enter_context(patch.object(NativeIds, 'observe', observe_ready))
            stack.enter_context(patch.object(score.scheduler, 'run_scheduler', model.scheduler()))
        else:
            stack.enter_context(patch.object(runtime.readback.REPLAY, 'measure_forecast', score_only))
        if method == COARSE:
            pool, _ = buffers
            stack.enter_context(patch.object(pool, 'shifted_capture', frozen_history(runtime.capture_base(pool))))
        return handoff.prior.measure_delivery('readback_handoff', ctx, components, record, metadata,
                    maximum=maximum, buffers=buffers, predictor=predictor, smoke=smoke)


def collect(method, ctx, components, record, metadata, *, buffers, predictor, model, smoke, diagnose):
    from .shifted_compact_history import retained_digest
    from .common import digest

    scope = waits.capture(components[5], ()) if diagnose else nullcontext()
    with scope as probe:
        result = measure(method, ctx, components, record, metadata, maximum=9 if smoke else 65,
                         buffers=buffers, predictor=predictor, smoke=smoke, model=model)
    if method == FULL:
        item = summarize_rank6(record, result, handoff.DEFAULT_PREFETCH, predictor, 0, smoke,
                               model=model, native_ready=model.native_ready)
    else:
        item = handoff.summarize(record, result, 'demand' if method in CONTROLS else handoff.DEFAULT_PREFETCH)
    steps = item['decode_steps']
    queue = result['queue']
    payload = 0 if method == CACHE else steps * 62 * 4096
    if (queue['input_d2h_bytes'] != payload
            or queue['anchor_queries'] != (0 if method in CONTROLS else steps * 8)
            or (method in (*CONTROLS, COARSE) and queue['history_commit_ns'])):
        raise ValueError('A cost control changed its promised data delivery or CPU work')
    item.update(method=method, delivery=queue, fine_rows=predictor.state.size,
                demand_copy_sha256=digest([(row['step'], row['layer'], row['expert']) for row in result['transfers']
                                      if row['kind'] == 'demand' and row['phase'] == 'decode']))
    if (method != FULL and item['decode_prefetch_copies']) or (method in (*CONTROLS, COARSE) and item['fine_rows']):
        raise ValueError('A control started a speculative copy or updated disabled fine history')
    if method in WAIT_METHODS:
        item['retained_history_sha256'] = retained_digest(predictor.state)
        actor = ctx.last_gpu_actor
        item['fine_commit_only_ns'] = actor.request.commit_only_ns
        pending = [max(0, actor.request.prepare_done_ns[i - 1] - actor.layer2_release_ns[i])
                   for i in range(1, steps)]
        item['previous_prepare_after_next_head'] = sum(bool(delta) for delta in pending)
        item['previous_prepare_after_next_head_ns'] = sum(pending)
    if probe is not None:
        item['weight_waits'] = probe.resolve(result)['layers']
    return item
