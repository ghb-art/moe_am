"""Ablate projection reuse and deadline admission on the existing 6544 path."""

from collections import deque
from contextlib import contextmanager, ExitStack, nullcontext
from copy import copy
from functools import lru_cache
from math import ceil
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import residual_group_sweep_ours_runtime as live
from .residual_group_sweep_core import Request, first_group_prefix
from .wildchat_ready_schedule import completed_copy_ns, prior_window_ns, unfinished_copy_count


WINDOW_HISTORY = 3
COPY_HISTORY = 8
COPY_MARGIN = 1.25
BOOTSTRAP_CAP = 1


@lru_cache(maxsize=1)
def reuse_predictor_type(parent):
    from .paired_residual_speed_core import Predictor

    class ReusingPredictor(parent):
        predict = _derive(Predictor.predict, (
            ('anchor = proj.base(z)\n        keys', 'anchor = self.source_projection(target, z)\n        keys'),
            ('state, ids = None, None', 'state, ids, extra = None, None, ()'),
            ('ids, scores = self.algorithm.rank(anchor, delta, effective_scale)',
             'ids, scores, extra = self.rank(target, anchor, delta, effective_scale)'),
            ('projected_fallback=projected_fallback)', 'projected_fallback=projected_fallback, extra_ids=extra)'),
        ))

        def source_projection(self, target, residual):
            base = self.projections[target].base(residual)
            if target in self.plan.earlier:
                self.source_projections[target] = base
            return base

    return ReusingPredictor


class ReusingRequest(live.LocalRequest):
    def __init__(self, predictor, row, publish, audit=False):
        instance = copy(predictor)
        instance.__class__ = reuse_predictor_type(type(predictor))
        instance.source_projections = {}
        self.reused_projections = 0
        super().__init__(instance, row, publish, audit)

    _anchor = _derive(Request._anchor, (
        ('base = predictor.projections[target].base(self.z)',
         'base = predictor.source_projection(target, self.z)'),
    ))

    def consume(self, step, anchor, buffer, audit=None):
        try:
            return super().consume(step, anchor, buffer, audit)
        finally:
            if anchor is None:
                self.request.predictor.source_projections.clear()

    def _commit_delta(self, slot, phases):
        req = self.request
        prefix = first_group_prefix(self.plan, req.a, req.m)
        for target, projection in req.predictor.projections.items():
            source = self.plan.earlier.get(target)
            if source is None:
                add = prefix[target - 2]
                delta = projection.contribution(add, add.new_zeros(()))
            else:
                cached = req.predictor.source_projections.get(target)
                if cached is None:
                    cached = projection.base(phases[source])
                else:
                    self.reused_projections += 1
                    if self.smoke:
                        from .paired_residual_replay import bitwise_equal

                        if not bitwise_equal(cached, projection.base(phases[source])):
                            raise ValueError('Reusing a source projection changed its FP32 bits')
                delta = projection.base(phases[target]) - cached
            req.state.fine_delta[target - 2, slot] = delta.reshape(-1).numpy()


reusing_capture = _derive(live.capture_types, (), LocalRequest=ReusingRequest)


def window_rejection(window_ns, now_ns, ready_ns, durations, issued, queued):
    """Return a reason when conservative CPU progress leaves no room for H2D."""
    if window_ns is None or not durations:
        return 'copy_calibration_cap' if issued >= BOOTSTRAP_CAP else None
    required = ceil(max(durations) * COPY_MARGIN) * (queued + 1)
    remaining = window_ns - max(0, now_ns - ready_ns)
    return 'estimated_window_exhausted' if remaining < required else None


def admission(arbiter, record, durations, inflight):
    # Only earlier steps enter the estimate. No model-thread probe or new fence.
    window, _ = prior_window_ns(arbiter.events, arbiter.gate_ns, record['step'],
                                record['target'], history=WINDOW_HISTORY)
    queued = unfinished_copy_count(arbiter.cache, inflight) if window is not None and durations else 0
    return window_rejection(window, perf_counter_ns(), record['cpu_ready_ns'], durations,
                            record['new_prefetch_copies_started'], queued)


budgeted_process = _derive(batch._process, (
    ('    inflight = []', '    inflight = []\n    copy_times = deque(maxlen=COPY_HISTORY)'),
    ('            del inflight[0]', '            token, _ = inflight.pop(0)\n'
     '            duration = completed_copy_ns(token)\n'
     '            if duration is not None:\n'
     '                copy_times.append(duration)'),
    ('if len(inflight) == 2:', 'if len(inflight) == 1:'),
    ('        intent = (*batch.key, expert)\n', '        intent = (*batch.key, expert)\n'
     '        reason = admission(self, record, copy_times, inflight)\n'),
    ('            self._admitted = intent', '            if reason is not None:\n'
     '                for rejected in batch.experts[batch.cursor:]:\n'
     '                    record[\'actions\'][rejected] = reason\n'
     '                batch.cursor = len(batch.experts)\n'
     '                self.pending.retire_completed()\n'
     '                continue\n'
     '            self._admitted = intent'),
), deque=deque, COPY_HISTORY=COPY_HISTORY, completed_copy_ns=completed_copy_ns, admission=admission)
budgeted_run = _derive(batch._run, (), _process=budgeted_process)

prediction_only_submit = _derive(batch._submit, (
    ('    order = _order(metadata, ids)', "    order, offered = tuple(ids), metadata['prefetch_ids']"),
    ('schedule_ids=order, prefetch_top_k=6',
     'schedule_ids=order, prefetch_ids=offered, prefetch_top_k=len(offered)'),
    ("        if layer == 1:\n            return\n        if late:\n            record['actions'] = dict.fromkeys(order, 'late_prediction')\n            return\n"
     '        self.pending.add(Batch(key, record))\n        self.condition.notify()',
     "        record['actions'] = dict.fromkeys(offered, 'prediction_only')"),
))


@contextmanager
def scheduling(method):
    scope = patch.object(batch, '_run', budgeted_run) if method in ('budget', 'combined') else nullcontext()
    with scope:
        yield


def native_states(cache, layer, experts):
    lock = getattr(cache, '_metadata_lock', None)
    # Demand-only cache has one model-thread owner and no concurrent reservations.
    states = {}
    with lock if lock is not None else nullcontext():
        starting = cache._starting if lock is not None else ()
        busy = cache._busy_slots if lock is not None else ()
        for expert in experts:
            key = layer, expert
            slot = cache._by_key.get(key)
            if key in starting or (slot is not None and id(slot) in busy):
                state = 'inflight'
            elif slot is None:
                state = 'missing'
            elif slot.transfer is not None and not slot.transfer.query():
                state = 'inflight'
            else:
                state = 'ready'
            states[expert] = state
    return states


@contextmanager
def diagnosis(ctx, prefetch):
    """Use nonblocking slot/copy checks and the existing model-stream markers."""
    from . import prefetch_ready_probe, warm_block_layer_probe
    from .local_prefetch_13g_pinned import DirectPinnedTransfer
    from .shared_during_copy import SharedDuringCopies

    readiness = prefetch_ready_probe.installed(ctx) if prefetch else nullcontext(None)
    with warm_block_layer_probe.capture(ctx) as timeline, readiness as physical:
        original_decode = SharedDuringCopies._decode
        original_submit = DirectPinnedTransfer._submit
        native_ready, demand_behind = [], []
        last_prefetch = None

        def decode(compute, original, experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs):
            if timeline.step is not None and layer >= 2:
                native_ready.append(dict(step=timeline.step, layer=layer,
                                         states=native_states(view.cache, layer, cpu_ids)))
            return original_decode(compute, original, experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs)

        def submit(transport, slot, key, kind):
            nonlocal last_prefetch
            if timeline.step is not None and kind == 'demand' and last_prefetch is not None:
                old_key, token = last_prefetch
                if not token.query():
                    demand_behind.append(dict(step=timeline.step, layer=key[0], expert=key[1],
                                              preceding_layer=old_key[0], preceding_expert=old_key[1]))
            token = original_submit(transport, slot, key, kind)
            if kind == 'prefetch':
                last_prefetch = key, token
            return token

        with patch.object(SharedDuringCopies, '_decode', decode), patch.object(DirectPinnedTransfer, '_submit', submit):
            yield timeline, physical, native_ready, demand_behind


def finish_diagnosis(probes, result):
    timeline, physical, native_ready, demand_behind = probes
    steps = result['decode_steps']
    waits = timeline.resolve(result, result['shared_copy'])
    forecasts = {(row['step'], row['target']): row['prefetch_ids'] for row in result['gate_events']}
    if [(row['step'], row['layer']) for row in native_ready] != [
            (t, layer) for t in range(steps) for layer in range(2, 27)]:
        raise ValueError('Incomplete native-demand readiness grid')
    for row in native_ready:
        t, layer = row['step'], row['layer']
        layer_times = waits['tokens'][t][2][layer]
        row['explicit_wait_ns'] = layer_times[2]
        row['demand_copies'] = layer_times[3]
        row['layer_gpu_ns'] = layer_times[0][-1] - layer_times[0][0]
        row['offered'] = forecasts.get((t, layer), ())
    copies = physical.finish(steps)['events'] if physical else []
    expected = sum(r['phase'] == 'decode' and r['kind'] == 'prefetch' for r in result['transfers'])
    if len(copies) != expected:
        raise ValueError('Readiness samples differ from the physical prefetch count')
    return dict(native=native_ready, copies=copies,
                demand_submitted_behind_prefetch=demand_behind,
                all_layers_weight_wait_ns=sum(layer[2] for _, _, layers in waits['tokens'] for layer in layers))


measure_forecast = _derive(live.measure_request, (
    ('buffers, predictor, smoke):', 'buffers, predictor, smoke, method, probes=False):'),
    ("'submit', submit)", "'submit', prediction_only_submit if method == 'prediction_only' else submit)"),
    ('        result = runner(ctx, layout, memory, cap, move, guard, row, metadata,',
     '        measurement = scopes.enter_context(diagnosis(ctx, True)) if probes else None\n'
     '        result = runner(ctx, layout, memory, cap, move, guard, row, metadata,'),
    ("        result['shared_copy'] = compute.validate(result['decode_steps'])",
     "        result['shared_copy'] = compute.validate(result['decode_steps'])\n"
     '        if measurement is not None:\n'
     "            result['_diagnosis'] = finish_diagnosis(measurement, result)\n"
     '        actor = ctx.last_gpu_actor\n'
     "        result['queue']['reused_projections'] = getattr(actor.request, 'reused_projections', 0)\n"
     "        result['_matches'] = actor.request.matches if smoke else ()"),
), diagnosis=diagnosis, finish_diagnosis=finish_diagnosis, prediction_only_submit=prediction_only_submit)


def measure_demand(ctx, components, row, metadata, *, maximum, probes=False):
    from . import paper1600_prefill, prefetch_cache_fast, prefetch_hotpath, prefetch_native_h2d
    from . import prefetch_transfer_finish, warm_block_native_ids
    from .cpu_prefetch_live import run
    from .cpu_shared_completion import installed as shared
    from .layer_ahead_13g import execution

    guard, layout, memory, cap, move, compute, h2d, _ = components
    with ExitStack() as scopes:
        native = scopes.enter_context(warm_block_native_ids.dispatch(reuse=True))
        scopes.enter_context(execution('demand', ctx.torch))
        scopes.enter_context(shared())
        scopes.enter_context(paper1600_prefill.installed())
        scopes.enter_context(prefetch_native_h2d.installed(ctx, module=h2d))
        scopes.enter_context(prefetch_transfer_finish.installed(True))
        scopes.enter_context(prefetch_cache_fast.installed(True))
        scopes.enter_context(prefetch_hotpath.installed(True))
        scopes.enter_context(native.install_capture())
        scopes.enter_context(compute.installed(audit=False))
        measurement = scopes.enter_context(diagnosis(ctx, False)) if probes else None
        result = run(ctx, layout, memory, cap, move, guard, row, metadata, mode='demand', maximum=maximum)
        result['shared_copy'] = compute.validate(result['decode_steps'])
        if measurement is not None:
            result['_diagnosis'] = finish_diagnosis(measurement, result)
    return result
