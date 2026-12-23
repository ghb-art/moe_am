"""Independent execution-path variants for the eight-group predictor."""

from contextlib import contextmanager
from threading import get_ident
from types import FunctionType
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import cpu_background_runtime, prefetch_hotpath, residual_prefetch_fill_policy as scheduler
from . import residual_history_projection_reuse_runtime as history
from .residual_anchor_core import reconstruct
from .shared_during_copy import DeferDemandWaits


def acquire_without_wake(request_ref, key, *, protected=()):
    request = request_ref()
    if request is None or request.retired or get_ident() != request.owner:
        raise RuntimeError('Expired model cache callback')
    return cpu_background_runtime.ConcurrentExpertSlotCache.acquire(request.cache, key, protected=protected)


process = _derive(scheduler.process, (
    ('            pending = [item for _, item in sorted(arbiter.pending.heap) if not item.done]',
     '            pending = tuple(arbiter.pending.heap)'),
    ('        if scan(arbiter, pending, size, inspect, reserve=False):',
     '        ordered = [item for _, item in sorted(pending) if not item.done]\n'
     '        if scan(arbiter, ordered, size, inspect, reserve=False):'),
    ('        if scan(arbiter, pending, size, inspect, reserve=True):\n            continue\n', ''),
))


@contextmanager
def layered_wake():
    prepare = DeferDemandWaits.defer_demand_waits

    @contextmanager
    def prepare_and_wake(cache):
        with prepare(cache):
            yield
        arbiter = cache.coordinator
        if arbiter is not None and arbiter.pending:
            arbiter.pump()

    with (patch.object(prefetch_hotpath, 'background_acquire', acquire_without_wake),
          patch.object(DeferDemandWaits, 'defer_demand_waits', prepare_and_wake),
          patch.dict(scheduler.run.__globals__, _process=process)):
        yield


def prepare_branches(actor, step, buffer):
    """Populate the original request workspace using two BF16 batch copies."""
    import torch

    req = actor.request
    if (req.step != step or tuple(actor.anchors) != actor.plan.anchors or req.current or req.predicted
            or buffer.device.type != 'cpu' or buffer.dtype != torch.bfloat16
            or tuple(buffer.shape) != (54, req.state.hidden)):
        raise ValueError('Batched history requires one complete true input packet')
    req.guard()
    phases = tuple(reconstruct(buffer))
    if actor.smoke:
        for target, residual in actor.anchors.items():
            actor._check_z_against(residual, phases[actor.plan.source(target)])
    req.a.copy_(buffer[1::2])
    req.m[:26].copy_(buffer[2::2])
    req.current['e', 0] = buffer[0]
    req.current.update((('a', layer), value) for layer, value in enumerate(req.a.unbind()))
    req.current.update((('m', layer), value) for layer, value in enumerate(req.m[:26].unbind()))
    for target in range(1, 27):
        if target not in actor.anchors:
            actor._fill_keys(target)
        req.predicted.add(target)
    return phases


class BatchHistory(history.ProjectionReuseRequest):
    consume = FunctionType(history.ProjectionReuseRequest.consume.__code__,
                           dict(history.ProjectionReuseRequest.consume.__globals__,
                                _reveal_history=prepare_branches),
                           argdefs=history.ProjectionReuseRequest.consume.__defaults__)


def batched_capture(existing):
    class BatchCapture(existing):
        request_type = BatchHistory

    return BatchCapture
