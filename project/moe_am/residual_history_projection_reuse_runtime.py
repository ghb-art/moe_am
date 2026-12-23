"""Reuse same-Token source Gate projections while preparing the fine history."""

from copy import copy
from time import perf_counter_ns

from paper80_v2.resident import _derive

from . import residual_history_early_runtime as early
from .residual_prefetch_balance_runtime import ReusingRequest, reuse_predictor_type


def source_for_history(request, target, projection, residual):
    cached = request.request.predictor.source_projections.get(target)
    if cached is None:
        request.recomputed_projections += 1
        return projection.base(residual)
    if request.smoke:
        from .paired_residual_replay import bitwise_equal

        if not bitwise_equal(cached, projection.base(residual)):
            raise ValueError('The cached Gate projection differs from the true BF16 source projection')
        request.checked_projections += 1
    request.reused_projections += 1
    return cached


_reused_delta = _derive(early.Request._commit_delta, (
    ('def _commit_delta(self, slot, phases):', 'def _commit_delta(self, phases, destination):'),
    ('projection.base(phases[target]) - projection.base(phases[source])',
     'projection.base(phases[target]) - source_for_history(self, target, projection, phases[source])'),
    ('req.state.fine_delta[target - 2, slot]', 'destination[target - 2]'),
), first_group_prefix=early.prefix, source_for_history=source_for_history)


_CONSUME_EDITS = (
    ('return super().consume(step, anchor, buffer, audit)', 'return consume_prediction(self, step, anchor, buffer, audit)'),
    ('_project_delta(self, phases, self.delta)', 'self.prepare_delta(phases)'),
)


class TimedEarlyRequest(early.EarlyHistoryRequest):
    project_delta = early._project_delta

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.delta_ns = 0
        self.projected_records = 0

    def prepare_delta(self, phases):
        started = perf_counter_ns()
        self.project_delta(phases, self.delta)
        self.delta_ns += perf_counter_ns() - started
        self.projected_records += 1

    consume = _derive(early.EarlyHistoryRequest.consume, _CONSUME_EDITS,
                      consume_prediction=early.MixedLiveRequest.consume)


class ProjectionReuseRequest(TimedEarlyRequest):
    project_delta = _reused_delta

    def __init__(self, predictor, row, publish, audit=False):
        instance = copy(predictor)
        instance.__class__ = reuse_predictor_type(type(predictor))
        instance.source_projections = {}
        super().__init__(instance, row, publish, audit)
        self.reused_projections = 0
        self.recomputed_projections = 0
        self.checked_projections = 0

    _anchor = ReusingRequest._anchor

    consume = _derive(early.EarlyHistoryRequest.consume, (*_CONSUME_EDITS,
        ('    ended = perf_counter_ns()',
         '    req.predictor.source_projections.clear()\n'
         '    ended = perf_counter_ns()'),
    ), consume_prediction=early.MixedLiveRequest.consume)


def capture_types(normal, plan):
    _, early_capture = early.capture_types(normal, plan)

    class ControlCapture(early_capture):
        request_type = TimedEarlyRequest

    class ReuseCapture(early_capture):
        request_type = ProjectionReuseRequest

    return ControlCapture, ReuseCapture
