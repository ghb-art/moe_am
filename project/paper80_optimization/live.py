"""Local-only score-ordered prefetch for the 895-slot, resident-layer-1 trial.

All 26 real forecasts are delivered and recorded. A fully resident layer has
no transfer intents. The remaining layers use the existing two-copy loop.
"""
from contextlib import contextmanager
import time
from unittest.mock import patch

from moe_am import wildchat_ready_cpu as scored_cpu
from moe_am import wildchat_ready_schedule as schedule


class _RankedSix(tuple):
    """Already validated by the live Gate producer on the predictor thread."""

    def __new__(cls, order, ids, scores):
        ranked = super().__new__(cls, order)
        ranked.ids = tuple(ids)
        ranked.scores = tuple(scores)
        return ranked


def _order(metadata, ids):
    order = metadata.get('schedule_ids')
    if (isinstance(order, _RankedSix) and order.ids == tuple(ids)
            and order.scores == tuple(metadata.get('prediction_scores', ()))):
        return tuple(order)
    # Other consumers, including independently reconstructed data, need the
    # original validation. Both Gate input lists are checked against frozen values.
    return schedule.schedule_order(metadata, ids, enabled=True)


def _submit(self, metadata, ids):
    step = metadata['decode_step']
    layer = metadata['target_layer']
    if (metadata['request_id'] != self.request_id or type(step) is not int
            or not 0 <= step < self.max_steps or layer not in self.targets):
        raise ValueError('Forecast belongs to a different request, Token or layer')
    order = _order(metadata, ids)
    key = step, layer
    # The observer releases its own Gate deadline without taking this lock.
    # The copy worker retains both of its existing before-start checks.
    with self.condition:
        if self.closed or key in self.events:
            raise RuntimeError('Duplicate or closed forecast')
        if self.error is not None:
            raise RuntimeError('Prefetch worker failed') from self.error
        late = key in self.closed_gates or self.stopping
        record = dict(request_id=self.request_id, step=step, target=layer,
                      predicted_ids=tuple(ids), cpu_ready_ns=time.perf_counter_ns(),
                      owner_ingest_ns=None, deadline_passed=late, actions={},
                      states_at_owner_ingest={}, ranked_prediction_ids=order,
                      schedule_ids=order, prefetch_top_k=6, prefetch_order='score',
                      copy_budget=None, new_prefetch_copies_started=0,
                      budget_basis='disabled', prefetch_resident_bypass=(layer == 1))
        self.events[key] = record
        if layer == 1:
            return
        if late:
            record['actions'] = dict.fromkeys(order, 'late_prediction')
            return
        for expert in order:
            self.pending[step, layer, expert] = record
        self.condition.notify()


def _without_budget_cost(token):
    # The original loop has already tested token.query(); all mandatory fences,
    # drains and formal transfer event measurements remain in the copier.
    return None


@contextmanager
def installed():
    """Wrap a whole optimized Local worker, before its per-request imports."""
    from moe_am import cpu_background_runtime as runtime
    original_scope = schedule.installed
    original_rank = scored_cpu.scheduling_order

    def ranked(ids, scores):
        return _RankedSix(original_rank(ids, scores), ids, scores)

    @contextmanager
    def local_schedule(enabled=True, *, score_order=True, gate_budget=True, copy_cap=2,
                       window_history=3, copy_margin=1.25):
        if enabled is not True or score_order is not True or gate_budget is not False or copy_cap != 2:
            raise ValueError('Optimized local worker requires the frozen unbudgeted ranked two-copy policy')
        with original_scope(enabled, score_order=score_order, gate_budget=gate_budget,
                            copy_cap=copy_cap, window_history=window_history, copy_margin=copy_margin) as metrics, \
             patch.object(schedule, 'completed_copy_ns', _without_budget_cost):
            class LocalArbiter(runtime.BackgroundArbiter):
                # The real decode entry checks this attribute on the concrete class.
                _intent_priority = schedule._priority
                submit = _submit

                def __init__(self, request_id, cache, **kwargs):
                    if (cache.resident_depth != 1 or cache.layer_capacity(1) != 64
                            or not cache.verify_resident()):
                        raise RuntimeError('Resident layer bypass requires all 64 physical experts')
                    super().__init__(request_id, cache, **kwargs)

            with patch.object(runtime, 'BackgroundArbiter', LocalArbiter):
                yield metrics

    with patch.object(schedule, 'installed', local_schedule), patch.object(scored_cpu, 'scheduling_order', ranked):
        yield
