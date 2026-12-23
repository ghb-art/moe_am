"""Score-ranked, bounded speculation over the existing submitted-demand cache.

Enter after the existing full-six/two-copy policy, before request creation.
This scope changes no prediction, tensor, stream, expert slot or native math.
Its time budget is an empirical CPU-progress heuristic, never a promise that
a copy will finish before a GPU deadline. Unknown estimates use the explicit
per-target copy cap. All six predicted IDs remain in quality/readiness logs.
"""
from contextlib import contextmanager
import math
import time

from .cpu_special_scheduler import COUNTERS, CompletionWaitArbiter, SubmittedBatchAdmission


def schedule_order(metadata, ids, *, enabled):
    ids = tuple(ids)
    if len(ids) != 6 or len(set(ids)) != 6:
        raise ValueError('Six unique forecast IDs are required')
    if not enabled:
        return tuple(sorted(ids))
    scores = tuple(metadata.get('prediction_scores', ()))
    order = tuple(metadata.get('schedule_ids', ()))
    if (len(scores) != 6 or any(not math.isfinite(float(x)) for x in scores)
            or len(order) != 6 or set(order) != set(ids)):
        raise ValueError('Score scheduling requires scores aligned with original IDs and a permutation')
    expected = tuple(e for _, e in sorted(zip(scores, ids), key=lambda pair: (-float(pair[0]), pair[1])))
    if order != expected:
        raise ValueError('Scheduling order differs from the same six forecast scores')
    return order


def submitted_admission_contract(cache):
    """Report the actual MRO contract; no fake transfer queries or CUDA work."""
    method = getattr(cache, '_batch_ready_locked', None)
    implementation = getattr(method, '__func__', method)
    expected = SubmittedBatchAdmission._batch_ready_locked
    return dict(submitted_batch_admission=implementation is expected,
                function=getattr(implementation, '__qualname__', repr(implementation)),
                demand_waits_for_copy_completion=implementation is not expected)


def prior_window_ns(events, gate_ns, step, target, *, history=3):
    """Only previously completed Token observations, retaining late samples."""
    samples = []
    for previous in range(max(0, step-history), step):
        row = events.get((previous, target)); deadline = gate_ns.get((previous, target))
        if row is not None and deadline is not None:
            ready = row.get('cpu_ready_ns')
            if type(ready) is int and type(deadline) is int:
                samples.append(deadline-ready)
    return (None, ()) if not samples else (max(0, min(samples)), tuple(samples))


def completed_copy_ns(token):
    """Read already-completed original CUDA events, never add/synchronize one."""
    record = getattr(token, 'record', {})
    value = record.get('gpu_stream_ms')
    if value is None and hasattr(token, 'start') and hasattr(token, 'end'):
        value = token.start.elapsed_time(token.end)
    if value is None:
        return None
    value = float(value)
    return math.ceil(value*1e6) if math.isfinite(value) and value > 0 else None


def unfinished_copy_count(cache, inflight):
    """Conservative remaining FIFO work from known submitted transfer tokens."""
    tokens = {id(token): token for token, _row in inflight}
    lock = getattr(cache, '_metadata_lock', None)
    if lock is None:
        return len(tokens)
    with lock:
        for key in cache._active_demand:
            slot = cache._by_key.get(key)
            token = None if slot is None else slot.transfer
            if token is not None:
                tokens[id(token)] = token
        # Full remaining copies, rather than unknown partial progress, give a
        # conservative FIFO estimate. Actual demand still owns admission.
        return sum(not token.query() for token in tokens.values())


def budget_decision(arbiter, record, inflight, now_ns):
    used = record['new_prefetch_copies_started']
    if used >= arbiter.copy_cap:
        return 'copy_budget_exhausted'
    window, samples = prior_window_ns(arbiter.events, arbiter.gate_ns,
        record['step'], record['target'], history=arbiter.window_history)
    record['budget_previous_signed_windows_ns'] = samples
    record['budget_CPU_window_ns'] = window
    cost = arbiter._ready_copy_cost_ns
    record['budget_observed_copy_ns'] = cost
    if window is None or cost is None:
        record['budget_basis'] = 'unknown_window_or_copy_cost; fixed_cap_fallback_not_a_readiness_guarantee'
        return None
    remaining = window-max(0, now_ns-record['cpu_ready_ns'])
    queued = unfinished_copy_count(arbiter.cache, inflight)
    # The 5/4 fixed margin is declared in configuration, not fit on results.
    required = math.ceil(cost*arbiter.copy_margin)*(queued+1)
    record.update(budget_basis='past_CPU_progress_and_completed_copy_heuristic',
        budget_remaining_CPU_ns=remaining, budget_known_queued_copies=queued,
        budget_required_ns=required)
    return 'estimated_window_exhausted' if remaining < required else None


def _priority(self, intent):
    step, target, expert = intent
    return step, target, self.pending[intent]['schedule_ids'].index(expert), expert


def _run(self):
    inflight = []
    try:
        while True:
            wait_token = None
            with self.condition:
                if self.stopping:
                    return
                keep = []
                for token, row in inflight:
                    if token.query():
                        cost = completed_copy_ns(token)
                        if cost is not None:
                            self._ready_copy_cost_ns = max(self._ready_copy_cost_ns or 0, cost)
                    else:
                        keep.append((token, row))
                inflight[:] = keep
                self.inflight = inflight[-1][0] if inflight else None
                if len(inflight) >= 2:
                    wait_token, inflight_record = inflight[0]
                    self._count(inflight_record, COUNTERS[0])
                else:
                    if not self.pending:
                        self.condition.wait()
                        continue
                    intent = min(self.pending, key=self._intent_priority)
                    step, target, expert = intent; record = self.pending[intent]
                    if (step, target) in self.closed_gates:
                        record['actions'][expert] = 'deadline_before_start'
                        del self.pending[intent]
                        continue
            if wait_token is not None:
                self._wait_copy_completion(wait_token)
                continue
            key = target, expert; state = self.cache.resident(key)
            with self.condition:
                if self.stopping:
                    return
                record['owner_ingest_ns'] = record['owner_ingest_ns'] or time.perf_counter_ns()
                record['states_at_owner_ingest'][expert] = state
                if (step, target) in self.closed_gates:
                    record['actions'][expert] = 'deadline_before_start'
                    del self.pending[intent]
                    continue
                if state != 'missing':
                    record['actions'][expert] = 'merged_'+state
                    del self.pending[intent]
                    continue
                reason = budget_decision(self, record, inflight, time.perf_counter_ns()) if self.budget_enabled else None
                if reason is not None:
                    record['actions'][expert] = reason
                    del self.pending[intent]
                    continue
                record.setdefault('admitted_ns', {})[expert] = time.perf_counter_ns()
                self._admitted = intent
                self._count(record, COUNTERS[2])
            # Existing cache still checks submitted demand, slot leases,
            # destination fences, deadline and two-copy capacity atomically.
            started = self.cache.prefetch(key, protected=tuple((target, e) for e in record['predicted_ids']))
            submission = self.cache.last_prefetch_submission if started else None
            if started and (submission is None or submission[0] != key):
                raise RuntimeError('Ready-scheduler copy publication changed identity')
            generation = None if submission is None else submission[1]
            token = None if submission is None else submission[2]
            with self.condition:
                if started:
                    record['actions'][expert] = 'started'
                    record['new_prefetch_copies_started'] += 1
                    record.setdefault('started_generations', {})[expert] = generation
                    inflight.append((token, record)); self.inflight = token
                    self.max_prefetch_inflight = max(getattr(self, 'max_prefetch_inflight', 0), len(inflight))
                    if generation is not None:
                        self.origins[key, generation] = (step, target, 0)
                    del self.pending[intent]
                self._admitted = None
                if not started and not self.stopping:
                    self._count(record, COUNTERS[1])
                    self.condition.wait(self.RETRY_SECONDS)
    except BaseException as error:
        import traceback
        traceback.print_exception(error)
        with self.condition:
            self.error = error; self.stopping = True; self.condition.notify_all()


@contextmanager
def installed(enabled=True, *, score_order=True, gate_budget=True, copy_cap=2,
              window_history=3, copy_margin=1.25):
    """Compose after policy(k=6,pipeline=True); all installed state is bounded."""
    if not enabled:
        yield dict(enabled=False)
        return
    if (type(score_order) is not bool or type(gate_budget) is not bool
            or type(copy_cap) is not int or not 1 <= copy_cap <= 6
            or type(window_history) is not int or not 1 <= window_history <= 3
            or not math.isfinite(copy_margin) or copy_margin < 1):
        raise ValueError('Explicit score/budget flags and bounded valid policy required')
    from . import cpu_background_runtime as runtime
    base = runtime.BackgroundArbiter
    metrics = dict(enabled=True, score_order=score_order, gate_budget=gate_budget,
        copy_cap=copy_cap, window_history=window_history, copy_margin=copy_margin,
        prefetch_top_k=6, capacity=2, requests=0, submitted_admission_verified=0,
        empirical_budget_not_GPU_deadline=True, new_GPU_storage_bytes=0)

    class Arbiter(base):
        _intent_priority = _priority
        _run = _run
        _count = staticmethod(CompletionWaitArbiter._count)
        _wait_copy_completion = staticmethod(CompletionWaitArbiter._wait_copy_completion)
        RETRY_SECONDS = CompletionWaitArbiter.RETRY_SECONDS

        def __init__(self, *args, **kwargs):
            self._ready_copy_cost_ns = None
            self.copy_cap, self.window_history, self.copy_margin = copy_cap, window_history, copy_margin
            self.budget_enabled = gate_budget
            super().__init__(*args, **kwargs)
            proof = submitted_admission_contract(self.cache)
            if not proof['submitted_batch_admission']:
                self.stop_background(raise_error=False)
                raise RuntimeError('Expected the existing submitted-demand cache admission')
            metrics['submitted_admission_verified'] += 1

        def submit(self, metadata, ids):
            ids = tuple(ids)
            order = schedule_order(metadata, ids, enabled=score_order)
            with self.condition:
                super().submit(metadata, ids)
                record = self.events[metadata['decode_step'], metadata['target_layer']]
                record.update(schedule_ids=order, ranked_prediction_ids=order,
                    prefetch_order='score' if score_order else 'expert_id',
                    prefetch_top_k=6, copy_budget=copy_cap if gate_budget else None,
                    new_prefetch_copies_started=0, budget_basis='not_evaluated',
                    empirical_budget_not_GPU_deadline=True)

        def finish(self, *, expected_predictions):
            rows = super().finish(expected_predictions=expected_predictions)
            metrics['requests'] += 1
            return rows

    runtime.BackgroundArbiter = Arbiter
    try:
        yield metrics
    finally:
        runtime.BackgroundArbiter = base
