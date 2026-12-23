"""Trace failed prefetch admission in the frozen 80-request one-in-flight path."""

from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import prefetch_two_copy as two_copy
from .cache_followup_live import require
from .gap80_probe import _offset
from .missing_wait80_probe import MIN_WAIT_MS, capture as capture_wait

_BASE_PROCESS = batch._process
_COLUMNS = (
    'step', 'layer', 'expert', 'wait_ms', 'outcome', 'rank', 'missing_rank',
    'initial_residency', 'scheduler_action', 'id_ready_ns', 'ingest_ns', 'gate_ns',
    'first_attempt_ns', 'last_attempt_ns', 'first_eligible_slot_ns',
    'attempts', 'rejection_counts', 'last_rejection',
    'retry_count', 'last_retry_start_ns', 'last_retry_wake_ns', 'last_retry_notified',
    'last_inflight_copy_id', 'last_inflight_wait_start_ns', 'last_inflight_wake_ns',
    'inflight_overlap_ns', 'last_copy_at_gate', 'last_copy_at_gate_pending',
    'gate_copy_query_begin_ns', 'gate_copy_query_end_ns',
)
_COPY_COLUMNS = ('id', 'kind', 'source_step', 'layer', 'expert', 'submit_ns',
                 'gpu_end_ns_from_request_marker', 'host_observed_complete_ns')
_MISS_TEST = '''if (self._demand_waiters or not self._batch_ready_locked() or deadline_passed(self,key)
                or key in self._starting or key in self._by_key or len(tokens)+pending>=CAPACITY):
            return False'''
_RECHECK_TEST = '''if ticket.speculative and (self._demand_waiters or not self._batch_ready_locked() or deadline_passed(self,ticket.key)):
                self._rollback_locked(ticket)
                return False'''


class Attempt:
    __slots__ = ('count', 'first', 'last', 'first_slot', 'rejections', 'last_rejection',
                 'retries', 'last_retry')

    def __init__(self, stamp):
        self.count = 0
        self.first = stamp
        self.last = None
        self.first_slot = None
        self.rejections = Counter()
        self.last_rejection = None
        self.retries = 0
        self.last_retry = None


class ScheduleProbe:
    def __init__(self, wait):
        self.wait = wait
        self.attempts = {}
        self.copy_waits = []
        self.copies = []
        self.copy_ids = {}
        self.gates = {}

    def attempt(self, intent):
        stamp = perf_counter_ns()
        data = self.attempts.get(intent)
        if data is None:
            self.attempts[intent] = data = Attempt(stamp)
        data.count += 1
        data.last = stamp

    def reason(self, cache, why):
        intent = cache.coordinator._admitted
        data = self.attempts[intent]
        data.rejections[why] += 1
        data.last_rejection = why

    def eligible_slot(self, cache):
        data = self.attempts[cache.coordinator._admitted]
        if data.first_slot is None:
            data.first_slot = perf_counter_ns()

    def retry(self, arbiter, intent):
        data = self.attempts[intent]
        stamp = perf_counter_ns()
        notified = arbiter.condition.wait(arbiter.RETRY_SECONDS)
        data.retries += 1
        data.last_retry = stamp, perf_counter_ns(), notified

    def await_copy(self, arbiter, token):
        copy_id = self.copy_ids[id(token.end)]
        stamp = perf_counter_ns()
        arbiter._wait_copy_completion(token)
        self.copy_waits.append((stamp, perf_counter_ns(), copy_id))

    def copy(self, token):
        record = token.record
        self.copy_ids[id(token.end)] = len(self.copies)
        self.copies.append((record, token.end))

    def gate(self, key):
        copy_id = len(self.copies) - 1
        if copy_id < 0:
            self.gates[key] = (None,) * 4
            return
        begin = perf_counter_ns()
        pending = not self.copies[copy_id][1].query()
        self.gates[key] = copy_id, pending, begin, perf_counter_ns()

    def scheduler_process(self):
        return _derive(_BASE_PROCESS, (
            ('if len(inflight) == 2:', 'if len(inflight) == 1:'),
            ('self._wait_copy_completion(token)', 'probe.await_copy(self, token)'),
            ('started = self.cache.prefetch(key, protected=batch.protected)',
             'probe.attempt(intent)\n        started = self.cache.prefetch(key, protected=batch.protected)'),
            ('self.condition.wait(self.RETRY_SECONDS)', 'probe.retry(self, intent)'),
        ), probe=self)

    def prefetch(self):
        # Preserve the existing short-circuit order, including all CUDA event
        # queries. A rejection refers to the first failed check of that attempt.
        return _derive(two_copy.prefetch, (
            ('if not self._metadata_lock.acquire(blocking=False):return False',
             "if not self._metadata_lock.acquire(blocking=False):\n"
             "        probe.reason(self, 'metadata_lock')\n        return False"),
            (_MISS_TEST,
             "why = ('demand_waiters' if self._demand_waiters else\n"
             "               'demand_batch_not_submitted' if not self._batch_ready_locked() else\n"
             "               'deadline' if deadline_passed(self,key) else\n"
             "               'same_expert_reserved' if key in self._starting else\n"
             "               'same_expert_present' if key in self._by_key else\n"
             "               'copy_limit_reservation' if len(tokens)+pending>=CAPACITY else None)\n"
             "        if why is not None:\n"
             "            probe.reason(self, why)\n            return False"),
            ("self.stats['prefetch_skipped']+=1;return False",
             "probe.reason(self, 'no_eligible_slot')\n"
             "            self.stats['prefetch_skipped']+=1;return False"),
            ('self._two_copy_pending=pending+1',
             'probe.eligible_slot(self)\n        self._two_copy_pending=pending+1'),
        ), probe=self)

    def submit_reserved(self):
        return _derive(two_copy.submit_reserved, (
            ('if not acquired:\n        with',
             "if not acquired:\n        probe.reason(self, 'submission_lock')\n        with"),
            (_RECHECK_TEST,
             "if ticket.speculative:\n"
             "                why = ('demand_waiters_recheck' if self._demand_waiters else\n"
             "                       'demand_batch_recheck' if not self._batch_ready_locked() else\n"
             "                       'deadline_recheck' if deadline_passed(self,ticket.key) else None)\n"
             "                if why is not None:\n"
             "                    probe.reason(self, why)\n"
             "                    self._rollback_locked(ticket)\n                    return False"),
            ('if token is None and ticket.speculative:\n            with',
             "if token is None and ticket.speculative:\n"
             "            probe.reason(self, 'copy_limit_transport')\n            with"),
        ), probe=self)

    def resolve(self, result):
        waits = self.wait.resolve(result)
        forecasts = {(event['step'], event['target']): event for event in result['gate_events']}
        require(set(self.gates) >= set(forecasts), 'Missing gate observations')
        transfers = result['transfers']
        require(len(self.copies) == len(transfers) and
                all(record == saved for (record, _), saved in zip(self.copies, transfers, strict=True)),
                'Physical copy receipt differs')
        wakes = [block[1] for block in self.copy_waits]
        rows = []
        referenced = set()
        for step, layer, expert, wait_ms, _, _, timely, _, kind, _ in waits:
            if wait_ms <= MIN_WAIT_MS or not timely or kind != 'demand':
                continue
            event = forecasts[step, layer]
            order = event['schedule_ids']
            states = event['states_at_owner_ingest']
            state = states.get(expert)
            missing = [e for e in order if states.get(e) == 'missing']
            missing_rank = missing.index(expert)+1 if expert in missing else None
            action = event['actions'].get(expert)
            ready, gate = event['cpu_ready_ns'], event['native_gate_cpu_ns']
            attempt = self.attempts.get((step, layer, expert))
            blocked = None
            overlap = 0
            # Only use observed scheduler wait intervals. Their intersection with
            # the CPU deadline window gives evidence, not a counterfactual delay.
            i = bisect_left(wakes, ready)
            while i < len(self.copy_waits):
                start, wake, cid = self.copy_waits[i]
                if start >= gate:
                    break
                duration = min(gate, wake) - max(ready, start)
                if duration > 0:
                    blocked = cid, start, wake
                    overlap += duration
                i += 1
            last_copy, pending, begin, end = self.gates[step, layer]
            if blocked is not None:
                referenced.add(blocked[0])
            if last_copy is not None:
                referenced.add(last_copy)

            if action == 'started':
                outcome = 'speculative_copy_replaced_by_demand'
            elif action in ('merged_ready', 'merged_inflight'):
                outcome = 'merged_then_demand'
            elif attempt is not None and attempt.last_rejection is not None:
                outcome = 'last_rejection_'+attempt.last_rejection
            elif overlap:
                outcome = 'inflight_wait_observed'
            elif action == 'deadline_before_start':
                outcome = 'deadline_unattributed'
            else:
                outcome = 'unknown'
            rows.append((
                step, layer, expert, wait_ms, outcome, order.index(expert)+1, missing_rank,
                state, action, ready, event['owner_ingest_ns'], gate,
                attempt.first if attempt else None, attempt.last if attempt else None,
                attempt.first_slot if attempt else None, attempt.count if attempt else 0,
                dict(attempt.rejections) if attempt else {}, attempt.last_rejection if attempt else None,
                attempt.retries if attempt else 0, *((attempt.last_retry if attempt else None) or (None,)*3),
                *(blocked or (None,)*3), overlap, last_copy, pending, begin, end,
            ))
        copies = []
        for cid in sorted(referenced):
            record, end = self.copies[cid]
            copies.append((cid, record['kind'], record.get('step'), record['layer'], record['expert'],
                           record['submit_ns'], _offset(self.wait.origin, end),
                           record['observed_complete_ns']))
        return dict(schema=1, columns=_COLUMNS, rows=rows,
                    copy_columns=_COPY_COLUMNS, copies=copies,
                    causes=dict(Counter(row[4] for row in rows)))


def summarize(detail, original_waits):
    """Join replay evidence by native expert identity without treating runs as identical."""
    require(detail['schema'] == 1 and tuple(detail['columns']) == _COLUMNS,
            'Unexpected schedule trace schema')
    original = {tuple(row[:3]) for row in original_waits
                if row[3] > MIN_WAIT_MS and row[6] and row[8] == 'demand'}
    replay = {tuple(row[:3]): dict(zip(_COLUMNS, row, strict=True)) for row in detail['rows']}
    require(len(replay) == len(detail['rows']), 'Duplicate native expert observation')
    matched = original & replay.keys()
    counts = Counter(original_cases=len(original), replay_cases=len(replay),
                     matched_cases=len(matched), original_only=len(original)-len(matched),
                     replay_only=len(replay)-len(matched))
    for key, row in replay.items():
        for prefix in (('replay', 'matched') if key in matched else ('replay',)):
            counts[f'{prefix}_outcome_{row["outcome"]}'] += 1
            if row['missing_rank'] is not None:
                counts[f'{prefix}_missing_rank_{row["missing_rank"]}'] += 1
            if row['retry_count']:
                counts[f'{prefix}_retry_observed'] += 1
                notification = 'notified' if row['last_retry_notified'] else 'timed_out'
                counts[f'{prefix}_last_retry_{notification}'] += 1
            if row['inflight_overlap_ns']:
                counts[f'{prefix}_inflight_overlap_observed'] += 1
            if row['last_copy_at_gate_pending']:
                counts[f'{prefix}_last_copy_at_gate_incomplete'] += 1
            for reason, n in row['rejection_counts'].items():
                counts[f'{prefix}_rejection_{reason}'] += n
    return counts


@contextmanager
def capture(ctx, request_id, labels, *, arm='B'):
    """Augment the real expert-wait trace only in a separately timed arm B."""
    from . import cpu_background_runtime
    from .local_prefetch_13g_pinned import TimedTransferToken

    require(arm == 'B' and two_copy.CAPACITY == 1, 'Expected one-in-flight diagnostic B')
    with ExitStack() as stack:
        wait = stack.enter_context(capture_wait(ctx, request_id, labels, arm=arm))
        probe = ScheduleProbe(wait)
        token_init = TimedTransferToken.__init__
        arbiter = cpu_background_runtime.BackgroundArbiter
        close_early = arbiter.close_early

        def copy(token, *args, **kwargs):
            token_init(token, *args, **kwargs)
            probe.copy(token)

        def close(obj, step, layer):
            close_early(obj, step, layer)
            if layer >= 2:
                probe.gate((step, layer))

        stack.enter_context(patch.object(TimedTransferToken, '__init__', copy))
        stack.enter_context(patch.object(arbiter, 'close_early', close))
        stack.enter_context(patch.object(batch, '_process', probe.scheduler_process()))
        stack.enter_context(patch.object(two_copy, 'prefetch', probe.prefetch()))
        stack.enter_context(patch.object(two_copy, 'submit_reserved', probe.submit_reserved()))
        yield probe
