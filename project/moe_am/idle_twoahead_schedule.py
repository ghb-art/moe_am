"""At most one opportunistic expert copy per auxiliary two-layer forecast.

The original worker owns every speculative copy. Its single H2D stream also
carries native demand. Auxiliary work occupies one expendable host mailbox and
never enters the ordinary forecast heap or the ordinary prediction ledger.
"""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import ast
import inspect
import threading
from time import perf_counter_ns
from types import FunctionType
from unittest.mock import patch

from paper80_v2 import batch


@lru_cache(maxsize=1)
def _worker_codes():
    # one.installed() specializes this loop using exec, so its source cannot
    # be recovered with inspect.getsource(the_specialized_function).
    source = inspect.getsource(batch)
    fn = next(node for node in ast.parse(source).body
              if isinstance(node, ast.FunctionDef) and node.name == '_process')
    source = ast.get_source_segment(source, fn)
    cap = 'if len(inflight) == 2:'
    if source.count(cap) != 1:
        raise RuntimeError('Unexpected expert transfer capacity in the reference worker')
    single = source.replace(cap, 'if len(inflight) == 1:')
    start = single.index('            if not self.pending:')
    end = single.index('        if not batch.inspected:', start)
    ordinary = single[start:end].rstrip()
    replacement = (
        '            hint = None\n'
        '            if not self.pending and _idle.mailbox is not None:\n'
        '                hint, _idle.mailbox = _idle.mailbox, None\n'
        '            else:\n' + '\n'.join('    ' + line for line in ordinary.splitlines()) +
        '\n        if hint is not None:\n'
        '            _idle.try_idle(self, hint, inflight)\n'
        '            continue\n')
    altered = single[:start] + replacement + single[end:]
    codes = []
    for text in (single, altered):
        scope = {}
        exec(compile(text, __file__ + '<one-inflight>', 'exec'), {}, scope)
        codes.append(scope['_process'].__code__)
    return tuple(codes)


def _cutoff(arbiter, hint):
    key = hint['step'], hint['target']
    if arbiter.stopping or arbiter.closed:
        return 'stopped'
    if key in arbiter.closed_gates:
        return 'target_gate'
    if key in arbiter.events:
        return 'normal_ids'
    # In a real decode every target Gate closes before its token ends. This
    # check also covers a late callback arriving after the next Token began.
    if (key[0]+1, 1) in arbiter.closed_gates:
        return 'token_advanced'
    return None


def _free_channel(cache):
    """Use the tail of the single physical FIFO, including native demand."""
    records = cache.transport.records
    return not records or records[-1][1].query()


def _cache_busy(cache):
    return bool(cache._demand_waiters or not cache._batch_ready_locked())


BUSY = frozenset(('metadata_busy', 'demand_or_reservation', 'copy_inflight', 'scheduler_busy',
                  'normal_pending', 'mapping_changed', 'reservation_unavailable'))


class IdleHints:
    def __init__(self, enabled, diagnostic):
        self.enabled = enabled
        self.diagnostic = diagnostic
        self.counts = Counter()
        self.retry_counts = Counter()
        self.result_lock = threading.Lock()
        self.rows = []
        self.mailbox = None
        self.arbiter = None
        self.next_offer = 0

    def bind(self, arbiter):
        if self.arbiter is not None:
            raise RuntimeError('An idle hint mailbox belongs to exactly one request')
        self.arbiter = arbiter

    def _finish(self, hint, action):
        with self.result_lock:
            if hint.get('action') is not None:
                raise RuntimeError('Auxiliary hint retired twice')
            hint['action'] = action
            self.counts[action] += 1
            if self.diagnostic:
                self.rows.append(hint)

    def _finish_or_defer(self, arbiter, hint, reason):
        if reason not in BUSY:
            self._finish(hint, reason)
            return
        with arbiter.condition:
            terminal = _cutoff(arbiter, hint)
            self.retry_counts[reason] += 1
            if terminal or self.next_offer != hint['step']*25 + hint['target']-1:
                self._finish(hint, terminal or 'superseded')
                return
            self.mailbox = hint
            if not arbiter.pending:
                # Ordinary publication, model progress, and shutdown wake
                # this worker. A CUDA completion has no host notification.
                # Only the background worker sleeps; retries never spin.
                arbiter.condition.wait(arbiter.RETRY_SECONDS)

    def offer(self, step, target, ids, *, request_id=None, id_ready_ns=None,
              prediction_started_ns=None, fallback_reason=None):
        if not self.enabled:
            return
        arbiter = self.arbiter
        if arbiter is None or (request_id is not None and arbiter.request_id != request_id):
            raise RuntimeError('Auxiliary prediction arrived outside its request')
        if (type(step) is not int or type(target) is not int or
                not 0 <= step < arbiter.max_steps or not 2 <= target <= 26 or
                step*25 + target-2 != self.next_offer):
            raise ValueError('Missing, repeated or out-of-order two-layer forecast')
        ids = tuple(ids)
        if (ids and (len(ids) != 6 or len(set(ids)) != 6 or
                any(type(e) is not int or not 0 <= e < 64 for e in ids))) or (
                not ids and not fallback_reason):
            raise ValueError('Invalid two-layer forecast IDs')
        hint = dict(step=step, target=target, source=target-2, ranked_ids=ids,
                    id_ready_ns=id_ready_ns, prediction_started_ns=prediction_started_ns,
                    fallback_reason=fallback_reason)
        with arbiter.condition:
            self.next_offer += 1
            self.counts['offered'] += 1
            reason = _cutoff(arbiter, hint)
            if reason or fallback_reason:
                self._finish(hint, reason or 'prediction_fallback')
                return
            if self.mailbox is not None:
                old = self.mailbox
                self._finish(old, _cutoff(arbiter, old) or 'superseded')
            self.mailbox = hint
            arbiter.condition.notify()

    def _select(self, arbiter, hint):
        cache = arbiter.cache
        if not cache._metadata_lock.acquire(blocking=False):
            return 'metadata_busy'
        try:
            cache._check_open_locked()
            if _cache_busy(cache) or cache._starting:
                return 'demand_or_reservation'
            if not _free_channel(cache):
                return 'copy_inflight'
            for rank, expert in enumerate(hint['ranked_ids'], 1):
                key = hint['target'], expert
                if key not in cache._starting and key not in cache._by_key:
                    hint.update(expert=expert, rank=rank)
                    return None
            return 'all_cached_or_inflight'
        finally:
            cache._metadata_lock.release()

    def _admit(self, arbiter, hint):
        """Last decision under the original all-copies submission lock."""
        cache = arbiter.cache
        if not cache._submission_lock.locked():
            raise RuntimeError('Physical H2D admission requires the shared submission lock')
        if not arbiter.condition.acquire(blocking=False):
            return 'scheduler_busy'
        try:
            reason = _cutoff(arbiter, hint)
            if not reason and self.next_offer != hint['step']*25 + hint['target']-1:
                reason = 'superseded'
            if reason or arbiter.pending:
                return reason or 'normal_pending'
            if not cache._metadata_lock.acquire(blocking=False):
                return 'metadata_busy'
            try:
                cache._check_open_locked()
                if _cache_busy(cache) or len(cache._starting) != 1:
                    return 'demand_or_reservation'
                key = hint['target'], hint['expert']
                if key not in cache._starting or key in cache._by_key:
                    return 'mapping_changed'
                for expert in hint['ranked_ids'][:hint['rank']-1]:
                    previous = hint['target'], expert
                    if previous not in cache._starting and previous not in cache._by_key:
                        return 'mapping_changed'
                # Destination has a speculative lease. Validate actual GPU
                # completion at admission and never queue behind a busy tail.
                if not _free_channel(cache):
                    return 'copy_inflight'
                if self.diagnostic:
                    hint['admitted_ns'] = perf_counter_ns()
                    victim = cache._starting[key].slot
                    hint.update(displaced_key=victim.key, displaced_generation=victim.generation)
            finally:
                cache._metadata_lock.release()
        finally:
            arbiter.condition.release()
        return None

    def try_idle(self, arbiter, hint, inflight):
        # This executes on exactly the original copy worker, outside its
        # condition, between ordinary batches. A busy channel leaves at most
        # this one candidate available to the next admission opportunity.
        if self.diagnostic:
            hint['inspected_ns'] = perf_counter_ns()
        with arbiter.condition:
            reason = _cutoff(arbiter, hint)
            if not reason and arbiter.pending:
                reason = 'normal_pending'
        if reason is None:
            reason = self._select(arbiter, hint)
        if reason:
            self._finish_or_defer(arbiter, hint, reason)
            return

        cache = arbiter.cache
        transport = cache.transport
        key = hint['target'], hint['expert']
        normal_start = transport.try_start
        rejection = None

        def idle_start(slot, actual_key):
            nonlocal rejection
            if actual_key != key:
                raise RuntimeError('Physical transfer target changed')
            rejection = self._admit(arbiter, hint)
            if rejection:
                return None
            copy_id = len(transport.records)
            token = normal_start(slot, actual_key)
            if token is not None:
                # Only transfers under this same lock can append a record.
                if len(transport.records) != copy_id+1 or transport.records[copy_id][1] is not token:
                    raise RuntimeError('Physical extra copy identity changed at submission')
                if self.diagnostic:
                    hint.update(copy_id=copy_id, submit_ns=token.record['submit_ns'],
                                submitted_ns=perf_counter_ns())
            return token

        if arbiter._admitted is not None:
            raise RuntimeError('Another speculative admission is active')
        arbiter._admitted = (hint['step'], *key)
        try:
            # The only other submitter is model demand, which uses start(),
            # never try_start(). Preserve the original destination fence and
            # reservation/rollback path, including its nonblocking try-locks.
            with patch.object(transport, 'try_start', idle_start):
                started = cache.prefetch(key, protected=tuple(
                    (hint['target'], expert) for expert in hint['ranked_ids']))
            if started:
                actual, generation, token = cache.last_prefetch_submission
                if actual != key:
                    raise RuntimeError('Published auxiliary expert key changed')
                # The preceding normal-copy token can remain in the scheduler
                # list after its GPU event finishes. Physical FIFO now proves
                # completion of all such predecessors.
                if any(not prev.query() for prev, _ in inflight):
                    raise RuntimeError('Auxiliary copy overlapped a preceding expert copy')
                inflight[:] = [(token, hint)]
                arbiter.inflight = token
                arbiter.origins[(key, generation)] = (hint['step'], hint['target'], 0)
                if self.diagnostic:
                    hint['generation'] = generation
                self._finish(hint, 'started')
            else:
                reason = rejection or _cutoff(arbiter, hint) or 'reservation_unavailable'
        finally:
            arbiter._admitted = None
        if not started:
            self._finish_or_defer(arbiter, hint, reason)

    def summary(self):
        if self.arbiter is not None and self.arbiter.worker.is_alive():
            raise RuntimeError('Finish request before reading auxiliary copy measurements')
        if self.mailbox is not None:
            self._finish(self.mailbox, 'stopped')
            self.mailbox = None
        if sum(v for k,v in self.counts.items() if k != 'offered') != self.counts['offered']:
            raise RuntimeError('Auxiliary hint dispositions do not reconcile')
        return dict(counts={'offered': 0, 'started': 0, **self.counts}, retry_counts=dict(self.retry_counts),
                    hints=sorted(self.rows, key=lambda h: (h['step'],h['target'])))


@contextmanager
def installed(*, enabled, diagnostic=False):
    """Per request, inside the existing single-inflight batched scheduler."""
    hints = IdleHints(enabled, diagnostic)
    if not enabled:
        yield hints
        return
    from . import cpu_background_runtime, prefetch_two_copy
    active = batch._process
    reference, alternate = _worker_codes()
    if (prefetch_two_copy.CAPACITY != 1 or active.__code__.co_code != reference.co_code
            or active.__code__.co_consts != reference.co_consts):
        raise RuntimeError('Expected the locked single-inflight batch worker')
    scope = active.__globals__.copy()
    scope['_idle'] = hints
    replacement = FunctionType(alternate, scope)
    actor = cpu_background_runtime.BackgroundArbiter
    ordinary_init = actor.__init__

    def create(arbiter, *args, **kwargs):
        ordinary_init(arbiter, *args, **kwargs)
        hints.bind(arbiter)

    try:
        with patch.object(batch, '_process', replacement), patch.object(actor, '__init__', create):
            yield hints
    finally:
        if hints.arbiter is not None and not hints.arbiter.worker.is_alive():
            hints.arbiter = None
