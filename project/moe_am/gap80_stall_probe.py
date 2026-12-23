"""Thread-local observations for a repeat of the real single-credit H2D diagnostic.

The existing worker executes every original wait and admission predicate. Only
diagnostic capture is added; CPU/GIL descheduling has no direct probe here.
"""
from array import array
from contextlib import ExitStack, contextmanager
import gc
import inspect
from pathlib import Path
import threading
import time
from unittest.mock import patch


KINDS = ('copy_completion_wait', 'retry_wait', 'idle_wait', 'cache_admission')
DETAILS = ('outer_rejection_unknown', 'cuda_end_event', 'condition_timeout_or_notify',
           'no_pending_work', 'issued', 'metadata_lock_busy', 'demand_waiter',
           'demand_unsubmitted', 'gate_expired', 'key_starting', 'key_present',
           'inflight_limit', 'no_slot', 'submission_lock_busy', 'transport_capacity')
FIELDS = ('start_ns','end_ns','thread_cpu_ns','kind','step','layer','expert','detail','token_submit_ns')
GC_FIELDS = ('start_ns','end_ns','generation','thread_native_id','collected','uncollectable')
EMPTY = (-1, -1, -1)


class FixedRows:
    """One producer and bounded numerical storage. Report overflow explicitly."""
    def __init__(self, width, capacity):
        self.width = width
        self.data = array('q', [0]) * (width * capacity)
        self.count = self.dropped = 0
        self.capacity = capacity

    def append(self, *items):
        if self.count >= self.capacity:
            self.dropped += 1
            return
        base = self.width * self.count
        for offset, value in enumerate(items):
            self.data[base+offset] = value
        self.count += 1

    def rows(self):
        return [list(self.data[i:i+self.width]) for i in range(0, self.width*self.count, self.width)]


def _gc_state():
    return dict(enabled=gc.isenabled(), threshold=list(gc.get_threshold()), stats=gc.get_stats())


def _cpu_stat():
    for path in (Path('/sys/fs/cgroup/cpu.stat'), Path('/sys/fs/cgroup/cpu/cpu.stat')):
        if path.is_file():
            try:
                return dict(path=str(path), values={k:int(v) for k,v in
                            (s.split() for s in path.read_text().splitlines())})
            except (OSError, ValueError) as e:
                return dict(path=str(path), reason=str(e))
    return dict(reason='no_cgroup_cpu_stat')


def _replace(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError('Frozen H2D admission predicate differs: '+old)
    return source.replace(old, new, 1)


def _observed_predicates(r):
    """Label the *actual* short-circuit branch. Do not query cache state twice."""
    from . import prefetch_two_copy as transport
    original = transport.prefetch
    code = inspect.getsource(original)
    code = _replace(code, 'blocking=False):return False', "blocking=False):return _refuse(5)")
    checks = (('self._demand_waiters', 6), ('not self._batch_ready_locked()', 7),
              ('deadline_passed(self,key)', 8), ('key in self._starting', 9),
              ('key in self._by_key', 10), ('len(tokens)+pending>=CAPACITY', 11))
    for expression, reason in checks:
        code = _replace(code, expression, f'_reason_if({expression},{reason})')
    code = _replace(code, "self.stats['prefetch_skipped']+=1;return False",
                    "self.stats['prefetch_skipped']+=1;return _refuse(12)")
    scope = dict(original.__globals__, _reason_if=r.reason_if, _refuse=r.refuse)
    exec(compile(code, __file__+'<admission-diagnostic>', 'exec'), scope)
    prefetch = scope['prefetch']

    submit = transport.submit_reserved
    code = inspect.getsource(submit)
    code = _replace(code, 'if not acquired:\n', 'if not acquired:\n        _refuse(13)\n')
    for expression, reason in checks[:3]:
        code = _replace(code, expression.replace('self,key','self,ticket.key'),
                        f'_reason_if({expression.replace("self,key","self,ticket.key")},{reason})')
    code = _replace(code,'if token is None and ticket.speculative:\n',
                    'if token is None and ticket.speculative:\n            _refuse(14)\n')
    scope = dict(submit.__globals__, _reason_if=r.reason_if, _refuse=r.refuse)
    exec(compile(code, __file__+'<submit-diagnostic>', 'exec'), scope)
    instrumented_submit = scope['submit_reserved']

    def submit_reserved(cache, ticket):
        if ticket.speculative:
            return instrumented_submit(cache, ticket)
        return submit(cache, ticket)
    return prefetch, submit_reserved


class StallProbe:
    def __init__(self, ctx, request_id):
        self.ctx = ctx
        self.request_id = request_id
        self.scheduler = FixedRows(len(FIELDS), 32_768)
        self.collections = FixedRows(len(GC_FIELDS), 8192)
        self.gc_start = [None]*3
        self.bad_gc = 0
        self.open_gc = 0
        self.actors = 0
        self.reason = 0
        self.intent = EMPTY
        self.retired = False
        self.thread = None

    def reason_if(self, value, reason):
        if value:
            self.reason = reason
        return value

    def refuse(self, reason):
        self.reason = reason
        return False

    def gc_callback(self, phase, info):
        at = time.perf_counter_ns()
        gen = info['generation']
        if phase == 'start':
            if self.gc_start[gen] is not None:
                self.bad_gc += 1
            self.gc_start[gen] = (at, threading.get_native_id())
        elif phase == 'stop':
            beginning, self.gc_start[gen] = self.gc_start[gen], None
            if beginning is None or beginning[1] != threading.get_native_id():
                self.bad_gc += 1
            else:
                self.collections.append(beginning[0], at, gen, beginning[1],
                                        info['collected'], info['uncollectable'])

    def interval(self, start, cpu, kind, coord, detail, submit=-1):
        end = time.perf_counter_ns()
        used = time.thread_time_ns()-cpu
        self.scheduler.append(start, end, used, kind, *coord, detail, submit)

    def actor(self, arbiter, process):
        self.actors += 1
        self.thread = threading.get_native_id()
        if self.actors != 1:
            raise RuntimeError('Expected one background expert-copy scheduler per request')
        wait_event = arbiter._wait_copy_completion
        wait_condition = arbiter.condition.wait
        issue = arbiter.cache.prefetch

        def completion(token):
            t0, cpu = time.perf_counter_ns(), time.thread_time_ns()
            try:
                return wait_event(token)
            finally:
                # Exact transfer identity is resolved after all H2D receipts retire.
                self.interval(t0, cpu, 0, EMPTY, 1, token.record['submit_ns'])

        def condition(timeout=None):
            if threading.get_native_id() != self.thread:
                return wait_condition(timeout)
            coord = EMPTY if timeout is None else self.intent
            start, cpu = time.perf_counter_ns(), time.thread_time_ns()
            try:
                return wait_condition(timeout)
            finally:
                self.interval(start, cpu, 2 if timeout is None else 1, coord, 3 if timeout is None else 2)

        def prefetch(key, *, protected=()):
            self.intent = tuple(arbiter._admitted)
            if self.intent[1:] != tuple(key):
                raise RuntimeError('Admission identity differs from active scheduler intent')
            self.reason = 0
            start, cpu = time.perf_counter_ns(), time.thread_time_ns()
            started = False
            try:
                started = issue(key, protected=protected)
                return started
            finally:
                self.interval(start, cpu, 3, self.intent, 4 if started else self.reason)

        with (patch.object(arbiter, '_wait_copy_completion', completion),
              patch.object(arbiter.condition, 'wait', condition),
              patch.object(arbiter.cache, 'prefetch', prefetch)):
            return process(arbiter)

    @contextmanager
    def installed(self):
        from paper80_v2 import batch
        from . import prefetch_two_copy as transport
        from . import cpu_background_runtime as runtime
        from .cpu_background_cache import ConcurrentExpertSlotCache
        self.owner = threading.get_native_id()
        run = batch._run
        def actor(arbiter):
            return self.actor(arbiter, run)
        # The single-inflight scope sets CAPACITY=1 when entering the worker.
        if transport.CAPACITY != 1:
            raise RuntimeError('Expected the installed one-copy policy before request observation')
        before_prefetch, before_submit = transport.prefetch, transport.submit_reserved
        observed_prefetch, observed_submit = _observed_predicates(self)
        self.cpu_before, self.gc_before = _cpu_stat(), _gc_state()
        with ExitStack() as s:
            s.enter_context(patch.object(batch, '_run', actor))
            # The enclosing engine may have constructed the class for this
            # request before dispatch enters capture. Each new scheduler
            # thread still looks up _run on that class at thread start.
            if getattr(runtime.BackgroundArbiter, '_run', None) is run:
                s.enter_context(patch.object(runtime.BackgroundArbiter, '_run', actor))
            s.enter_context(patch.object(transport, 'prefetch', observed_prefetch))
            s.enter_context(patch.object(transport, 'submit_reserved', observed_submit))
            # Covers both orders: cache installed outside capture, or later during forward.
            for name, initial, obs in (('prefetch', before_prefetch, observed_prefetch),
                                       ('_submit_reserved', before_submit, observed_submit)):
                if getattr(ConcurrentExpertSlotCache, name) is initial:
                    s.enter_context(patch.object(ConcurrentExpertSlotCache, name, obs))
            callback = self.gc_callback
            gc.callbacks.append(callback)
            try:
                yield self
            finally:
                gc.callbacks.remove(callback)
                self.open_gc = sum(v is not None for v in self.gc_start)
                self.gc_after, self.cpu_after = _gc_state(), _cpu_stat()
                self.retired = True

    def resolve(self, payload):
        if not self.retired or self.actors != 1 or payload['request_id'] != self.request_id:
            raise RuntimeError('Incomplete or mismatched scheduler trace')
        origins = {c['submit_ns']: (c['origin_step'], c['origin_layer'], c['expert'])
                   for c in payload['copies'] if c['kind'] == 'prefetch'}
        intervals = self.scheduler.rows()
        for row in intervals:
            if row[3] == 0:
                row[4:7] = origins[row[8]]
            row[3], row[7] = KINDS[row[3]], DETAILS[row[7]]
            if row[8] == -1:
                row[8] = None
        return dict(schema='cpu-stall-observers-v1', clock='host perf_counter_ns, thread_time_ns deltas',
                    event_fields=FIELDS, gc_fields=GC_FIELDS, events=intervals, gc=self.collections.rows(),
                    scheduler_complete=self.scheduler.dropped == 0, scheduler_dropped=self.scheduler.dropped,
                    scheduler_thread_native_id=self.thread, model_thread_native_id=self.owner,
                    gc_complete=not (self.collections.dropped or self.bad_gc or self.open_gc),
                    gc_dropped=self.collections.dropped, gc_unpaired_stops=self.bad_gc,
                    gc_unclosed_at_exit=self.open_gc, gc_before=self.gc_before, gc_after=self.gc_after,
                    cgroup_cpu_before=self.cpu_before, cgroup_cpu_after=self.cpu_after)


def capture(ctx, request_id):
    return StallProbe(ctx, request_id).installed()
