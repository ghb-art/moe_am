"""Fixed-method process GC policy with an explicit continuous boundary.

Use one fresh worker per method/policy. Enter after equal initialization and
warmup; the common fullGC is setup. Call begin_segment before the first input
and end_segment AFTER the final drained request, while model/history/slots
remain resident. The caller owns those device/lifetime guarantees. No old
runner timer, GPU code, background thread or implicit teardown is used here.

Deferred mode keeps automatic GC off across the whole worker segment. Each
request gets collect(0), except the eighth request or >=128MiB RSS growth gets
collect(2) directly (it includes young generations). Segment tail ALWAYS runs
a real collect(2), even after a just-completed full collection. It is charged
once and is never counted as another request.
"""
from contextlib import contextmanager
import gc
import os
import threading
import time

from .prefetch_stable_gc import _controller_lock


def rss_bytes():
    with open('/proc/self/statm') as stream:
        return int(stream.read().split()[1])*os.sysconf('SC_PAGE_SIZE')


class PeriodicGC:
    def __init__(self,method,*,mode,max_requests=15,max_events=32,
                 gc_module=gc,clock=time.perf_counter_ns,rss=rss_bytes):
        if not isinstance(method,str) or not method or mode not in ('default','deferred'):
            raise ValueError('One fixed method and default/deferred policy are required')
        if (type(max_requests) is not int or not 1<=max_requests<=30
                or type(max_events) is not int or not max_requests+2<=max_events<=32):
            raise ValueError('Request/maintenance capacity must fit the fixed32-event bound')
        self.method,self.mode=method,mode;self.max_requests=max_requests
        self.gc,self.clock,self.rss=gc_module,clock,rss
        self._events=[None]*max_events;self.event_count=0
        self.original=None;self.owner=None;self.active=self.used=self.failed=self.in_request=False
        self.entered_ns=self.exited_ns=self.segment_started_ns=self.segment_ended_ns=None
        self.requests=self.since_full=0;self.rss_baseline=None
        self.current_request_id=None;self.last_timing=None;self.request_wall_ns_sum=0
        self.initial_event=self.tail_event=None;self.restored=False

    def _owner(self):
        if not self.active or threading.get_ident()!=self.owner:
            raise RuntimeError('GC maintenance belongs to one active model-owner controller')

    def _rss(self):
        value=self.rss()
        if type(value) is not int or value<0:raise RuntimeError('RSS must be a nonnegative byte count')
        return value

    def _check_policy(self):
        expected=False if self.mode=='deferred' else self.original[0]
        if self.gc.isenabled()!=expected or self.gc.get_threshold()!=self.original[1]:
            raise RuntimeError('The fixed worker GC policy changed unexpectedly')

    def _collect(self,generation,reason):
        self._owner()
        if self.in_request:raise RuntimeError('Collection requires the caller-owned drained maintenance window')
        if self.event_count>=len(self._events):raise RuntimeError('Bounded maintenance log is full')
        started=self.clock();before=self._rss();gc_started=self.clock()
        collected=self.gc.collect(generation);gc_ended=self.clock();after=self._rss();ended=self.clock()
        event=dict(generation=generation,reason=reason,request_number=self.requests,
            request_id=self.current_request_id,started_ns=started,completed_ns=ended,
            wall_ns=ended-started,gc_wall_ns=gc_ended-gc_started,collected=collected,
            rss_before=before,rss_after=after)
        self._events[self.event_count]=event;self.event_count+=1
        if generation==2:self.since_full=0;self.rss_baseline=after
        return event

    def _restore(self):
        enabled,threshold=self.original
        self.gc.set_threshold(*threshold)
        if enabled:self.gc.enable()
        else:self.gc.disable()
        self.restored=(self.gc.isenabled(),self.gc.get_threshold())==self.original
        if not self.restored:raise RuntimeError('Original GC enabled/threshold state was not restored')

    def __enter__(self):
        if self.used or not _controller_lock.acquire(blocking=False):
            raise RuntimeError('Only one single-use controller may own interpreter GC')
        self.used=self.active=True;self.owner=threading.get_ident()
        try:
            self.original=(self.gc.isenabled(),self.gc.get_threshold());self.entered_ns=self.clock()
            if self.mode=='default' and not self.original[0]:
                raise RuntimeError('The default baseline requires original automatic GC enabled')
            self.initial_event=self._collect(2,'common_post_warmup_initial')
            if self.mode=='deferred':self.gc.disable()
            return self
        except BaseException:
            try:
                if self.original is not None:self._restore()
            finally:self.active=False;_controller_lock.release()
            raise

    def begin_segment(self):
        self._owner();self._check_policy()
        if self.failed or self.segment_started_ns is not None:raise RuntimeError('Continuous segment is single-use')
        self.segment_started_ns=self.clock()

    @contextmanager
    def request_scope(self,request_id):
        self._owner();self._check_policy()
        if (self.failed or self.in_request or self.segment_started_ns is None or self.segment_ended_ns is not None
                or self.requests>=self.max_requests or not isinstance(request_id,str) or not request_id):
            raise RuntimeError('Invalid, nested, excess or out-of-segment request')
        started=self.clock();timing={};self.last_timing=None
        self.current_request_id=request_id;self.in_request=True
        try:
            yield timing
            body_end=self.clock();self._check_policy();self.in_request=False
            self.requests+=1;current_rss=self._rss();maintenance=None
            if self.mode=='deferred':
                self.since_full+=1
                if self.since_full>=8:reason='eight_requests';generation=2
                elif current_rss-self.rss_baseline>=128<<20:reason='rss_growth_128MiB';generation=2
                else:reason='request_end_young';generation=0
                maintenance=self._collect(generation,reason)
            self._check_policy();ended=self.clock();self.request_wall_ns_sum+=ended-started
            timing.update(method=self.method,mode=self.mode,request_id=request_id,request_number=self.requests,
                service_wall_ns=ended-started,callback_wall_ns=body_end-started,rss_after_request=current_rss,
                maintenance=maintenance,boundary='Scope entry through caller-owned drain/cleanup and actual per-request maintenance')
            self.last_timing=timing
        except BaseException:self.failed=True;raise
        finally:self.in_request=False;self.current_request_id=None

    def end_segment(self):
        """Always settle a real fullGC before the external model teardown."""
        self._owner();self._check_policy()
        if self.failed or self.in_request or self.segment_started_ns is None or self.segment_ended_ns is not None:
            raise RuntimeError('Cannot settle an incomplete or already-ended continuous segment')
        try:
            self.tail_event=self._collect(2,'segment_tail')
            self._check_policy();self.segment_ended_ns=self.clock()
        except BaseException:self.failed=True;raise

    def __exit__(self,kind,error,tb):
        self._owner();missing_end=(kind is None and self.segment_started_ns is not None and self.segment_ended_ns is None)
        try:self._restore()
        finally:
            try:self.exited_ns=self.clock()
            finally:self.active=False;_controller_lock.release()
        if missing_end:
            self.failed=True
            raise RuntimeError('Explicit end_segment is required while model/history/slots remain resident')
        return False

    def summary(self):
        events=tuple(self._events[:self.event_count])
        return dict(method=self.method,mode=self.mode,requests=self.requests,failed=self.failed,
            segment_complete=self.segment_ended_ns is not None,
            continuous_wall_ns=None if self.segment_ended_ns is None else self.segment_ended_ns-self.segment_started_ns,
            controller_wall_ns=None if self.exited_ns is None else self.exited_ns-self.entered_ns,
            request_wall_ns_sum=self.request_wall_ns_sum,initial_event=self.initial_event,tail_event=self.tail_event,
            maintenance_events=events,maintenance_capacity=len(self._events),
            segment_explicit_gc_wall_ns=sum(r['gc_wall_ns'] for r in events if r is not self.initial_event),
            automatic_gc_events_measured=False,automatic_gc_wall_ns=None,
            original_gc_enabled=None if self.original is None else self.original[0],
            original_threshold=None if self.original is None else self.original[1],gc_state_restored=self.restored,
            scope='External explicit begin/end continuous boundary, including actual inter-request work and tail fullGC; caller keeps model/history/slots resident. Not automatically pure decode.',
            request_sum_warning='Request scope sum excludes inter-request work and segment-tail collection; never substitute it for continuous wall')
