"""Small process-owned GC windows around already drained request callbacks.

Enter after model/history initialization and warmup. Both LRU and prefetch
must use the same policy. A successful callback must return only after its
CPU prediction worker, GPU/D2H/H2D work and request references are drained by
the existing runtime. This module does not perform or pretend to verify that
drain and imports no model/CUDA code.

Managed mode performs one full collection initially, disables automatic GC,
then collects generation2 after *every* request (which also collects younger
generations). The request's maintenance is inside service_wall_ms. A final
collection is inside continuous_wall_ms. Measure the outer run_request call
as well when its actual return is the published service boundary.

managed=False, trace=True is a separate default-GC diagnostic. Optional Gen2
trigger stacks contain strings/line numbers only; never enable that trace in
formal performance measurements. No heap traversal or background GC thread.
"""
import gc
import sys
import threading
import time
from contextlib import contextmanager


_controller_lock=threading.Lock()


class RequestGC:
    def __init__(self,*,managed=True,trace=False,capture_stacks=False,
                 trace_capacity=2048,gc_module=None,clock=time.perf_counter_ns):
        if any(type(v) is not bool for v in (managed,trace,capture_stacks)):
            raise ValueError('GC mode flags must be explicit booleans')
        if capture_stacks and not trace:
            raise ValueError('Stacks are allowed only in an independent trace')
        if type(trace_capacity) is not int or trace_capacity<=0:
            raise ValueError('Trace capacity must be positive')
        self.gc=gc if gc_module is None else gc_module
        self.clock,self.managed,self.trace=clock,managed,trace
        self.capture_stacks,self.trace_capacity=capture_stacks,trace_capacity
        self.owner=None;self.active=self.used=self.failed=self.in_request=False
        self.original=None;self._callback=None;self.phase='not_started'
        self.method=self.request_id=None
        self.trace_events=[];self._trace_pending={};self.trace_dropped=0;self.trace_error=None
        self.initial=self.tail=None;self.requests=0
        self.last_timing=None
        self.service_wall_ns=self.maintenance_wall_ns=0
        self.started_ns=self.segment_started_ns=self.ended_ns=None
        self.restored=False

    def _owner(self):
        if not self.active or threading.get_ident()!=self.owner:
            raise RuntimeError('GC windows belong to one active model controller')

    def mark(self,phase):
        """Optional coarse phase label for independent trace hooks only."""
        self._owner()
        if not isinstance(phase,str) or not phase:
            raise ValueError('Expected a phase name')
        self.phase=phase

    def _on_gc(self,event,info):
        try:
            generation=int(info['generation']);stamp=self.clock()
            if event=='start':
                row=dict(generation=generation,started_ns=stamp,phase=self.phase,
                         method=self.method,request_id=self.request_id)
                if self.capture_stacks and generation==2:
                    frames=[];frame=sys._getframe(1)
                    try:
                        for _ in range(8):
                            if frame is None:break
                            frames.append(dict(file=frame.f_code.co_filename,
                                function=frame.f_code.co_name,line=frame.f_lineno))
                            frame=frame.f_back
                    finally:del frame
                    row['trigger_stack']=frames
                self._trace_pending[generation]=row
            elif event=='stop':
                row=self._trace_pending.pop(generation,None)
                if row is None:
                    self.trace_error='GC stop without a matching start'
                    row=dict(generation=generation,started_ns=None,phase=self.phase,
                             method=self.method,request_id=self.request_id)
                row.update(completed_ns=stamp,
                    wall_ns=None if row['started_ns'] is None else stamp-row['started_ns'],
                    collected=int(info.get('collected',0)),uncollectable=int(info.get('uncollectable',0)))
                if len(self.trace_events)<self.trace_capacity:self.trace_events.append(row)
                else:self.trace_dropped+=1
        except BaseException as error:
            # Python ignores exceptions raised by gc.callbacks. Preserve an
            # explicit incomplete-trace flag instead of silently losing it.
            self.trace_error=type(error).__name__+': '+str(error)

    def _collect(self,reason):
        if self.in_request:
            raise RuntimeError('Explicit collection cannot run inside the model callback')
        self.phase=reason;started=self.clock();collected=self.gc.collect(2);ended=self.clock()
        return dict(generation=2,reason=reason,started_ns=started,completed_ns=ended,
                    wall_ns=ended-started,collected=collected)

    def _restore(self):
        if self._callback is not None:
            if self._callback in self.gc.callbacks:self.gc.callbacks.remove(self._callback)
            self._callback=None  # Break the controller -> bound-method -> controller cycle.
        if self._trace_pending:
            self.trace_error='GC start without a matching stop at controller exit'
        self._trace_pending.clear()
        enabled,threshold=self.original
        self.gc.set_threshold(*threshold)
        if enabled:self.gc.enable()
        else:self.gc.disable()
        self.restored=(self.gc.isenabled(),self.gc.get_threshold())==self.original
        if not self.restored:raise RuntimeError('Original GC state could not be restored')

    def __enter__(self):
        if self.used or not _controller_lock.acquire(blocking=False):
            raise RuntimeError('Only one single-use GC controller may own the interpreter')
        self.used=self.active=True;self.owner=threading.get_ident()
        try:
            self.original=(self.gc.isenabled(),self.gc.get_threshold())
            self.started_ns=self.clock()
            if self.trace:
                self._callback=self._on_gc;self.gc.callbacks.append(self._callback)
            if self.managed:
                self.initial=self._collect('post_warmup_initial_full_gc');self.gc.disable()
            self.phase='between_requests';self.segment_started_ns=self.clock()
            return self
        except BaseException:
            try:
                if self.original is not None:self._restore()
            finally:self.active=False;_controller_lock.release()
            raise

    @contextmanager
    def request_scope(self,*,method,request_id=None):
        """Fill a timing dict after the caller's drained request exits.

        Enter outside the request's existing runtime contexts so their exits
        drain and clean up before this scope collects. Drain correctness is
        supplied by the caller, not verified here. On error no maintenance
        collection over potentially undrained state; the caller must discard
        the failed worker and the context restores the original GC state.
        """
        started=self.clock();self._owner()
        if self.failed or self.in_request:
            raise RuntimeError('Request is nested or follows a failed request')
        if self.managed and self.gc.isenabled():
            raise RuntimeError('Automatic GC was enabled inside the managed segment')
        timing={};self.last_timing=None
        self.method,self.request_id=method,request_id;self.phase='request';self.in_request=True
        try:
            yield timing
            body_end=self.clock()
            if self.managed and self.gc.isenabled():
                raise RuntimeError('Request callback changed the process GC policy')
            self.in_request=False
            maintenance=self._collect('request_full_gc') if self.managed else None
            self.requests+=1
            ended=self.clock();wall=ended-started
            self.service_wall_ns+=wall
            if maintenance:self.maintenance_wall_ns+=maintenance['wall_ns']
            timing.update(method=method,request_id=request_id,managed=self.managed,
                service_wall_ms=wall/1e6,callback_wall_ms=(body_end-started)/1e6,
                maintenance_wall_ms=0.0 if maintenance is None else maintenance['wall_ns']/1e6,
                maintenance=maintenance,diagnostic_trace=self.trace,
                boundary='Request scope entry until caller-owned drain/cleanup and full GC have completed')
            self.last_timing=timing
        except BaseException:
            self.failed=True
            raise
        finally:
            self.in_request=False;self.method=self.request_id=None;self.phase='between_requests'

    def run_request(self,callback,*,method,request_id=None):
        """Return (result, timing) using the same drained request scope."""
        if not callable(callback):raise RuntimeError('Request callback is missing')
        with self.request_scope(method=method,request_id=request_id) as timing:
            result=callback()
        return result,timing

    def __exit__(self,kind,error,tb):
        self._owner()
        try:
            # Each request already has its own full GC. Final cleanup is
            # separately visible and remains inside the continuous segment.
            if self.managed and kind is None and not self.failed:
                self.tail=self._collect('segment_tail_full_gc')
        finally:
            self.phase='restore'
            try:self._restore()
            finally:
                try:self.ended_ns=self.clock()
                finally:self.active=False;_controller_lock.release()
        return False

    def summary(self):
        return dict(managed=self.managed,diagnostic_only=self.trace,requests=self.requests,
            request_service_wall_ms_sum=self.service_wall_ns/1e6,
            request_maintenance_wall_ms_sum=self.maintenance_wall_ns/1e6,
            initial_maintenance=self.initial,tail_maintenance=self.tail,
            continuous_wall_ms=None if self.ended_ns is None else (self.ended_ns-self.segment_started_ns)/1e6,
            controller_total_wall_ms=None if self.ended_ns is None else (self.ended_ns-self.started_ns)/1e6,
            original_gc_enabled=None if self.original is None else self.original[0],
            original_threshold=None if self.original is None else self.original[1],gc_state_restored=self.restored,
            trace_events=list(self.trace_events),trace_dropped=self.trace_dropped,
            trace_error=self.trace_error,trace_complete=self.trace_dropped==0 and self.trace_error is None,
            trace_stack_scope='Gen2 allocation trigger stack, not types of collected objects' if self.capture_stacks else None,
            interpretation='Continuous wall includes between-request work and final GC; request walls include their own full GC. Do not replace it with the sum of request walls.')
