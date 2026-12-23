"""Per-method GC windows with an untouched default-GC request baseline.

Create one controller after initialization and warmup, for the whole mixed
method segment. The single initial full collection is setup, not a repeated
request fee. A default request retains the captured GC flag and thresholds;
a managed request disables automatic GC through caller-owned drain/cleanup,
then includes one full collection and state restoration in service time.

This module verifies no device drain. Its caller must place request_scope
outside the existing CPU/GPU/D2H/H2D cleanup contexts. Methods in one worker
share the interpreter: a managed request's collection can benefit the next
default request. This is a conservative shared-process baseline, not an
independent-interpreter comparison. No formal GC callback is installed.
"""
import threading
from contextlib import contextmanager
from types import MappingProxyType

from .prefetch_stable_gc import RequestGC as _BaseRequestGC, _controller_lock


class RequestGC(_BaseRequestGC):
    def __init__(self,*,method_modes,**kwargs):
        # Accept the old runtime's managed/trace arguments for drop-in use;
        # the explicit method mapping alone controls each request's policy.
        modes=dict(method_modes)
        if not modes or any(not isinstance(k,str) or not k or type(v) is not bool
                            for k,v in modes.items()):
            raise ValueError('Expected explicit method names mapped to boolean GC modes')
        super().__init__(**kwargs)
        self.method_modes=MappingProxyType(modes)

    def _restore_policy(self):
        enabled,threshold=self.original
        if self.gc.get_threshold()!=threshold:self.gc.set_threshold(*threshold)
        if self.gc.isenabled()!=enabled:
            if enabled:self.gc.enable()
            else:self.gc.disable()
        if (self.gc.isenabled(),self.gc.get_threshold())!=self.original:
            raise RuntimeError('Original request GC policy could not be restored')

    def __enter__(self):
        if self.used or not _controller_lock.acquire(blocking=False):
            raise RuntimeError('Only one single-use GC controller may own the interpreter')
        self.used=self.active=True;self.owner=threading.get_ident()
        try:
            self.original=(self.gc.isenabled(),self.gc.get_threshold())
            self.started_ns=self.clock()
            if self.trace:
                self._callback=self._on_gc;self.gc.callbacks.append(self._callback)
            self.initial=self._collect('common_post_warmup_initial_full_gc')
            self._restore_policy()
            self.phase='between_requests';self.segment_started_ns=self.clock()
            return self
        except BaseException:
            try:
                if self.original is not None:self._restore()
            finally:self.active=False;_controller_lock.release()
            raise

    @contextmanager
    def request_scope(self,*,method,request_id=None):
        """Yield a dict filled only after drain, own maintenance and restore."""
        self._owner()
        if self.failed or self.in_request:
            raise RuntimeError('Request is nested or follows a failed request')
        if method not in self.method_modes:raise ValueError('No GC policy for method '+str(method))
        if (self.gc.isenabled(),self.gc.get_threshold())!=self.original:
            raise RuntimeError('GC state changed outside the request scope')
        started=self.clock();managed=self.method_modes[method]
        timing={};self.last_timing=None
        self.method,self.request_id=method,request_id;self.phase='request';self.in_request=True
        try:
            if managed:self.gc.disable()
            yield timing
            body_end=self.clock()
            if self.gc.isenabled()!=(False if managed else self.original[0]) or self.gc.get_threshold()!=self.original[1]:
                raise RuntimeError('Request changed the process GC policy')
            self.in_request=False
            maintenance=self._collect('request_full_gc') if managed else None
            self._restore_policy()
            ended=self.clock();wall=ended-started
            self.requests+=1;self.service_wall_ns+=wall
            if maintenance:self.maintenance_wall_ns+=maintenance['wall_ns']
            timing.update(method=method,request_id=request_id,managed=managed,
                service_wall_ms=wall/1e6,callback_wall_ms=(body_end-started)/1e6,
                maintenance_wall_ms=0.0 if maintenance is None else maintenance['wall_ns']/1e6,
                maintenance=maintenance,diagnostic_trace=self.trace,
                boundary='Request scope entry through caller-owned drain/cleanup, own GC if managed, and policy restoration')
            self.last_timing=timing
        except BaseException:
            self.failed=True
            raise
        finally:
            try:
                if self.failed:self._restore_policy()
            finally:
                self.in_request=False;self.method=self.request_id=None;self.phase='between_requests'

    def __exit__(self,kind,error,tb):
        self._owner();self.phase='restore'
        try:self._restore()
        finally:
            try:self.ended_ns=self.clock()
            finally:self.active=False;_controller_lock.release()
        return False

    def summary(self):
        value=super().summary()
        value.update(managed=None,managed_by_method=dict(self.method_modes),
            policy='Per-method request GC; one common initial full GC; no forced tail GC',
            comparison_scope='Mixed methods share one interpreter; managed collection can benefit a following default request. This is not an independent-interpreter baseline.',
            interpretation='Each service wall includes its own GC when managed and GC-state restoration; default requests have no forced collection. Continuous wall also includes actual inter-request work.')
        return value
