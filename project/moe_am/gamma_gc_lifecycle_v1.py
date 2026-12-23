"""Request-owned GC policy and bounded lifecycle checks (no CUDA at import)."""
from __future__ import annotations
from array import array
import gc
import os
import sys
import threading
import time


def rss_bytes():
    with open('/proc/self/statm') as fp:
        return int(fp.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')


class Slots:
    """A whole request exclusively owns slots until drain AND seal."""
    def __init__(self, capacity):
        self.capacity=capacity; self.used=bytearray(capacity)
        self.epoch=0; self.active=False; self.drained=False; self.sealed=False
        self.owner=threading.get_ident()
    def begin(self):
        if threading.get_ident()!=self.owner or self.active:
            raise RuntimeError('Pool still belongs to an unsealed request')
        self.epoch+=1; self.active=True; self.drained=self.sealed=False
        self.used[:]=b'\0'*self.capacity
        return self.epoch
    def claim(self, index, epoch):
        if (threading.get_ident()!=self.owner or not self.active or epoch!=self.epoch
                or not 0<=index<self.capacity or self.used[index]):
            raise RuntimeError('Duplicate, stale, foreign or out-of-bound pool slot')
        self.used[index]=1
    def finish(self, epoch, *, drained, sealed):
        if not self.active or epoch!=self.epoch or not drained or not sealed:
            raise RuntimeError('Cannot recycle before GPU/D2H/CPU/timestamps/seal')
        self.drained=self.sealed=True; self.active=False


class GCPolicy:
    """One process controller; automatic GC disabled across complete requests."""
    def __init__(self, version):
        if version not in ('A','B','C'): raise ValueError('Unknown version')
        self.version=version; self.original=None; self.count=0; self.base=None
        self.owner=threading.get_ident(); self.rows=[]; self.in_request=False
    def __enter__(self):
        self.original=(gc.isenabled(),gc.get_threshold())
        if not self.original[0]: raise RuntimeError('A must start with default enabled GC')
        if self.version!='A':
            self.collect(2,'post_warmup_initial'); gc.disable()
        return self
    def collect(self, generation, reason):
        if self.in_request or threading.get_ident()!=self.owner:
            raise RuntimeError('GC may only run in controller maintenance window')
        start=time.perf_counter_ns(); before=rss_bytes()
        n=gc.collect(generation); end=time.perf_counter_ns(); after=rss_bytes()
        row={'generation':generation,'reason':reason,'start_ns':start,'end_ns':end,
             'wall_ms':(end-start)/1e6,'collected':n,'rss_before':before,'rss_after':after}
        self.rows.append(row)
        if generation==2: self.count=0; self.base=after
        return row
    def enter_request(self):
        if self.in_request or (self.version!='A' and gc.isenabled()):
            raise RuntimeError('Invalid request GC state')
        self.in_request=True
    def exit_request(self):
        if not self.in_request: raise RuntimeError('No active request')
        self.in_request=False
    def maintain(self, *, final=False):
        if self.version=='A':
            if final: self.collect(2,'segment_end')
            return
        self.collect(0,'request_end_young'); self.count+=1
        reason=('segment_end' if final else 'eight_requests' if self.count>=8 else
                'rss_growth_128MiB' if rss_bytes()-self.base>=128<<20 else None)
        if reason: self.collect(2,reason)
    def __exit__(self,*exc):
        self.in_request=False
        enabled,threshold=self.original
        gc.set_threshold(*threshold)
        if enabled: gc.enable()
        else: gc.disable()
        if (gc.isenabled(),gc.get_threshold())!=self.original:
            raise RuntimeError('GC state restoration failed')


class GCLog:
    """Fixed numeric callback storage; trace-only bounded Gen2 stack strings."""
    width=10
    def __init__(self, *, trace=False, capacity=65536):
        self.data=array('q',[0])*(capacity*self.width); self.capacity=capacity
        self.n=0; self.request=-1; self.stage=0; self.inside=0
        self.trace=trace; self.stacks=[]; self.error=None; self.callback=self._callback
        self.stages={'outside':0}; self.stage_rows=[]
    def mark(self,name):
        if name not in self.stages: self.stages[name]=len(self.stages)
        self.stage=self.stages[name]
        if self.trace: self.stage_rows.append({'request':self.request,'stage':name,'at_ns':time.perf_counter_ns()})
    def _callback(self,phase,info):
        try:
            if self.n>=self.capacity: raise RuntimeError('GC telemetry exhausted')
            vals=(self.request,self.stage,self.inside,0 if phase=='start' else 1,
                  int(info['generation']),time.perf_counter_ns(),time.thread_time_ns(),
                  threading.get_native_id(),int(info.get('collected',0)),int(info.get('uncollectable',0)))
            off=self.n*self.width
            for i,v in enumerate(vals): self.data[off+i]=v
            self.n+=1
            if self.trace and phase=='start' and info['generation']==2:
                frames=[]; frame=sys._getframe(1)
                try:
                    for _ in range(16):
                        if frame is None: break
                        frames.append({'file':frame.f_code.co_filename,'function':frame.f_code.co_name,'line':frame.f_lineno})
                        frame=frame.f_back
                finally: del frame
                self.stacks.append({'request':self.request,'at_ns':vals[5],'stage':self.stage,'stack':frames,
                    'interpretation':'allocation trigger stack, not types of collected objects'})
        except BaseException as error:
            self.error=type(error).__name__+': '+str(error)
    def __enter__(self): gc.callbacks.append(self.callback); return self
    def __exit__(self,*args): gc.callbacks.remove(self.callback)
    def rows(self):
        columns=('request','stage','inside_request','phase','generation','wall_ns','thread_cpu_ns','tid','collected','uncollectable')
        for i in range(self.n):
            yield dict(zip(columns,self.data[i*self.width:(i+1)*self.width]))
    def validate(self, version):
        if self.error: raise RuntimeError(self.error)
        if version!='A' and any(r['inside_request'] for r in self.rows()):
            raise RuntimeError('GC happened inside protected request')
