"""Bounded FIFO protocol for a future live ahead-distance adapter.

This module provides no model hooks or CUDA operations. Callers must snapshot
real branch inputs into request-owned slots, arrange GPU stream dependencies,
and retain all slots until the worker and consumer have finished. A capacity
or lifecycle violation invalidates the request instead of blocking or dropping
an individual prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import time


@dataclass(frozen=True)
class Prediction:
    request_id: str
    step: int
    target: int
    source: int
    cutoff: int
    payload: object
    submitted_ns: int


@dataclass(frozen=True)
class Commit:
    request_id: str
    step: int
    payload: object


class BoundedAheadQueue:
    """One worker; caller remains nonblocking and the FIFO freezes causality."""
    def __init__(self, request_id, targets, distance, predict, commit, *, capacity=2048):
        if (not isinstance(request_id,str) or not request_id or distance not in (1,2,3)
                or not targets or len(set(targets))!=len(targets)
                or any(not 1<=l-distance<l<=26 for l in targets)
                or type(capacity) is not int or capacity<1):
            raise ValueError('Invalid bounded request queue')
        self.request_id=request_id; self.targets=frozenset(targets); self.distance=distance
        self.predict=predict; self.commit_callback=commit; self._queue=queue.Queue(maxsize=capacity)
        self.step=0; self.seen=set(); self.closed=False; self.error=None
        self.submitted=0;self.completed=0;self.queue_peak=0;self.times=[]
        self.worker=threading.Thread(target=self._run,daemon=True,name='ahead-prediction-worker')
        self.worker.start()

    def _offer(self,item):
        if self.closed or self.error is not None:
            raise RuntimeError('Request queue is closed or failed')
        try:self._queue.put_nowait(item)
        except queue.Full as exc:
            self.error=RuntimeError('Prediction queue capacity exhausted; trial invalid')
            raise self.error from exc
        self.queue_peak=max(self.queue_peak,self._queue.qsize())

    def submit(self,step,target,payload):
        if step!=self.step or target not in self.targets or target in self.seen:
            raise ValueError('Duplicate target or wrong decode step')
        item=Prediction(self.request_id,step,target,target-self.distance,step-1,payload,time.perf_counter_ns())
        self._offer(item);self.seen.add(target);self.submitted+=1

    def publish(self,step,payload):
        if step!=self.step or self.seen!=self.targets:
            raise ValueError('A token cannot publish before all targets are submitted')
        self._offer(Commit(self.request_id,step,payload));self.step+=1;self.seen=set()

    def _run(self):
        committed=-1
        try:
            while True:
                item=self._queue.get()
                try:
                    if item is None:return
                    if isinstance(item,Commit):
                        if item.step!=committed+1:raise RuntimeError('Non-consecutive commit')
                        self.commit_callback(item);committed=item.step
                    else:
                        if item.cutoff!=item.step-1 or committed!=item.cutoff:
                            raise RuntimeError('Prediction observed wrong history cutoff')
                        started=time.perf_counter_ns();self.predict(item);ready=time.perf_counter_ns()
                        self.times.append((item.step,item.target,item.submitted_ns,started,ready))
                        self.completed+=1
                finally:self._queue.task_done()
        except BaseException as exc:
            self.error=exc

    def drain(self, *, timeout=30):
        """Call only at request end; the sentinel must not wait for free space."""
        if self.seen:raise RuntimeError('Incomplete token; request invalid')
        self._offer(None);self.closed=True;self.worker.join(timeout)
        if self.worker.is_alive():raise TimeoutError('Worker did not drain; no reuse allowed')
        if self.error is not None:raise RuntimeError('Prediction worker failed') from self.error
        if self.completed!=self.submitted:raise RuntimeError('Missing results; request invalid')
        return {'submitted':self.submitted,'completed':self.completed,'queue_peak':self.queue_peak}
