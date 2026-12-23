"""Bounded FIFO actor for a single causal asynchronous decode predictor.

The model producer only enqueues immutable observations; it never waits for a
prediction. All predictor state, including online history, belongs to one worker
and is mutated in exactly the order that observations occurred.
"""
from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import time
from typing import Any

from .common import check_lease


class QueueOverflow(RuntimeError):
    """The trial must be invalidated instead of silently dropping work."""


@dataclass(frozen=True)
class LiveMessage:
    kind: str
    step: int
    layer: int | None = None
    branch: str | None = None
    tensor: Any = None
    z: Any = None
    stage: str | None = None
    ready: Any = None
    enqueue_ns: int = 0
    snapshot_bytes: int = 0


class AsyncPredictorActor:
    """One FIFO worker; no future token is exposed to a predictor call."""
    def __init__(self, predictor, *, max_pending_bytes=1 << 30, max_messages=32768,
                 prepare=None, lease_path=None):
        if type(max_pending_bytes) is not int or max_pending_bytes < 1 or type(max_messages) is not int or max_messages < 1:
            raise ValueError('Positive queue and snapshot limits required')
        self.predictor=predictor;self.limit=max_pending_bytes;self.max_messages=max_messages
        self.prepare=prepare or (lambda msg:None);self.lease_path=lease_path
        self.q=queue.Queue();self.lock=threading.Lock();self.pending_bytes=0;self.pending_count=0
        self.retained_bytes=0;self.first_bytes=0;self.first_sizes={}
        self.max_observed_bytes=0;self.max_observed_messages=0;self.error=None;self.closed=False
        self.results=[];self.maintenance=[];self.first={};self.worker=threading.Thread(target=self._run,name='history-predictor',daemon=True)
        self.worker.start()

    def submit(self, message):
        if not isinstance(message,LiveMessage):raise TypeError('Expected immutable live message')
        if type(message.snapshot_bytes) is not int or message.snapshot_bytes<0:raise ValueError('Invalid snapshot size')
        with self.lock:
            if self.closed:raise RuntimeError('Prediction actor is closed')
            if self.error is not None:raise RuntimeError('Prediction worker failed') from self.error
            cost=message.snapshot_bytes+512  # conservative Python message/reference overhead
            total=self.pending_bytes+self.retained_bytes+self.first_bytes+cost
            if total>self.limit or self.pending_count>=self.max_messages:
                raise QueueOverflow('Live queue limit reached; invalidate the entire timing run')
            self.pending_bytes+=cost;self.pending_count+=1
            self.max_observed_bytes=max(self.max_observed_bytes,total)
            self.max_observed_messages=max(self.max_observed_messages,self.pending_count)
            self.q.put_nowait(message)

    def _run(self):
        while True:
            msg=self.q.get()
            if msg is None:self.q.task_done();return
            start=time.perf_counter_ns()
            try:
                if self.error is None:
                    check_lease(self.lease_path);self.prepare(msg)
                    if msg.kind=='begin':self.predictor.begin_token(msg.step)
                    elif msg.kind=='reveal':
                        self.predictor.reveal(msg.branch,msg.layer,msg.tensor)
                        # Predictor retains each revealed cloned branch for its
                        # current or completed online history until trial ends.
                        with self.lock:self.retained_bytes+=msg.snapshot_bytes
                    elif msg.kind=='finish':self.predictor.finish_token()
                    elif msg.kind=='predict':
                        key=(msg.step,msg.layer)
                        preserved=self.first.get(key) if msg.stage=='corrected' else None
                        gate=getattr(self.predictor,'gate',None)
                        if hasattr(gate,'begin_measurement'):gate.begin_measurement()
                        # finish/reveal/predict all execute in original FIFO order.
                        snapshot=self.predictor.snapshot(msg.layer,msg.stage,msg.z,
                            true_m=msg.tensor if msg.stage=='corrected' else None,preserved=preserved)
                        value=self.predictor.predict(snapshot)
                        end=time.perf_counter_ns()
                        gpu_markers=gate.end_measurement() if hasattr(gate,'end_measurement') else []
                        if msg.stage=='first':
                            self.first[key]=value.get('internal')
                            if self.first[key] is not None:
                                with self.lock:
                                    self.first_sizes[key]=msg.snapshot_bytes;self.first_bytes+=msg.snapshot_bytes
                        else:
                            self.first.pop(key,None)
                            with self.lock:self.first_bytes-=self.first_sizes.pop(key,0)
                        self.results.append({'step':msg.step,'layer':msg.layer,'stage':msg.stage,
                            'enqueued_ns':msg.enqueue_ns,'worker_started_ns':start,'cpu_result_ready_ns':end,
                            'queue_wait_ns':start-msg.enqueue_ns,'gpu_markers':gpu_markers,
                            'value':{k:v for k,v in value.items() if k!='internal'}})
                    else:raise ValueError('Unknown live message kind')
                    if msg.kind!='predict':
                        self.maintenance.append({'step':msg.step,'kind':msg.kind,'branch':msg.branch,
                            'layer':msg.layer,'worker_started_ns':start,'completed_ns':time.perf_counter_ns(),
                            'queue_wait_ns':start-msg.enqueue_ns})
            except BaseException as exc:
                with self.lock:
                    if self.error is None:self.error=exc
            finally:
                with self.lock:
                    self.pending_bytes-=msg.snapshot_bytes+512;self.pending_count-=1
                    total=self.pending_bytes+self.retained_bytes+self.first_bytes
                    self.max_observed_bytes=max(self.max_observed_bytes,total)
                    if total>self.limit and self.error is None:
                        self.error=QueueOverflow('Retained online history exceeds the snapshot limit')
                self.q.task_done()

    def finish(self):
        """Drain after model timing stops; never hide a failed task."""
        with self.lock:
            if not self.closed:self.closed=True;self.q.put_nowait(None)
        self.worker.join()
        if self.error is not None:raise RuntimeError('Live asynchronous prediction failed') from self.error
        return self.results
