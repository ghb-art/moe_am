"""Isolation-only observers for the existing CPU prediction timing path.

Neither component computes experts.  The external GPU-priority guard and its
lease remain mandatory for the transfer actor.  Model hooks and GPU event
boundaries are inherited from the existing single-decode observer.
"""
from __future__ import annotations

import queue
import threading
import time

from .common import BusinessBusy
from .history_live_queue import LiveMessage, QueueOverflow
from .local_single_async import SingleDecodeObserver
from .local_single_cpu_actor import CachedLease


class ObserverOnlyActor:
    """Discard each message synchronously, with no actor queue or transfer."""
    def __init__(self):
        self.closed=False
        self.messages=0

    def submit(self,msg):
        if self.closed:
            raise RuntimeError('Observer-only actor is closed')
        if not isinstance(msg,LiveMessage):
            raise TypeError('Expected immutable live message')
        self.messages+=1

    def finish(self):
        self.closed=True
        return [],{'messages_discarded':self.messages,'execution':'synchronous_discard',
                   'prediction_performed':False,'gpu_to_cpu_transfer':False}


class ObserverOnlyDecodeObserver(SingleDecodeObserver):
    """Identical hooks, shapes, checks and markers; retain no branch copies."""
    def _copy(self,tensor):
        if (not isinstance(tensor,self.torch.Tensor) or tensor.device.type!='cuda'
                or tensor.dtype!=self.torch.bfloat16
                or tuple(tensor.shape)!=(1,1,self.spec['hidden_size'])):
            raise RuntimeError('One native BF16 CUDA branch vector is required')
        value=tensor.detach()
        ready=self._marker()
        return value,ready,value.numel()*value.element_size()


class CaptureTransferActor:
    """Bounded FIFO measuring CPU snapshot readiness, with no predictions."""
    def __init__(self,stream,*,lease_path,max_pending_bytes=1 << 30,max_messages=32768,
                 targets=tuple(range(2,27)),prepare=None,transfer=None):
        if (type(max_pending_bytes) is not int or max_pending_bytes<1
                or type(max_messages) is not int or max_messages<1):
            raise ValueError('Positive snapshot and queue limits required')
        targets=tuple(sorted(targets))
        if not targets or min(targets)<2 or len(set(targets))!=len(targets):
            raise ValueError('Invalid target layers')
        self.cached_lease=CachedLease(lease_path)
        if prepare is None:
            from .history_live_hooks import cuda_actor_prepare
            prepare=lambda msg:cuda_actor_prepare(stream,msg)
        self.prepare=prepare
        self.transfer=transfer or (lambda value:value.detach().reshape(-1).to('cpu',copy=True))
        self.targets=targets
        self.limit,self.max_messages=max_pending_bytes,max_messages
        self.q,self.lock=queue.Queue(),threading.Lock()
        self.pending_bytes=self.pending_count=self.retained_bytes=0
        self.max_observed_bytes=self.max_observed_messages=0
        self.current={};self._active_step=None;self._last_step=-1;self._seen=set()
        self.error,self.closed,self.results,self.maintenance=None,False,[],[]
        self.worker=threading.Thread(target=self._run,name='capture-transfer',daemon=True)
        self.worker.start()

    def submit(self,msg):
        if not isinstance(msg,LiveMessage):
            raise TypeError('Expected immutable live message')
        if type(msg.snapshot_bytes) is not int or msg.snapshot_bytes<0:
            raise ValueError('Invalid snapshot size')
        cost=msg.snapshot_bytes+512
        with self.lock:
            if self.closed:raise RuntimeError('Capture-transfer actor is closed')
            if self.error is not None:
                if isinstance(self.error,BusinessBusy):raise self.error
                raise RuntimeError('Capture-transfer worker failed') from self.error
            total=self.pending_bytes+self.retained_bytes+cost
            if total>self.limit or self.pending_count>=self.max_messages:
                self.error=QueueOverflow('Capture-transfer queue exceeded its bound')
                raise self.error
            self.pending_bytes+=cost;self.pending_count+=1
            self.max_observed_bytes=max(self.max_observed_bytes,total)
            self.max_observed_messages=max(self.max_observed_messages,self.pending_count)
            self.q.put_nowait(msg)

    def _handle(self,msg,start):
        self.cached_lease.check()
        self.prepare(msg)
        if msg.kind in ('predict','finish'):
            self.cached_lease.check()
        if msg.kind=='begin':
            if self._active_step is not None or msg.step!=self._last_step+1 or self.current:
                raise ValueError('Begin is not the next completed-token boundary')
            self._active_step=msg.step;self._seen=set()
        elif msg.kind=='reveal':
            if msg.step!=self._active_step or msg.branch not in ('a','ffn') or type(msg.layer) is not int:
                raise ValueError('Invalid branch or cross-token reveal')
            key=(msg.branch,msg.layer)
            if key in self.current or msg.tensor is None:
                raise ValueError('Duplicate or absent branch')
            copied=self.transfer(msg.tensor)
            self.current[key]=copied
            with self.lock:self.retained_bytes+=msg.snapshot_bytes
        elif msg.kind=='predict':
            if (msg.step!=self._active_step or msg.stage!='first' or msg.layer not in self.targets
                    or msg.layer in self._seen or msg.z is None
                    or ('a',msg.layer-1) not in self.current or ('ffn',msg.layer-2) not in self.current):
                raise ValueError('Invalid or noncausal snapshot trigger')
            self._seen.add(msg.layer)
            copied=self.transfer(msg.z)
            ready=time.perf_counter_ns()
            del copied
            self.results.append({'step':msg.step,'layer':msg.layer,
                'enqueued_ns':msg.enqueue_ns,'worker_started_ns':start,
                'queue_wait_ns':start-msg.enqueue_ns,'cpu_result_ready_ns':ready,
                'cpu_snapshot_ready_ns':ready,'processing_ns':ready-start,
                'kind':'snapshot_ready','prediction_performed':False})
        elif msg.kind=='finish':
            if msg.step!=self._active_step or self._seen!=set(self.targets):
                raise ValueError('Cannot finish an incomplete token')
            # The original observer captures a1..a26 and ffn0..ffn25 for
            # this full target range; future token data is never committed.
            expected={('a',i) for i in range(1,max(self.targets)+1)} | {
                     ('ffn',i) for i in range(max(self.targets))}
            if set(self.current)!=expected:
                raise ValueError('Cannot finish with missing or extra branches')
            self.current.clear()
            with self.lock:self.retained_bytes=0
            self._last_step=msg.step;self._active_step=None;self._seen=set()
        else:
            raise ValueError('Unknown capture-transfer message kind')
        if msg.kind!='predict':
            self.maintenance.append({'step':msg.step,'kind':msg.kind,'branch':msg.branch,
                'layer':msg.layer,'worker_started_ns':start,'completed_ns':time.perf_counter_ns(),
                'queue_wait_ns':start-msg.enqueue_ns})

    def _run(self):
        while True:
            msg=self.q.get()
            if msg is None:
                with self.lock:
                    if self.error is None and self._active_step is not None:
                        self.error=RuntimeError('Cannot close an incomplete token')
                self.q.task_done();return
            start=time.perf_counter_ns()
            try:
                if self.error is not None:continue
                self._handle(msg,start)
            except BaseException as exc:
                with self.lock:
                    if self.error is None:self.error=exc
            finally:
                with self.lock:
                    self.pending_bytes-=msg.snapshot_bytes+512;self.pending_count-=1
                    total=self.pending_bytes+self.retained_bytes
                    self.max_observed_bytes=max(self.max_observed_bytes,total)
                    if total>self.limit and self.error is None:
                        self.error=QueueOverflow('CPU snapshot storage exceeded its bound')
                self.q.task_done()

    def finish(self):
        started=time.perf_counter_ns()
        with self.lock:
            if not self.closed:
                self.closed=True;self.q.put_nowait(None)
        self.worker.join()
        end=time.perf_counter_ns()
        if self.error is not None:
            # Fail closed without retaining an incomplete token's CPU tensors.
            self.current.clear()
            self.retained_bytes=0
            if isinstance(self.error,BusinessBusy):raise self.error
            raise RuntimeError('Capture-transfer actor failed') from self.error
        return self.results,{'drain_wait_ns':end-started,'finish_end_ns':end,
            'max_pending_and_retained_bytes':self.max_observed_bytes,
            'max_messages':self.max_observed_messages,'retained_snapshot_bytes':self.retained_bytes,
            'lease_cache':dict(self.cached_lease.stats),'external_guard_required':True,
            'prediction_performed':False,'cpu_snapshot_scope':'current token only'}
