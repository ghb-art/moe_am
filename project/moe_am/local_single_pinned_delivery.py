"""Bounded asynchronous CPU delivery of already-computed Top-6 IDs.

This independent prototype retains the packet actor's FIFO and native model
semantics.  A fixed pinned host pool and one delivery thread decouple D2H ID
readiness from subsequent GPU submissions.  It is not installed in the frozen
worker; a real guarded validation must prove results, timing and resource use.
"""
from __future__ import annotations

import functools
import queue
import threading
import time

from .common import BusinessBusy,check_lease
from .history_live_queue import QueueOverflow
from .local_single_packet import PacketActor,PacketObserver,prepare_packet

EXPERIMENT_ID='pinned-id-delivery-v1'


def _host_pinned_stats(torch):
    """Use installed runtime telemetry when available; never infer actual pages."""
    memory=getattr(torch.cuda,'memory',None)
    fn=getattr(memory,'host_memory_stats',None) if memory is not None else None
    if fn is None:fn=getattr(torch.cuda,'host_memory_stats',None)
    if not callable(fn):return {'available':False,'reason':'installed runtime exposes no host allocator statistics'}
    try:
        values=fn()
        return {'available':True,'values':{str(k):v for k,v in values.items()
                if isinstance(v,(int,float)) and not isinstance(v,bool)}}
    except (RuntimeError,NotImplementedError,AttributeError,TypeError,ValueError) as exc:
        return {'available':False,'reason':type(exc).__name__+': '+str(exc)}


class PinnedIdDelivery:
    """Fixed pinned slots, one FIFO delivery thread, no discarded prediction."""
    def __init__(self,stream,*,capacity=64,top_k=6,torch_module=None,event_factory=None):
        if type(capacity) is not int or not 1<=capacity<=4096 or top_k!=6:
            raise ValueError('Expected bounded fixed-capacity Top-6 delivery')
        if torch_module is None:
            import torch as torch_module
        self.torch,self.stream,self.capacity,self.top_k=torch_module,stream,capacity,top_k
        self.host_allocator_before=_host_pinned_stats(torch_module)
        self.slots=torch_module.empty((capacity,top_k),dtype=torch_module.int64,
                                      device='cpu',pin_memory=True)
        if not self.slots.is_pinned():
            raise RuntimeError('CPU ID pool is not actually pinned')
        self.host_allocator_after_allocation=_host_pinned_stats(torch_module)
        self.event_factory=event_factory or (lambda:torch_module.cuda.Event(enable_timing=False))
        self.free,self.jobs=queue.Queue(maxsize=capacity),queue.Queue(maxsize=capacity)
        for index in range(capacity):self.free.put_nowait(index)
        self.lock=threading.Lock();self.closed=False;self.error=None
        self.submitted=self.completed=self.inflight=self.peak_inflight=0
        self.results=[]
        self.worker=threading.Thread(target=self._run,name='pinned-id-delivery',daemon=True)
        self.worker.start()

    def submit(self,ids,metadata,*,audit=None):
        if (getattr(ids,'dtype',None)!=self.torch.int64 or getattr(ids,'numel',lambda:None)()!=self.top_k
                or getattr(getattr(ids,'device',None),'type',None)!='cuda'
                or ids.device!=getattr(self.stream,'device',None)):
            raise ValueError('Expected six int64 CUDA expert IDs')
        with self.lock:
            if self.closed:raise RuntimeError('Pinned delivery is closed')
            if self.error is not None:raise RuntimeError('Pinned delivery worker failed') from self.error
            try:index=self.free.get_nowait()
            except queue.Empty as exc:
                raise QueueOverflow('Pinned ID pool exhausted; invalidate the whole request') from exc
            try:
                event=self.event_factory()
                # Copy and marker use the same already-ordered prediction
                # stream; no other GPU work or tensor replica is introduced.
                with self.torch.cuda.stream(self.stream):
                    self.slots[index].copy_(ids.reshape(-1),non_blocking=True)
                    event.record(self.stream)
                self.jobs.put_nowait((index,event,dict(metadata),audit))
            except BaseException:
                # If submission fails after enqueueing DMA, do not recycle a
                # pinned slot before its stream can no longer write to it.
                try:self.stream.synchronize()
                finally:self.free.put_nowait(index)
                raise
            self.submitted+=1;self.inflight+=1
            self.peak_inflight=max(self.peak_inflight,self.inflight)

    def _run(self):
        while True:
            item=self.jobs.get()
            if item is None:
                self.jobs.task_done();return
            index,event,metadata,audit=item
            synchronized=False
            try:
                event.synchronize()
                synchronized=True
                ids=self.slots[index].tolist()
                ready=time.perf_counter_ns()
                if len(ids)!=self.top_k or not all(type(x) is int for x in ids):
                    raise ValueError('Pinned CPU consumer did not receive six integer IDs')
                row=dict(metadata,ids=ids,cpu_result_ready_ns=ready)
                if audit is not None:
                    # Diagnostic-only callback receives already CPU-ready IDs.
                    # Any extra synchronizations here are excluded from the
                    # saved ready timestamp and forbidden in formal timing.
                    details=audit(ids)
                    if details is not None:
                        if not isinstance(details,dict) or set(details)-{'candidate','fallback_reason'}:
                            raise ValueError('Diagnostic callback returned unsupported metadata')
                        row.update(details)
                with self.lock:self.results.append(row);self.completed+=1
            except BaseException as exc:
                with self.lock:
                    if self.error is None:self.error=exc
            finally:
                with self.lock:self.inflight-=1
                if synchronized:self.free.put_nowait(index)
                self.jobs.task_done()

    def finish(self):
        started=time.perf_counter_ns()
        with self.lock:
            if not self.closed:self.closed=True;need_stop=True
            else:need_stop=False
        # Do not hold self.lock while waiting for a queue slot: the consumer
        # needs that lock to complete and recycle its pinned buffer.
        if need_stop:self.jobs.put(None)
        self.worker.join()
        end=time.perf_counter_ns()
        if self.error is not None:raise RuntimeError('Pinned ID delivery failed') from self.error
        if self.completed!=self.submitted or self.inflight!=0:
            raise RuntimeError('Pinned ID delivery lost an event')
        return self.results,{'drain_wait_ns':end-started,'finish_end_ns':end,
            'experiment_id':EXPERIMENT_ID,
            'capacity':self.capacity,'top_k':self.top_k,'slots_peak_inflight':self.peak_inflight,
            'submitted':self.submitted,'completed':self.completed,
            'pinned_storage_bytes':self.slots.numel()*self.slots.element_size(),
            'pinned_storage_note':'logical tensor bytes; allocator page overhead must be measured externally',
            'host_allocator_before':self.host_allocator_before,
            'host_allocator_after_allocation':self.host_allocator_after_allocation,
            'host_allocator_after_drain':_host_pinned_stats(self.torch),
            'consumer':'CPU list after per-event synchronization',
            'overflow_policy':'invalidate request; never drop work'}


class PinnedPacketActor(PacketActor):
    """Original packet FIFO, with a bounded asynchronous CPU ID consumer."""
    def __init__(self,predictor,*,delivery,prepare=None,lease_path=None,
                 max_pending_bytes=1 << 30,max_messages=32768):
        self.delivery=delivery
        super().__init__(predictor,prepare=prepare,lease_path=lease_path,
                         max_pending_bytes=max_pending_bytes,max_messages=max_messages)

    def _run(self):
        while True:
            packet=self.q.get()
            if packet is None:
                with self.lock:
                    if self.error is None and self._active_step is not None:
                        self.error=RuntimeError('Cannot close with an incomplete token')
                self.q.task_done();return
            start=time.perf_counter_ns()
            try:
                if self.error is not None:continue
                check_lease(self.lease_path);self.prepare(packet)
                if packet.kind=='begin':
                    if self._active_step is not None:raise ValueError('Previous token not committed')
                    self.predictor.begin_token(packet.step)
                    self._active_step=packet.step;self._next_target=2
                elif packet.kind in ('predict','finish'):
                    if packet.step!=self._active_step:raise ValueError('Packet crossed a token boundary')
                    target=packet.layer if packet.kind=='predict' else 27
                    if (type(target) is not int or not 2<=target<=27 or target!=self._next_target
                            or packet.a is None or packet.m is None
                            or (packet.kind=='predict' and packet.z is None)
                            or (packet.kind=='finish' and packet.z is not None)):
                        raise ValueError('Missing causal branch pair')
                    self.predictor.reveal('ffn',target-2,packet.m)
                    self.predictor.reveal('a',target-1,packet.a)
                    with self.lock:self.retained_bytes+=packet.branch_bytes
                    if packet.kind=='finish':
                        self.predictor.finish_token();self._active_step=None;self._next_target=None
                    else:
                        key=(packet.step,target)
                        if key in self._seen:raise ValueError('Duplicate target prediction')
                        self._seen.add(key)
                        value=self.predictor.first_device(target,packet.z)
                        if (value['projection'].backend!='triton' or value['match'].backend!='triton'):
                            raise RuntimeError('Explicit fused Triton backend did not execute')
                        audit_factory=getattr(self.predictor,'make_delivery_audit',None)
                        audit=audit_factory(packet.step,target,value) if audit_factory is not None else None
                        self.delivery.submit(value['ids_device'],{'step':packet.step,'layer':target,
                            'stage':'first','enqueued_ns':packet.enqueue_ns,'worker_started_ns':start,
                            'queue_wait_ns':start-packet.enqueue_ns,'candidate':None,'fallback_reason':None},audit=audit)
                        self._next_target+=1
                else:raise ValueError('Unknown packet kind')
                if packet.kind!='predict':
                    self.maintenance.append({'step':packet.step,'kind':packet.kind,'branch':None,
                        'layer':packet.layer,'worker_started_ns':start,
                        'completed_ns':time.perf_counter_ns(),'queue_wait_ns':start-packet.enqueue_ns})
            except BaseException as exc:
                with self.lock:
                    if self.error is None:self.error=exc
            finally:
                with self.lock:
                    self.pending_bytes-=packet.snapshot_bytes+512;self.pending_count-=1
                    total=self.pending_bytes+self.retained_bytes
                    self.max_observed_bytes=max(self.max_observed_bytes,total)
                    if total>self.limit and self.error is None:
                        self.error=QueueOverflow('Retained history exceeds packet limit')
                self.q.task_done()

    def finish(self):
        # Even if the prediction worker fails, drain all previously enqueued
        # DMA/events before releasing the pinned storage or surfacing failure.
        actor_error=None;stats=None
        try:
            _,stats=super().finish()
        except BaseException as exc:
            actor_error=exc
        delivery_error=None
        try:
            results,delivery_stats=self.delivery.finish()
        except BaseException as exc:
            delivery_error=exc;results=[];delivery_stats={}
        if actor_error is not None:raise actor_error
        if delivery_error is not None:raise delivery_error
        stats['pinned_delivery']=delivery_stats
        return results,stats


class PinnedPacketObserver(PacketObserver):
    """Same no-clone observer with a sealed pinned-delivery actor contract."""
    def _actor_check(self):
        actor=self.actor;prepare=getattr(actor,'prepare',None)
        if (type(actor) is not PinnedPacketActor or getattr(actor,'_packet_stream',None) is not self.prediction_stream
                or getattr(getattr(actor,'submit',None),'__func__',None) is not PacketActor.submit
                or not isinstance(prepare,functools.partial) or prepare.func is not prepare_packet
                or prepare.args!=(self.prediction_stream,) or prepare.keywords not in (None,{})
                or actor.closed or actor.error is not None or not actor.worker.is_alive()
                or not actor.delivery.worker.is_alive() or actor.delivery.error is not None
                or actor.delivery.stream is not self.prediction_stream
                or type(actor.limit) is not int or not 0<actor.limit<=1 << 30
                or type(actor.max_messages) is not int or not 0<actor.max_messages<=32768):
            raise RuntimeError('Pinned observer requires its bounded live stream actor')


def make_pinned_packet_actor(predictor,stream,*,lease_path,capacity=64,**kwargs):
    """Production entry requires the guard and actual incremental-final type."""
    from .local_single_incremental import IncrementalFinalRequest
    if not lease_path or not isinstance(predictor,IncrementalFinalRequest):
        raise ValueError('Live lease and incremental-final request are required')
    delivery=PinnedIdDelivery(stream,capacity=capacity)
    try:
        actor=PinnedPacketActor(predictor,delivery=delivery,
            prepare=functools.partial(prepare_packet,stream),lease_path=lease_path,**kwargs)
    except BaseException:
        delivery.finish()
        raise
    actor._packet_stream=stream
    return actor
