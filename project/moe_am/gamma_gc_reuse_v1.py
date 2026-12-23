"""Scoped C-only object reuse. All numerical Graph kernels remain frozen.

Actual CUDA Events are pooled, not proxy events. Slots are exclusive for an
entire request and reset only after delivery, timestamp parsing and sealing.
The existing CUDA/pinned tensors are reused; this module allocates none.
"""
from __future__ import annotations
from contextlib import contextmanager
import threading
import time
from .gamma_gc_lifecycle_v1 import Slots


class Reuse:
    def __init__(self, ctx, method):
        import torch
        from .local_single_packet import Packet
        from .gamma_async_trial import NativeGateCapture, _cpu_serial_observer_class
        from .local_single_graph_serial import SerialOrigin
        from .local_single_graph_serial import SerialGraphRequest
        self.ctx=ctx; self.method=method; self.torch=torch; self.owner=threading.get_ident()
        self.slots=Slots(1728); self.epoch=None; self.used=[]; self.previous=None
        self.original_event=torch.cuda.Event
        self.timing_capacity=1666 if method=='Pure' else 8066
        self.ready_capacity=0 if method=='Pure' else 1664
        self.timing=[self.original_event(enable_timing=True) for _ in range(self.timing_capacity)]
        self.ready=[self.original_event(enable_timing=False) for _ in range(self.ready_capacity)]
        # Driver initialization is setup work, not a hidden first-request cost.
        for e in (*self.timing,*self.ready): e.record(ctx.model_stream)
        ctx.model_stream.synchronize()
        self.ti=self.ri=0; self.bypass=threading.local()
        self.packets=[Packet('begin',0) for _ in range(1728)] if method!='Pure' else []
        self.origin=SerialOrigin(); self.predictor=None; self.observer=None; self.pure=None; self.native=None
        self.serial_class=SerialGraphRequest
        self.observer_class=_cpu_serial_observer_class(self.origin,ctx.model_stream)
        self.records=[{'ids':[0]*6} for _ in range(1600)] if method!='Pure' else []
        self.metadata=[{} for _ in self.records]
        self.results=[{'ids':None,'candidate':None,'fallback_reason':None} for _ in self.records]
        self.originals=[]
    def begin(self):
        self.epoch=self.slots.begin(); self.ti=self.ri=0; self.used.clear(); self.previous=None
    def event(self,*args,**kwargs):
        if threading.get_ident()!=self.owner or getattr(self.bypass,'active',False):
            return self.original_event(*args,**kwargs)
        if not self.slots.active: raise RuntimeError('Event requested outside C epoch')
        timing=kwargs.get('enable_timing',args[0] if args else False)
        if kwargs.get('blocking',False) or kwargs.get('interprocess',False) or kwargs.get('external',False):
            raise ValueError('Unexpected Event flags')
        if timing:
            if self.ti>=len(self.timing): raise RuntimeError('Timing Event capacity exhausted')
            e=self.timing[self.ti]; self.ti+=1
        else:
            if self.ri>=len(self.ready): raise RuntimeError('Readiness Event capacity exhausted')
            e=self.ready[self.ri]; self.ri+=1
        return e
    def packet(self,kind,step,**kw):
        if self.previous is not None:
            # Never keep 64 Tokens of real GPU activations alive via the pool.
            # Previous packet has finished its synchronous consumer; object
            # identity remains reserved and its Event remains in the pool.
            for field in ('a','m','z','ready'): object.__setattr__(self.previous,field,None)
        i=step*27+(0 if kind=='begin' else 26 if kind=='finish' else kw['layer']-1)
        self.slots.claim(i,self.epoch); packet=self.packets[i]
        for field,value in (('kind',kind),('step',step),('layer',None),('a',None),('m',None),('z',None),('ready',None)):
            object.__setattr__(packet,field,value)
        for field,value in kw.items(): object.__setattr__(packet,field,value)
        self.used.append(i); self.previous=packet
        return packet
    def serial(self,graphs,coordinates,record,torch,stream,origin,*,audit_callback=None):
        from .local_single_graph_live import GraphLiveRequest, REASONS
        pool=self
        if self.predictor is None:
            class Fast(GraphLiveRequest):
                def first(inner,layer,z):
                    def execute():
                        p=inner.packet
                        if (inner.step is None or p is None or p.kind!='predict' or p.layer!=layer
                                or z is not p.z or layer in inner.predicted):
                            raise ValueError('Prediction is not the legal packet trigger')
                        result=inner.graphs[layer].first(z,producer_ready=p.ready)
                        inner.predicted.add(layer)
                        row=pool.results[inner.step*25+layer-2]; row['ids']=result.ids
                        if inner.audit_callback is not None:
                            out=inner.graphs[layer].out
                            area,index,reason,count=(int(out[n].item()) for n in ('area','index','reason','valid_candidates'))
                            candidate=None
                            if area==0:
                                rid,u=inner.coordinates[index]; candidate={'request_id':rid,'decode_step':u}
                            elif area==1: candidate={'request_id':inner.request_id,'decode_step':index}
                            elif area!=-1: raise ValueError('Invalid history area')
                            inner.audit_callback(inner.step,layer,'first',{'ids':row['ids'],'state':out['state'],
                                'candidate':candidate,'fallback_reason':REASONS[reason],
                                'valid_candidates':count})
                        return row
                    return inner._checked(execute)
            self.predictor=object.__new__(self.serial_class)
            self.predictor.bridge=object.__new__(Fast)
        p=self.predictor; p.graphs=graphs; p.torch=torch; p.stream=stream; p.origin=origin
        p.request_id=record['id']; p.step=None; p.next_step=0; p.current={}; p.poisoned=False
        b=p.bridge
        b.graphs=graphs; b.coordinates=coordinates; b.request_id=record['id']; b.group=record['document_group']
        b.audit_callback=audit_callback; b.execution_context=torch.inference_mode
        b.packet=None; b.step=None; b.predicted=set(); b.staged=set(); b.poisoned=False; b.next_step=0
        with torch.inference_mode():
            for layer in range(2,27): graphs[layer].reset_request(record['id'],record['document_group'])
        return p
    def observer_factory(self,*args,**kw):
        if self.observer is None: self.observer=object.__new__(self.observer_class)
        self.observer.__dict__.clear(); self.observer_class.__init__(self.observer,*args,**kw)
        return self.observer
    def native_factory(self,*args,**kw):
        from .gamma_async_trial import NativeGateCapture
        if self.native is None:
            self.native=object.__new__(NativeGateCapture)
            NativeGateCapture.__init__(self.native,*args,**kw)
            self.native_pre={l:self.native._pre(l) for l in range(1,27)}
            self.native_post={l:self.native._post(l) for l in range(1,27)}
            self.native._pre=self.native_pre.__getitem__; self.native._post=self.native_post.__getitem__
        else:
            NativeGateCapture.__init__(self.native,*args,**kw)
        return self.native
    def finish(self,*,sealed):
        if not self.ctx.model_stream.query(): raise RuntimeError('C request GPU has not drained')
        for e in self.timing[:self.ti]+self.ready[:self.ri]:
            if not e.query(): raise RuntimeError('Cannot recycle an unfinished Event')
        if self.observer is not None:
            if self.observer.handles: raise RuntimeError('Observer hooks still installed')
            self.observer.__dict__.clear()
        if self.pure is not None: self.pure.__dict__.clear()
        if self.native is not None:
            if self.native.handles: raise RuntimeError('Native hooks still installed')
            self.native.observer=None; self.native.entries.clear(); self.native.seen.clear()
        for i in self.used:
            for field in ('a','m','z','ready'): object.__setattr__(self.packets[i],field,None)
        if self.predictor is not None:
            self.predictor.current.clear(); self.predictor.bridge.packet=None
            self.predictor.bridge.audit_callback=None
        self.previous=None; self.origin.current=None
        self.slots.finish(self.epoch,drained=True,sealed=sealed)
    def inventory(self):
        return {'events_timing':len(self.timing),'events_readiness':len(self.ready),'packet_slots':len(self.packets),
            'result_slots':len(self.records),'epoch':self.slots.epoch,'active_epoch':self.slots.active,
            'timing_events_used':self.ti,'readiness_events_used':self.ri,
            'active_packet_tensor_references':sum(getattr(p,k) is not None for p in self.packets for k in ('a','m','z')),
            'new_tensor_storage_bytes':0}
    @contextmanager
    def installed(self):
        from . import gamma_gc_trial_v1 as trial, local_single_graph_serial as serial
        from . import history_live_clock as clock, history_live_b as pure
        from .gamma_async_lifecycle import PinnedGraphDelivery
        original_anchor=clock.take_cuda_anchor; original_pure=pure.PureDecodeObserver
        pool=self
        def anchor(*args,**kw):
            self.bypass.active=True
            try: return original_anchor(*args,**kw)
            finally: self.bypass.active=False
        def pure_factory(*args,**kw):
            if self.pure is None: self.pure=object.__new__(original_pure)
            self.pure.__dict__.clear(); original_pure.__init__(self.pure,*args,**kw)
            return self.pure
        class Delivery(PinnedGraphDelivery):
            def deliver(delivery,step,layer,out,*,gpu_started):
                torch=delivery.torch; key=(step,layer)
                if (delivery.poisoned or type(step) is not int or not 0<=step<64 or layer not in range(2,27)
                        or key in delivery.seen or delivery.mode!='serial' or threading.get_ident()!=delivery.owner
                        or torch.cuda.current_stream(device=delivery.stream.device)!=delivery.stream or gpu_started is None):
                    delivery.poisoned=True; raise ValueError('Invalid pooled delivery')
                ids=out['ids']
                if ids.dtype!=torch.int64 or tuple(ids.shape)!=(6,) or ids.device!=delivery.stream.device:
                    delivery.poisoned=True; raise ValueError('Invalid pooled expert tensor')
                i=step*25+layer-2; row=delivery.slots[i]; delivery.seen.add(key)
                submitted=time.perf_counter_ns()
                try:
                    gpu_done=torch.cuda.Event(enable_timing=True); gpu_done.record(delivery.stream)
                    row[:6].copy_(ids,non_blocking=True)
                    for dst,name in enumerate(('area','index','reason','valid_candidates'),6):
                        value=out[name]
                        if value.dtype!=torch.int64 or value.numel()!=1 or value.device!=delivery.stream.device:
                            raise ValueError('Invalid Graph metadata')
                        row[dst].copy_(value,non_blocking=True)
                    done=torch.cuda.Event(enable_timing=True); done.record(delivery.stream); done.synchronize()
                    values=row.tolist(); result=pool.records[i]; result_ids=result['ids']
                    result_ids[:]=values[:6]
                    if len(set(result_ids))!=6 or any(not 0<=v<64 for v in result_ids): raise ValueError('Invalid IDs')
                    meta=pool.metadata[i]; meta.update(request_id=delivery.request_id,decode_step=step,target_layer=layer)
                    delivery.consumer(meta,result_ids); ready=time.perf_counter_ns()
                    result.update(meta); result.update(area=values[6],index=values[7],reason=values[8],valid_candidates=values[9],
                        gpu_prediction_start=gpu_started,gpu_prediction_done=gpu_done,gpu_id_copy_done=done,
                        cpu_copy_submit_ns=submitted,cpu_id_ready_ns=ready,d2h_bytes=80)
                    delivery.records[key]=result
                    return result
                except BaseException: delivery.poisoned=True; raise
        patches=((self.torch.cuda,'Event',self.event),(clock,'take_cuda_anchor',anchor),
            (serial,'Packet',self.packet),(serial,'SerialOrigin',lambda:self.origin),
            (serial,'SerialGraphRequest',self.serial),(trial,'_cpu_serial_observer_class',lambda *a:self.observer_factory),
            (trial,'NativeGateCapture',self.native_factory),(pure,'PureDecodeObserver',pure_factory))
        old_cls=self.ctx.delivery.__class__
        self.ctx.delivery.__class__=Delivery
        try:
            for obj,key,value in patches:
                self.originals.append((obj,key,getattr(obj,key))); setattr(obj,key,value)
            yield self
        finally:
            for obj,key,value in reversed(self.originals): setattr(obj,key,value)
            self.originals.clear(); self.ctx.delivery.__class__=old_cls
