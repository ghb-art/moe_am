"""Fate paper components on the pinned native DeepSeek-V2 implementation."""
import contextlib
import queue
import threading
import time
from collections import Counter
from types import SimpleNamespace
from .common import check_lease
from .fate_paper_policy import candidate_ids,low_popularity


class Inputs:
    def __init__(self,torch,M,C):
        self.torch,self.M,self.C=torch,M,C
        self.pg=torch.empty((26,512,2048),device=M.device,dtype=torch.bfloat16)
        self.dg=torch.empty((64,26,2048),device=M.device,dtype=torch.bfloat16)
        self.pc=torch.empty_like(self.pg,device='cpu',pin_memory=True)
        self.dc=torch.empty_like(self.dg,device='cpu',pin_memory=True)
        self.ready=[torch.cuda.Event() for _ in range(65*26)]
        self.done=[torch.cuda.Event() for _ in self.ready]
        self.used=set()

    def reset(self):self.used.clear()
    def publish(self,phase,step,target,value):
        index=(0 if phase=='prefill' else step+1)*26+target-1
        if index in self.used:raise RuntimeError('Input slot reused before request drain')
        self.used.add(index);length=value.shape[1]
        dst=self.pg[target-1,:length] if phase=='prefill' else self.dg[step,target-1].reshape(1,-1)
        dst.copy_(value.detach().reshape(length,2048),non_blocking=True);self.ready[index].record(self.M)
        return dict(phase=phase,step=step,target=target,index=index,length=length,enqueued_ns=time.perf_counter_ns())

    def consume(self,p):
        i=p['index'];l=p['target']-1;n=p['length']
        a,b=(self.pg[l,:n],self.pc[l,:n]) if p['phase']=='prefill' else (self.dg[p['step'],l].reshape(1,-1),self.dc[p['step'],l].reshape(1,-1))
        with self.torch.cuda.stream(self.C):
            self.C.wait_event(self.ready[i]);b.copy_(a,non_blocking=True);self.done[i].record(self.C)
        self.done[i].synchronize();return b


class Predictor:
    def __init__(self,run):
        self.run=run;self.q=queue.Queue(maxsize=8192);self.error=None;self.rows=[];self.peak=0
        self.thread=threading.Thread(target=self._work,name='fate-paper-cpu-predictor',daemon=True);self.thread.start()

    def submit(self,p):
        if self.error is not None:raise RuntimeError('Fate CPU worker failed') from self.error
        self.q.put_nowait(p);self.peak=max(self.peak,self.q.qsize())

    def _work(self):
        import torch
        import torch.nn.functional as F
        with torch.inference_mode():
            while True:
                p=self.q.get()
                try:
                    if p is None:return
                    if self.error is not None:continue
                    check_lease(self.run.lease);started=time.perf_counter_ns()
                    h=self.run.pool.consume(p)
                    compute=time.perf_counter_ns();l=p['target']
                    probabilities=F.linear(h.float(),self.run.gates[l]).softmax(-1)
                    if not bool(torch.isfinite(probabilities).all()):raise ValueError('Invalid CPU Fate probabilities')
                    top6=probabilities.topk(6,dim=-1,sorted=False).indices
                    if p['phase']=='prefill':
                        counts=Counter(top6.reshape(-1).tolist());mask=set(low_popularity(counts,self.run.int2_rate))
                        # p75 expansion defines candidates; top6 frequencies define predicted workload.
                        threshold=torch.quantile(probabilities,.75,dim=-1,keepdim=True)
                        union=(probabilities>threshold).any(0).nonzero().reshape(-1).tolist()
                        full=sorted(union,key=lambda e:(-counts[e],e));selected=full
                        raw=top6.tolist()
                    else:
                        full,selected,_=candidate_ids(probabilities.reshape(-1).tolist(),self.run.budgets.get(l,0))
                        mask=set();raw=top6.reshape(-1).tolist();counts={}
                    ready=time.perf_counter_ns()
                    row=dict(**p,worker_start_ns=started,compute_start_ns=compute,cpu_ready_ns=ready,
                        top6=raw,p75_ids=full,planned_ids=selected,int2_ids=sorted(mask),counts=dict(counts))
                    self.rows.append(row);self.run.coordinator.submit(row)
                except BaseException as e:
                    if self.error is None:self.error=e
                finally:self.q.task_done()

    def drain(self):
        self.q.join()
        if self.error is not None:raise RuntimeError('Fate CPU worker failed') from self.error

    def close(self):
        self.drain();self.q.put(None);self.thread.join()


class Coordinator:
    def __init__(self,run):
        self.run=run;self.condition=threading.Condition();self.pending={};self.closed=set();self.predictions={}
        self.stopping=False;self.error=None;self.active=False;self.demand_waiters=0;self.inflight=None
        self.thread=threading.Thread(target=self._work,name='fate-paper-prefetch',daemon=True);self.thread.start()

    def reset(self):
        with self.condition:
            if self.pending or self.active:raise RuntimeError('Request prefetch work not drained')
            self.closed.clear();self.predictions.clear();self.inflight=None

    def submit(self,row):
        key=(row['phase'],row['step'],row['target'])
        with self.condition:
            if key in self.predictions:raise ValueError('Duplicate Fate prediction')
            self.predictions[key]=row
            row['consumer_ready_ns']=time.perf_counter_ns()
            row['late_at_delivery']=key in self.closed;row['actions']={}
            if key not in self.closed:
                for rank,e in enumerate(row['planned_ids']):
                    bits=2 if e in row['int2_ids'] else 4
                    self.pending[key+(rank,e)]=(bits,row)
            self.condition.notify_all()

    def gate(self,phase,step,l):
        key=phase,step,l
        with self.condition:
            self.closed.add(key)
            for p in list(self.pending):
                if p[:3]==key:
                    _,row=self.pending.pop(p);row['actions'].setdefault(p[-1],'cancelled_at_gate')
            return self.predictions.get(key)

    def _work(self):
        import torch
        with torch.inference_mode():
            try:
                while True:
                    with self.condition:
                        if self.stopping:return
                        if self.demand_waiters or not self.pending or self.inflight is not None and not self.inflight.query():
                            self.condition.wait(.0005);continue
                        self.inflight=None;p=min(self.pending,key=lambda x:(x[1],x[2],x[3]))
                        bits,row=self.pending.pop(p);key=p[:3];e=p[-1]
                        if key in self.closed:row['actions'][e]='cancelled_at_gate';continue
                        self.active=True
                    cache=self.run.caches[p[2]];encoded=e+(64 if bits==2 else 0)
                    if cache.resident((p[2],e))!='missing':action='merged_int4'
                    elif cache.resident((p[2],encoded))!='missing':action='merged'
                    else:
                        ok=cache.prefetch((p[2],encoded))
                        action='started' if ok else 'no_slot_or_busy'
                        if ok:self.inflight=cache.last_prefetch_submission[2]
                    with self.condition:
                        row['actions'][e]=action;self.active=False;self.condition.notify_all()
            except BaseException as e:
                with self.condition:self.error=e;self.active=False;self.condition.notify_all()

    def drain(self):
        with self.condition:
            while self.pending or self.active:
                if self.error is not None:raise RuntimeError('Fate prefetch failed') from self.error
                self.condition.wait(.002)
        self.run.H.synchronize()
        if self.error is not None:raise RuntimeError('Fate prefetch failed') from self.error

    def close(self):
        self.drain()
        with self.condition:self.stopping=True;self.condition.notify_all()
        self.thread.join()


class Execution:
    def __init__(self,torch,model,modules,masters,caches,transport,*,pool,gates,lease,method):
        self.torch,self.model,self.modules,self.masters,self.caches,self.transport=torch,model,modules,masters,caches,transport
        self.M=torch.cuda.current_stream();self.H=transport.stream;self.C=pool.C
        self.pool,self.gates,self.lease,self.method=pool,gates,lease,method
        self.phase='setup';self.step=-1;self.rid='setup';self.calls=0;self.int2_rate=0.;self.budgets={}
        self.enabled=method=='fate';self.coordinator=Coordinator(self);self.predictor=Predictor(self)
        self.handles=[];self.originals={};self.audit=False;self.audit_checks=0;self.profile=False
        self.bf16_reference=False
        self.working=torch.empty((4224,2048),dtype=torch.bfloat16,device=self.M.device)  # bounded matrix work area

    def start_request(self,rid,*,audit=False):
        self.coordinator.reset();self.pool.reset();self.predictor.rows=[]
        self.rid=rid;self.calls=0;self.phase='prefill';self.step=-1;self.audit=audit;self.audit_checks=0
        self.truth=[];self.computations=[];self.attention=[];self.gates_times=[];self.shared=[]
        self.transport.records=[]

    def _pre(self,module,args,kwargs):
        check_lease(self.lease)
        if self.calls:
            if self.calls==1:
                self.predictor.drain();self.coordinator.drain();self.M.synchronize()
                for cache in self.caches.values():cache.forget_int2()
                self.decode_start=time.perf_counter_ns()
            self.phase='decode';self.step=self.calls-1
        else:self.prefill_start=time.perf_counter_ns()
        self.calls+=1

    def norm(self,source):
        def hook(module,args,output):
            l=source+1
            if not self.enabled or len(self.caches[l]._slots)>=64:return
            self.predictor.submit(self.pool.publish(self.phase,self.step,l,output))
        return hook

    def experts(self,l,experts,hidden,ids,weights):
        import torch
        import torch.nn.functional as F
        cpu=ids.detach().cpu().tolist();counts=Counter(e for line in cpu for e in line)
        row=self.coordinator.gate(self.phase,self.step,l)
        self.truth.append(dict(phase=self.phase,step=self.step,layer=l,ids=cpu))
        mask=set(row['int2_ids']) if row is not None and self.phase=='prefill' else set()
        cache=self.caches[l]
        chosen={e:2 if e in mask and cache.resident((l,e))=='missing' else 4 for e in counts}
        order=sorted(counts,key=lambda e:(cache.resident((l,e+(64 if chosen[e]==2 else 0)))!='ready',-counts[e],e)) if self.method=='fate' and not self.bf16_reference and self.phase=='prefill' else sorted(counts)
        output=torch.zeros_like(hidden);onehot=F.one_hot(ids,num_classes=64).permute(2,1,0)
        for e in order:
            encoded=e+(64 if chosen[e]==2 else 0);key=l,encoded
            before=cache.resident(key);wait=time.perf_counter_ns()
            with self.coordinator.condition:self.coordinator.demand_waiters+=1
            try:lease=None if self.bf16_reference else cache.acquire(key)
            finally:
                with self.coordinator.condition:self.coordinator.demand_waiters-=1;self.coordinator.condition.notify_all()
            acquired=time.perf_counter_ns();top,pos=torch.where(onehot[e]);x=hidden[pos]
            if not self.bf16_reference and cache.arc is not None and counts[e]>1:
                # Consecutive repeated real assignments are equivalent after the first promotion.
                with cache._metadata_lock:cache.arc.hit(key)
            begin=torch.cuda.Event(enable_timing=True) if self.profile else None
            if begin is not None:begin.record(self.M)
            gu=self.working[:2816];down=self.working[2816:4224].reshape(2048,1408)
            if self.bf16_reference:
                gu.copy_(experts.gate_up_proj[e]);down.copy_(experts.down_proj[e])
            else:
                a,b,d=self.masters.decode(lease.slot[0][:self.masters.per_expert[chosen[e]]],chosen[e])
                gu[:1408].copy_(a);gu[1408:].copy_(b);down.copy_(d)
            g,u=F.linear(x,gu).chunk(2,-1);value=F.linear(experts.act_fn(g)*u,down)
            value=value*weights[pos,top,None];output.index_add_(0,pos,value.to(output.dtype))
            if self.audit and not self.bf16_reference:
                raw=self.masters.source(key).to(hidden.device)
                ar,br,dr=self.masters.decode(raw,chosen[e]);gr,ur=F.linear(x,torch.cat((ar,br))).chunk(2,-1)
                ref=F.linear(experts.act_fn(gr)*ur,dr)*weights[pos,top,None]
                if not torch.equal(ref,value):raise ValueError('Packed expert differs from direct HQQ reference')
                self.audit_checks+=1
            end=torch.cuda.Event(enable_timing=self.profile);end.record(self.M)
            if lease is not None:cache.release(lease,end)
            self.computations.append(dict(phase=self.phase,step=self.step,layer=l,expert=e,bits=chosen[e],
                state=before,acquire_ns=acquired-wait,begin=begin,end=end if self.profile else None,order_rank=order.index(e)))
        if self.method=='lod' and not self.bf16_reference:cache.expire_logical()
        return output

    def install(self):
        import types
        self.handles=[self.model.register_forward_pre_hook(self._pre,with_kwargs=True)]
        for l in range(27):
            if l<26:self.handles.append(self.modules[l][3].register_forward_hook(self.norm(l)))
            if l:
                experts=self.modules[l][2].experts;self.originals[l]=vars(experts).get('forward')
                def forward(obj,hidden,ids,weights,layer=l):return self.experts(layer,obj,hidden,ids,weights)
                experts.forward=types.MethodType(forward,experts)
            if self.profile:
                for name,module in [('attention',self.modules[l][1])]+([] if not l else [('gate',self.modules[l][2].gate),('shared',self.modules[l][2].shared_experts)]):
                    clock={}
                    def pre(obj,args,box=clock):
                        box['start']=self.torch.cuda.Event(enable_timing=True);box['start'].record(self.M)
                    def post(obj,args,out,box=clock,kind=name,layer=l):
                        end=self.torch.cuda.Event(enable_timing=True);end.record(self.M)
                        store=self.attention if kind=='attention' else self.gates_times if kind=='gate' else self.shared
                        store.append(dict(phase=self.phase,step=self.step,layer=layer,begin=box['start'],end=end))
                    self.handles.extend((module.register_forward_pre_hook(pre),module.register_forward_hook(post)))
        return self

    def finish_request(self):
        self.M.synchronize();text_ready=time.perf_counter_ns();self.predictor.drain();self.coordinator.drain();self.C.synchronize()
        for _,token in self.transport.records:token.synchronize()
        for cache in self.caches.values():cache.forget_int2()
        return text_ready,time.perf_counter_ns()

    def close(self):
        self.predictor.close();self.coordinator.close();self.M.synchronize();self.C.synchronize()
        for h in self.handles:h.remove()
        for l,old in self.originals.items():
            experts=self.modules[l][2].experts
            if old is None:vars(experts).pop('forward',None)
            else:experts.forward=old
        for cache in self.caches.values():cache.close()
        # Break engine/worker/transport back-references; no GC-delayed GPU work buffer.
        self.predictor.run=None;self.coordinator.run=None;self.transport.state=None
        self.working=None;self.handles=[];self.originals={}
