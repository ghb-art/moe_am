"""BF16 native DeepSeek execution and YALIS-style two-bank speculation.

The paper arms deliberately execute predicted IDs AND mixing weights; native
correction is a separately named hint control. All weight storage is borrowed
from one persistent256-slot arena. No original module is edited on disk.
"""
from collections import Counter
import threading,time,types
from .common import check_lease
from .speculating_core import quasi,predict_logits,hybrid_layer


class Transfer:
    def __init__(self,run,*,batch=False):
        self.run=run;self.stream=run.H;self.records=[];self.batch=batch;self.last=None
    def _start(self,slot,key,kind):
        from .expert_cache_runtime import TorchTransferToken
        from .local_prefetch_13g_pinned import TimedTransferToken
        torch=self.run.torch;l,e=key;source=self.run.ctx.layout['experts'][l]
        rows=(source['gate_up_proj'][e],source['down_proj'][e])
        if not all(x.is_pinned() for x in rows):raise ValueError('Expert masters must be pinned')
        r=dict(layer=l,expert=e,kind=kind,phase=self.run.phase,step=self.run.step,
            bytes=17301504,submit_ns=time.perf_counter_ns(),gpu_stream_ms=None,completion_event_count=2)
        with torch.cuda.stream(self.stream):
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record(self.stream)
            for dst,src in zip(slot,rows):dst.copy_(src,non_blocking=True)
            b.record(self.stream)
        token=TimedTransferToken(TorchTransferToken(b,rows),a,b,r);self.records.append((r,token));return token
    def start(self,slot,key):return self._start(slot,key,'demand')
    def try_start(self,slot,key):
        if not self.batch and self.last is not None and not self.last.query():return None
        self.last=self._start(slot,key,'prefetch');return self.last
    def close(self):
        self.stream.synchronize()
        for _,t in self.records:t.synchronize()
    abort=close


class Banks:
    """Two64-expert physical banks; only selected6 rows move in decode.

    GPU wait_event protects a previous bank reader before overwriting; it
    never substitutes a CPU completion guess for stream dependency ordering.
    """
    def __init__(self,run):
        self.run=run;self.layers=[None,None];self.ids=[set(),set()];self.ready=[None,None];self.read=[None,None]
    def load(self,layer,experts,kind):
        run=self.run;torch=run.torch;bank=layer%2
        if self.layers[bank]==layer:
            if not set(experts)<=self.ids[bank]:raise ValueError('Mismatched speculated versus executed IDs')
            return
        with torch.cuda.stream(run.H):
            if self.read[bank] is not None:run.H.wait_event(self.read[bank])
            for e in sorted(experts):
                slot=run.ctx.expert_slot_engine.slots[bank*64+e]
                run.transport._start(slot,(layer,e),kind)
            event=torch.cuda.Event();event.record(run.H)
        self.layers[bank]=layer;self.ids[bank]=set(experts);self.ready[bank]=event
    def wait(self,layer,experts):
        self.load(layer,experts,'demand');self.run.M.wait_event(self.ready[layer%2])
    def slot(self,layer,expert):
        if self.layers[layer%2]!=layer or expert not in self.ids[layer%2]:raise ValueError('Reading an unloaded bank row')
        return self.run.ctx.expert_slot_engine.slots[(layer%2)*64+expert]
    def done(self,layer):
        event=self.run.torch.cuda.Event();event.record(self.run.M);self.read[layer%2]=event


class Live:
    def __init__(self,ctx,item,method,*,audit=False):
        from .cpu_fast_cache import FastConcurrentExpertSlotCache
        from .layer_lru_13g_cache import cache_class
        from .cpu_background_runtime import BackgroundArbiter
        self.ctx=ctx;self.torch=ctx.torch;self.model=ctx.model;self.modules=ctx.modules
        self.M,self.C,self.H=ctx.model_stream,ctx.copy_stream,ctx.H
        self.lease=ctx.lease_path;self.method=method;self.item=item;self.rid=item['id'];self.audit=audit
        self.calls=0;self.step=-1;self.phase='setup';self.residual={};self.predicted={};self.used=[];self.predictions=[];self.shadow=[]
        self.handles=[];self.originals={};self.bank_mode=method in ('paper_demand','router_spec','estimator_spec','hybrid_spec')
        self.speculate=method in ('router_spec','estimator_spec','hybrid_spec')
        self.prefetch=method in ('our_local','router_hint')
        self.transport=Transfer(self,batch=self.bank_mode)
        self.banks=Banks(self) if self.bank_mode else None
        self.cache=None if self.bank_mode else cache_class(FastConcurrentExpertSlotCache,'layer')(
            ctx.expert_slot_engine.slots,slot_bytes=17301504,cache_budget_bytes=4429185024,transport=self.transport)
        self.arbiter=BackgroundArbiter(self.rid,self.cache,execution_context=self.torch.inference_mode) if self.prefetch else None
        self.actor=self.observer=None;self.queue_stats={};self.state_checks=0
        if method=='our_local':self._local()

    def _local(self):
        from . import cpu_background_actor as background
        from .gamma_async_trial import CpuSinkRequest
        self.ctx.background_pool.begin_request();self.ctx.arena.begin_request(self.rid)
        self.inner=self.ctx.cpu_history.for_request(self.ctx.prepared[self.rid][0])
        wrapped=CpuSinkRequest(self.inner,self.arbiter.submit,self.rid)
        self.actor=background.BackgroundActor(wrapped,self.ctx.background_pool,lease_path=self.lease)
        self.observer=background.PublishObserver(self.model,self.ctx.spec,self.modules,self.actor,
            target_layers=tuple(range(2,27)),lease_path=self.lease,arena=self.ctx.arena,pool=self.ctx.background_pool)

    def root_pre(self,module,args,kwargs):
        check_lease(self.lease)
        if self.calls:
            if self.calls==1:self.M.synchronize();self.decode_start=time.perf_counter_ns()
            self.phase='decode';self.step=self.calls-1
        else:self.phase='prefill';self.prefill_start=time.perf_counter_ns()
        self.calls+=1;self.predicted={}

    def norm_pre(self,layer):
        def hook(module,args):self.residual[layer]=args[0]
        return hook

    def next(self,layer,ids,weights):
        if layer>=26:return None
        start=time.perf_counter_ns();r=self.residual[layer]
        # Prediction must not fire native Norm hooks/observers for a future
        # physical layer. Its real input is revealed only by the model.
        q=quasi(r,self.ctx.defaults[layer-1],ids,weights,self.modules[layer+1][3].forward)
        if self.method=='estimator_spec' or self.method=='hybrid_spec' and hybrid_layer(layer+1):
            labels=self.torch.full((len(q),),layer+1,device=q.device,dtype=self.torch.long)
            with self.torch.autocast('cuda',dtype=self.torch.bfloat16):logits=self.ctx.estimator(q.float(),labels)
            nw,ni=predict_logits(logits,scale=self.modules[layer+1][2].gate.routed_scaling_factor)
        else:
            # Predictor calls bypass native Gate hooks/deadline publications.
            _,nw,ni=self.modules[layer+1][2].gate.forward(q)
        self.predicted[layer+1]=(nw,ni)
        # Needed by the CPU weight-transfer scheduler, included in hot path.
        cpu=ni.detach().cpu().tolist();done=time.perf_counter_ns()
        if self.phase=='decode':
            self.predictions.append(dict(step=self.step,layer=layer+1,ids=cpu[0],cpu_ready_ns=done,
                prediction_ns=done-start,trigger='sourceGate/E1',method=self.method))
        return cpu

    def moe(self,layer,obj,hidden):
        residual=hidden;shape=hidden.shape
        if layer==1 or not self.speculate:
            _,weights,ids=obj.gate(hidden)
        else:
            if layer not in self.predicted:raise ValueError('Missing previous-layer prediction')
            weights,ids=self.predicted[layer]
            self.speculated_calls+=1
            if self.audit:
                truth=obj.gate(hidden)[2].cpu().tolist()
                if self.phase=='decode':self.shadow.append(dict(step=self.step,layer=layer,ids=truth[0]))
        value=self.experts(layer,obj.experts,hidden.reshape(-1,shape[-1]),ids,weights).view(*shape)
        return value+obj.shared_experts(residual)

    def experts(self,layer,experts,hidden,ids,weights):
        import torch
        import torch.nn.functional as F
        cpu=ids.detach().cpu().tolist();counts=Counter(e for row in cpu for e in row)
        self.used.append(dict(phase=self.phase,step=self.step,layer=layer,ids=cpu))
        if self.arbiter is not None and self.phase=='decode':self.arbiter.close_gate(self.step,layer)
        if self.banks:
            current=range(64) if self.phase=='prefill' else counts
            # Compute the next prediction BEFORE inserting the current-copy
            # wait on M, as Algorithm1 GetNextExperts -> WaitAndPrefetch. This
            # permits predictor kernels to overlap the remaining current H2D.
            self.banks.load(layer,current,'demand')
            nxt=self.next(layer,ids,weights) if self.speculate else None
            self.banks.wait(layer,current)
            if self.speculate:
                if nxt is not None:
                    future=range(64) if self.phase=='prefill' else set(nxt[0])
                    self.banks.load(layer+1,future,'prefetch')
        elif self.method=='router_hint' and self.phase=='decode':
            nxt=self.next(layer,ids,weights)
            if nxt is not None:self.arbiter.submit(dict(request_id=self.rid,decode_step=self.step,target_layer=layer+1),nxt[0])
        output=torch.zeros_like(hidden);decode=len(hidden)==1
        if self.cache is not None and decode:self.cache.begin_demand([(layer,e) for e in counts])
        mask=None if decode else F.one_hot(ids,num_classes=64).permute(2,1,0)
        token_index=ids.new_zeros(1) if decode else None
        try:
            for e in sorted(counts):
                lease=None if self.banks else self.cache.acquire((layer,e))
                slot=self.banks.slot(layer,e) if self.banks else lease.slot
                if decode:
                    position=cpu[0].index(e)
                    self.ctx.native.expert(hidden,*slot,weights[:,position:position+1],output,token_index)
                else:
                    top,pos=torch.where(mask[e]);g,u=F.linear(hidden[pos],slot[0]).chunk(2,-1)
                    value=F.linear(experts.act_fn(g)*u,slot[1])*weights[pos,top,None]
                    output.index_add_(0,pos,value.to(output.dtype))
                if self.audit:
                    # Computation checks on actual selected inputs, not a
                    # prediction-quality assumption. No diagnostic in timing.
                    if decode:
                        g,u=F.linear(hidden,slot[0]).chunk(2,-1)
                        value=F.linear(experts.act_fn(g)*u,slot[1])*weights[:,position:position+1]
                        if not torch.isfinite(value).all():raise ValueError('Nonfinite native expert output')
                        self.state_checks+=1
                if lease is not None:
                    event=torch.cuda.Event();event.record(self.M);self.cache.release(lease,event)
        finally:
            if self.cache is not None and decode:self.cache.end_demand()
        if self.banks:self.banks.done(layer)
        self.residual.pop(layer,None)
        return output

    def install(self):
        self.speculated_calls=0
        self.handles=[self.model.register_forward_pre_hook(self.root_pre,with_kwargs=True)]
        for l in range(1,27):
            moe=self.modules[l][2];experts=moe.experts
            self.handles.append(self.modules[l][3].register_forward_pre_hook(self.norm_pre(l)))
            obj=moe if self.speculate else experts
            self.originals[l]=(obj,vars(obj).get('forward'))
            if self.speculate:
                def forward(module,hidden,layer=l):return self.moe(layer,module,hidden)
            else:
                def forward(module,hidden,ids,weights,layer=l):return self.experts(layer,module,hidden,ids,weights)
            obj.forward=types.MethodType(forward,obj)
            if self.arbiter is not None and l>=2:
                def early(module,args,layer=l):
                    if self.phase=='decode':self.arbiter.close_early(self.step,layer)
                self.handles.append(moe.gate.register_forward_pre_hook(early,prepend=True))
        if self.observer is not None:self.observer.__enter__()
        return self

    def finish(self):
        self.M.synchronize();ready=time.perf_counter_ns()
        if self.actor is not None:
            rows,self.queue_stats=self.actor.finish();self.C.synchronize()
            self.ctx.background_pool.end_request(self.actor)
            self.ctx.arena.end_request(self.step+1,actor=self.actor,consumer_streams=[self.C]);self.inner.end_request()
            self.predictions=rows
        if self.arbiter is not None:self.prefetch_events=self.arbiter.finish(expected_predictions=(self.step+1)*25)
        else:self.prefetch_events=[]
        self.transport.close();return ready,time.perf_counter_ns()

    def close(self):
        if self.actor is not None and not self.actor.closed:self.actor.finish()
        if self.arbiter is not None:self.arbiter.stop_background()
        self.M.synchronize();self.H.synchronize();self.C.synchronize()
        if self.observer is not None:self.observer.__exit__(None,None,None)
        for h in self.handles:h.remove()
        for obj,old in self.originals.values():
            if old is None:vars(obj).pop('forward',None)
            else:obj.forward=old
        if self.cache is not None:self.cache.close()
        self.transport.run=None
        if self.banks is not None:self.banks.run=None
        if self.arbiter is not None:self.arbiter.cache=None
        self.actor=self.observer=None;self.handles=[];self.originals={};self.residual={};self.predicted={}


def request(ctx,item,method,*,maximum=65,audit=False):
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    from .local_cross_layer_request import _stop_reason
    from .five_core_live import _rss
    start=time.perf_counter_ns();check_lease(ctx.lease_path);ctx.guard()
    ids=item['input_ids'] if item.get('synthetic_fixed_ids') else ctx.tokenizer.encode(item['prompt'],add_special_tokens=True,truncation=False)
    if ids!=item['input_ids']:raise ValueError('Input identity changed')
    inputs=torch.tensor([ids],device=input_device(ctx.model));reset_request_state(ctx.model);torch.manual_seed(17)
    run=Live(ctx,item,method,audit=audit).install();native_audit=None
    if audit and not run.speculate and item['id'] in ctx.prepared:
        from .five_core_evaluation import load_request_record
        from .five_core_live import SerialMethodObserver
        expected=load_request_record(ctx.prepared[item['id']][0])
        native_audit=SerialMethodObserver(ctx.model,ctx.spec,ctx.modules,'pure',None,ctx.lease_path,expected_trace=expected,verify_inputs=True)
        native_audit.__enter__()
    try:
        with torch.inference_mode():
            out=ctx.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),generation_config=generation_config(ctx.model,maximum))
            generated=out.sequences[0,len(ids):].cpu().tolist();ctx.model_stream.synchronize();model_done=time.perf_counter_ns()
            text=ctx.tokenizer.decode(generated,skip_special_tokens=True);text_ready,complete=run.finish()
        result=dict(id=item['id'],method=method,generated_token_ids=generated,text=text,
            decode_steps=max(0,len(generated)-1),stop_reason=_stop_reason(generated,ctx.model.generation_config.eos_token_id,maximum),
            input_ids=ids,request_ms=(complete-start)/1e6,text_ready_ms=(text_ready-start)/1e6,tail_ms=(complete-text_ready)/1e6,
            prefill_ms=((run.decode_start if len(generated)>1 else model_done)-start)/1e6,
            decode_ms=(model_done-run.decode_start)/1e6 if len(generated)>1 else None,
            used_experts=run.used,predictions=run.predictions,shadow_native=run.shadow,queue=run.queue_stats,
            transfers=[r for r,_ in run.transport.records],audit_compute_checks=run.state_checks,
            native_branch_audit=None if native_audit is None else native_audit.smoke_checks,
            speculated_layer_calls=run.speculated_calls,
            prefetch_events=run.prefetch_events,cpu_memory=_rss(),
            gpu_allocated=torch.cuda.memory_allocated(),gpu_reserved=torch.cuda.memory_reserved(),
            gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_peak_reserved=torch.cuda.max_memory_reserved())
    finally:
        if native_audit is not None:native_audit.__exit__(None,None,None)
        run.close()
    ctx.guard();return result


def choice(ctx,item,method,labels):
    """Small auxiliary task-quality test, no generated-answer substitution."""
    import torch
    from .adapters import input_device,reset_request_state
    reset_request_state(ctx.model)
    ids=ctx.tokenizer.encode(item['prompt'],add_special_tokens=True)
    x=torch.tensor([ids],device=input_device(ctx.model))
    run=Live(ctx,item,method).install()
    try:
        with torch.inference_mode():
            out=ctx.model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False)
            scores=out.logits[0,-1].float().cpu();run.finish()
        chosen=max(labels,key=lambda k:float(scores[labels[k]]))
        return dict(id=item['id'],method=method,answer=item['answer'],chosen=chosen,
            correct=chosen==item['answer'],logits={k:float(scores[v]) for k,v in labels.items()})
    finally:run.close()
