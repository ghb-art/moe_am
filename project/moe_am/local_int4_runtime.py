"""INT4 expert execution with the retained CPU one-ahead local predictor.

Only routed expert storage/transfer is quantized. Attention, shared/dense
branches and native routing remain BF16. No Fate predictor/ARC/INT2 is used.
"""
from types import SimpleNamespace
import contextlib, hashlib, threading, time, types
from .common import check_lease
from .fate_paper_quant import Masters, pack_matrix, unpack_matrix
from .fate_paper_live import Execution


def layer_counts(total=256):
    if total != 256: raise ValueError('This comparison fixes the original256 slots')
    q,r=divmod(total,26)
    return {l:q+(l<=r) for l in range(1,27)}


class Q4Masters(Masters):
    def build(self,model,layout,guard,emit):
        import torch
        self.hashes={};started=time.perf_counter()
        for l in range(1,27):
            guard();parts=layout['experts'][l];store=None
            for e in range(64):
                matrices=(*parts['gate_up_proj'][e].chunk(2,0),parts['down_proj'][e])
                packed=[];specs=[]
                for j,w in enumerate(matrices):
                    raw,spec=pack_matrix(w,4);packed.append(raw);specs.append(spec)
                    if e==0:
                        restored=unpack_matrix(raw,spec).float();base=w.float()
                        self.matrix_errors.append(dict(layer=l,part=j,bits=4,
                            relative_l2=float((restored-base).norm()/base.norm()),
                            finite=bool(torch.isfinite(restored).all())))
                raw=torch.cat(packed)
                if store is None:
                    store=torch.empty((64,raw.numel()),dtype=torch.uint8,pin_memory=True)
                    self.specs[4]=specs
                store[e].copy_(raw)
            self.layers[l,4]=store
            self.hashes[str(l)]=hashlib.sha256(memoryview(store.numpy())).hexdigest()
            # Real execution uses packed masters; release CPU BF16 parameters
            # after quantizing the whole layer, without touching checkpoint files.
            del matrices,packed,raw,w,restored,base
            for p in parts.values():p.data=torch.empty(0,dtype=torch.bfloat16)
            emit(dict(stage='quantize_int4',layer=l,layers=26,seconds=time.perf_counter()-started))
        self.bytes=sum(x.numel() for x in self.layers.values())
        self.per_expert={4:self.layers[1,4].shape[1]}
        return dict(seconds=time.perf_counter()-started,pinned_bytes=self.bytes,
            hashes=self.hashes,per_expert_bytes=self.per_expert,errors=self.matrix_errors,
            CPU_BF16_routed_parameters_released=True)


@contextlib.contextmanager
def predictor_scope():
    from .cpu_incremental_live import installed as incremental
    from .cpu_klook_runtime import installed as look
    with incremental(),look(1,6):yield


def build(job,guard):
    import torch
    from .deepseek_13gb_assembly_v2 import configure_allocator_cap,load_fixed_deepseek_cpu,move_nonrouted_to_cuda
    from .gamma_13g_experiment_v2 import memory_plan,_probe,REVISION
    from .cuda_driver_uuid import verify_current_cuda_uuid
    from .cache_ablation_gpu import _apply_precision
    from .joint_adapters import decoder_spec
    from .cpu_background_inputs import load_inputs
    from .cpu_prefetch_core import CpuHistory
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_single_cpu_core import CpuGateBank
    from .cpu_background_actor import InputSlots
    from .gamma_async_lifecycle import StableGpuArena
    started=time.perf_counter();_apply_precision(torch);torch.set_num_threads(1);torch.manual_seed(17)
    plan=memory_plan();probe=_probe()
    cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,expected_torch_git=probe['torch_git_commit'])
    torch.cuda.current_stream();verify_current_cuda_uuid(torch,guard.latest['uuid'])
    model,tokenizer,layout,proof=load_fixed_deepseek_cpu(job['model_path'],revision=REVISION,plan=plan,allocator_receipt=cap)
    move_nonrouted_to_cuda(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,observe=guard)
    spec,modules=decoder_spec(model,'deepseek');masters=Q4Masters()
    quant=masters.build(model,layout,guard,lambda r:print(__import__('json').dumps(r),flush=True))
    records,prepared,source,precision,reference=load_inputs(job)
    history=CpuHistory(records,CpuGammaGate(CpuGateBank.from_checkpoint(job['model_path'])),lease_path=job['lease_path'])
    M=torch.cuda.current_stream();C=torch.cuda.Stream();H=torch.cuda.Stream()
    ctx=SimpleNamespace(torch=torch,model=model,tokenizer=tokenizer,modules=modules,spec=spec,
        masters=masters,M=M,C=C,H=H,lease=job['lease_path'],guard=guard,history=history,
        prepared=prepared,pool=InputSlots(torch,C),snapshots=StableGpuArena(M),layout=layout,
        arena=torch.empty((256,masters.per_expert[4]),dtype=torch.uint8,device=M.device),
        working=torch.empty((4224,2048),dtype=torch.bfloat16,device=M.device))
    ctx.setup=dict(model=proof,quantization=quant,source=source,precision=precision,
        reference=reference,seconds=time.perf_counter()-started,slots=256,
        layer_counts=layer_counts(),cache_payload_bytes=ctx.arena.numel(),
        GPU_allocated=torch.cuda.memory_allocated(),GPU_reserved=torch.cuda.memory_reserved(),
        history_requests=len(records),history_precision='original BF16 values/FP32 keys; not quantized',
        quantization_scope='routed expert matrices only; no INT2/ARC/extra candidates')
    return ctx


class CacheFacade:
    """Global admission/demand priority, existing per-layer LRU storage."""
    def __init__(self,caches):self.caches=caches;self.last_prefetch_submission=None;self.coordinator=None
    def resident(self,key):return self.caches[key[0]].resident(key)
    def prefetch(self,key,*,protected=()):
        if self.coordinator.demand_waiters:return False
        cache=self.caches[key[0]];started=cache.prefetch(key,protected=protected)
        if started:self.last_prefetch_submission=cache.last_prefetch_submission
        return started


class Coordinator:
    def __init__(self,run,enabled):
        from .cpu_background_runtime import BackgroundArbiter
        self.run=run;self.demand_waiters=0
        self.facade=CacheFacade(run.caches);self.facade.coordinator=self
        self.arbiter=BackgroundArbiter(run.rid,self.facade,execution_context=run.torch.inference_mode) if enabled else None
        self.condition=self.arbiter.condition if enabled else threading.Condition()
    def gate(self,phase,step,layer):
        if self.arbiter is not None and phase=='decode':self.arbiter.close_gate(step,layer)
        return None


class Live(Execution):
    """Reuse packed expert math; independently attach the unchanged local core."""
    def __init__(self,ctx,item,method,*,audit=False,capture=False):
        from .fate_paper_cache import PackedTransfer,create_caches
        self.ctx=ctx;self.torch=ctx.torch;self.model=ctx.model;self.modules=ctx.modules
        self.masters=ctx.masters;self.M,self.C,self.H=ctx.M,ctx.C,ctx.H
        self.lease=ctx.lease;self.method=method;self.rid=item['id'];self.calls=0
        self.phase='setup';self.step=-1;self.int2_rate=0.;self.profile=False;self.bf16_reference=False
        self.audit=audit;self.audit_checks=0;self.capture=capture
        self.enabled=method=='local_prefetch';self.handles=[];self.originals={}
        self.transport=PackedTransfer(ctx.masters,ctx.H,self)
        _,self.caches=create_caches(ctx.torch,ctx.masters,layer_counts(),self.transport,arc=False,arena=ctx.arena)
        self.working=ctx.working;self.coordinator=Coordinator(self,self.enabled)
        self.predictor=SimpleNamespace(rows=[],peak=0);self.truth=[];self.computations=[]
        self.trace={k:[] for k in ('a','ffn','z')};self.source_z={};self.actor=None;self.observer=None
        self._capture_handles=[];self.prediction_checks=0;self.source_checks=0
        if self.enabled:
            from . import cpu_background_actor as background
            from .gamma_async_trial import CpuSinkRequest
            ctx.pool.begin_request();ctx.snapshots.begin_request(self.rid)
            self.inner=ctx.history.for_request(ctx.prepared[self.rid][0],audit=audit)
            # The actor's old smoke callback expects BF16 trajectory truth.
            # Keep it disabled; audit INT4-native z and predictions independently.
            class Delivery(CpuSinkRequest):
                def first(wrapper,layer,z):
                    if audit:
                        expected=self.reference[wrapper.step,layer]
                        actual=wrapper.inner.first(layer,z)
                        from .five_core_evaluation import _tensor_sha
                        if (actual['candidate']!=expected['candidate'] or actual['fallback_reason']!=expected['fallback_reason']
                            or actual['ids']!=expected['ids'] or _tensor_sha(actual['state'])!=expected['state_sha256']):
                            raise ValueError('INT4 live CPU prediction differs from serial same-input reference')
                        if not self.torch.equal(z,self.source_z[wrapper.step,layer].cpu().reshape(-1)):
                            raise ValueError('Incrementally reconstructed residual differs from INT4 native z')
                        self.prediction_checks+=1;self.source_checks+=1
                        wrapper.sink(dict(request_id=self.rid,decode_step=wrapper.step,target_layer=layer),actual['ids'])
                        return actual
                    return super().first(layer,z)
            wrapped=Delivery(self.inner,self.coordinator.arbiter.submit,self.rid)
            self.actor=background.BackgroundActor(wrapped,ctx.pool,lease_path=self.lease)
            self.observer=background.PublishObserver(ctx.model,ctx.spec,ctx.modules,self.actor,
                target_layers=tuple(range(2,27)),lease_path=self.lease,arena=ctx.snapshots,pool=ctx.pool)

    def _pre(self,module,args,kwargs):
        check_lease(self.lease)
        if self.calls:
            if self.calls==1:self.M.synchronize();self.decode_start=time.perf_counter_ns()
            self.phase='decode';self.step=self.calls-1
        else:self.phase='prefill';self.prefill_start=time.perf_counter_ns()
        self.calls+=1

    def start_request(self,rid,*,audit=False):
        if rid!=self.rid:raise ValueError('Request identity changed')
        self.audit=audit

    def install(self):
        self.handles=[self.model.register_forward_pre_hook(self._pre,with_kwargs=True)]
        for l in range(1,27):
            experts=self.modules[l][2].experts;self.originals[l]=vars(experts).get('forward')
            def forward(obj,hidden,ids,weights,layer=l):return self.experts(layer,obj,hidden,ids,weights)
            experts.forward=types.MethodType(forward,experts)
        if self.capture:
            for l in range(27):
                for key,mod in [('a',self.modules[l][1]),('ffn',self.modules[l][2])]:
                    def output(module,args,out,kind=key,layer=l):
                        if self.phase=='decode':
                            if layer==0:self.trace[kind].append([])
                            x=out[0] if isinstance(out,tuple) else out
                            self.trace[kind][-1].append(x.detach().reshape(-1).clone())
                    self.handles.append(mod.register_forward_hook(output))
                if l:
                    def before(module,args,layer=l):
                        if self.phase=='decode':
                            if layer==1:self.trace['z'].append([])
                            self.trace['z'][-1].append(args[0].detach().reshape(-1).clone())
                    self.handles.append(self.modules[l][3].register_forward_pre_hook(before))
        if self.enabled:
            if self.audit:
                for l in range(1,26):
                    def before(module,args,source=l):
                        if self.phase=='decode':self.source_z[self.step,source+1]=args[0].detach().clone()
                    self.handles.append(self.modules[l][3].register_forward_pre_hook(before))
            for l in range(2,27):
                def early(module,args,layer=l):
                    if self.phase=='decode':self.coordinator.arbiter.close_early(self.step,layer)
                self.handles.append(self.modules[l][2].gate.register_forward_pre_hook(early,prepend=True))
            self.observer.__enter__()
        return self

    def finish_request(self):
        self.M.synchronize();ready=time.perf_counter_ns()
        if self.enabled:
            rows,self.queue_stats=self.actor.finish();self.C.synchronize()
            self.ctx.pool.end_request(self.actor)
            self.ctx.snapshots.end_request(self.step+1,actor=self.actor,consumer_streams=[self.C])
            self.inner.end_request();self.predictor.rows=rows
            self.prefetch_events=self.coordinator.arbiter.finish(expected_predictions=(self.step+1)*25)
        else:self.queue_stats={};self.prefetch_events=[]
        for _,token in self.transport.records:token.synchronize()
        return ready,time.perf_counter_ns()

    def close(self):
        if self.actor is not None and not self.actor.closed:self.actor.finish()
        if self.coordinator.arbiter is not None:self.coordinator.arbiter.stop_background()
        self.M.synchronize();self.C.synchronize();self.H.synchronize()
        if self.observer is not None:self.observer.__exit__(None,None,None)
        for h in self.handles:h.remove()
        for l,old in self.originals.items():
            experts=self.modules[l][2].experts
            if old is None:vars(experts).pop('forward',None)
            else:experts.forward=old
        for cache in self.caches.values():cache.close()
        self.transport.state=None;self.coordinator.run=None;self.working=None
        self.actor=self.observer=None;self.handles=[];self.originals={}


def reference(ctx,trace,rid):
    """Serial evaluator over genuine INT4 inputs; never uses BF16 labels."""
    from .five_core_evaluation import _tensor_sha
    from .cpu_incremental_actor import RealResidual
    request=ctx.history.for_request(ctx.prepared[rid][0],audit=True);rows={};residual=RealResidual()
    with ctx.torch.inference_mode():
        for t in range(len(trace['a'])):
            request.begin_token(t);residual.begin_token(t)
            for l in range(2,27):
                m,a=trace['ffn'][t,l-2],trace['a'][t,l-1]
                z=residual.accept(l,m,a,trace['z'][t,0] if l==2 else None)
                if not ctx.torch.equal(z,trace['z'][t,l-2]):raise ValueError('INT4 residual reference mismatch')
                request.reveal('ffn',l-2,m);request.reveal('a',l-1,a)
                value=request.first(l,z)
                rows[t,l]=dict(ids=value['ids'],candidate=value['candidate'],fallback_reason=value['fallback_reason'],
                    state_sha256=_tensor_sha(value['state']))
            request.reveal('ffn',25,trace['ffn'][t,25]);request.reveal('a',26,trace['a'][t,26])
            request.finish_token();residual.finish_token()
    request.end_request();return rows
