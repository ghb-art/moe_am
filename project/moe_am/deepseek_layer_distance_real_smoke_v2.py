"""One-shot guarded real-model correctness smoke for distance replacement.

Four arms use identical phase instrumentation: LRU/distance x demand/first1.
Original LocalFirst fires only from the prior layer's post-attention RMSNorm
pre-hook; a separate verifier checks the exact same z against the saved native
residual. Three decode steps are diagnostic only and are not a timing result.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time

from .common import atomic_json,check_lease,now,read_json,sha_file
from .local_single_pipeline import REVISION,budget,validate_config,verify
from .deepseek_13gb_lru_timing_v4 import (ROOT as PRIOR_ROOT,SMOKE_REQUEST_ID,
    cache_stats_delta,validate_sources,validate_segmented_prior,validate_prediction_reference)
from .deepseek_13gb_demand_overlap_smoke import (validate_prerequisites as validate_old_prerequisites,
    ResidualVerifier)
from .deepseek_13gb_native_smoke_v5 import (EXPERT_BYTES,TOTAL_LIMIT_BYTES,SampledMemoryGuard,
    TraceVerifier,nvml_compute_processes,validate_cap_probe_prior)
from .cuda_driver_uuid import verify_current_cuda_uuid
from .deepseek_13gb_local_prefetch import LocalFirstPrefetch

ROOT=Path('/opt/moe/data/results/deepseek_layer_distance_real_smoke_v2')
STAGE='layer_distance_real_smoke_v2'
CONTRACT_RECEIPT=Path('/opt/moe/data/execution/deepseek_layer_distance_adapter_v2_contracts/tests/complete.json')
POLICIES={'lru_demand':0,'lru_first1':1,'distance_demand':0,'distance_first1':1}
STEPS=3;LAYERS=26


def validate_job(job):
    if (job.get('stage')!=STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()
            or job.get('model_revision')!=REVISION or not job.get('identity') or not job.get('run_config_path')):
        raise ValueError('Expected dedicated guarded layer-distance smoke')
    return True


def validate_prerequisites(record):
    from .deepseek_layer_distance_adapter_v2_tests import NAMES,PROJECT,TEST_COUNT
    old=validate_old_prerequisites(record)
    inputs=record.get('inputs',{})
    if (CONTRACT_RECEIPT.is_symlink() or not CONTRACT_RECEIPT.is_file()
            or inputs.get(str(CONTRACT_RECEIPT))!=sha_file(CONTRACT_RECEIPT)):
        raise ValueError('V2 adapter CPU contract receipt is not SHA-bound')
    receipt=read_json(CONTRACT_RECEIPT);sources=receipt.get('source_sha256')
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('test_count')!=TEST_COUNT or not isinstance(sources,dict)
            or set(sources)!={str(PROJECT/name) for name in NAMES}):
        raise ValueError('V2 fixed-image CPU contracts incomplete')
    for name,digest in sources.items():
        if sha_file(name)!=digest:raise ValueError('V2 source differs from CPU receipt: '+name)
    log=Path(receipt['attempt'])/'worker.log'
    if log.is_symlink() or not log.is_file() or sha_file(log)!=receipt.get('worker_log_sha256'):
        raise ValueError('V2 contract log differs')
    text=log.read_text()
    if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
        raise ValueError('V2 CPU contract log incomplete')
    return {'old':old,'v2_contract_receipt_sha256':sha_file(CONTRACT_RECEIPT),
            'v2_contract_log_sha256':sha_file(log)}


def adopt_empty_distance_cache(base,*,observe):
    """Move ownership of the exact 320 original slots and two pinned stages."""
    from .expert_cache_runtime import ExpertSlotCache
    from .expert_cache_layer_distance import LayerDistanceExpertSlotCache
    if type(base) is not ExpertSlotCache or not callable(observe):
        raise ValueError('Expected a fresh allocated base cache')
    base._check();observe()
    if (len(base._slots)!=320 or base._by_key or base.slot_bytes!=EXPERT_BYTES
            or base.payload_bytes!=320*EXPERT_BYTES or base.cache_budget_bytes!=320*EXPERT_BYTES
            or any(s.key is not None or s.pins or s.transfer is not None or s.fences for s in base._slots)
            or any(base.stats.values()) or getattr(base.transport,'closed',False)
            or getattr(base.transport,'poisoned',False)
            or len(getattr(base.transport,'staging_slots',()))!=2
            or len(getattr(base.transport,'pending',()))!=2
            or getattr(base.transport,'pinned_payload_bytes',None)!=2*EXPERT_BYTES
            or any(x is not None for x in getattr(base.transport,'pending',()))):
        raise ValueError('Only the empty 320-slot/two-stage cache can be adopted')
    slots=[slot.value for slot in base._slots]
    cache=LayerDistanceExpertSlotCache(slots,slot_bytes=base.slot_bytes,
        cache_budget_bytes=base.cache_budget_bytes,transport=base.transport)
    if (cache.payload_bytes!=base.payload_bytes or cache.transport is not base.transport
            or any(cache._slots[i].value is not slots[i] for i in range(320))):
        raise RuntimeError('Distance adoption changed GPU slot ownership')
    # Guard before retiring the original owner.  If it raises, the caller
    # still owns the original open cache and can poison/drain it safely.
    observe();base.closed=True
    return cache


def cleanup_unclosed_cache(cache):
    """Drain a cache whenever installation failed before context ownership.

    abort itself refuses unproven active leases and preserves poison/resources
    on a drain failure. The caller must discard the worker in that case.
    """
    if cache is None or cache.closed:
        return
    cache.poisoned=True
    cache.abort()


def validate_trial(policy,limit,stats_before,stats_after,transport_before,transport_after,
                   predicted,pre_norm_coords,first_coords,*,steps=STEPS):
    if policy not in POLICIES or POLICIES[policy]!=limit or type(limit) is not int:
        raise ValueError('Unknown distance/LRU smoke arm')
    if (type(steps) is not int or steps<1 or type(transport_before) is not int
            or type(transport_after) is not int or transport_before<0 or transport_after<transport_before):
        raise ValueError('Invalid smoke/transport counters')
    expected={(s,l) for s in range(steps) for l in range(2,27)}
    if not isinstance(pre_norm_coords,(list,tuple)) or len(pre_norm_coords)!=len(expected) or set(pre_norm_coords)!=expected:
        raise ValueError('Incomplete exact pre-normalization z coverage')
    wanted=expected if limit else set()
    if not isinstance(first_coords,(list,tuple)) or len(first_coords)!=len(wanted) or set(first_coords)!=wanted:
        raise ValueError('LocalFirst did not use exact norm-pre z triggers')
    delta=cache_stats_delta(stats_before,stats_after)
    if delta['demand_hits']+delta['demand_misses']!=steps*LAYERS*6:
        raise ValueError('Native decode demand differs from 26 x Top6')
    if not isinstance(predicted,list):raise ValueError('Prediction events missing')
    seen=set();starts=skips=0
    for event in predicted:
        if not isinstance(event,dict):raise ValueError('Malformed prediction event')
        step,layer=event.get('step'),event.get('layer')
        if type(step) is not int or type(layer) is not int or (step,layer) not in wanted or (step,layer) in seen:
            raise ValueError('Invalid prediction coordinate')
        seen.add((step,layer));actions=event.get('actions')
        if not isinstance(actions,list) or len(actions)>1:raise ValueError('More than one prediction prefetch')
        for action in actions:
            if (not isinstance(action,dict) or type(action.get('started')) is not bool
                    or type(action.get('expert')) is not int or not 0<=action['expert']<64
                    or action.get('status') not in ('started_not_proven_complete','skipped')
                    or (action['status']=='started_not_proven_complete')!=action['started']):
                raise ValueError('Invalid predicted prefetch action')
            starts+=int(action['started']);skips+=int(not action['started'])
    if seen!=wanted or starts!=delta['prefetch_started'] or skips!=delta['prefetch_skipped']:
        raise ValueError('Prediction versus cache counters differ')
    if transport_after-transport_before!=delta['demand_misses']+delta['prefetch_started']:
        raise ValueError('Physical loads do not equal demand misses plus prediction loads')
    return {'cache_delta':delta,'physical_loads':transport_after-transport_before,
            'norm_pre_checks':len(pre_norm_coords),'actual_first_checks':len(first_coords)}


class ZTriggerVerifier:
    """Pre-norm hooks audit true z and the exact tensor passed to LocalFirst."""
    def __init__(self,model,reference,phase,*,observe):
        self.model,self.reference,self.phase,self.observe=model,reference,phase,observe
        self.step=None;self.pending={};self.norm_coords=[];self.first_coords=[];self.handles=[]

    def _pre(self,source,args,kwargs):
        if self.step is None:return
        import torch
        from .adapters import hidden_input
        self.observe();target=source+1;coord=(self.step,target);z=hidden_input(args,kwargs)
        if (self.phase.active!='decode' or self.phase.awaiting!=source or not self.phase.window_open
                or self.phase.gate_started or coord in self.pending or coord in self.norm_coords
                or z.dtype!=torch.bfloat16 or tuple(z.shape)!=(1,1,2048)):
            raise RuntimeError('True pre-norm z did not arrive at legal E0')
        expected=self.reference['router_residual'][self.step,source-1]
        lhs=z.detach().reshape(-1).cpu().contiguous().view(torch.int16)
        rhs=expected.detach().reshape(-1).cpu().contiguous().view(torch.int16)
        if not torch.equal(lhs,rhs):raise ValueError('True E0 z differs from saved native residual')
        self.pending[coord]=(z.data_ptr(),tuple(z.shape),z.dtype,tuple(z.stride()),z.storage_offset(),z.device)
        self.norm_coords.append(coord)

    def first(self,target,z):
        coord=(self.step,target)
        if (coord not in self.pending or coord in self.first_coords
                or (z.data_ptr(),tuple(z.shape),z.dtype,tuple(z.stride()),z.storage_offset(),z.device)!=self.pending[coord]
                or self.phase.awaiting!=target-1 or not self.phase.window_open or self.phase.gate_started):
            raise RuntimeError('LocalFirst used something other than true pre-norm z')
        self.first_coords.append(coord)

    def __enter__(self):
        try:
            for source in range(1,26):
                def pre(_m,args,kwargs,_s=source):self._pre(_s,args,kwargs)
                self.handles.append(self.model.model.layers[source].post_attention_layernorm.register_forward_pre_hook(pre,with_kwargs=True))
            return self
        except BaseException:
            self.__exit__(None,None,None);raise

    def __exit__(self,_type,_error,_traceback):
        for handle in self.handles:handle.remove()
        self.handles.clear();self.pending.clear()
        return False


class AuditedLocalFirst(LocalFirstPrefetch):
    def __init__(self,*args,z_audit,**kwargs):
        self.z_audit=z_audit
        super().__init__(*args,**kwargs)
    def first(self,target,z):
        if self.step is not None:
            self.z_audit.first(target,z)
        return super().first(target,z)


def verify_resource_release(policy,cache_ref,adopted_cache_ref,slot_refs,before_alloc,after_alloc,
                            before_reserved,after_reserved,collected):
    """Require physical slot/owner destruction without clearing the allocator."""
    counters=(before_alloc,after_alloc,before_reserved,after_reserved,collected)
    if (policy not in POLICIES or any(type(x) is not int or x<0 for x in counters)
            or not callable(cache_ref) or not isinstance(slot_refs,list) or len(slot_refs)!=640
            or any(not callable(ref) for ref in slot_refs)
            or (adopted_cache_ref is not None and not callable(adopted_cache_ref))):
        raise ValueError('Invalid per-arm resource evidence')
    live_slots=sum(ref() is not None for ref in slot_refs)
    live_owners=int(cache_ref() is not None)+int(adopted_cache_ref is not None and adopted_cache_ref() is not None)
    if live_slots or live_owners or after_alloc>before_alloc:
        raise RuntimeError('Previous arm retained cache owner or GPU slot storage')
    return {'policy':policy,'allocated_before_bytes':before_alloc,'allocated_after_bytes':after_alloc,
        'reserved_before_bytes':before_reserved,'reserved_after_bytes':after_reserved,
        'live_slot_tensors':live_slots,'live_cache_owners':live_owners,'python_gc_collected':collected}


def run(job):
    validate_job(job);record=read_json(job['run_config_path']);verify(record,ROOT)
    if record.get('identity')!=job['identity']:raise ValueError('Frozen smoke identity differs')
    _,execution,_,_=validate_config(record['config'])
    check_lease(job['lease_path']);budget(32<<20,execution=execution)
    prior=validate_prerequisites(record);manifest,rows,metas,ids=validate_sources(record)
    if ids[0]!=SMOKE_REQUEST_ID:raise ValueError('Fixed first smoke request differs')
    validate_segmented_prior(record);prediction_prior=validate_prediction_reference(record,SMOKE_REQUEST_ID,manifest)
    cap_prior=validate_cap_probe_prior(record)
    from .cache_transfer_probe import nvml_snapshot,enforce_device_limit
    from .deepseek_13gb_assembly_v2 import (MemoryPlan,configure_allocator_cap,load_fixed_deepseek_cpu,
        move_nonrouted_to_cuda,allocate_expert_cache,CachedExpertForwardContext)
    from .deepseek_13gb_local_prefetch import verify_gatebank_against_native
    from .deepseek_layer_distance_adapter_v2 import (LayerDistancePhaseHooks,PhaseAwarePrefetchProxy,
        layer_distance_cached_experts_forward)
    guard=SampledMemoryGuard(nvml_snapshot,enforce_device_limit,job['lease_path'],
        process_snapshot=nvml_compute_processes,fault_path=ROOT/(STAGE+'_fatal.json')).start()
    try:
        import torch
        from safetensors import safe_open
        from .history_capture_v2 import GateBank,runtime_precision
        from .five_core_live import _records,_prediction_reference
        from .local_cross_layer_index import SharedLocalIndex
        if torch.__version__!='2.11.0+cu130' or torch.version.cuda!='13.0':raise ValueError('Pinned runtime differs')
        if runtime_precision()!=metas[SMOKE_REQUEST_ID]['identity']['binding']['precision']:
            raise ValueError('Native precision differs')
        plan=MemoryPlan(fixed_nonrouted_bytes=3_000_000_000,per_expert_bytes=EXPERT_BYTES,expert_slots=320,
            pinned_staging_slots=2,external_context_reserve=2_000_000_000,kv_reserve=900_000_000,
            workspace_reserve=800_000_000,prediction_reserve=300_000_000,allocator_slack=400_000_000,
            total_gpu_limit=TOTAL_LIMIT_BYTES)
        guard();cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,expected_torch_git=cap_prior['torch_git_commit'])
        torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize('cuda:0')
        binding=verify_current_cuda_uuid(torch,guard.latest['uuid'])
        if cap.physical_bytes!=cap_prior['device_total_bytes'] or binding['cuda_uuid']!=cap_prior['cuda_uuid']:
            raise ValueError('GPU identity differs from allocator probe')
        torch.cuda.reset_peak_memory_stats(0);torch.manual_seed(17);guard()
        model,tokenizer,layout,proof=load_fixed_deepseek_cpu(job['model_path'],revision=REVISION,
                                                              plan=plan,allocator_receipt=cap)
        move=move_nonrouted_to_cuda(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,observe=guard)
        source_root=PRIOR_ROOT.parent/'deepseek_five_core_comparison_v1'
        history=_records(manifest,'local_first',source_root);source=next(x for x in history if x['id']==SMOKE_REQUEST_ID)
        gatebank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
        gate_audit=verify_gatebank_against_native(model,gatebank,observe=guard)
        index=SharedLocalIndex(history,gatebank,lease_path=job['lease_path'])
        item=next(x for x in manifest['traces'] if x['id']==SMOKE_REQUEST_ID)
        with safe_open(item['trace_path'],framework='pt',device='cpu') as handle:
            names=('a','ffn','router_residual','router_logits','expert_weights','expert_ids',
                   'decode_steps','input_token_ids','next_token_ids')
            if not set(names)<=set(handle.keys()):raise ValueError('Frozen native trace is incomplete')
            reference={name:handle.get_tensor(name)[:STEPS].contiguous() for name in names}
        meta=metas[SMOKE_REQUEST_ID];expected=meta['generated_token_ids'];row=rows[SMOKE_REQUEST_ID]
        if (reference['decode_steps'].tolist()!=list(range(STEPS))
                or reference['input_token_ids'].tolist()!=expected[:STEPS]
                or reference['next_token_ids'].tolist()!=expected[1:STEPS+1]):
            raise ValueError('Frozen decode coordinates differ')
        import gc
        def _run_arm(policy,limit):
            guard();check_lease(job['lease_path'])
            predictor=index.for_request(source,capacity=64) if limit else None
            comparison=_prediction_reference(source_root,SMOKE_REQUEST_ID,'local_first',maximum=STEPS) if limit else None
            outputs=[];predicted=[];prefill_calls=0;started=time.perf_counter_ns();observer=None;cache=None
            try:
                cache,allocation=allocate_expert_cache(model,layout,'cuda:0',plan=plan,
                    allocator_receipt=cap,move_receipt=move,observe=guard)
                import weakref
                cache_ref=weakref.ref(cache)
                slot_refs=[weakref.ref(value) for slot in cache._slots for value in slot.value]
                if policy.startswith('distance_'):
                    base=cache;cache=adopt_empty_distance_cache(base,observe=guard);del base
                    adopted_cache_ref=weakref.ref(cache)
                else:adopted_cache_ref=None
                with torch.inference_mode(),LayerDistancePhaseHooks(model,cache,observe=guard) as phase:
                    def runner(experts,layer,hidden,actual_ids,actual_weights,real_cache):
                        nonlocal prefill_calls
                        if phase.active=='prefill':prefill_calls+=1
                        return layer_distance_cached_experts_forward(experts,layer,hidden,actual_ids,
                            actual_weights,real_cache,controller=phase)
                    with ZTriggerVerifier(model,reference,phase,observe=guard) as zaudit:
                        observer=AuditedLocalFirst(predictor,PhaseAwarePrefetchProxy(cache,phase),limit=limit,
                            observe=guard,check_prediction=comparison,z_audit=zaudit).attach(model)
                        try:
                            with CachedExpertForwardContext(model,cache,layout=layout,runner=runner):
                                with TraceVerifier(model,reference,decode_steps=STEPS,observe=guard) as verifier, \
                                        ResidualVerifier(model,steps=STEPS,observe=guard) as residual:
                                    tokens=tokenizer.encode(row['prompt'],add_special_tokens=True,truncation=False)
                                    if tokens!=meta['input_ids']:raise ValueError('Frozen input IDs differ')
                                    inp=torch.tensor([tokens],dtype=torch.long,device='cuda:0');mask=torch.ones_like(inp)
                                    phase.begin_forward('prefill')
                                    output=model(input_ids=inp,attention_mask=mask,use_cache=True);past=output.past_key_values
                                    phase.end_forward()
                                    if past is None or past.get_seq_length()!=len(tokens):raise ValueError('Prefill cache length differs')
                                    first=int(output.logits[:,-1,:].argmax(dim=-1).item())
                                    if first!=expected[0]:raise ValueError('Prefill greedy token differs')
                                    outputs.append(first)
                                    eos=model.generation_config.eos_token_id
                                    eos_ids=set(eos if isinstance(eos,(list,tuple)) else [eos]) if eos is not None else set()
                                    if (prefill_calls!=LAYERS or not cache._by_key
                                            or cache.stats['prefetch_started'] or cache.stats['prefetch_skipped']
                                            or zaudit.norm_coords or zaudit.first_coords):
                                        raise RuntimeError('Prefill must use no prediction or speculative prefetch')
                                    before=dict(cache.stats);transport_before=cache.transport.started
                                    for step in range(STEPS):
                                        if outputs[-1] in eos_ids:raise RuntimeError('Natural EOS before requested smoke decode')
                                        guard();observer.begin_decode(step);verifier.step=step;residual.step=step;zaudit.step=step
                                        inp=torch.tensor([[outputs[-1]]],dtype=torch.long,device='cuda:0')
                                        mask=torch.ones((1,len(tokens)+step+1),dtype=torch.long,device='cuda:0')
                                        phase.begin_forward('decode')
                                        output=model(input_ids=inp,attention_mask=mask,past_key_values=past,use_cache=True)
                                        past=output.past_key_values;phase.end_forward()
                                        if past.get_seq_length()!=len(tokens)+step+1:
                                            raise ValueError('Decode cache did not grow by exactly one')
                                        selected=int(output.logits[:,-1,:].argmax(dim=-1).item())
                                        if selected!=expected[step+1]:raise ValueError('Real generated token differs')
                                        outputs.append(selected);predicted.extend(observer.finish_decode())
                                    verifier.step=None;residual.step=None;zaudit.step=None
                                    counts=verifier.validate();residual_counts=residual.validate()
                                    if policy.startswith('distance_'):cache.assert_consistent()
                                    after=dict(cache.stats);transport_after=cache.transport.started
                                    accounting=validate_trial(policy,limit,before,after,transport_before,transport_after,
                                        predicted,zaudit.norm_coords,zaudit.first_coords,steps=STEPS)
                                    if comparison is not None and len(comparison.seen)!=STEPS*25:
                                        raise RuntimeError('LocalFirst old-event checks incomplete')
                                    if phase.decode_forwards!=STEPS:raise RuntimeError('Phase decode coverage differs')
                        finally:
                            observer.detach()
                torch.cuda.synchronize();guard()
                if outputs!=expected[:STEPS+1]:raise ValueError('Generated token sequence differs')
                result={'policy':policy,'prefill_moe_calls':prefill_calls,'generated_token_ids':outputs,
                    'last_token_is_eos':outputs[-1] in eos_ids,'cache_growth_verified':True,
                    'native_bitwise_counts':counts,'native_residual_arithmetic':residual_counts,
                    'old_local_prediction_checks':None if comparison is None else len(comparison.seen),
                    'old_local_events_sha256':None if comparison is None else comparison.events_sha256,
                    'diagnostic_wall_ns':time.perf_counter_ns()-started,'cache_allocation':allocation,
                    'stats_before_decode':before,'stats_after_decode':after,'accounting':accounting,
                    'predicted_events':predicted}
            finally:
                try:
                    if observer is not None:observer.detach()
                finally:
                    active_error=sys.exc_info()[1]
                    was_open=cache is not None and not cache.closed
                    try:
                        cleanup_unclosed_cache(cache)
                    except BaseException as cleanup_error:
                        if active_error is not None:
                            active_error.add_note('Expert cache abort failed: '+repr(cleanup_error))
                            raise active_error from cleanup_error
                        raise
                    if was_open and active_error is None:
                        raise RuntimeError('Expert context left an unclosed cache')
            return result,cache_ref,adopted_cache_ref,slot_refs
        trials=[];resources=[]
        for policy,limit in POLICIES.items():
            torch.cuda.synchronize();guard()
            before_alloc=int(torch.cuda.memory_allocated());before_reserved=int(torch.cuda.memory_reserved())
            trial,cache_ref,adopted_cache_ref,slot_refs=_run_arm(policy,limit)
            # Closure/hook cycles may delay destruction even after the arm's
            # scoped owner has returned. Collect Python cycles only; do not
            # clear CUDA allocator cache or change the configured cap.
            collected=gc.collect();torch.cuda.synchronize();guard()
            after_alloc=int(torch.cuda.memory_allocated());after_reserved=int(torch.cuda.memory_reserved())
            resources.append(verify_resource_release(policy,cache_ref,adopted_cache_ref,slot_refs,
                before_alloc,after_alloc,before_reserved,after_reserved,collected))
            trials.append(trial)
        peaks={'allocated_bytes':int(torch.cuda.max_memory_allocated(0)),'reserved_bytes':int(torch.cuda.max_memory_reserved(0)),
               'allocated_current_bytes':int(torch.cuda.memory_allocated(0)),'reserved_current_bytes':int(torch.cuda.memory_reserved(0))}
        if peaks['reserved_bytes']>cap.stored_limit_bytes:raise RuntimeError('Allocator peak exceeds checked cap')
        guard();sampled=guard.stop();summary_path=ROOT/STAGE/'summary.json'
        atomic_json(summary_path,{'passed':True,'identity':job['identity'],'completed_at':now(),
            'request_id':SMOKE_REQUEST_ID,'policies':trials,'arm_resource_release':resources,'prerequisites':prior,'prediction_prior':prediction_prior,
            'model_proof':proof,'gatebank_audit':gate_audit,'cuda_nvml_device_binding':binding,
            'allocator_cap':vars(cap),'memory_plan':vars(plan),'torch_peaks':peaks,'sampled_memory':sampled,
            'timing_scope':'Diagnostic only, no performance conclusion',
            'memory_scope':'13e9 target; sampled device-wide guard is not a hard instantaneous process limit'})
        check_lease(job['lease_path']);budget(1<<20,execution=execution)
        atomic_json(ROOT/'receipts'/(STAGE+'.json'),{'passed':True,'stage':STAGE,'identity':job['identity'],
            'completed_at':now(),'outputs':{str(summary_path.relative_to(ROOT)):sha_file(summary_path)}})
    finally:
        guard.stop_event.set()
        if guard.thread is not None:guard.thread.join(timeout=10)
        if guard.watchdog is not None:guard.watchdog.join(timeout=10)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))

if __name__=='__main__':main()
