"""Guarded GPU worker: capture metadata after prefill, never run decode.

The launcher supplies the original frozen v3 timing identity and a live lease.
Each arm is scoped, fully drained and its 640 slot tensors proven released
before its metadata receipt commits or the next arm starts.
"""
import gc
import hashlib
import sys
import time
import weakref
from pathlib import Path

from .common import atomic_json,check_lease,read_json,sha_file
from .local_single_pipeline import REVISION,budget,check_stage,check_worker_receipt,verify
from .prefill_cache_snapshot_v1 import POLICIES,capture_metadata

ROOT=Path('/opt/moe/data/results/prefill_cache_snapshot_v1')
STAGE='prefill_cache_capture'
TIMING_ROOT=Path('/opt/moe/data/results/deepseek_layer_distance_timing_v3')
TIMING_STAGE='layer_distance_timing'


def item_folder(rid,policy):
    if not isinstance(rid,str) or not rid or policy not in POLICIES:raise ValueError('Invalid snapshot identity')
    return ROOT/STAGE/'requests'/hashlib.sha256((rid+'\0'+policy).encode()).hexdigest()[:24]


def verify_prior(job):
    from .deepseek_layer_distance_timing_v3 import validate_sources,validate_distance_prior
    record=read_json(TIMING_ROOT/'run_config.json');verify(record,TIMING_ROOT)
    if (sha_file(TIMING_ROOT/'run_config.json')!=job['timing_config_sha256'] or
            not check_stage(TIMING_ROOT,TIMING_STAGE,record['identity'])):
        raise ValueError('Frozen v3 timing stage differs or incomplete')
    receipt=check_worker_receipt(TIMING_ROOT,TIMING_STAGE,record['identity'])
    if sha_file(receipt)!=job['timing_receipt_sha256']:raise ValueError('Frozen timing receipt differs')
    validate_distance_prior(record)
    manifest,rows,metas,ids=validate_sources(record)
    if len(ids)!=5 or ids!=job['request_ids']:raise ValueError('Fixed five request IDs differ')
    return record,manifest,rows,metas,ids


def arm(policy,rid,*,model,tokenizer,layout,plan,cap,move,index,history_by_id,rows,metas,guard,job):
    import torch
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext,allocate_expert_cache
    from .deepseek_13gb_local_prefetch import LocalFirstPrefetch
    from .deepseek_layer_distance_real_smoke import adopt_empty_distance_cache,cleanup_unclosed_cache
    from .deepseek_layer_distance_timing_v3 import adopt_empty_segmented_cache
    from .deepseek_layer_distance_adapter_v2 import (LayerDistancePhaseHooks,PhaseAwarePrefetchProxy,
        layer_distance_cached_experts_forward)
    cache=None;observer=None
    try:
        guard();check_lease(job['lease_path'])
        meta=metas[rid];tokens=tokenizer.encode(rows[rid]['prompt'],add_special_tokens=True,truncation=False)
        if tokens!=meta['input_ids'] or len(tokens)!=meta['prompt_length']:
            raise ValueError('Frozen prompt token IDs differ')
        cache,_=allocate_expert_cache(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,move_receipt=move,observe=guard)
        base_ref=weakref.ref(cache);slot_refs=[weakref.ref(value) for slot in cache._slots for value in slot.value]
        if policy=='segmented192_first1':
            original=cache;cache=adopt_empty_segmented_cache(original,observe=guard);del original
        elif policy=='distance_first1':
            original=cache;cache=adopt_empty_distance_cache(original,observe=guard);del original
        cache_ref=weakref.ref(cache)
        predictor=index.for_request({'id':rid,'document_group':history_by_id[rid]['document_group']},capacity=64)
        with torch.inference_mode(),LayerDistancePhaseHooks(model,cache,observe=guard) as phase:
            def runner(experts,layer,hidden,ids,weights,actual_cache):
                return layer_distance_cached_experts_forward(experts,layer,hidden,ids,weights,actual_cache,controller=phase)
            observer=LocalFirstPrefetch(predictor,PhaseAwarePrefetchProxy(cache,phase),limit=1,observe=guard).attach(model)
            try:
                with CachedExpertForwardContext(model,cache,layout=layout,runner=runner):
                    inp=torch.tensor([tokens],dtype=torch.long,device='cuda:0');mask=torch.ones_like(inp)
                    phase.begin_forward('prefill')
                    output=model(input_ids=inp,attention_mask=mask,use_cache=True)
                    phase.end_forward();first=int(output.logits[:,-1,:].argmax(dim=-1).item())
                    if output.past_key_values is None or output.past_key_values.get_seq_length()!=len(tokens):
                        raise ValueError('Actual prefill KV length differs')
                    if first!=meta['generated_token_ids'][0]:raise ValueError('Prefill greedy token differs from frozen run')
                    snapshot=capture_metadata(cache,phase,observer,policy=policy,request_id=rid,
                        prompt_length=len(tokens),first_token=first,kv_length=output.past_key_values.get_seq_length())
            finally:observer.detach()
        snapshot['source']={'revision':REVISION,'timing_config_sha256':job['timing_config_sha256'],
            'timing_receipt_sha256':job['timing_receipt_sha256'],
            'input_text_sha256':rows[rid]['text_sha256'],'native_metadata_sha256':
                next(x['metadata_sha256'] for x in job['trace_manifest'] if x['id']==rid),
            'native_trace_sha256':next(x['trace_sha256'] for x in job['trace_manifest'] if x['id']==rid)}
        return snapshot,base_ref,cache_ref,slot_refs
    finally:
        try:
            if observer is not None:observer.detach()
        finally:
            active_error=sys.exc_info()[1];was_open=cache is not None and not cache.closed
            try:cleanup_unclosed_cache(cache)
            except BaseException as error:
                if active_error is not None:
                    active_error.add_note('Snapshot cache abort failed: '+repr(error));raise active_error from error
                raise
            if was_open and active_error is None:raise RuntimeError('Prefill cache was not closed')


def run(job):
    from .deepseek_13gb_native_smoke_v5 import (TOTAL_LIMIT_BYTES,EXPERT_BYTES,SampledMemoryGuard,
        nvml_compute_processes,validate_cap_probe_prior)
    from .deepseek_13gb_assembly_v2 import MemoryPlan,configure_allocator_cap,load_fixed_deepseek_cpu,move_nonrouted_to_cuda
    from .deepseek_13gb_local_prefetch import verify_gatebank_against_native
    from .deepseek_layer_distance_timing_v3 import verify_resource_release
    from .cache_transfer_probe import nvml_snapshot,enforce_device_limit
    from .cuda_driver_uuid import verify_current_cuda_uuid
    if (not isinstance(job,dict) or job.get('stage')!=STAGE or job.get('gpu') is not True
            or job.get('model_revision')!=REVISION or not job.get('lease_path') or job.get('output_dir')!=str(ROOT)):
        raise ValueError('Expected guarded snapshot-only GPU job')
    record,manifest,rows,metas,ids=verify_prior(job)
    job['trace_manifest']=manifest['traces']
    check_lease(job['lease_path']);budget(16<<20,execution=Path(job['execution_dir']))
    cap_prior=validate_cap_probe_prior(record)
    guard=SampledMemoryGuard(nvml_snapshot,enforce_device_limit,job['lease_path'],
        process_snapshot=nvml_compute_processes,fault_path=ROOT/(STAGE+'_fatal.json')).start()
    try:
        import torch
        from .history_capture_v2 import GateBank,runtime_precision
        from .five_core_live import _records
        from .safe_local_index import SafeSharedLocalIndex
        if torch.__version__!='2.11.0+cu130' or torch.version.cuda!='13.0':raise ValueError('Pinned runtime differs')
        if any(runtime_precision()!=metas[r]['identity']['binding']['precision'] for r in ids):
            raise ValueError('Frozen numerical precision differs')
        plan=MemoryPlan(fixed_nonrouted_bytes=3_000_000_000,per_expert_bytes=EXPERT_BYTES,expert_slots=320,
            pinned_staging_slots=2,external_context_reserve=2_000_000_000,kv_reserve=900_000_000,
            workspace_reserve=800_000_000,prediction_reserve=300_000_000,allocator_slack=400_000_000,
            total_gpu_limit=TOTAL_LIMIT_BYTES)
        guard();cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,expected_torch_git=cap_prior['torch_git_commit'])
        torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize('cuda:0')
        binding=verify_current_cuda_uuid(torch,guard.latest['uuid'])
        if cap.physical_bytes!=cap_prior['device_total_bytes'] or binding['cuda_uuid']!=cap_prior['cuda_uuid']:
            raise ValueError('GPU identity differs from allocator probe')
        torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(17);model,tokenizer,layout,proof=load_fixed_deepseek_cpu(job['model_path'],revision=REVISION,
            plan=plan,allocator_receipt=cap)
        move=move_nonrouted_to_cuda(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,observe=guard)
        from .deepseek_layer_distance_timing_v3 import SOURCE
        history=_records(manifest,'local_first',SOURCE);history_by_id={x['id']:x for x in history}
        gate=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
        gate_audit=verify_gatebank_against_native(model,gate,observe=guard)
        index=SafeSharedLocalIndex(history,gate,lease_path=job['lease_path'])
        done=[]
        for rid in ids:
            for policy in POLICIES:
                guard();check_lease(job['lease_path']);folder=item_folder(rid,policy)
                if folder.exists():raise FileExistsError('Preserve prior snapshot or partial arm')
                torch.cuda.synchronize();before=int(torch.cuda.memory_allocated());reserved_before=int(torch.cuda.memory_reserved())
                snapshot,base_ref,cache_ref,slot_refs=arm(policy,rid,model=model,tokenizer=tokenizer,layout=layout,
                    plan=plan,cap=cap,move=move,index=index,history_by_id=history_by_id,rows=rows,metas=metas,guard=guard,job=job)
                collected=gc.collect();torch.cuda.synchronize();guard()
                after=int(torch.cuda.memory_allocated());reserved_after=int(torch.cuda.memory_reserved())
                release=verify_resource_release(policy,base_ref,cache_ref,slot_refs,before,after,reserved_before,reserved_after,collected)
                check_lease(job['lease_path']);budget(1<<20,execution=Path(job['execution_dir']))
                atomic_json(folder/'snapshot.json',snapshot);atomic_json(folder/'resource_release.json',release)
                atomic_json(folder/'complete.json',{'passed':True,'request_id':rid,'policy':policy,
                    'snapshot_sha256':sha_file(folder/'snapshot.json'),'resource_sha256':sha_file(folder/'resource_release.json')})
                done.append({'request_id':rid,'policy':policy,'receipt':str((folder/'complete.json').relative_to(ROOT)),
                             'receipt_sha256':sha_file(folder/'complete.json')})
        if len(done)!=15:raise RuntimeError('Snapshot request/policy coverage incomplete')
        peaks={'allocated_bytes':int(torch.cuda.max_memory_allocated(0)),
               'reserved_bytes':int(torch.cuda.max_memory_reserved(0))}
        if peaks['reserved_bytes']>cap.stored_limit_bytes:raise RuntimeError('Allocator peak exceeds checked cap')
        sampled=guard.stop();summary=ROOT/STAGE/'summary.json'
        atomic_json(summary,{'passed':True,'stage':STAGE,'source_timing_identity':record['identity'],
            'request_ids':ids,'policies':list(POLICIES),'items':done,'cuda_nvml_device_binding':binding,
            'model_proof':proof,'gatebank_audit':gate_audit,'allocator_cap':vars(cap),'memory_plan':vars(plan),'torch_peaks':peaks,
            'runtime':{'torch':torch.__version__,'cuda':torch.version.cuda,'precision':runtime_precision()},
            'sampled_memory':sampled,'scope':'prefill only; no decode and no timing conclusion',
            'observations_not_atomic':True,'memory_scope':'13e9 target; finite-rate device sampling cannot prove instantaneous maximum'})
        atomic_json(ROOT/'receipts'/(STAGE+'.json'),{'passed':True,'stage':STAGE,'source_timing_identity':record['identity'],
            'summary_sha256':sha_file(summary),'items':done})
    finally:
        guard.stop_event.set()
        if guard.thread is not None:guard.thread.join(timeout=10)
        if guard.watchdog is not None:guard.watchdog.join(timeout=10)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__=='__main__':main()
