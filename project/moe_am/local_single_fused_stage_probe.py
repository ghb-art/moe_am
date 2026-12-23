"""Guarded GPU real-trace comparison of fused and original incremental staging.

This diagnostic replays real saved branches on one CUDA stream; it does not
run a model forward or measure production asynchronous request latency.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import time

from .common import BusinessBusy, atomic_json, check_lease, now, read_json
from .five_core_prepare import TIMING_IDS
from .local_single_benchmark import _inputs, _reference, _stage_receipt, compare_event
from .local_single_pipeline import budget, verify
from .local_single_incremental_async import configure_private_cache, cache_inventory, REQUIRED_SOURCES

LAYERS=tuple(range(2,27))
PROBE_SOURCES = REQUIRED_SOURCES | frozenset({'moe_am/local_single_fused_stage.py',
    'moe_am/local_single_fused_stage_probe.py', 'tests/test_local_single_fused_stage.py'})


def _bits_equal(a,b):
    """Compare saved row bytes, including NaNs and signed zeros."""
    import torch
    if a.shape!=b.shape or a.dtype!=b.dtype:return False
    if a.dtype==torch.bfloat16:return torch.equal(a.view(torch.int16),b.view(torch.int16))
    if a.dtype==torch.float32:return torch.equal(a.view(torch.int32),b.view(torch.int32))
    return torch.equal(a,b)


def nonfinite_slot_probe(torch):
    """Compare eager and Triton slots using finite and adversarial raw bits.

    This deliberately synchronizes; neither these times nor allocations are
    representative of the production request path.
    """
    from .local_single_device import LayerRows
    from .local_single_fused_stage import stage_into_existing_slot
    e,h=64,2048
    def rows():
        return LayerRows(torch.empty((1,e),dtype=torch.float32,device='cuda'),
            torch.empty((1,e),dtype=torch.float32,device='cuda'),
            torch.empty((1,h),dtype=torch.bfloat16,device='cuda'),
            torch.empty((1,h),dtype=torch.bfloat16,device='cuda'),
            *[torch.empty((1,),dtype=torch.bool,device='cuda') for _ in range(4)])
    fields=('attention_key','old_moe_key','attention_value','moe_value',
            'attention_valid','old_moe_valid','attention_value_valid','moe_value_valid')
    cases=[]
    for mode in ('finite', 'nonfinite', 'noncontiguous'):
        # Strided sources explicitly exercise the layout accepted by eager.
        stride=2 if mode=='noncontiguous' else 1
        q=torch.arange(2*e*stride,dtype=torch.float32,device='cuda').reshape(2,e*stride)[:,::stride]
        valid=torch.tensor([True,False] if stride==1 else [True,False,False,False],device='cuda')[::stride]
        a=torch.arange(h*stride,dtype=torch.float32,device='cuda').to(torch.bfloat16)[::stride]
        m=(-torch.arange(h*stride,dtype=torch.float32,device='cuda')).to(torch.bfloat16)[::stride]
        if mode=='nonfinite':
            # Construct BF16 directly from raw bits, preserving signed zero,
            # infinities and both signs of quiet NaN through source transfer.
            bits=torch.tensor([0, -32768, 0x7f80, -128, 0x7fc1, -63],dtype=torch.int16,device='cuda')
            a[:6].copy_(bits.view(torch.bfloat16));m[:6].copy_(bits.flip(0).view(torch.bfloat16))
            q[0,:4]=torch.tensor([0.,-0.,float('inf'),float('nan')],device='cuda')
        old,new=rows(),rows()
        old.attention_key[0].copy_(q[0]);old.old_moe_key[0].copy_(q[1])
        old.attention_value[0].copy_(a);old.moe_value[0].copy_(m)
        old.attention_valid[0].copy_(valid[0]);old.old_moe_valid[0].copy_(valid[1])
        old.attention_value_valid[0].copy_(torch.isfinite(a).all())
        old.moe_value_valid[0].copy_(torch.isfinite(m).all())
        start=time.perf_counter_ns();stage_into_existing_slot(new,0,q,valid,a,m)
        torch.cuda.synchronize();elapsed=(time.perf_counter_ns()-start)/1e6
        bad=[name for name in fields if not _bits_equal(getattr(old,name),getattr(new,name))]
        cases.append({'case':mode,'mismatched_fields':bad,'whole_launch_wait_ms':elapsed,
            'includes_possible_compilation':mode=='finite'})
    return cases


def probe(job):
    if job.get('stage') != 'fused_stage_probe' or job.get('gpu') is not True or not job.get('lease_path'):
        raise ValueError('Expected guarded fused_stage_probe GPU stage')
    output=Path(job['output_dir'])
    config=read_json(job['run_config_path'])
    if (config.get('identity') != job.get('identity')
            or Path(config['config']['output_dir']).resolve() != output.resolve()
            or not PROBE_SOURCES.issubset(config.get('sources',{}))):
        raise ValueError('Probe identity or frozen source inventory differs')
    verify(config, output)
    check_lease(job['lease_path']);budget(64 << 20)
    cache, cache_before=configure_private_cache(output)
    import torch
    from .five_core_evaluation import load_request_record, stage_token, _tensor_sha
    from .local_single_adapter import DeviceHistory
    from .local_single_fused_adapter import FusedHistory
    from .local_single_final_adapter import FinalHistory
    from .local_single_incremental import IncrementalHistory
    from .local_single_fused_stage import FusedStageHistory
    if job.get('stage')!='fused_stage_probe' or job.get('gpu') is not True:
        raise ValueError('Expected guarded fused_stage_probe GPU stage')
    check_lease(job.get('lease_path'));budget(64 << 20)
    method=job.get('stage_backend','final')
    if method != 'final':
        raise ValueError('Unsupported incremental backend')
    output=Path(job['output_dir']);root=output/'fused_stage_probe';root.mkdir(parents=True,exist_ok=True)
    import importlib.util
    if importlib.util.find_spec('triton') is None:
        raise RuntimeError('Triton unavailable; fused staging was not run')
    adversarial=nonfinite_slot_probe(torch)
    if any(row['mismatched_fields'] for row in adversarial):
        raise RuntimeError('Fused stage disagrees on nonfinite or strided synthetic slots')
    records,gate,manifest,_,_,binding,precision,settings=_inputs(dict(job,stage='smoke'))
    rid=str(job.get('probe_request_id',TIMING_IDS[0]))
    desc=next((x for x in records if str(x['id'])==rid),None)
    if desc is None or int(desc['n_decode'])<3:
        raise ValueError('Probe requires an existing request with at least 3 decode tokens')
    record=load_request_record(desc);reference,old_sha=_reference(rid,maximum=3)
    before_alloc,before_reserved=torch.cuda.memory_allocated(),torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    cls={'device':DeviceHistory,'fused':FusedHistory,'final':FinalHistory}[method]
    options={} if method=='device' else {'backend':'triton'}
    history=cls(records,gate,layers=LAYERS,capacity=64,lease_path=job['lease_path'],**options)
    old=IncrementalHistory(history).for_request(record,audit=True)
    incremental=FusedStageHistory(history).for_request(record,audit=True)
    rows=[];row_mismatch=[];seen=set();finish_rows=[]
    fields=('attention_key','old_moe_key','attention_value','moe_value',
            'attention_valid','old_moe_valid','attention_value_valid','moe_value_valid')
    with torch.inference_mode():
        for step in range(3):
            check_lease(job['lease_path']);values=stage_token(record,step,gate.device)
            for req in (old,incremental):req.begin_token(step);req.reveal('m',0,values['ffn'][0])
            for layer in LAYERS:
                check_lease(job['lease_path'])
                for req in (old,incremental):req.reveal('a',layer-1,values['a'][layer-1])
                z=values['router_residual'][layer-2]
                baseline=old.first(layer,z);candidate=incremental.first(layer,z)
                _,ids,ref_diff=compare_event(step,layer,candidate,reference)
                _,_,old_ref_diff=compare_event(step,layer,baseline,reference)
                differences=[]
                for name in ('candidate','fallback_reason','raw_candidates','valid_candidates'):
                    if baseline.get(name)!=candidate.get(name):differences.append(name)
                if set(baseline['ids'])!=set(ids):differences.append('top6_set')
                if _tensor_sha(baseline['state'])!=_tensor_sha(candidate['state']):differences.append('bf16_state')
                if ref_diff!=old_ref_diff:differences.append('reference_difference_changed')
                rows.append({'decode_step':step,'target_layer':layer,'candidate_vs_incremental':differences,
                    'candidate_vs_old_reference':ref_diff,
                    'candidate':candidate['candidate'],'predicted_ids':ids,
                    'published_cutoff_before_end':incremental.inner.completed})
                seen.add((step,layer))
                for req in (old,incremental):req.reveal('m',layer-1,values['ffn'][layer-1])
            for req in (old,incremental):req.reveal('a',LAYERS[-1],values['a'][LAYERS[-1]])
            if incremental.inner.completed!=step or incremental._staged!=set(LAYERS):
                raise RuntimeError('Incomplete staging or premature current-token publication')
            start=time.perf_counter_ns();old.finish_token();old_ms=(time.perf_counter_ns()-start)/1e6
            start=time.perf_counter_ns();incremental.finish_token();new_ms=(time.perf_counter_ns()-start)/1e6
            if old.inner.completed!=step+1 or incremental.inner.completed!=step+1:
                raise RuntimeError('Completed cutoff did not advance exactly once')
            # Equality is diagnostic and synchronizes; it is outside the
            # enqueue timing and must never be billed as live performance.
            for layer in LAYERS:
                for name in fields:
                    a=getattr(old.inner.online[layer],name)[step]
                    b=getattr(incremental.inner.online[layer],name)[step]
                    if not _bits_equal(a,b):row_mismatch.append({'step':step,'layer':layer,'field':name})
            finish_rows.append({'step':step,'incremental_finish_cpu_enqueue_ms':old_ms,
                'fused_stage_finish_cpu_enqueue_ms':new_ms,'whole_gpu_completion_not_measured':True})
    torch.cuda.synchronize()
    if seen!=set(reference) or len(rows)!=3*len(LAYERS):
        raise RuntimeError('Incremental probe event coverage is incomplete')
    mismatches=sum(bool(r['candidate_vs_incremental']) for r in rows)
    result={'passed':mismatches==0 and not row_mismatch,'backend':method,'request_id':rid,
        'source':'real saved decode trace replay, not a fresh native forward',
        'source_trace_sha256':desc['trace_sha256'],'old_reference_sha256':old_sha,
        'decode_steps':[0,1,2],'target_layers':list(LAYERS),'events':len(rows),
        'prediction_mismatch_events':mismatches,'staged_row_mismatches':row_mismatch,
        'old_reference_difference_events':sum(bool(r['candidate_vs_old_reference']) for r in rows),
        'private_stage_events':incremental.stage_events,'finish_enqueue_diagnostic':finish_rows,
        'stream_policy':'one actor thread/one CUDA stream; same-stream queued writes precede later reads',
        'publication_policy':'only finish after all real branches and target stages; future and u=0 masked',
        'timing_warning':'diagnostic includes native/CPU audits and stream synchronization, not request timing',
        'history_memory':history.memory_manifest(),
        'adversarial_slot_cases':adversarial,
        'compiler_cache_before':cache_before,'compiler_cache_after':cache_inventory(cache,with_sha=True),
        'jit_note':'first synchronized synthetic launch includes setup and possible JIT; isolated compile time not measured',
        'memory_bytes':{'before_history_allocated':before_alloc,'before_history_reserved':before_reserved,
            'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),
            'scope':'both request indexes coexist for diagnostic comparison; not a production peak'},
        'precision':precision,'precision_settings':settings}
    events=root/'events.json.gz';tmp=root/'.events.json.gz.partial'
    with gzip.open(tmp,'wt',encoding='utf-8') as stream:json.dump(rows,stream,ensure_ascii=False,separators=(',',':'))
    tmp.replace(events);path=root/'summary.json';atomic_json(path,result)
    if not result['passed']:
        raise RuntimeError('Fused staging differs from incremental reference; formal runs forbidden')
    return _stage_receipt(job,[path,events],events=len(rows),backend=method,
                          prediction_mismatch_events=mismatches,staged_row_mismatches=len(row_mismatch))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        result=probe(job);print(json.dumps({'stage':'fused_stage_probe','passed':result['passed']}),flush=True)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'fused_stage_probe_error.json',{
            'stage':job.get('stage'),'identity':job.get('identity'),
            'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
