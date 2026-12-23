"""Guarded GPU real-trace comparison of incremental and end-of-token commit.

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
from .local_single_pipeline import budget

LAYERS=tuple(range(2,27))


def _bits_equal(a,b):
    """Compare saved row bytes, including NaNs and signed zeros."""
    import torch
    if a.shape!=b.shape or a.dtype!=b.dtype:return False
    if a.dtype==torch.bfloat16:return torch.equal(a.view(torch.int16),b.view(torch.int16))
    if a.dtype==torch.float32:return torch.equal(a.view(torch.int32),b.view(torch.int32))
    return torch.equal(a,b)


def probe(job):
    import torch
    from .five_core_evaluation import load_request_record, stage_token, _tensor_sha
    from .local_single_adapter import DeviceHistory
    from .local_single_fused_adapter import FusedHistory
    from .local_single_final_adapter import FinalHistory
    from .local_single_incremental import IncrementalHistory
    if job.get('stage')!='incremental_probe' or job.get('gpu') is not True:
        raise ValueError('Expected guarded incremental_probe GPU stage')
    check_lease(job.get('lease_path'));budget(64 << 20)
    method=job.get('incremental_backend','device')
    if method not in ('device','fused','final'):
        raise ValueError('Unsupported incremental backend')
    output=Path(job['output_dir']);root=output/'incremental_probe';root.mkdir(parents=True,exist_ok=True)
    if method in ('fused','final'):
        import importlib.util, os
        if importlib.util.find_spec('triton') is None:
            raise RuntimeError('Triton unavailable; fused/final probe was not run')
        cache=root/'triton_cache'
        if cache.is_symlink():raise ValueError('Compiler cache cannot be a symlink')
        cache.mkdir(parents=True,exist_ok=True);os.environ['TRITON_CACHE_DIR']=str(cache)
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
    old=history.for_request(record,audit=True)
    incremental=IncrementalHistory(history).for_request(record,audit=True)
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
                differences=[]
                for name in ('candidate','fallback_reason','raw_candidates','valid_candidates'):
                    if baseline.get(name)!=candidate.get(name):differences.append(name)
                if set(baseline['ids'])!=set(ids):differences.append('top6_set')
                if _tensor_sha(baseline['state'])!=_tensor_sha(candidate['state']):differences.append('bf16_state')
                rows.append({'decode_step':step,'target_layer':layer,'incremental_vs_concentrated':differences,
                    'incremental_vs_old_reference':ref_diff,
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
            finish_rows.append({'step':step,'concentrated_finish_cpu_enqueue_ms':old_ms,
                'incremental_publish_cpu_enqueue_ms':new_ms,'whole_gpu_completion_not_measured':True})
    torch.cuda.synchronize()
    if seen!=set(reference) or len(rows)!=3*len(LAYERS):
        raise RuntimeError('Incremental probe event coverage is incomplete')
    mismatches=sum(bool(r['incremental_vs_concentrated']) for r in rows)
    result={'passed':mismatches==0 and not row_mismatch,'backend':method,'request_id':rid,
        'source':'real saved decode trace replay, not a fresh native forward',
        'source_trace_sha256':desc['trace_sha256'],'old_reference_sha256':old_sha,
        'decode_steps':[0,1,2],'target_layers':list(LAYERS),'events':len(rows),
        'prediction_mismatch_events':mismatches,'staged_row_mismatches':row_mismatch,
        'old_reference_difference_events':sum(bool(r['incremental_vs_old_reference']) for r in rows),
        'private_stage_events':incremental.stage_events,'finish_enqueue_diagnostic':finish_rows,
        'stream_policy':'one actor thread/one CUDA stream; same-stream queued writes precede later reads',
        'publication_policy':'only finish after all real branches and target stages; future and u=0 masked',
        'timing_warning':'diagnostic includes native/CPU audits and stream synchronization, not request timing',
        'history_memory':history.memory_manifest(),
        'memory_bytes':{'before_history_allocated':before_alloc,'before_history_reserved':before_reserved,
            'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()},
        'precision':precision,'precision_settings':settings}
    events=root/'events.json.gz';tmp=root/'.events.json.gz.partial'
    with gzip.open(tmp,'wt',encoding='utf-8') as stream:json.dump(rows,stream,ensure_ascii=False,separators=(',',':'))
    tmp.replace(events);path=root/'summary.json';atomic_json(path,result)
    if not result['passed']:
        raise RuntimeError('Incremental staging differs from concentrated commit; formal runs forbidden')
    return _stage_receipt(job,[path,events],events=len(rows),backend=method,
                          prediction_mismatch_events=mismatches,staged_row_mismatches=len(row_mismatch))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        result=probe(job);print(json.dumps({'stage':'incremental_probe','passed':result['passed']}),flush=True)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'incremental_probe_error.json',{
            'stage':job.get('stage'),'identity':job.get('identity'),
            'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
