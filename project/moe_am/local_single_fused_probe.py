"""Guarded real-trace diagnostic for Triton fused local prediction.

This is not a real-model timing benchmark. It replays three complete native
decode-token trajectories, including causal history commits, on the pinned
device and Gate. GPU timing includes audit and/or JIT effects; measurements
must not be substituted for complete request latency.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time

from .common import BusinessBusy, atomic_json, check_lease, now, read_json
from .five_core_prepare import TIMING_IDS
from .local_single_benchmark import _inputs, _reference, compare_event, _stage_receipt
from .local_single_pipeline import budget

LAYERS = tuple(range(2,27))


def cache_snapshot(root):
    root = Path(root)
    count = total = metadata = 0
    if root.exists():
        for path in root.rglob('*'):
            if path.is_file() and not path.is_symlink():
                count += 1
                total += path.stat().st_size
                metadata += int(path.suffix == '.json')
    return {'files':count,'bytes':total,'metadata_json_files':metadata}


def _maxdiff(a,b):
    import torch
    a,b=a.detach().float(),b.detach().float()
    if a.shape != b.shape:
        raise ValueError('Numerical audit tensor shapes differ')
    finite = torch.isfinite(a) & torch.isfinite(b)
    finite_count = int(finite.sum().item())
    if not finite_count:
        return {'max_abs':None,'finite_elements':0,'elements':a.numel()}
    return {'max_abs':float((a[finite]-b[finite]).abs().max().item()),
            'finite_elements':finite_count,'elements':a.numel()}


def probe(job):
    import torch
    from .five_core_evaluation import load_request_record, stage_token, _tensor_sha
    from .local_single_adapter import DeviceRequest
    from .local_single_fused_adapter import FusedHistory
    if job.get('stage') != 'fused_probe' or job.get('gpu') is not True:
        raise ValueError('This worker only accepts a guarded fused_probe GPU stage')
    check_lease(job.get('lease_path')); budget(64 << 20)
    output = Path(job['output_dir']); root = output / 'fused_probe'
    root.mkdir(parents=True,exist_ok=True)
    available = importlib.util.find_spec('triton') is not None
    if not available:
        atomic_json(root/'unavailable.json',{'triton_available':False,'fused_executed':False,
            'reason':'Triton not installed in the pinned image','time':now()})
        raise RuntimeError('Triton is unavailable; fused execution was not attempted')
    # Keep compiler output isolated and measurable; never touch global cache or
    # the platform. This is per-experiment JIT caching, not a model cache.
    cache = root/'triton_cache'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ['TRITON_CACHE_DIR'] = str(cache)
    cache_before = cache_snapshot(cache)
    records,gate,manifest,_,_,binding,precision,settings = _inputs(dict(job,stage='smoke'))
    rid = str(job.get('probe_request_id',TIMING_IDS[0]))
    descriptor=next((x for x in records if str(x['id'])==rid),None)
    if descriptor is None or int(descriptor['n_decode'])<3:
        raise ValueError('Probe requires an existing request with >=3 decode tokens')
    record=load_request_record(descriptor)
    reference,old_sha=_reference(rid,maximum=3)
    alloc_before,reserved_before=torch.cuda.memory_allocated(),torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    begin=time.perf_counter_ns()
    history=FusedHistory(records,gate,layers=LAYERS,capacity=64,lease_path=job['lease_path'],backend='triton')
    torch.cuda.synchronize()
    build_ms=(time.perf_counter_ns()-begin)/1e6
    alloc_history,reserved_history=torch.cuda.memory_allocated(),torch.cuda.memory_reserved()
    build_peak_allocated,build_peak_reserved=torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()
    # Both predictors borrow one immutable offline history; each owns a small
    # distinct causal online region so neither sees the other's state.
    device=DeviceRequest(history,record,audit=True)
    fused=history.for_request(record,audit=True)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    samples=[]; seen=set(); cache_last=cache_snapshot(cache)
    with torch.inference_mode():
        for step in range(3):
            check_lease(job['lease_path'])
            values=stage_token(record,step,gate.device)
            for req in (device,fused):
                req.begin_token(step);req.reveal('m',0,values['ffn'][0])
            for layer in LAYERS:
                check_lease(job['lease_path'])
                for req in (device,fused): req.reveal('a',layer-1,values['a'][layer-1])
                z=values['router_residual'][layer-2]
                dev=device.first(layer,z)
                start=time.perf_counter_ns()
                out=fused.first(layer,z)
                elapsed=(time.perf_counter_ns()-start)/1e6
                if out['projection_backend']!='triton' or out['match_backend']!='triton':
                    raise RuntimeError('A fused candidate silently used a different backend')
                old,ids,diff=compare_event(step,layer,out,reference)
                ref_query=torch.stack((values['a'][layer-1],values['ffn'][layer-2]))
                ref_projection=gate.project(layer,ref_query)
                raw_difference=_maxdiff(ref_projection,out['projected_query'])
                key_difference=_maxdiff(device.inner._query_cache[layer][0],fused.inner._query_cache[layer][0])
                device_ids=set(dev['ids']); fused_ids=set(ids)
                device_equal={'candidate':dev['candidate']==out['candidate'],
                    'fallback_reason':dev['fallback_reason']==out['fallback_reason'],
                    'raw_candidates':dev['raw_candidates']==out['raw_candidates'],
                    'valid_candidates':dev['valid_candidates']==out['valid_candidates'],
                    'bf16_state_sha':_tensor_sha(dev['state'])==_tensor_sha(out['state']),
                    'topk_set':device_ids==fused_ids}
                score_diff=None if dev['score'] is None or out['score'] is None else abs(dev['score']-out['score'])
                sample={'decode_step':step,'target_layer':layer,
                    'reported_reference':{'candidate':old['candidate'],'expert_ids':old['predicted_experts'],
                        'differences':diff},
                    'device_candidate':dev['candidate'],'fused_candidate':out['candidate'],
                    'device_vs_fused_equal':device_equal,'device_fused_score_abs_difference':score_diff,
                    'projection_fp32_error':raw_difference,'normalized_key_error':key_difference,
                    'fused_cpu_ready_wall_ms_including_audit_and_possible_jit':elapsed,
                    'first_ever_fused_call':not samples,
                    'projection_explicit_temporary_bytes':out['projection_temporary_bytes'],
                    'match_explicit_temporary_bytes':out['match_temporary_bytes']}
                # Filesystem scans are outside the timed call. Cache metadata
                # file count is an observable, not a proof of compilation count.
                snap=cache_snapshot(cache)
                sample['cache_bytes_after']=snap['bytes']
                sample['cache_new_files_since_previous']=snap['files']-cache_last['files']
                sample['cache_new_metadata_since_previous']=snap['metadata_json_files']-cache_last['metadata_json_files']
                cache_last=snap;samples.append(sample);seen.add((step,layer))
                for req in (device,fused): req.reveal('m',layer-1,values['ffn'][layer-1])
            for req in (device,fused):
                req.reveal('a',LAYERS[-1],values['a'][LAYERS[-1]])
                req.finish_token()
    torch.cuda.synchronize()
    if seen != set(reference) or len(samples)!=3*len(LAYERS):
        raise ValueError('Fused diagnostic did not cover three tokens and every target layer')
    warm=[x['fused_cpu_ready_wall_ms_including_audit_and_possible_jit'] for x in samples[1:]]
    differences=sum(bool(x['reported_reference']['differences']) for x in samples)
    device_differences={key:sum(not x['device_vs_fused_equal'][key] for x in samples)
                        for key in samples[0]['device_vs_fused_equal']}
    result={'passed':True,'triton_available':True,'fused_executed':True,'backend':'triton',
        'request_id':rid,'source_trace_sha256':descriptor['trace_sha256'],'reference_sha256':old_sha,
        'source':'recorded native decode trajectories; no fresh model forward','events':len(samples),
        'layers':list(LAYERS),'decode_steps':[0,1,2],
        'old_reference_any_difference_events':differences,'device_vs_fused_difference_counts':device_differences,
        'first_call_wall_ms_including_jit':samples[0]['fused_cpu_ready_wall_ms_including_audit_and_possible_jit'],
        'later_call_wall_mean_ms_including_audit':statistics.mean(warm),
        'timing_warning':'first call combines JIT and execution; later calls include audit synchronization; not production latency',
        'cache_before':cache_before,'cache_after':cache_last,
        'cache_delta_bytes':cache_last['bytes']-cache_before['bytes'],
        'cache_count_warning':'cache files/metadata are observed proxies, not a verified count of compiler invocations',
        'history_build_ms_gpu_complete':build_ms,'history_manifest':history.memory_manifest(),
        'memory_bytes':{'before_history_allocated':alloc_before,'before_history_reserved':reserved_before,
            'after_history_allocated':alloc_history,'after_history_reserved':reserved_history,
            'history_build_peak_allocated':build_peak_allocated,
            'history_build_peak_reserved':build_peak_reserved,
            'probe_peak_allocated':torch.cuda.max_memory_allocated(),
            'probe_peak_reserved':torch.cuda.max_memory_reserved()},
        'precision':precision,'precision_settings':settings,'samples':samples}
    path=root/'fused_probe.json';check_lease(job['lease_path']);budget(32 << 20);atomic_json(path,result)
    return _stage_receipt(job,[path],events=len(samples),
        old_reference_any_difference_events=differences,device_vs_fused_difference_counts=device_differences,
        cache_delta_bytes=result['cache_delta_bytes'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args();job=read_json(args.job)
    try:
        result=probe(job)
        print(json.dumps({'stage':'fused_probe','passed':result['passed']},ensure_ascii=False),flush=True)
    except BusinessBusy:
        raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'fused_probe_error.json',{
            'stage':job.get('stage'),'identity':job.get('identity'),'error_type':type(exc).__name__,
            'error':str(exc),'time':now()})
        raise


if __name__ == '__main__': main()
