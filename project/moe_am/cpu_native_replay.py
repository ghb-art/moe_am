"""Guarded CPU-only native math validation over the frozen50/80,000 events.

One history/key/weight source is shared by the original and native request.
Paired CPU call times are diagnostics, not model-decode or prefetch speed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import uuid

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

OUTPUT=Path('/opt/moe/data/results/deepseek_cpu_fast_v1/native_accuracy')
REFERENCE=Path('/opt/moe/data/results/deepseek_cpu_background_v1/accuracy')


def _environment():
    if 'torch' in sys.modules or 'numpy' in sys.modules:
        raise RuntimeError('Configure one-thread CPU replay before importing numerical libraries')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''


def _reference(rid,key,summary):
    folder=REFERENCE/'requests'/key;marker=folder/'complete.json'
    if sha_file(marker)!=summary['request_receipts'][rid]:raise ValueError('Old CPU request receipt changed')
    receipt=read_json(marker);events=folder/'events.jsonl.gz'
    if (receipt.get('passed') is not True or receipt.get('request_id')!=rid
            or receipt.get('events')!=1600 or receipt.get('mismatch_events')!=0
            or sha_file(events)!=receipt['events_sha256']):raise ValueError('Old CPU event evidence differs')
    with gzip.open(events,'rt') as stream:rows=[json.loads(line) for line in stream]
    indexed={(row['decode_step'],row['target_layer']):row for row in rows}
    grid={(step,layer) for step in range(64) for layer in range(2,27)}
    if len(rows)!=1600 or set(indexed)!=grid or any(row['request_id']!=rid for row in rows):
        raise ValueError('Old CPU reference event grid differs')
    return indexed,sha_file(events),sha_file(marker)


def _resume(folder,identity,rid,reference_sha):
    marker=folder/'complete.json'
    if not marker.exists():
        if folder.exists() and any(folder.iterdir()):
            dest=OUTPUT/'interrupted'/(folder.name+'-'+uuid.uuid4().hex)
            dest.parent.mkdir(parents=True,exist_ok=True);folder.rename(dest)
        return None
    receipt=read_json(marker);events=folder/'events.jsonl.gz'
    if (receipt.get('identity')!=identity or receipt.get('request_id')!=rid
            or receipt.get('events')!=1600 or receipt.get('reference_events_sha256')!=reference_sha
            or sha_file(events)!=receipt.get('events_sha256')):
        raise ValueError('Native request resume identity differs')
    with gzip.open(events,'rt') as stream:rows=[json.loads(line) for line in stream]
    if len(rows)!=1600:raise ValueError('Native resumed request is incomplete')
    return rows


def _quantile(values,p):
    if not values:return None
    values=sorted(values);position=(len(values)-1)*p;lo=math.floor(position);hi=math.ceil(position)
    return values[lo]+(values[hi]-values[lo])*(position-lo)


def _timing(rows):
    # Exclude the first8decode per request from these paired CPU diagnostics.
    chosen=[row for row in rows if row['decode_step']>=8]
    values={name:[row[name+'_cpu_ns']/1e3 for row in chosen] for name in ('original','native')}
    return {'scope':'CPU replay only; includes audit-return query copies, excludes SHA/comparison; not decode latency',
        'warmup_tokens_per_request':8,'events':len(chosen),
        **{name:{'mean_us':statistics.mean(v) if v else None,'p50_us':_quantile(v,.5),
                 'p95_us':_quantile(v,.95)} for name,v in values.items()},
        'native_minus_original_mean_us':statistics.mean(b-a for a,b in zip(values['original'],values['native']))
            if chosen else None}


def run(build_dir,lease_path=None):
    _environment()
    import numpy as np
    import torch
    from .cpu_fast_pipeline import space
    from .cpu_native_core import NativeCpuHistory,NativeCpuRequest,load
    from .cpu_prefetch_core import CpuRequest
    from .five_core_evaluation import _tensor_sha
    from .gamma_async_accuracy import _prior,_load_records,request_key
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_first_rms_ab_v1 import summarize
    from .local_single_cpu_core import CpuGateBank
    from .local_single_thread_audit import inspect_threads,inspect_new_thread
    torch.set_num_threads(1)
    if torch.__version__!='2.11.0+cu130' or torch.cuda.is_initialized():
        raise RuntimeError('The pinned CPU-only numerical runtime is required')
    check_lease(lease_path);space(32<<20)
    module=load(build_dir);build_receipt=read_json(Path(build_dir)/'build.json')
    manifest,_,_,binding=_prior()
    prior=read_json(REFERENCE/'summary.json')
    if (prior.get('passed') is not True or prior.get('events')!=80000 or prior.get('requests')!=50
            or prior.get('mismatch_events')!=0 or len(prior.get('request_receipts',{}))!=50):
        raise ValueError('A complete strict original CPU80,000-event reference is required')
    files=('cpu_native_replay.py','cpu_native_core.py','cpu_native_kernel.cpp','cpu_prefetch_core.py',
           'gamma_async_cpu_index.py','local_single_cpu_core.py','local_single_reference.py','history_evaluation.py')
    sources={name:sha_file(Path(__file__).with_name(name)) for name in files}
    precision={'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','dtype':'bfloat16',
        'gate_dtype':'float32','torch_threads':torch.get_num_threads(),
        'float32_matmul_precision':torch.get_float32_matmul_precision(),
        'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
        'bf16_reduced_precision_reduction':torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}
    content={'sources':sources,'binding':binding,'traces':manifest['traces'],
        'reference_summary_sha256':sha_file(REFERENCE/'summary.json'),
        'reference_config_sha256':sha_file(REFERENCE/'config.json'),
        'build_receipt_sha256':sha_file(Path(build_dir)/'build.json'),
        'extension_sha256':build_receipt['extension_sha256'],'precision':precision,
        'seed':17,'warmup_tokens':8,'requests':50,'events':80000}
    identity=digest(content);OUTPUT.mkdir(parents=True,exist_ok=True)
    config=OUTPUT/'config.json'
    if config.exists() and read_json(config).get('identity')!=identity:
        raise ValueError('Existing native replay identity differs')
    if not config.exists():atomic_json(config,{'identity':identity,**content,
        'thread_observation':inspect_threads(1),'fresh_thread_observation':inspect_new_thread(1),'at':now()})
    started=time.monotonic();records=_load_records(manifest,lease_path)
    for record in records.values():
        record['dataset']='gsm8k'
        if record['n_decode']!=64:raise ValueError('Expected the frozen64-decode trajectory')
    gate=CpuGammaGate(CpuGateBank.from_checkpoint(manifest['model_path']))
    history=NativeCpuHistory([records[rid] for rid in sorted(records)],gate,
                             native_module=module,lease_path=lease_path)
    setup_seconds=time.monotonic()-started
    receipt_shas={};all_rows=[];differences=Counter();comparisons=[]
    for rid in sorted(records):
        check_lease(lease_path);space(8<<20)
        if sources!={name:sha_file(Path(__file__).with_name(name)) for name in files}:
            raise ValueError('Native replay sources changed after configuration freeze')
        record=records[rid];key=request_key(rid)
        reference,reference_sha,reference_receipt_sha=_reference(rid,key,prior)
        folder=OUTPUT/'requests'/key;rows=_resume(folder,identity,rid,reference_sha)
        if rows is None:
            original=CpuRequest(history,record,audit=True)
            native=NativeCpuRequest(history,record,audit=True);requests={'original':original,'native':native}
            rows=[]
            with torch.inference_mode():
                for step in range(64):
                    for request in requests.values():
                        request.begin_token(step);request.reveal('m',0,record['ffn'][step,0])
                    for layer in range(2,27):
                        for request in requests.values():request.reveal('a',layer-1,record['a'][step,layer-1])
                        result={};times={}
                        order=('original','native') if (step*25+layer)%2==0 else ('native','original')
                        for name in order:
                            begin=time.perf_counter_ns()
                            result[name]=requests[name].first(layer,record['router_residual'][step,layer-2])
                            times[name]=time.perf_counter_ns()-begin
                        old,new=result['original'],result['native'];ref=reference[step,layer]
                        old_sha,new_sha=_tensor_sha(old['state']),_tensor_sha(new['state'])
                        truth=record['expert_ids'][step,layer-1].tolist()
                        old_fields=(old['candidate']==ref['candidate'],old['fallback_reason']==ref['fallback_reason'],
                            old_sha==ref['state_sha256'],set(old['ids'])==set(ref['predicted_ids']),
                            set(truth)==set(ref['truth_ids']))
                        if not all(old_fields):
                            raise ValueError('Original Python CPU path no longer reproduces sealed reference '+str((rid,step,layer,old_fields)))
                        mismatch=[]
                        for field in ('candidate','fallback_reason','raw_candidates','valid_candidates'):
                            if old[field]!=new[field]:mismatch.append(field)
                        if old_sha!=new_sha:mismatch.append('bf16_state')
                        if set(old['ids'])!=set(new['ids']):mismatch.append('top6_set')
                        for field in ('query_valid','query_zero'):
                            if not np.array_equal(old[field],new[field]):mismatch.append(field)
                        if not np.array_equal(old['query_keys'],new['query_keys']):mismatch.append('query_keys')
                        query_error=float(np.max(np.abs(old['query_keys']-new['query_keys'])))
                        score_error=(abs(old['score']-new['score'])
                            if old['score'] is not None and new['score'] is not None else None)
                        rows.append({'request_id':rid,'decode_step':step,'target_layer':layer,
                            'scope':'cold_start' if step==0 else 'main','candidate':new['candidate'],
                            'reference_candidate':old['candidate'],'fallback_reason':new['fallback_reason'],
                            'reference_fallback_reason':old['fallback_reason'],'state_sha256':new_sha,
                            'reference_state_sha256':old_sha,'predicted_ids':new['ids'],
                            'reference_ids':old['ids'],'truth_ids':truth,'differences':mismatch,
                            'top6_order_differs':old['ids']!=new['ids'],'max_query_abs_error':query_error,
                            'query_keys_sha256':hashlib.sha256(new['query_keys'].tobytes()).hexdigest(),
                            'reference_query_keys_sha256':hashlib.sha256(old['query_keys'].tobytes()).hexdigest(),
                            'query_valid':new['query_valid'].tolist(),'query_zero':new['query_zero'].tolist(),
                            'reference_query_valid':old['query_valid'].tolist(),
                            'reference_query_zero':old['query_zero'].tolist(),
                            'selected_score_abs_error':score_error,'raw_candidates':new['raw_candidates'],
                            'valid_candidates':new['valid_candidates'],'original_cpu_ns':times['original'],
                            'native_cpu_ns':times['native'],'execution_order':order})
                        for request in requests.values():request.reveal('m',layer-1,record['ffn'][step,layer-1])
                    for request in requests.values():
                        request.reveal('a',26,record['a'][step,26]);request.commit_token()
            original.end_request();native.end_request()
            count=sum(bool(row['differences']) for row in rows)
            folder.mkdir(parents=True,exist_ok=True);path=folder/'events.jsonl.gz'
            partial=folder/'events.jsonl.gz.partial'
            with gzip.open(partial,'wt') as stream:
                for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            partial.replace(path)
            atomic_json(folder/'complete.json',{'passed':count==0,'identity':identity,'request_id':rid,
                'events':len(rows),'mismatch_events':count,'events_sha256':sha_file(path),
                'reference_events_sha256':reference_sha,'reference_receipt_sha256':reference_receipt_sha,
                'cpu_replay_timing':_timing(rows),'at':now()})
        receipt_shas[rid]=sha_file(folder/'complete.json')
        all_rows.extend(rows)
        for row in rows:
            differences.update(row['differences'])
            comparisons.append({'request_id':rid,'target_layer':row['target_layer'],'scope':row['scope'],
                'a_ids':row['reference_ids'],'b_ids':row['predicted_ids'],'truth_ids':row['truth_ids']})
        print(json.dumps({'stage':'native_cpu_replay','requests':len(receipt_shas),'total':50,
                          'request_id':rid,'mismatch_events':sum(bool(r['differences']) for r in all_rows)}),flush=True)
        if any(row['differences'] for row in rows):
            atomic_json(OUTPUT/'first_mismatch.json',{'identity':identity,'request_id':rid,
                'first':next(row for row in rows if row['differences']),'at':now()})
            raise ValueError('Native CPU math mismatch; request evidence sealed, comparison stopped')
    if len(all_rows)!=80000 or len(receipt_shas)!=50 or torch.cuda.is_initialized():
        raise ValueError('Incomplete CPU-only native replay')
    summary={'passed':True,'identity':identity,'requests':50,'events':80000,'main_events':78750,
        'cold_start_events':1250,'mismatch_events':0,'differences':dict(differences),
        'max_query_abs_error':max(row['max_query_abs_error'] for row in all_rows),
        'max_selected_score_abs_error':max((row['selected_score_abs_error'] or 0) for row in all_rows),
        'top6_order_differences':sum(row['top6_order_differs'] for row in all_rows),
        'results':summarize(comparisons,draws=2000,seed=17),'cpu_replay_timing':_timing(all_rows),
        'request_receipts':receipt_shas,'reference_summary_sha256':sha_file(REFERENCE/'summary.json'),
        'setup_seconds':setup_seconds,'wall_seconds':time.monotonic()-started,'cuda_initialized':False,'at':now()}
    atomic_json(OUTPUT/'summary.json',summary)
    return {name:summary[name] for name in ('passed','identity','requests','events','mismatch_events','cpu_replay_timing')}


def main():
    from .cpu_native_core import DEFAULT_BUILD
    parser=argparse.ArgumentParser();parser.add_argument('--build-dir',type=Path,default=DEFAULT_BUILD)
    parser.add_argument('--lease');args=parser.parse_args()
    print(json.dumps(run(args.build_dir,args.lease)),flush=True)


if __name__=='__main__':main()
