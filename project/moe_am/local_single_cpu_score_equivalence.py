"""Guarded 80k-event audit of score-buffer reuse; no real decode timing."""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path

from .common import atomic_json,check_lease,read_json
from .local_single_benchmark import _commit,_inputs,_receipt,_reference,_stage_receipt,compare_event
from .local_single_cpu_benchmark import LAYERS,REQUIRED_SOURCES
from .local_single_cpu_core import CpuGateBank
from .local_single_cpu_packet_benchmark import validate_packet_smoke
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_cpu_score_buffer import InPlaceScoreHistory
from .local_single_pipeline import budget,validate_config,verify


def differences(left,right):
    """Check event identities, unmasked scores, masks, BF16 state and Top6."""
    import numpy as np
    import torch
    diff=[]
    for key in ('ids','candidate','fallback_reason','raw_candidates','valid_candidates',
                'score','attention_score','moe_score'):
        a,b=left.get(key),right.get(key)
        equal=(a==b or (isinstance(a,float) and isinstance(b,float) and math.isnan(a) and math.isnan(b)))
        if not equal:diff.append(key)
    for key in ('state','selected_a','selected_m'):
        a,b=left.get(key),right.get(key)
        if (a is None)!=(b is None) or (a is not None and not torch.equal(a,b)):diff.append(key)
    for area in ('offline','online'):
        for key in ('row_coordinates','valid_mask','attention_scores','moe_scores'):
            a,b=left['audit'][area][key],right['audit'][area][key]
            equal=(a is None and b is None)
            if a is not None and b is not None:
                if key in ('attention_scores','moe_scores'):
                    equal=np.array_equal(np.asarray(a,dtype=np.float32).view(np.uint32),
                                         np.asarray(b,dtype=np.float32).view(np.uint32))
                else:equal=np.array_equal(a,b)
            if not equal:diff.append(area+'_'+key)
    return diff


def run(job):
    import torch
    from safetensors import safe_open
    stage=job['stage'];root=Path(job['output_dir']);config=read_json(job['run_config_path'])
    if stage!='score_buffer_equivalence' or job.get('gpu') is not True:
        raise ValueError('Expected guarded score-buffer equivalence stage')
    required=set(REQUIRED_SOURCES)|{'moe_am/local_single_cpu_score_buffer.py',
        'moe_am/local_single_cpu_score_equivalence.py','tests/test_local_single_cpu_score_buffer.py',
        'tests/check_local_single_cpu_score_equivalence.py'}
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=root.resolve() or
            not required.issubset(config.get('sources',{}))):raise ValueError('Score audit identity incomplete')
    verify(config,root);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(32<<20,execution=execution);prior_smoke=validate_packet_smoke(config)
    records,gpu_gate,manifest,_,_,binding,precision,settings=_inputs(dict(job,stage='accuracy'))
    cpu_gate=CpuGateBank.from_checkpoint(job['model_path'])
    baseline=PrestagedCpuHistory(records,cpu_gate,history_gate=gpu_gate,layers=LAYERS,lease_path=job['lease_path'])
    candidate=InPlaceScoreHistory.__new__(InPlaceScoreHistory);candidate.__dict__.update(baseline.__dict__)
    torch.cuda.synchronize();gpu_gate=None;gc.collect()
    base=root/stage;base.mkdir(parents=True,exist_ok=True);outputs=[];requests=[]
    for record in records:
        check_lease(job['lease_path']);budget(2<<20,execution=execution)
        rid=str(record['id']);token=hashlib.sha256(rid.encode()).hexdigest()[:24]
        folder=base/'requests'/token;identity=hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
        done=_receipt(folder/'complete.json',identity)
        if done is None:
            reference,reference_sha=_reference(rid,64)
            with safe_open(record['trace_file'],framework='pt',device='cpu') as source:
                residual=source.get_tensor('router_residual')
            if residual.shape[0]!=64 or record['a'].shape[0]!=64:
                raise ValueError('Expected frozen 64-decode request')
            left=baseline.for_request(record,capacity=64,audit=True)
            right=candidate.for_request(record,capacity=64,audit=True)
            count=0;reference_mismatch=0
            for step in range(64):
                check_lease(job['lease_path'])
                for request in (left,right):
                    request.begin_token(step);request.reveal('m',0,record['ffn'][step,0])
                for layer in LAYERS:
                    for request in (left,right):request.reveal('a',layer-1,record['a'][step,layer-1])
                    z=residual[step,layer-2];a=left.first(layer,z);b=right.first(layer,z)
                    diff=differences(a,b)
                    if diff:
                        folder.mkdir(parents=True,exist_ok=True)
                        atomic_json(folder/'mismatch.json',{'request_id':rid,'step':step,'layer':layer,'differences':diff})
                        raise ValueError('Score-buffer event differs: '+json.dumps(diff))
                    _,_,ref_diff=compare_event(step,layer,a,reference)
                    reference_mismatch+=bool(ref_diff);count+=1
                    for request in (left,right):request.reveal('m',layer-1,record['ffn'][step,layer-1])
                for request in (left,right):request.reveal('a',max(LAYERS),record['a'][step,max(LAYERS)]);request.finish_token()
            if count!=1600:raise ValueError('Request event coverage differs')
            result={'request_id':rid,'events':count,'score_buffer_mismatches':0,
                    'prior_gpu_reference_mismatches':reference_mismatch,'prior_reference_sha256':reference_sha}
            folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'summary.json',result)
            done=_commit(folder,identity,{'request_id':rid},['summary.json'])
        result=read_json(folder/'summary.json')
        if result.get('request_id')!=rid or result.get('events')!=1600 or result.get('score_buffer_mismatches')!=0:
            raise ValueError('Committed audit request differs')
        requests.append(result);outputs += [folder/'complete.json',folder/'summary.json'];gc.collect()
    if len(requests)!=50 or sum(x['events'] for x in requests)!=80000:raise ValueError('80k audit coverage incomplete')
    summary={'passed':True,'requests':50,'events':80000,'score_buffer_mismatches':0,
        'prior_gpu_reference_mismatches':sum(x['prior_gpu_reference_mismatches'] for x in requests),
        'prior_packet_smoke':prior_smoke,'precision':precision,'precision_settings':settings,'source':binding,
        'note':'Audit only, not a speed measurement. Old online row0 behavior is intentionally unchanged; GPU reference discrepancies are counted separately.'}
    atomic_json(base/'summary.json',summary);outputs.append(base/'summary.json')
    return _stage_receipt(job,outputs,requests=50,events=80000)


def main():
    import argparse
    from .common import BusinessBusy
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
