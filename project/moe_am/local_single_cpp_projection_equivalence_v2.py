"""80k real-trace equality audit for the fixed compiled C++ projection."""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
from pathlib import Path

from .common import atomic_json,check_lease,read_json,sha_file
from .history_evaluation import _normalized_projected
from .local_single_aten_router_benchmark import select_router,validate_aten_smoke
from .local_single_aten_router_smoke import load_aten_backend
from .local_single_benchmark import _commit,_inputs,_receipt,_reference,_stage_receipt,compare_event
from .local_single_cpu_benchmark import LAYERS,REQUIRED_SOURCES
from .local_single_cpu_core import CpuGateBank
from .local_single_cpu_packet_benchmark import validate_packet_smoke
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_cpu_score_equivalence import differences
from .local_single_cpp_projection import CppProjectionHistory,SOURCE,normalize_projected
from .local_single_pipeline import budget,validate_config,verify

TEST=Path('/opt/moe/data/execution/local_single_cpp_projection_v1/tests/complete.json')


def load_tested_extension(config):
    """Load only the exact CPU-tested artifact; do not recompile on GPU."""
    receipt=read_json(TEST)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Pinned CPU projection contracts did not pass')
    build_path=Path(receipt['build_receipt']);build=read_json(build_path)
    library=Path(build['library'])
    for path in (TEST,build_path,library):
        if config.get('inputs',{}).get(str(path))!=sha_file(path):
            raise ValueError('Tested compiled artifact is not pinned: '+str(path))
    if (sha_file(build_path)!=receipt.get('build_receipt_sha256') or
            sha_file(library)!=receipt.get('compiled_artifact_sha256') or
            sha_file(library)!=build.get('library_sha256') or
            sha_file(SOURCE)!=build.get('source_sha256')):
        raise ValueError('Compiled artifact/source SHA differs')
    for name,expected in receipt.get('source_sha256',{}).items():
        p=Path(name)
        if sha_file(p)!=expected:raise ValueError('CPU-tested source differs: '+name)
    spec=importlib.util.spec_from_file_location('moe_am_cpp_projection_v1',library)
    if spec is None or spec.loader is None:raise ValueError('Compiled extension cannot be loaded')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module,{'test_receipt_sha256':sha_file(TEST),'build_receipt_sha256':sha_file(build_path),
                   'binary_sha256':sha_file(library),'source_sha256':sha_file(SOURCE)}


def compare_projection(gate,extension,layer,rows,expert_count):
    """Compare FP32 output bits and the original NumPy normalized key bits."""
    import numpy as np
    import torch
    gamma,weight=gate.layers[layer]
    values=torch.stack([x.reshape(-1) for x in rows])
    with torch.inference_mode():
        baseline=gate.project(layer,values)
        candidate=extension.project_rows(rows,gamma,weight)
    differences=[]
    if not torch.equal(baseline.contiguous().view(torch.int32),candidate.contiguous().view(torch.int32)):
        differences.append('projection_fp32_bits')
    with np.errstate(all='ignore'):
        left=_normalized_projected(gate,layer,values,expert_count)
        right=normalize_projected(candidate,len(rows),expert_count)
    for name,a,b in zip(('normalized_key_fp32_bits','valid','zero'),left,right):
        if name=='normalized_key_fp32_bits':
            a=np.asarray(a,dtype=np.float32).view(np.uint32);b=np.asarray(b,dtype=np.float32).view(np.uint32)
        if not np.array_equal(a,b):differences.append(name)
    return differences


def run(job):
    import torch
    from safetensors import safe_open
    stage=job['stage'];root=Path(job['output_dir']);config=read_json(job['run_config_path'])
    if stage!='cpp_projection_equivalence_v2' or job.get('gpu') is not True:
        raise ValueError('Expected guarded C++ projection equivalence stage')
    required=set(REQUIRED_SOURCES)|{'moe_am/cpp/local_single_projection.cpp',
        'moe_am/local_single_cpp_projection.py','moe_am/local_single_cpp_projection_equivalence_v2.py',
        'moe_am/local_single_aten_router.py','moe_am/local_single_aten_router_smoke.py',
        'moe_am/local_single_aten_router_benchmark.py',
        'tests/test_local_single_cpp_projection.py','tests/check_local_single_cpp_projection_equivalence_v2.py'}
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=root.resolve() or
            not required.issubset(config.get('sources',{}))):raise ValueError('C++ audit identity incomplete')
    verify(config,root);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(32<<20,execution=execution)
    extension,artifact=load_tested_extension(config);prior_smoke=validate_packet_smoke(config)
    router,router_proof=load_aten_backend(config);router_smoke=validate_aten_smoke(config)
    records,gpu_gate,_,_,_,binding,precision,settings=_inputs(dict(job,stage='accuracy'))
    cpu_gate=CpuGateBank.from_checkpoint(job['model_path'])
    baseline=PrestagedCpuHistory(records,cpu_gate,history_gate=gpu_gate,layers=LAYERS,lease_path=job['lease_path'])
    candidate=CppProjectionHistory.__new__(CppProjectionHistory);candidate.__dict__.update(baseline.__dict__)
    candidate.projection_extension=extension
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
            if residual.shape[0]!=64 or record['a'].shape[0]!=64:raise ValueError('Expected 64 decode steps')
            left=baseline.for_request(record,capacity=64,audit=True)
            right=candidate.for_request(record,capacity=64,audit=True)
            count=two=five=0
            for step in range(64):
                check_lease(job['lease_path'])
                for request in (left,right):request.begin_token(step);request.reveal('m',0,record['ffn'][step,0])
                for layer in LAYERS:
                    a,m=record['a'][step,layer-1],record['ffn'][step,layer-2]
                    for request in (left,right):request.reveal('a',layer-1,a)
                    geometry=[('two',[a,m])]
                    if step>=1:
                        dummy=torch.zeros_like(a);geometry.append(('five',[dummy,dummy,a,m,dummy]))
                    for name,values in geometry:
                        mismatch=compare_projection(cpu_gate,extension,layer,values,baseline.expert_count)
                        if mismatch:
                            folder.mkdir(parents=True,exist_ok=True)
                            atomic_json(folder/'mismatch.json',{'request_id':rid,'step':step,'layer':layer,
                                                               'geometry':name,'differences':mismatch})
                            raise ValueError('Raw/key projection differs: '+json.dumps(mismatch))
                        if name=='two':two+=1
                        else:five+=1
                    z=residual[step,layer-2]
                    with select_router('cpu_aten_router',router):
                        a_result=left.first(layer,z);b_result=right.first(layer,z)
                    mismatch=differences(a_result,b_result)
                    _,_,reference_diff=compare_event(step,layer,a_result,reference)
                    if mismatch or reference_diff:
                        folder.mkdir(parents=True,exist_ok=True)
                        atomic_json(folder/'mismatch.json',{'request_id':rid,'step':step,'layer':layer,
                                                           'event_differences':mismatch,'reference_differences':reference_diff})
                        raise ValueError('Event or sealed reference differs')
                    count+=1
                    for request in (left,right):request.reveal('m',layer-1,record['ffn'][step,layer-1])
                for request in (left,right):request.reveal('a',max(LAYERS),record['a'][step,max(LAYERS)]);request.finish_token()
            if count!=1600 or two!=1600 or five!=1575:raise ValueError('Projection geometry coverage differs')
            result={'request_id':rid,'events':count,'two_row':two,'five_row':five,
                    'mismatches':0,'prior_reference_sha256':reference_sha}
            folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'summary.json',result)
            done=_commit(folder,identity,{'request_id':rid},['summary.json'])
        result=read_json(folder/'summary.json')
        if (result.get('request_id')!=rid or result.get('events')!=1600 or result.get('two_row')!=1600
                or result.get('five_row')!=1575 or result.get('mismatches')!=0):
            raise ValueError('Committed C++ audit request differs')
        requests.append(result);outputs += [folder/'complete.json',folder/'summary.json'];gc.collect()
    if len(requests)!=50:raise ValueError('50-request audit incomplete')
    report={'passed':True,'requests':50,'events':80000,'two_row':80000,'five_row':78750,'mismatches':0,
            'artifact':artifact,'aten_router_artifact':router_proof,'aten_router_3200_event_smoke':router_smoke,
            'prior_packet_smoke':prior_smoke,'source':binding,'precision':precision,
            'precision_settings':settings,'note':'Audit only; exact tested binary; not a latency measurement.'}
    atomic_json(base/'summary.json',report);outputs.append(base/'summary.json')
    return _stage_receipt(job,outputs,requests=50,events=80000)


def main():
    import argparse
    from .common import BusinessBusy
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
