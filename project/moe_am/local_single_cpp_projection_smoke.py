"""Guarded real-forward smoke for tested C++ projection plus ATen router."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

from .common import atomic_json,check_lease,read_json,sha_file
from .five_core_live import _load_diagnostic
from .five_core_prepare import REVISION
from .history_capture_v2 import validate_architecture
from .joint_adapters import decoder_spec
from .joint_collector import load_native
from .local_single_aten_router_benchmark import select_router,validate_aten_smoke
from .local_single_aten_router_smoke import load_aten_backend
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_v2 import ReusablePredictionStream
from .local_single_benchmark import _commit,_inputs,_receipt,_stage_receipt
from .local_single_cpu_benchmark import LAYERS,REQUIRED_SOURCES,TIMING_IDS,_csv,_trial,assemble_input
from .local_single_cpu_core import CpuGateBank
from .local_single_cpu_native_ids_benchmark import ThreadAuditedHistory
from .local_single_cpu_packet_benchmark import validate_packet_smoke
from .local_single_cpu_packet_smoke import packet_transport,normalize_captured,compare_captured
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_cpu_prestage_benchmark import enforce_predictions
from .local_single_cpp_projection import CppProjectionHistory
from .local_single_cpp_projection_equivalence_v2 import load_tested_extension,compare_projection
from .local_single_pipeline import PRIOR,budget,check_worker_receipt,validate_config,verify

EQUIVALENCE=Path('/opt/moe/data/results/local_single_cpp_projection_equivalence_v2')


def validate_equivalence(config):
    prior=read_json(EQUIVALENCE/'run_config.json');verify(prior,EQUIVALENCE)
    receipt=check_worker_receipt(EQUIVALENCE,'cpp_projection_equivalence_v2',prior['identity'])
    path=EQUIVALENCE/'cpp_projection_equivalence_v2/summary.json';summary=read_json(path)
    if (summary.get('passed') is not True or summary.get('requests')!=50 or summary.get('events')!=80000
            or summary.get('two_row')!=80000 or summary.get('five_row')!=78750 or summary.get('mismatches')!=0):
        raise ValueError('80k projection equivalence audit incomplete')
    for p in (receipt,EQUIVALENCE/'run_config.json',path):
        if config.get('inputs',{}).get(str(p))!=sha_file(p):raise ValueError('80k audit evidence is not pinned')
    for name,digest in prior['sources'].items():
        if config.get('sources',{}).get(name)!=digest:raise ValueError('80k audit source differs: '+name)
    return {'identity':prior['identity'],'receipt_sha256':sha_file(receipt),
            'summary_sha256':sha_file(path),'projection_binary_sha256':summary['artifact']['binary_sha256'],
            'router_binary_sha256':summary['aten_router_artifact']['extension_sha256']}


def audit_real_projection(record,gate,extension,*,steps=8):
    import torch
    rows=two=five=0
    for step in range(steps):
        for layer in LAYERS:
            a,m=record['a'][step,layer-1],record['ffn'][step,layer-2]
            geometry=[('two',[a,m])]
            if step:
                z=torch.zeros_like(a);geometry.append(('five',[z,z,a,m,z]))
            for name,values in geometry:
                mismatch=compare_projection(gate,extension,layer,values,int(gate.layers[layer][1].shape[0]))
                if mismatch:raise ValueError(f'Real smoke projection differs step={step},layer={layer},geometry={name}: {mismatch}')
                if name=='two':two+=1
                else:five+=1
            rows+=1
    return {'events':rows,'two_row':two,'five_row':five}


def run(job):
    import torch
    stage=job['stage'];root=Path(job['output_dir']);config=read_json(job['run_config_path'])
    if stage!='cpp_projection_smoke' or job.get('gpu') is not True:raise ValueError('Expected guarded projection smoke')
    required=set(REQUIRED_SOURCES)|{'moe_am/local_single_cpp_projection_smoke.py',
        'moe_am/local_single_cpp_projection_equivalence_v2.py','moe_am/local_single_cpp_projection.py',
        'moe_am/cpp/local_single_projection.cpp','tests/check_local_single_cpp_projection_smoke.py'}
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=root.resolve() or
            not required.issubset(config.get('sources',{}))):raise ValueError('Projection smoke identity incomplete')
    verify(config,root);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    equivalence=validate_equivalence(config);aten_smoke=validate_aten_smoke(config);packet_smoke=validate_packet_smoke(config)
    projection,projection_proof=load_tested_extension(config);router,router_proof=load_aten_backend(config)
    if (projection_proof['binary_sha256']!=equivalence['projection_binary_sha256']
            or router_proof['extension_sha256']!=equivalence['router_binary_sha256']):
        raise ValueError('Smoke binary SHA differs from 80k audit')
    records,gpu_gate,manifest,prompts,items,_,precision,settings=_inputs(dict(job,stage='smoke'))
    gate=CpuGateBank.from_checkpoint(job['model_path'])
    original=PrestagedCpuHistory(records,gate,history_gate=gpu_gate,layers=LAYERS,lease_path=job['lease_path'])
    cpp=CppProjectionHistory.__new__(CppProjectionHistory);cpp.__dict__.update(original.__dict__);cpp.projection_extension=projection
    torch.cuda.synchronize()
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
        'revision':REVISION,'lease_path':job['lease_path']})
    if proof!=manifest['model_proof']:raise ValueError('Model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gpu_gate=None;gc.collect();torch.cuda.synchronize();stream=ReusablePredictionStream(torch,device='cuda:0')
    base=root/stage;base.mkdir(parents=True,exist_ok=True);outputs=[];reports=[];geometry=[]
    for rid in TIMING_IDS[:2]:
        meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
        record,_=_load_diagnostic(items[rid],plain,PRIOR);captures={}
        for method in ('original_projection','cpp_projection'):
            check_lease(job['lease_path']);budget(2<<20,execution=execution)
            token=hashlib.sha256(json.dumps([rid,method],separators=(',',':')).encode()).hexdigest()[:24]
            folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
            done=_receipt(folder/'complete.json',identity)
            if done is None:
                audited=ThreadAuditedHistory(cpp if method=='cpp_projection' else original)
                with packet_transport(True),select_router('cpu_aten_router',router):
                    trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,audited,record,
                        prompts[rid]['prompt'],meta,method='cpu_async',maximum=9,lease=job['lease_path'],
                        round_index=0,prediction_stream=stream,diagnostic=True)
                if trial['real_decode_forwards']!=8 or trial['token_ids_equal'] is not True:
                    raise ValueError('Real smoke decode or token IDs differ')
                quality=compare_recorded_predictions(rid,events,8);enforce_predictions(quality)
                predictions=normalize_captured(captured)
                if len(predictions)!=8*len(LAYERS):raise ValueError('Projection smoke capture incomplete')
                trial['reference_quality']=quality;trial['projection_method']=method
                trial['actual_actor_thread_audit']=audited.one_observation()
                folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'request.json',trial)
                atomic_json(folder/'clock.json',clock);atomic_json(folder/'predictions.json',predictions)
                _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
                done=_commit(folder,identity,{'request_id':rid,'method':method},
                    ['request.json','clock.json','predictions.json','events.csv','maintenance.csv'])
            reports.append(read_json(folder/'request.json'));captures[method]=read_json(folder/'predictions.json')
            outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
            stream.require_idle();gc.collect()
        mismatch=compare_captured(captures['original_projection'],captures['cpp_projection'])
        if mismatch:
            atomic_json(base/'mismatch.json',{'request_id':rid,'differences':mismatch})
            raise ValueError('Live C++ candidate/state/Top6 mismatch')
        geometry.append(audit_real_projection(record,gate,projection))
    if len(reports)!=4 or sum(x['events'] for x in geometry)!=400:
        raise ValueError('Real projection smoke coverage incomplete')
    summary={'passed':True,'trials':4,'requests':2,'compared_events':400,
        'candidate_state_top6_mismatches':0,'two_row':sum(x['two_row'] for x in geometry),
        'five_row':sum(x['five_row'] for x in geometry),
        'all_native_branch_gate_and_token_checks_passed':True,'all_actors_drained':True,
        'projection_binary':projection_proof,'router_binary':router_proof,'prior_80k_audit':equivalence,
        'prior_aten_smoke':aten_smoke,'prior_packet_smoke':packet_smoke,
        'precision':precision,'precision_settings':settings,'requests_detail':reports,
        'note':'Diagnostic only; timings are not performance results. Raw projection geometry replay uses SHA-bound branches checked against native live outputs.'}
    atomic_json(base/'summary.json',summary);outputs.append(base/'summary.json')
    return _stage_receipt(job,outputs,trials=4,compared_events=400)


def main():
    import argparse
    from .common import BusinessBusy
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
