"""Require real-model isolation smoke before the four-level benchmark."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

from .common import atomic_json,check_lease,read_json
from .five_core_live import SerialMethodObserver,_load_diagnostic
from .five_core_prepare import REVISION
from .history_capture_v2 import validate_architecture
from .joint_adapters import decoder_spec
from .joint_collector import load_native
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_v2 import ReusablePredictionStream
from .local_single_benchmark import _commit,_inputs,_receipt,_stage_receipt
from .local_single_cpu_benchmark import LAYERS,TIMING_IDS,_csv,_trial,assemble_input
from .local_single_cpu_core import CpuGateBank
from .local_single_cpu_isolation_benchmark import METHODS,_isolation_trial
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_cpu_prestage_benchmark import enforce_predictions,validate_smoke
from .local_single_pipeline import PRIOR,budget,check_worker_receipt,validate_config,verify


def enforce_smoke(summary):
    if (summary.get('passed') is not True or summary.get('trials')!=8
            or summary.get('decode_forwards_per_trial')!=8
            or summary.get('all_native_branches_gate_and_tokens_equal') is not True
            or summary.get('all_actors_drained') is not True):
        raise ValueError('Isolation real-model smoke is incomplete')


def run(job):
    import torch
    root=Path(job['output_dir']);stage=job['stage'];config=read_json(job['run_config_path'])
    if stage not in ('cpu_isolation_smoke','cpu_isolation_benchmark') or job.get('gpu') is not True:
        raise ValueError('Expected guarded isolation GPU-model stage')
    required={'moe_am/local_single_cpu_isolation_guarded.py',
              'tests/check_local_single_cpu_isolation_guarded.py'}
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=root.resolve() or
            not required.issubset(config.get('sources',{}))):
        raise ValueError('Isolation smoke source identity incomplete')
    verify(config,root);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    if stage=='cpu_isolation_benchmark':
        check_worker_receipt(root,'cpu_isolation_smoke',job['identity'])
        enforce_smoke(read_json(root/'cpu_isolation_smoke/summary.json'))
        from .local_single_cpu_isolation_benchmark import run as benchmark
        return benchmark(job)
    prestage_smoke=validate_smoke(config)
    records,gpu_gate,manifest,prompts,items,_,_,_=_inputs(dict(job,stage='smoke'))
    cpu_gate=CpuGateBank.from_checkpoint(job['model_path'])
    history=PrestagedCpuHistory(records,cpu_gate,history_gate=gpu_gate,layers=LAYERS,lease_path=job['lease_path'])
    torch.cuda.synchronize()
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
                                         'revision':REVISION,'lease_path':job['lease_path']})
    if proof!=manifest['model_proof']:raise ValueError('Model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gpu_gate=None;gc.collect();torch.cuda.synchronize()
    stream=ReusablePredictionStream(torch,device='cuda:0');base=root/stage;base.mkdir(parents=True,exist_ok=True)
    trials=[];outputs=[]
    for rid in TIMING_IDS[:2]:
        meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
        record,_=_load_diagnostic(items[rid],plain,PRIOR)
        for method in METHODS:
            check_lease(job['lease_path']);budget(2<<20,execution=execution)
            token=hashlib.sha256(json.dumps([rid,method],separators=(',',':')).encode()).hexdigest()[:24]
            folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
            done=_receipt(folder/'complete.json',identity)
            if done is None:
                audit=SerialMethodObserver(model,spec,modules,'pure',None,job['lease_path'],
                                           expected_trace=record,verify_inputs=True)
                with audit:
                    if method in ('pure','cpu_async'):
                        trial,events,clock,_,maintenance=_trial(model,tokenizer,spec,modules,history,record,
                            prompts[rid]['prompt'],meta,method=method,maximum=9,lease=job['lease_path'],
                            round_index=0,prediction_stream=stream,diagnostic=False)
                        if method=='cpu_async':
                            quality=compare_recorded_predictions(rid,events,trial['real_decode_forwards'])
                            enforce_predictions(quality);trial['reference_quality']=quality
                    else:
                        trial,events,clock,maintenance=_isolation_trial(model,tokenizer,spec,modules,record,
                            prompts[rid]['prompt'],meta,method=method,maximum=9,lease=job['lease_path'],
                            round_index=0,stream=stream)
                if trial['real_decode_forwards']!=8 or trial['token_ids_equal'] is not True:
                    raise ValueError('Isolation smoke decode/token count differs')
                expected={k:8*(27 if k in ('a','ffn') else 26) for k in audit.smoke_checks}
                if audit.smoke_checks!=expected:
                    raise ValueError('Native branch or gate audit coverage incomplete')
                consumed=torch.cat(audit.input_ids).cpu().tolist()
                if consumed!=meta['generated_token_ids'][:8]:raise ValueError('Consumed smoke inputs differ')
                if method=='capture_transfer' and trial['queue']['retained_snapshot_bytes']!=0:
                    raise ValueError('Transfer actor did not drain/clear CPU snapshots')
                trial['native_checks']=audit.smoke_checks;trial['actor_fully_drained']=True
                trial['smoke_only_no_performance_claim']=True
                folder.mkdir(parents=True,exist_ok=True)
                atomic_json(folder/'request.json',trial);atomic_json(folder/'clock.json',clock)
                _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
                done=_commit(folder,identity,{'request_id':rid,'method':method},
                             ['request.json','clock.json','events.csv','maintenance.csv'])
            trials.append(read_json(folder/'request.json'))
            outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
            stream.require_idle();gc.collect()
    if len(trials)!=8:raise ValueError('Expected eight independent smoke trials')
    summary={'passed':True,'trials':8,'decode_forwards_per_trial':8,
        'all_native_branches_gate_and_tokens_equal':True,'all_actors_drained':True,
        'prestage_smoke':prestage_smoke,'requests':trials,'note':'Diagnostic only; times not performance results.'}
    enforce_smoke(summary);atomic_json(base/'summary.json',summary);outputs.append(base/'summary.json')
    return _stage_receipt(job,outputs,trials=8)


def main():
    import argparse
    from .common import BusinessBusy
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
