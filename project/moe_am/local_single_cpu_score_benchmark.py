"""Paired CPU packet score-buffer benchmark after strict 80k audit."""
from __future__ import annotations

import gc
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from .common import atomic_json,check_lease,read_json,sha_file
from .five_core_prepare import REVISION,TIMING_IDS
from .history_capture_v2 import validate_architecture
from .joint_adapters import decoder_spec
from .joint_collector import load_native
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_report import paired_bootstrap,summarize_events
from .local_single_async_v2 import ReusablePredictionStream
from .local_single_benchmark import _commit,_inputs,_receipt,_stage_receipt
from .local_single_cpu_benchmark import LAYERS,REQUIRED_SOURCES,_csv,_resources,_trial,assemble_input
from .local_single_cpu_core import CpuGateBank
from .local_single_cpu_packet_benchmark import validate_packet_smoke
from .local_single_cpu_packet_smoke import packet_transport
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_cpu_prestage_benchmark import enforce_predictions,parse_events
from .local_single_cpu_score_buffer import InPlaceScoreHistory
from .local_single_pipeline import budget,check_worker_receipt,validate_config,verify

EQUIVALENCE=Path('/opt/moe/data/results/local_single_cpu_score_equivalence_v1')
CORE=('moe_am/local_single_cpu_score_buffer.py','moe_am/local_single_cpu_prestage.py',
      'moe_am/local_single_cpu_core.py','moe_am/local_cross_layer_index.py',
      'moe_am/local_single_reference.py')
METHODS=('pure','original_packet','score_packet')


def design():
    base=list(METHODS);random.Random(17).shuffle(base)
    return [(rid,method,rnd) for rnd in range(4) for i,rid in enumerate(TIMING_IDS)
            for method in base[(rnd+i)%3:]+base[:(rnd+i)%3]]


def validate_equivalence(config):
    old=read_json(EQUIVALENCE/'run_config.json');verify(old,EQUIVALENCE)
    receipt=check_worker_receipt(EQUIVALENCE,'score_buffer_equivalence',old['identity'])
    path=EQUIVALENCE/'score_buffer_equivalence/summary.json';summary=read_json(path)
    if (summary.get('passed') is not True or summary.get('requests')!=50
            or summary.get('events')!=80000 or summary.get('score_buffer_mismatches')!=0):
        raise ValueError('Required 80k score-buffer equivalence is incomplete')
    if any(config['sources'].get(name)!=old['sources'].get(name) for name in CORE):
        raise ValueError('80k audit and benchmark source identity differ')
    for p in (receipt,EQUIVALENCE/'run_config.json',path):
        if config.get('inputs',{}).get(str(p))!=sha_file(p):
            raise ValueError('80k equivalence evidence is not pinned')
    return {'identity':old['identity'],'receipt_sha256':sha_file(receipt),
            'summary_sha256':sha_file(path),
            'prior_gpu_reference_mismatches':summary.get('prior_gpu_reference_mismatches')}


def run(job):
    import torch
    stage=job['stage'];root=Path(job['output_dir']);config=read_json(job['run_config_path'])
    if stage!='score_packet_benchmark' or job.get('gpu') is not True:
        raise ValueError('Expected guarded score packet benchmark')
    required=set(REQUIRED_SOURCES)|set(CORE)|{'moe_am/local_single_cpu_score_benchmark.py',
        'tests/test_local_single_cpu_score_benchmark.py'}
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=root.resolve() or
            not required.issubset(config.get('sources',{}))):raise ValueError('Score benchmark identity incomplete')
    verify(config,root);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    equivalence=validate_equivalence(config);packet_smoke=validate_packet_smoke(config)
    records,gpu_gate,manifest,prompts,items,_,precision,settings=_inputs(dict(job,stage='benchmark'))
    t=time.perf_counter_ns();cpu_gate=CpuGateBank.from_checkpoint(job['model_path']);gate_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();history=PrestagedCpuHistory(records,cpu_gate,history_gate=gpu_gate,
        layers=LAYERS,lease_path=job['lease_path']);torch.cuda.synchronize();history_ms=(time.perf_counter_ns()-t)/1e6
    score_history=InPlaceScoreHistory.__new__(InPlaceScoreHistory);score_history.__dict__.update(history.__dict__)
    t=time.perf_counter_ns();model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
        'revision':REVISION,'lease_path':job['lease_path']});model_ms=(time.perf_counter_ns()-t)/1e6
    if proof!=manifest['model_proof']:raise ValueError('Model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gpu_gate=None;gc.collect();torch.cuda.synchronize();stream=ReusablePredictionStream(torch,device='cuda:0')
    base=root/stage;base.mkdir(parents=True,exist_ok=True);by_id={str(r['id']):r for r in records}
    entries=design();rows=[];outputs=[];warmed=set()
    for rid,method,rnd in entries:
        check_lease(job['lease_path']);budget(2<<20,execution=execution)
        token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
        folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
        done=_receipt(folder/'complete.json',identity)
        if done is None:
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            record=dict(by_id[rid],**plain);engine='pure' if method=='pure' else 'cpu_async'
            selected=score_history if method=='score_packet' else history;warmup=None
            with packet_transport(method!='pure'):
                if (rid,method) not in warmed:
                    t=time.perf_counter_ns()
                    warm,*_=_trial(model,tokenizer,spec,modules,selected,record,prompts[rid]['prompt'],meta,
                        method=engine,maximum=9,lease=job['lease_path'],round_index=-1,prediction_stream=stream)
                    if warm['real_decode_forwards']!=8:raise ValueError('Warmup requires eight decode steps')
                    warmup={'wall_ms':(time.perf_counter_ns()-t)/1e6,'decode_forwards':8,'outside_request_wall':True}
                    warmed.add((rid,method))
                trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,selected,record,
                    prompts[rid]['prompt'],meta,method=engine,maximum=65,lease=job['lease_path'],
                    round_index=rnd,prediction_stream=stream,diagnostic=False)
            if captured:raise ValueError('Diagnostic capture entered formal timing')
            if method!='pure':
                quality=compare_recorded_predictions(rid,events,trial['real_decode_forwards'])
                enforce_predictions(quality);trial['reference_quality']=quality
            trial['score_method']=method;trial['warmup_outside_formal_timing']=warmup
            folder.mkdir(parents=True,exist_ok=True)
            atomic_json(folder/'request.json',trial);atomic_json(folder/'clock.json',clock)
            _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
            done=_commit(folder,identity,{'request_id':rid,'method':method,'round':rnd},
                         ['request.json','clock.json','events.csv','maintenance.csv'])
        trial=read_json(folder/'request.json')
        if (trial.get('score_method')!=method or trial.get('token_ids_equal') is not True
                or trial.get('stop_reason_equal') is not True):raise ValueError('Resumed trial or generation differs')
        if method!='pure':enforce_predictions(trial['reference_quality'])
        rows.append(trial);outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
        stream.require_idle();gc.collect()
    if len(rows)!=60:raise ValueError('Expected 5 requests × 3 methods × 4 rounds')
    means={m:{rid:statistics.mean(r['request_wall_ms'] for r in rows if r['request_id']==rid and r['score_method']==m)
              for rid in TIMING_IDS} for m in METHODS}
    pairs={f'{a}_vs_{b}':paired_bootstrap([(means[a][rid],means[b][rid]) for rid in TIMING_IDS])
           for a,b in (('original_packet','pure'),('score_packet','pure'),('score_packet','original_packet'))}
    deadline={}
    for method in ('original_packet','score_packet'):
        grouped=[]
        for rid,m,rnd in entries:
            if m!=method:continue
            token=hashlib.sha256(json.dumps([rid,m,rnd],separators=(',',':')).encode()).hexdigest()[:24]
            trial=next(r for r in rows if (r['request_id'],r['score_method'],r['round'])==(rid,m,rnd))
            events=parse_events(base/'trials'/token/'events.csv',rid,rnd,trial['real_decode_forwards'],trial['clock_calibrated'])
            grouped.append({'request_id':rid,'round':rnd,'events':events})
        layers,request_layers,request_rows,overall=summarize_events(grouped);deadline[method]=overall
        for suffix,data in (('by_layer',layers),('by_request_layer',request_layers),('by_request',request_rows)):
            path=base/(method+'_'+suffix+'.csv');_csv(path,data);outputs.append(path)
    summary={'passed':True,'trials':len(rows),'requests':rows,'score_equivalence':equivalence,'packet_smoke':packet_smoke,
        'request_mean_ms':{m:statistics.mean(means[m].values()) for m in METHODS},
        'paired_comparisons':pairs,'main_accuracy_and_gate_entry_deadline':deadline,
        'setup':{'model_load_ms':model_ms,'cpu_gate_load_ms':gate_ms,'history_build_ms':history_ms,
                 'resources':_resources(torch),'precision':precision,'precision_settings':settings},
        'note':'Same shared immutable history and weights; requests carry separate private state. Full wall includes actor and stream drain; per-trial Top6 verified outside request wall.'}
    atomic_json(base/'summary.json',summary);outputs.append(base/'summary.json');stream.require_idle()
    return _stage_receipt(job,outputs,trials=60)


def main():
    import argparse
    from .common import BusinessBusy
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
