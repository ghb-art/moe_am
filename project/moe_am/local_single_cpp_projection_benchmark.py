"""Same-worker real-request timing for original vs C++ projection."""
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
from .five_core_live import _rss
from .history_capture_v2 import validate_architecture
from .joint_adapters import decoder_spec
from .joint_collector import load_native
from .local_single_aten_router_benchmark import select_router,validate_aten_smoke
from .local_single_aten_router_smoke import load_aten_backend
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_report import paired_bootstrap,summarize_events
from .local_single_async_v2 import ReusablePredictionStream
from .local_single_benchmark import _commit,_inputs,_receipt,_stage_receipt
from .local_single_cpu_benchmark import LAYERS,REQUIRED_SOURCES,_csv,_history_bytes,_resources,_trial,assemble_input
from .local_single_cpu_core import CpuGateBank
from .local_single_cpu_native_ids_benchmark import ThreadAuditedHistory
from .local_single_cpu_packet_smoke import packet_transport
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_cpu_prestage_benchmark import enforce_predictions,parse_events
from .local_single_cpp_projection import CppProjectionHistory
from .local_single_cpp_projection_equivalence_v2 import load_tested_extension
from .local_single_pipeline import budget,check_worker_receipt,validate_config,verify
from .local_single_thread_audit import inspect_threads

SMOKE=Path('/opt/moe/data/results/local_single_cpp_projection_smoke_v1')
METHODS=('pure','original_projection','cpp_projection')


def design():
    base=list(METHODS);random.Random(17).shuffle(base)
    return [(rid,method,rnd) for rnd in range(4) for i,rid in enumerate(TIMING_IDS)
            for method in base[(rnd+i)%3:]+base[:(rnd+i)%3]]


def validate_projection_smoke(config):
    prior=read_json(SMOKE/'run_config.json');verify(prior,SMOKE)
    receipt=check_worker_receipt(SMOKE,'cpp_projection_smoke',prior['identity'])
    path=SMOKE/'cpp_projection_smoke/summary.json';summary=read_json(path)
    if (summary.get('passed') is not True or summary.get('trials')!=4 or summary.get('requests')!=2
            or summary.get('compared_events')!=400 or summary.get('candidate_state_top6_mismatches')!=0
            or summary.get('two_row')!=400 or summary.get('five_row')!=350
            or summary.get('all_native_branch_gate_and_token_checks_passed') is not True
            or summary.get('all_actors_drained') is not True):
        raise ValueError('Real-forward C++ projection smoke incomplete')
    for p in (receipt,SMOKE/'run_config.json',path):
        if config.get('inputs',{}).get(str(p))!=sha_file(p):raise ValueError('Projection smoke evidence is not pinned')
    for name,digest in prior['sources'].items():
        if config.get('sources',{}).get(name)!=digest:raise ValueError('Projection smoke source differs: '+name)
    return {'identity':prior['identity'],'receipt_sha256':sha_file(receipt),'summary_sha256':sha_file(path),
            'projection_binary_sha256':summary['projection_binary']['binary_sha256'],
            'router_binary_sha256':summary['router_binary']['extension_sha256'],
            'prior_80k_audit':summary['prior_80k_audit']}


def memory_summary(rows):
    output={}
    for method in METHODS:
        selected=[r for r in rows if r.get('projection_method')==method]
        if not selected:raise ValueError('Missing method memory observations')
        def aggregate(values):
            values=[v for v in values if v is not None]
            return {'mean':statistics.mean(values),'max':max(values)} if values else None
        output[method]={
            'cpu_rss_after_bytes':aggregate(r.get('rss_after',{}).get('VmRSS_bytes') for r in selected),
            'cpu_pss_after_bytes':aggregate(r.get('rss_after',{}).get('Pss_bytes') for r in selected),
            'gpu_allocated_before_bytes':aggregate(r.get('gpu_allocated_before_bytes') for r in selected),
            'gpu_reserved_before_bytes':aggregate(r.get('gpu_reserved_before_bytes') for r in selected),
            'gpu_peak_allocated_bytes':aggregate(r.get('gpu_peak_allocated_bytes') for r in selected),
            'gpu_peak_reserved_bytes':aggregate(r.get('gpu_peak_reserved_bytes') for r in selected)}
    return output


def run(job):
    import torch
    stage=job['stage'];root=Path(job['output_dir']);config=read_json(job['run_config_path'])
    if stage!='cpp_projection_benchmark' or job.get('gpu') is not True:
        raise ValueError('Expected guarded projection benchmark')
    required=set(REQUIRED_SOURCES)|{'moe_am/local_single_cpp_projection_benchmark.py',
        'moe_am/local_single_cpp_projection_smoke.py','moe_am/local_single_cpp_projection_equivalence_v2.py',
        'moe_am/local_single_cpp_projection.py','moe_am/cpp/local_single_projection.cpp',
        'tests/test_local_single_cpp_projection_benchmark.py'}
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=root.resolve() or
            not required.issubset(config.get('sources',{}))):raise ValueError('Projection benchmark identity incomplete')
    verify(config,root);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    smoke=validate_projection_smoke(config);aten_smoke=validate_aten_smoke(config)
    rss_before_router=_rss();t=time.perf_counter_ns();router,router_proof=load_aten_backend(config)
    router_load_ms=(time.perf_counter_ns()-t)/1e6;rss_after_router=_rss()
    t=time.perf_counter_ns();projection,projection_proof=load_tested_extension(config)
    projection_load_ms=(time.perf_counter_ns()-t)/1e6;rss_after_projection=_rss()
    if (projection_proof['binary_sha256']!=smoke['projection_binary_sha256']
            or router_proof['extension_sha256']!=smoke['router_binary_sha256']):
        raise ValueError('Benchmark binaries differ from real smoke')
    records,gpu_gate,manifest,prompts,items,_,precision,settings=_inputs(dict(job,stage='benchmark'))
    t=time.perf_counter_ns();gate=CpuGateBank.from_checkpoint(job['model_path']);gate_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();original=PrestagedCpuHistory(records,gate,history_gate=gpu_gate,
        layers=LAYERS,lease_path=job['lease_path']);torch.cuda.synchronize();history_ms=(time.perf_counter_ns()-t)/1e6
    cpp=CppProjectionHistory.__new__(CppProjectionHistory);cpp.__dict__.update(original.__dict__);cpp.projection_extension=projection
    t=time.perf_counter_ns();model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
        'revision':REVISION,'lease_path':job['lease_path']});model_ms=(time.perf_counter_ns()-t)/1e6
    if proof!=manifest['model_proof']:raise ValueError('Model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gpu_gate=None;gc.collect();torch.cuda.synchronize();stream=ReusablePredictionStream(torch,device='cuda:0')
    main_thread=inspect_threads(4)
    base=root/stage;base.mkdir(parents=True,exist_ok=True);by_id={str(r['id']):r for r in records}
    entries=design();rows=[];outputs=[];warmed=set()
    for rid,method,rnd in entries:
        check_lease(job['lease_path']);budget(2<<20,execution=execution)
        token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
        folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
        done=_receipt(folder/'complete.json',identity)
        if done is None:
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            record=dict(by_id[rid],**plain);engine='pure' if method=='pure' else 'cpu_async';warmup=None
            history=ThreadAuditedHistory(cpp if method=='cpp_projection' else original)
            with packet_transport(method!='pure'),select_router('pure' if method=='pure' else 'cpu_aten_router',router):
                if (rid,method) not in warmed:
                    t=time.perf_counter_ns();warm,*_=_trial(model,tokenizer,spec,modules,history,record,
                        prompts[rid]['prompt'],meta,method=engine,maximum=9,lease=job['lease_path'],
                        round_index=-1,prediction_stream=stream)
                    if warm['real_decode_forwards']!=8:raise ValueError('Warmup requires eight decode steps')
                    warmup={'wall_ms':(time.perf_counter_ns()-t)/1e6,'decode_forwards':8,'outside_request_wall':True}
                    if method!='pure':warmup['actor_thread_audit']=history.one_observation()
                    warmed.add((rid,method))
                history.observations.clear()
                trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,history,record,
                    prompts[rid]['prompt'],meta,method=engine,maximum=65,lease=job['lease_path'],
                    round_index=rnd,prediction_stream=stream,diagnostic=False)
            if captured:raise ValueError('Diagnostic capture entered formal timing')
            if method!='pure':
                trial['actor_thread_audit']=history.one_observation()
                quality=compare_recorded_predictions(rid,events,trial['real_decode_forwards'])
                enforce_predictions(quality);trial['reference_quality']=quality
            trial['projection_method']=method;trial['warmup_outside_formal_timing']=warmup
            folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'request.json',trial);atomic_json(folder/'clock.json',clock)
            _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
            done=_commit(folder,identity,{'request_id':rid,'method':method,'round':rnd},
                         ['request.json','clock.json','events.csv','maintenance.csv'])
        trial=read_json(folder/'request.json')
        if (trial.get('projection_method')!=method or trial.get('token_ids_equal') is not True
                or trial.get('stop_reason_equal') is not True):raise ValueError('Resumed trial or generation differs')
        if method!='pure':
            enforce_predictions(trial['reference_quality']);audit=trial.get('actor_thread_audit',{})
            if (audit.get('requested')!=4 or audit.get('torch_intraop')!=4 or audit.get('mkl_max_threads')!=4
                    or not audit.get('openblas') or any(x.get('threads')!=4 for x in audit['openblas'])):
                raise ValueError('Actual actor thread audit differs')
        rows.append(trial);outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
        stream.require_idle();gc.collect()
    if len(rows)!=60:raise ValueError('Expected 5 requests × 3 methods × 4 rounds')
    means={m:{rid:statistics.mean(r['request_wall_ms'] for r in rows if r['request_id']==rid and r['projection_method']==m)
              for rid in TIMING_IDS} for m in METHODS}
    pairs={f'{a}_vs_{b}':paired_bootstrap([(means[a][rid],means[b][rid]) for rid in TIMING_IDS])
           for a,b in (('original_projection','pure'),('cpp_projection','pure'),('cpp_projection','original_projection'))}
    deadline={}
    for method in ('original_projection','cpp_projection'):
        grouped=[]
        for rid,m,rnd in entries:
            if m!=method:continue
            token=hashlib.sha256(json.dumps([rid,m,rnd],separators=(',',':')).encode()).hexdigest()[:24]
            trial=next(r for r in rows if (r['request_id'],r['projection_method'],r['round'])==(rid,m,rnd))
            events=parse_events(base/'trials'/token/'events.csv',rid,rnd,trial['real_decode_forwards'],trial['clock_calibrated'])
            grouped.append({'request_id':rid,'round':rnd,'events':events})
        layers,request_layers,request_rows,overall=summarize_events(grouped);deadline[method]=overall
        for suffix,data in (('by_layer',layers),('by_request_layer',request_layers),('by_request',request_rows)):
            path=base/(method+'_'+suffix+'.csv');_csv(path,data);outputs.append(path)
    build=read_json('/opt/moe/data/execution/local_single_cpp_projection_v1/build_receipt.json')
    build_dir=Path(build['library']).parent
    build_files={str(p):{'bytes':p.stat().st_size,'sha256':sha_file(p)} for p in sorted(build_dir.rglob('*')) if p.is_file() and not p.is_symlink()}
    summary={'passed':True,'trials':60,'requests':rows,'projection_smoke':smoke,'aten_router_smoke':aten_smoke,
        'request_mean_ms':{m:statistics.mean(means[m].values()) for m in METHODS},'memory_by_method':memory_summary(rows),
        'paired_comparisons':pairs,'main_accuracy_and_gate_entry_deadline':deadline,
        'setup':{'model_load_ms':model_ms,'cpu_gate_load_ms':gate_ms,'history_build_ms':history_ms,
                 'history_cpu_key_bytes':_history_bytes(original),'cpu_gate':gate.description(),
                 'router_load_ms':router_load_ms,'projection_load_ms':projection_load_ms,
                 'rss_before_router':rss_before_router,'rss_after_router':rss_after_router,
                 'rss_after_projection':rss_after_projection,'projection_build_files':build_files,
                 'projection_build_bytes':sum(x['bytes'] for x in build_files.values()),
                 'projection_compile_ms':None,'projection_build_receipt':build,
                 'main_thread_audit':main_thread,'resources':_resources(torch),
                 'precision':precision,'precision_settings':settings},
        'note':'Both CPU prediction methods use identical ATen router, packet transport and actor-thread audit; Pure has no actor audit. Both extensions load once for all groups. Compilation time is unmeasured; test duration is not compilation time. Full request includes actor/stream drain; every timed Top6 checked. Three methods and four rounds are near-balanced, not exactly balanced.'}
    atomic_json(base/'summary.json',summary);outputs.append(base/'summary.json');stream.require_idle()
    return _stage_receipt(job,outputs,trials=60)


def main():
    import argparse
    from .common import BusinessBusy
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
