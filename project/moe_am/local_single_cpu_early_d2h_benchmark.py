"""Guarded same-worker packet/early-D2H benchmark bound to real smoke."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import contextlib
import time

from .common import BusinessBusy,atomic_json,check_lease,read_json,sha_file
from .five_core_prepare import REVISION,TIMING_IDS
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_report import paired_bootstrap,summarize_events
from .local_single_benchmark import _commit,_inputs,_receipt,_stage_receipt
from .local_single_cpu_benchmark import LAYERS,REQUIRED_SOURCES,_csv,_trial,assemble_input
from .local_single_cpu_native_ids_smoke import packet_transport
from .local_single_cpu_early_d2h_v2_smoke import EXTRA as SMOKE_SOURCES,load_aten_backend,CPU_EXECUTION,validate_v1_failure
from .local_single_aten_router_benchmark import validate_aten_smoke
from .local_single_cpu_early_d2h_v2 import early_d2h_transport,CAPACITY
from .local_single_cpu_native_ids_benchmark import ThreadAuditedHistory,validate_native_ids_smoke
from .local_single_thread_audit import inspect_threads
from .local_single_pipeline import budget,check_worker_receipt,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_cpu_early_d2h_benchmark_v1')
SMOKE=Path('/opt/moe/data/results/local_single_cpu_early_d2h_smoke_v2')
METHODS=('pure','cpu_packet','cpu_early_d2h')
EXTRA=frozenset({'moe_am/local_single_cpu_early_d2h_benchmark.py',
                 'tests/test_local_single_cpu_early_d2h_benchmark.py',
                 'moe_am/local_single_thread_audit.py'}) | SMOKE_SOURCES


@contextlib.contextmanager
def select_router(method,backend):
    """Swap only CPU ID-producing router for this fully drained trial."""
    from . import history_evaluation
    from .local_single_cpu_native_ids import native_ids_python
    from .local_single_aten_router import native_ids_aten
    previous=history_evaluation._native_ids
    if method=='cpu_python_router':history_evaluation._native_ids=native_ids_python
    elif method=='cpu_aten_router':
        def route(gate,layer,state,mode,top_k,expert_count):
            return native_ids_aten(gate,layer,state,mode,top_k,expert_count,backend=backend)
        history_evaluation._native_ids=route
    elif method!='pure':raise ValueError('Unknown CPU router method')
    try:yield
    finally:history_evaluation._native_ids=previous


def summarize_memory(rows):
    """Trial-level process and CUDA observations, not isolated predictor cost."""
    output={}
    for method in METHODS:
        selected=[r for r in rows if r.get('transport')==method]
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


def design(rounds=4):
    if rounds != 4:raise ValueError('Exactly four rounds required')
    base=list(METHODS);random.Random(17).shuffle(base)
    return [(rid,method,rnd) for rnd in range(rounds) for i,rid in enumerate(TIMING_IDS)
            for method in base[(rnd+i)%len(base):]+base[:(rnd+i)%len(base)]]


def validate_early_smoke(config):
    prior=read_json(SMOKE/'run_config.json');verify(prior,SMOKE)
    receipt=check_worker_receipt(SMOKE,'cpu_early_d2h_v2_smoke',prior['identity'])
    summary_path=SMOKE/'cpu_early_d2h_v2_smoke/summary.json';summary=read_json(summary_path)
    if (summary.get('passed') is not True or summary.get('trials')!=4 or summary.get('requests')!=2
            or summary.get('compared_events')!=3200
            or summary.get('candidate_state_norm_logits_probability_weights_top6_mismatches')!=0
            or summary.get('complete_generation_and_stop_reason_verified') is not True
            or summary.get('all_native_branch_gate_and_token_checks_passed') is not True
            or summary.get('all_actors_drained') is not True
            or summary.get('identical_trigger_and_gate_entry_exit_markers') is not True
            or summary.get('injected_failure_probes_passed') is not True
            or summary.get('injected_failure_probe_types')!=['producer_after_enqueue','consumer_after_wait']):
        raise ValueError('Exact early-D2H real-forward smoke is incomplete')
    from .local_single_cpu_early_d2h_v2_smoke import validate_transfer_stats
    details=summary.get('requests_detail',[])
    if len(details)!=4:raise ValueError('Early-D2H real smoke detail missing')
    for row in details:validate_transfer_stats(row,row.get('transport'))
    fault_path=SMOKE/'cpu_early_d2h_v2_smoke/fault_probes.json';fault=read_json(fault_path)
    if (fault.get('passed') is not True or [p.get('kind') for p in fault.get('probes',[])]
            !=['producer_after_enqueue','consumer_after_wait']):
        raise ValueError('Early-D2H fault probes missing')
    for p in fault['probes']:
        failure=p.get('failure') or {};pool=failure.get('pool') or {}
        if (p.get('injected_cause_observed') is not True or p.get('producer_stream_drained') is not True
                or p.get('transfer_stream_drained') is not True or 'InjectedD2HFault' not in p.get('main_error_chain_types',[])
                or 'InjectedD2HFault' not in p.get('actor_error_chain_types',[])
                or failure.get('actor_packet_cleared') is not True or failure.get('drain_error_type') is not None
                or pool.get('poisoned') is not True or pool.get('retired') is not True
                or pool.get('failure_drain_ok') is not True or pool.get('remaining_slots')!=0
                or pool.get('remaining_markers')!=0 or pool.get('remaining_root_events')!=0):
            raise ValueError('Early-D2H fault provenance or drain incomplete')
    if config.get('inputs',{}).get(str(fault_path))!=sha_file(fault_path):
        raise ValueError('Early-D2H fault receipt is not bound')
    for path in (receipt,SMOKE/'run_config.json',summary_path):
        if config.get('inputs',{}).get(str(path))!=sha_file(path):
            raise ValueError('Packet smoke evidence not bound in benchmark identity')
    for name,digest in prior['sources'].items():
        if config.get('sources',{}).get(name)!=digest:
            raise ValueError('Benchmark source differs from packet smoke: '+name)
    return {'identity':prior['identity'],'receipt_sha256':sha_file(receipt),
            'summary_sha256':sha_file(summary_path)}


def validate_formal_transfer(trial,method):
    queue=trial.get('queue') or {};stats=queue.get('early_d2h')
    if method in ('pure','cpu_packet'):
        if stats is not None:raise ValueError('Unpinned method unexpectedly has staging')
        return
    if method!='cpu_early_d2h' or not isinstance(stats,dict):
        raise ValueError('Formal early-D2H accounting is missing')
    steps=trial['real_decode_forwards']
    if (stats.get('capacity')!=CAPACITY or stats.get('storage_bytes')!=CAPACITY*2048*2
            or not 0<stats.get('max_live_slots',0)<=CAPACITY or stats.get('remaining_slots')!=0
            or stats.get('copies')!=steps*77 or stats.get('producer_ready_events')!=steps*77
            or stats.get('group_completion_events')!=steps*26 or stats.get('consumer_event_waits')!=steps*26
            or stats.get('remaining_markers')!=0 or stats.get('remaining_root_events')!=0
            or stats.get('poisoned') is not False or stats.get('retired') is not False
            or stats.get('audit_enabled') is not False or stats.get('audit_checks')!=0):
        raise ValueError('Formal early-D2H capacity, counts or drain differs')


def summarize_early(rows):
    selected=[r for r in rows if r.get('transport')=='cpu_early_d2h']
    if not selected:raise ValueError('No early-D2H request measurements')
    records=[]
    for row in selected:
        validate_formal_transfer(row,'cpu_early_d2h')
        s=row['queue']['early_d2h']
        records.append({'request_id':row['request_id'],'round':row['round'],
            'pinned_storage_bytes':s['storage_bytes'],'max_live_slots':s['max_live_slots'],
            'enqueue_wall_ns':s['enqueue_wall_ns'],'consumer_wait_wall_ns':s['consumer_wait_wall_ns'],
            'before':s['pin_observation_before'],'after':s['pin_observation_after'],
            'at_drain':s['pin_observation_at_drain']})
    return {'requests':len(records),'observations':records,
        'note':'Exact tensor storage/is_pinned checked. Host allocator counters and VmPin/VmLck are raw process observations; they need not measure all driver-locked pages or isolate the candidate.'}


def run(job):
    if (job.get('stage')!='cpu_early_d2h_benchmark' or job.get('gpu') is not True
            or not job.get('lease_path') or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()
            or ROOT.is_symlink()):
        raise ValueError('Expected guarded early-D2H benchmark in dedicated directory')
    config=read_json(job['run_config_path'])
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=ROOT.resolve() or
            not (set(REQUIRED_SOURCES)|set(EXTRA)).issubset(config.get('sources',{}))):
        raise ValueError('early-D2H benchmark source identity incomplete')
    verify(config,ROOT);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    smoke=validate_early_smoke(config)
    v1_failure=validate_v1_failure(config)
    native_ids_prior=validate_native_ids_smoke(config)
    aten_prior=validate_aten_smoke(config)
    import torch
    from .five_core_live import _rss
    rss_before_backend=_rss();start=time.perf_counter_ns()
    backend,backend_proof=load_aten_backend(config)
    backend_load_ms=(time.perf_counter_ns()-start)/1e6
    compiled=read_json(CPU_EXECUTION/'worker_complete.json')
    backend_setup={'proof':backend_proof,'binary_load_ms':backend_load_ms,
        'cpu_rss_before_load':rss_before_backend,'cpu_rss_after_load':_rss(),
        'build_ms':compiled['build_ms'],'build_directory':compiled['build_directory'],
        'build_bytes':compiled['build_bytes'],'build_files':compiled['build_files'],
        'build_cgroup_peak_bytes':compiled.get('cgroup_peak_bytes'),
        'note':'Compilation happened once in an earlier guarded CPU-only process and is not included in request timings; binary loaded once into this shared worker.'}
    from .history_capture_v2 import validate_architecture
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .local_single_async_v2 import ReusablePredictionStream
    from .local_single_cpu_benchmark import _history_bytes,_resources
    from .local_single_cpu_core import CpuGateBank
    from .local_single_cpu_prestage import PrestagedCpuHistory
    from .local_single_cpu_prestage_benchmark import enforce_predictions,parse_events,validate_smoke
    prestage=validate_smoke(config)
    records,gpu_gate,manifest,prompts,items,_,precision,settings=_inputs(dict(job,stage='benchmark'))
    start=time.perf_counter_ns();cpu_gate=CpuGateBank.from_checkpoint(job['model_path'])
    gate_load_ms=(time.perf_counter_ns()-start)/1e6
    start=time.perf_counter_ns()
    history=PrestagedCpuHistory(records,cpu_gate,history_gate=gpu_gate,layers=LAYERS,lease_path=job['lease_path'])
    torch.cuda.synchronize();history_build_ms=(time.perf_counter_ns()-start)/1e6
    start=time.perf_counter_ns()
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
                                         'revision':REVISION,'lease_path':job['lease_path']})
    model_load_ms=(time.perf_counter_ns()-start)/1e6
    if proof!=manifest['model_proof']:raise ValueError('Model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gpu_gate=None;gc.collect();torch.cuda.synchronize()
    stream=ReusablePredictionStream(torch,device='cuda:0')
    main_thread=inspect_threads(4)
    audited_history=ThreadAuditedHistory(history)
    base=ROOT/'cpu_early_d2h_benchmark';base.mkdir(parents=True,exist_ok=True)
    by_id={str(r['id']):r for r in records};entries=design(job.get('rounds',4))
    rows=[];outputs=[];warmed=set()
    for rid,method,rnd in entries:
        check_lease(job['lease_path']);budget(2<<20,execution=execution)
        token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
        folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+token).encode()).hexdigest()
        done=_receipt(folder/'complete.json',identity)
        if done is None:
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            record=dict(by_id[rid],**plain);engine='pure' if method=='pure' else 'cpu_async';warmup=None
            with packet_transport(method!='pure'), early_d2h_transport(method=='cpu_early_d2h'), select_router('cpu_aten_router' if method!='pure' else 'pure',backend):
                if (rid,method) not in warmed:
                    audited_history.observations.clear()
                    start=time.perf_counter_ns()
                    warm,*_=_trial(model,tokenizer,spec,modules,audited_history,record,prompts[rid]['prompt'],meta,
                        method=engine,maximum=9,lease=job['lease_path'],round_index=-1,prediction_stream=stream)
                    if warm['real_decode_forwards']!=8:raise ValueError('Warmup requires eight real decode steps')
                    warmup={'wall_ms':(time.perf_counter_ns()-start)/1e6,'decode_forwards':8,'outside_request_wall':True}
                    if method!='pure': warmup['actor_thread_audit']=audited_history.one_observation()
                    warmed.add((rid,method))
                audited_history.observations.clear()
                trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,audited_history,record,
                    prompts[rid]['prompt'],meta,method=engine,maximum=65,lease=job['lease_path'],
                    round_index=rnd,prediction_stream=stream,diagnostic=False)
            if captured:raise ValueError('Diagnostic capture cannot enter formal timing')
            if method!='pure':trial['actor_thread_audit']=audited_history.one_observation()
            validate_formal_transfer(trial,method)
            if method!='pure':
                quality=compare_recorded_predictions(rid,events,trial['real_decode_forwards'])
                enforce_predictions(quality);trial['reference_quality']=quality
            trial['transport']=method;trial['warmup_outside_formal_timing']=warmup
            folder.mkdir(parents=True,exist_ok=True)
            atomic_json(folder/'request.json',trial);atomic_json(folder/'clock.json',clock)
            _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
            done=_commit(folder,identity,{'request_id':rid,'method':method,'round':rnd},
                         ['request.json','clock.json','events.csv','maintenance.csv'])
        trial=read_json(folder/'request.json')
        if (trial.get('transport')!=method or trial.get('token_ids_equal') is not True
                or trial.get('stop_reason_equal') is not True):
            raise ValueError('Resumed trial transport or generation differs')
        if method!='pure':
            enforce_predictions(trial['reference_quality'])
            audit=trial.get('actor_thread_audit',{})
            if (audit.get('requested')!=4 or audit.get('torch_intraop')!=4
                    or audit.get('mkl_max_threads')!=4 or not audit.get('openblas')
                    or any(x.get('threads')!=4 for x in audit['openblas'])):
                raise ValueError('Missing or inconsistent actual actor-thread audit')
        validate_formal_transfer(trial,method)
        rows.append(trial);outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
        stream.require_idle();gc.collect()
    if len(rows)!=len(entries):raise ValueError('Incomplete early-D2H benchmark trials')
    means={m:{rid:statistics.mean(r['request_wall_ms'] for r in rows if r['request_id']==rid and r['transport']==m)
              for rid in TIMING_IDS} for m in METHODS}
    pairs={f'{a}_vs_{b}':paired_bootstrap([(means[a][rid],means[b][rid]) for rid in TIMING_IDS])
           for a,b in (('cpu_early_d2h','pure'),('cpu_packet','pure'),('cpu_early_d2h','cpu_packet'))}
    deadline={}
    for method in ('cpu_packet','cpu_early_d2h'):
        grouped=[]
        for rid,m,rnd in entries:
            if m!=method:continue
            token=hashlib.sha256(json.dumps([rid,m,rnd],separators=(',',':')).encode()).hexdigest()[:24]
            trial=next(r for r in rows if (r['request_id'],r['transport'],r['round'])==(rid,m,rnd))
            events=parse_events(base/'trials'/token/'events.csv',rid,rnd,trial['real_decode_forwards'],trial['clock_calibrated'])
            grouped.append({'request_id':rid,'round':rnd,'events':events})
        layers,request_layers,request_rows,overall=summarize_events(grouped);deadline[method]=overall
        for suffix,data in (('by_layer',layers),('by_request_layer',request_layers),('by_request',request_rows)):
            path=base/(method+'_'+suffix+'.csv');_csv(path,data);outputs.append(path)
    report={'passed':True,'trials':len(rows),'requests':rows,'early_smoke':smoke,'preserved_v1_failure':v1_failure,
        'aten_smoke':aten_prior,'native_ids_smoke':native_ids_prior,'prestage_smoke':prestage,
        'request_mean_ms':{m:statistics.mean(means[m].values()) for m in METHODS},
        'memory_by_method':summarize_memory(rows),
        'early_pinned_memory':summarize_early(rows),
        'paired_comparisons':pairs,'main_accuracy_and_gate_entry_deadline':deadline,
        'setup':{'model_load_ms':model_load_ms,'cpu_gate_load_ms':gate_load_ms,
            'history_build_ms':history_build_ms,'history_cpu_key_bytes':_history_bytes(history),
            'cpu_gate':cpu_gate.description(),'resources':_resources(torch),
            'precision':precision,'precision_settings':settings,'main_thread_audit':main_thread,
            'aten_backend':backend_setup},
        'note':'Both CPU methods use the same ATen router and native cloned branches; early D2H uses a bounded pinned pool. Early pool initialization and drain also sample host allocator and /proc status inside request time; baseline does not perform those pool-specific measurements. Same worker, 4-thread CPU history and deadline markers. Each CPU actor audits its own library thread limits once inside request time, equally for both CPU methods. Pure has no actor or corresponding audit. Library limits do not measure active threads. Full request includes actor/stream drain; every timed Top6 checked. Four rounds across three groups give near-balanced positions, not exact balance.'}
    path=base/'summary.json';atomic_json(path,report);outputs.append(path)
    stream.require_idle()
    return _stage_receipt(job,outputs,trials=len(rows))


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True,type=Path)
    args=parser.parse_args();job=read_json(args.job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
