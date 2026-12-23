"""Guarded, paired CPU native-ID benchmark bound to full-model smoke."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import threading
import time

from .common import BusinessBusy,atomic_json,check_lease,read_json,sha_file
from .five_core_prepare import REVISION,TIMING_IDS
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_report import paired_bootstrap,summarize_events
from .local_single_benchmark import _commit,_inputs,_receipt,_stage_receipt
from .local_single_cpu_benchmark import LAYERS,REQUIRED_SOURCES,_csv,_trial,assemble_input
from .local_single_cpu_native_ids_smoke import EXTRA as SMOKE_SOURCES,packet_transport,id_validation
from .local_single_thread_audit import inspect_threads
from .local_single_pipeline import budget,check_worker_receipt,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_cpu_native_ids_benchmark_v1')
SMOKE=Path('/opt/moe/data/results/local_single_cpu_native_ids_smoke_v1')
METHODS=('pure','cpu_packet_original','cpu_packet_python_ids')
EXTRA=frozenset({'moe_am/local_single_cpu_native_ids_benchmark.py',
                 'tests/test_local_single_cpu_native_ids_benchmark.py',
                 'moe_am/local_single_thread_audit.py'}) | SMOKE_SOURCES


class ThreadAuditedRequest:
    """Observe the actual prediction actor once without modifying its math."""
    def __init__(self, inner, observations, probe=inspect_threads):
        self.inner, self.observations, self.probe = inner, observations, probe
        self.checked = False

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def begin_token(self, step):
        if not self.checked:
            if step != 0:
                raise ValueError('Actor thread audit requires the first decode step')
            started = time.perf_counter_ns()
            info = self.probe(4)
            self.observations.append(dict(info, actor_thread_id=threading.get_ident(),
                                          probe_wall_ms=(time.perf_counter_ns()-started)/1e6))
            self.checked = True
        return self.inner.begin_token(step)


class ThreadAuditedHistory:
    def __init__(self, inner, probe=inspect_threads):
        self.inner, self.probe, self.observations = inner, probe, []

    def for_request(self, *args, **kwargs):
        return ThreadAuditedRequest(self.inner.for_request(*args, **kwargs),
                                    self.observations, self.probe)

    def one_observation(self):
        if len(self.observations) != 1:
            raise ValueError('Expected one actual actor thread audit')
        return self.observations[0]


def design(rounds=4):
    if rounds != 4:raise ValueError('Exactly four rounds required')
    base=list(METHODS);random.Random(17).shuffle(base)
    return [(rid,method,rnd) for rnd in range(rounds) for i,rid in enumerate(TIMING_IDS)
            for method in base[(rnd+i)%len(base):]+base[:(rnd+i)%len(base)]]


def validate_native_ids_smoke(config):
    prior=read_json(SMOKE/'run_config.json');verify(prior,SMOKE)
    receipt=check_worker_receipt(SMOKE,'cpu_native_ids_smoke',prior['identity'])
    summary_path=SMOKE/'cpu_native_ids_smoke/summary.json';summary=read_json(summary_path)
    if (summary.get('passed') is not True or summary.get('trials')!=4 or summary.get('requests')!=2
            or summary.get('compared_events')!=3200
            or summary.get('candidate_state_logits_weights_top6_mismatches')!=0
            or summary.get('complete_generation_and_stop_reason_verified') is not True
            or summary.get('all_native_branch_gate_and_token_checks_passed') is not True
            or summary.get('all_actors_drained') is not True
            or summary.get('identical_trigger_and_gate_entry_exit_markers') is not True):
        raise ValueError('Exact CPU packet real-forward smoke is incomplete')
    for path in (receipt,SMOKE/'run_config.json',summary_path):
        if config.get('inputs',{}).get(str(path))!=sha_file(path):
            raise ValueError('Packet smoke evidence not bound in benchmark identity')
    for name,digest in prior['sources'].items():
        if config.get('sources',{}).get(name)!=digest:
            raise ValueError('Benchmark source differs from packet smoke: '+name)
    return {'identity':prior['identity'],'receipt_sha256':sha_file(receipt),
            'summary_sha256':sha_file(summary_path)}


def run(job):
    if (job.get('stage')!='cpu_native_ids_benchmark' or job.get('gpu') is not True
            or not job.get('lease_path') or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()
            or ROOT.is_symlink()):
        raise ValueError('Expected guarded CPU native IDs benchmark in dedicated directory')
    config=read_json(job['run_config_path'])
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=ROOT.resolve() or
            not (set(REQUIRED_SOURCES)|set(EXTRA)).issubset(config.get('sources',{}))):
        raise ValueError('CPU native IDs benchmark source identity incomplete')
    verify(config,ROOT);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    smoke=validate_native_ids_smoke(config)
    import torch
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
    base=ROOT/'cpu_native_ids_benchmark';base.mkdir(parents=True,exist_ok=True)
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
            with packet_transport(method!='pure'), id_validation(method=='cpu_packet_python_ids'):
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
        rows.append(trial);outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
        stream.require_idle();gc.collect()
    if len(rows)!=len(entries):raise ValueError('Incomplete CPU native IDs benchmark trials')
    means={m:{rid:statistics.mean(r['request_wall_ms'] for r in rows if r['request_id']==rid and r['transport']==m)
              for rid in TIMING_IDS} for m in METHODS}
    pairs={f'{a}_vs_{b}':paired_bootstrap([(means[a][rid],means[b][rid]) for rid in TIMING_IDS])
           for a,b in (('cpu_packet_python_ids','pure'),('cpu_packet_original','pure'),('cpu_packet_python_ids','cpu_packet_original'))}
    deadline={}
    for method in ('cpu_packet_original','cpu_packet_python_ids'):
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
    report={'passed':True,'trials':len(rows),'requests':rows,'native_ids_smoke':smoke,'prestage_smoke':prestage,
        'request_mean_ms':{m:statistics.mean(means[m].values()) for m in METHODS},
        'paired_comparisons':pairs,'main_accuracy_and_gate_entry_deadline':deadline,
        'setup':{'model_load_ms':model_load_ms,'cpu_gate_load_ms':gate_load_ms,
            'history_build_ms':history_build_ms,'history_cpu_key_bytes':_history_bytes(history),
            'cpu_gate':cpu_gate.description(),'resources':_resources(torch),
            'precision':precision,'precision_settings':settings,'main_thread_audit':main_thread},
        'note':'Same worker, 4-thread CPU history, native cloned branches and deadline markers. Each CPU actor audits its own library thread limits once inside request time, equally for both CPU methods. Pure has no actor or corresponding audit. Library limits do not measure active threads. Full request includes actor/stream drain; every timed Top6 checked. Four rounds across three groups give near-balanced positions, not exact balance.'}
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
