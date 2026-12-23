"""Four-way CPU packet benchmark with separate audited-clone native smoke."""
from __future__ import annotations

import contextlib
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from .common import BusinessBusy,atomic_json,check_lease,read_json,sha_file
from .five_core_live import _load_diagnostic
from .five_core_prepare import REVISION,TIMING_IDS
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_report import paired_bootstrap,summarize_events
from .local_single_benchmark import _commit,_inputs,_receipt,_stage_receipt
from .local_single_cpu_benchmark import LAYERS,REQUIRED_SOURCES,_csv,_trial,assemble_input
from .local_single_cpu_packet import CpuPacketCloneObserver,make_cpu_packet_actor
from .local_single_cpu_packet_audited_clone import CpuPacketAuditedCloneObserver
from .local_single_cpu_packet_no_clone import CpuPacketNoCloneObserver
from .local_single_cpu_packet_smoke import normalize_captured,compare_captured
from .local_single_no_clone_smoke import _diagnostic_owner
from .local_single_pipeline import PRIOR,budget,check_worker_receipt,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_cpu_packet_no_clone_benchmark_v1')
NOCLONE_SMOKE=Path('/opt/moe/data/results/local_single_cpu_packet_no_clone_smoke_v1')
METHODS=('pure','cpu_packet_clone','cpu_packet_audited_clone','cpu_packet_no_clone')
STAGES=('cpu_packet_audited_clone_smoke','cpu_packet_no_clone_benchmark')
EXTRA=frozenset({'moe_am/local_single_cpu_packet_no_clone_benchmark.py',
    'tests/test_local_single_cpu_packet_no_clone_benchmark.py',
    'moe_am/local_single_cpu_packet_audited_clone.py','tests/test_local_single_cpu_packet_audited_clone.py',
    'moe_am/local_single_cpu_packet_no_clone.py','moe_am/local_single_cpu_packet_no_clone_smoke.py',
    'tests/test_local_single_cpu_packet_no_clone.py','tests/test_local_single_cpu_packet_no_clone_smoke.py',
    'moe_am/local_single_cpu_packet.py','moe_am/local_single_cpu_packet_smoke.py',
    'tests/test_local_single_cpu_packet.py','tests/test_local_single_cpu_packet_smoke.py',
    'moe_am/local_single_cpu_prestage.py','moe_am/local_single_cpu_staged.py',
    'moe_am/local_single_cpu_prestage_benchmark.py'})


def design(rounds=4):
    if type(rounds) is not int or rounds<4:raise ValueError('At least four balanced rounds required')
    base=list(METHODS);random.Random(17).shuffle(base)
    return [(rid,m,rnd) for rnd in range(rounds) for i,rid in enumerate(TIMING_IDS)
            for m in base[(rnd+i)%len(base):]+base[:(rnd+i)%len(base)]]


def validate_no_clone_smoke(config):
    prior=read_json(NOCLONE_SMOKE/'run_config.json');verify(prior,NOCLONE_SMOKE)
    receipt=check_worker_receipt(NOCLONE_SMOKE,'cpu_packet_no_clone_smoke',prior['identity'])
    summary_path=NOCLONE_SMOKE/'cpu_packet_no_clone_smoke/summary.json';summary=read_json(summary_path)
    audits=summary.get('no_clone_snapshot_audits') or []
    if (summary.get('passed') is not True or summary.get('trials')!=4 or summary.get('requests')!=2
            or summary.get('decode_steps_per_request')!=8 or summary.get('compared_events')!=400
            or summary.get('candidate_state_top6_mismatches')!=0 or len(audits)!=2
            or any(a.get('passed') is not True or a.get('snapshots')!=616 for a in audits)
            or summary.get('all_native_branch_gate_and_token_checks_passed') is not True
            or summary.get('all_actors_drained') is not True):
        raise ValueError('CPU packet no-clone real-forward/lifetime smoke is incomplete')
    for path in (receipt,NOCLONE_SMOKE/'run_config.json',summary_path):
        if config.get('inputs',{}).get(str(path))!=sha_file(path):
            raise ValueError('CPU no-clone smoke evidence not bound')
    for name,digest in prior['sources'].items():
        if config.get('sources',{}).get(name)!=digest:
            raise ValueError('Benchmark source differs from no-clone smoke: '+name)
    return {'identity':prior['identity'],'receipt_sha256':sha_file(receipt),
            'summary_sha256':sha_file(summary_path)}


@contextlib.contextmanager
def transport(method,*,source_sha,diagnostic=False):
    from . import local_single_async,local_single_cpu_actor
    if method not in METHODS:raise ValueError('Unknown CPU packet transport')
    old_observer,old_factory=local_single_async.SingleDecodeObserver,local_single_cpu_actor.make_cpu_actor
    if method!='pure':
        observer_type=(CpuPacketAuditedCloneObserver if method=='cpu_packet_audited_clone'
                       else CpuPacketNoCloneObserver if method=='cpu_packet_no_clone' else None)
        if observer_type is None:
            local_single_async.SingleDecodeObserver=CpuPacketCloneObserver
        else:
            class BoundAudited(observer_type):
                def __init__(self,model,spec,modules,actor,*,target_layers,lease_path=None):
                    super().__init__(model,spec,modules,actor,target_layers=target_layers,
                        prediction_stream=actor._packet_stream,revision=REVISION,lease_path=lease_path,
                        diagnostic_source_sha256=source_sha,audit_snapshots=False)
                    self._diagnostic_authorized=False
                def _pre(self,module,args,kwargs):
                    if diagnostic and self.calls==0 and not self._diagnostic_authorized:
                        self.authorize_readonly_diagnostic(_diagnostic_owner(self));self._diagnostic_authorized=True
                    return super()._pre(module,args,kwargs)
            local_single_async.SingleDecodeObserver=BoundAudited
        local_single_cpu_actor.make_cpu_actor=make_cpu_packet_actor
    try:yield
    finally:
        local_single_async.SingleDecodeObserver=old_observer
        local_single_cpu_actor.make_cpu_actor=old_factory


def run(job):
    stage=job.get('stage')
    if (stage not in STAGES or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected guarded CPU no-clone stage in dedicated directory')
    config=read_json(job['run_config_path'])
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=ROOT.resolve() or
            not (set(REQUIRED_SOURCES)|set(EXTRA)).issubset(config.get('sources',{}))):
        raise ValueError('CPU no-clone benchmark source identity incomplete')
    verify(config,ROOT);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    no_clone_smoke=validate_no_clone_smoke(config)
    if stage=='cpu_packet_no_clone_benchmark':
        check_worker_receipt(ROOT,'cpu_packet_audited_clone_smoke',job['identity'])
        check=read_json(ROOT/'cpu_packet_audited_clone_smoke/summary.json')
        if (check.get('passed') is not True or check.get('compared_events')!=400
                or check.get('candidate_state_top6_mismatches')!=0):
            raise ValueError('Same-audit clone real-forward smoke is incomplete')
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
    alias='smoke' if stage=='cpu_packet_audited_clone_smoke' else 'benchmark'
    records,gpu_gate,manifest,prompts,items,_,precision,settings=_inputs(dict(job,stage=alias))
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
    stream=ReusablePredictionStream(torch,device='cuda:0');base=ROOT/stage;base.mkdir(parents=True,exist_ok=True)
    diagnostic=stage=='cpu_packet_audited_clone_smoke'
    entries=([(rid,m,0) for rid in TIMING_IDS[:2] for m in ('cpu_packet_clone','cpu_packet_audited_clone')]
             if diagnostic else design(job.get('rounds',4)))
    by_id={str(r['id']):r for r in records};rows=[];outputs=[];warmed=set()
    for rid,method,rnd in entries:
        check_lease(job['lease_path']);budget(2<<20,execution=execution)
        token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
        folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
        done=_receipt(folder/'complete.json',identity)
        if done is None:
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            record,_=_load_diagnostic(items[rid],plain,PRIOR) if diagnostic else (dict(by_id[rid],**plain),None)
            engine='pure' if method=='pure' else 'cpu_async';warmup=None
            with transport(method,source_sha=config['sources']['moe_am/five_core_live.py'],diagnostic=diagnostic):
                if not diagnostic and (rid,method) not in warmed:
                    start=time.perf_counter_ns()
                    warm,*_=_trial(model,tokenizer,spec,modules,history,record,prompts[rid]['prompt'],meta,
                        method=engine,maximum=9,lease=job['lease_path'],round_index=-1,prediction_stream=stream)
                    if warm['real_decode_forwards']!=8:raise ValueError('Warmup requires eight decode steps')
                    warmup={'wall_ms':(time.perf_counter_ns()-start)/1e6,'decode_forwards':8,'outside_request_wall':True}
                    warmed.add((rid,method))
                trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,history,record,
                    prompts[rid]['prompt'],meta,method=engine,maximum=9 if diagnostic else 65,
                    lease=job['lease_path'],round_index=rnd,prediction_stream=stream,diagnostic=diagnostic)
            if diagnostic:
                if trial['real_decode_forwards']!=8 or len(captured)!=200:raise ValueError('Audited clone smoke incomplete')
                predictions=normalize_captured(captured)
            elif captured:raise ValueError('Diagnostic capture cannot enter formal timing')
            if method!='pure':
                quality=compare_recorded_predictions(rid,events,trial['real_decode_forwards'])
                enforce_predictions(quality);trial['reference_quality']=quality
            trial['transport']=method;trial['warmup_outside_formal_timing']=warmup
            folder.mkdir(parents=True,exist_ok=True)
            atomic_json(folder/'request.json',trial);atomic_json(folder/'clock.json',clock)
            _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
            names=['request.json','clock.json','events.csv','maintenance.csv']
            if diagnostic:atomic_json(folder/'predictions.json',predictions);names.append('predictions.json')
            done=_commit(folder,identity,{'request_id':rid,'method':method,'round':rnd},names)
        trial=read_json(folder/'request.json')
        if trial.get('transport')!=method or trial.get('token_ids_equal') is not True:
            raise ValueError('Resumed trial transport or token IDs differ')
        if not diagnostic and trial.get('stop_reason_equal') is not True:raise ValueError('Stop reason differs')
        if method!='pure':enforce_predictions(trial['reference_quality'])
        rows.append(trial);outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
        stream.require_idle();gc.collect()
    if len(rows)!=len(entries):raise ValueError('Incomplete CPU no-clone trials')
    if diagnostic:
        for rid in TIMING_IDS[:2]:
            snapshots=[]
            for method in ('cpu_packet_clone','cpu_packet_audited_clone'):
                token=hashlib.sha256(json.dumps([rid,method,0],separators=(',',':')).encode()).hexdigest()[:24]
                snapshots.append(read_json(base/'trials'/token/'predictions.json'))
            differences=compare_captured(*snapshots)
            if differences:raise RuntimeError('Audited clone differs from clone: '+json.dumps(differences[:8]))
        report={'passed':True,'trials':len(rows),'requests':2,'compared_events':400,
            'candidate_state_top6_mismatches':0,'no_clone_smoke':no_clone_smoke,
            'requests_detail':rows,'note':'Audited-clone real-forward diagnostic, not performance.'}
    else:
        means={m:{rid:statistics.mean(r['request_wall_ms'] for r in rows if r['request_id']==rid and r['transport']==m)
                  for rid in TIMING_IDS} for m in METHODS}
        comparisons={f'{a}_vs_{b}':paired_bootstrap([(means[a][rid],means[b][rid]) for rid in TIMING_IDS])
            for a,b in (('cpu_packet_clone','pure'),('cpu_packet_audited_clone','pure'),
                        ('cpu_packet_no_clone','pure'),('cpu_packet_no_clone','cpu_packet_clone'),
                        ('cpu_packet_no_clone','cpu_packet_audited_clone'))}
        deadline={}
        for method in METHODS[1:]:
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
        report={'passed':True,'trials':len(rows),'requests':rows,'no_clone_smoke':no_clone_smoke,
            'request_mean_ms':{m:statistics.mean(means[m].values()) for m in METHODS},
            'paired_comparisons':comparisons,'main_accuracy_and_gate_entry_deadline':deadline,
            'setup':{'model_load_ms':model_load_ms,'cpu_gate_load_ms':gate_load_ms,
                'history_build_ms':history_build_ms,'history_cpu_key_bytes':_history_bytes(history),
                'cpu_gate':cpu_gate.description(),'resources':_resources(torch),
                'precision':precision,'precision_settings':settings},
            'note':'Same CPU history and markers. Audited clone/no-clone share source/hook checks; CPU-ready and full actor drain are included.'}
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
