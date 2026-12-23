"""Two-thread combined projection/router smoke and paired real requests."""
from __future__ import annotations

import gc
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from .common import atomic_json,check_lease,read_json,sha_file
from .five_core_live import _load_diagnostic,_rss
from .five_core_prepare import REVISION,TIMING_IDS
from .history_capture_v2 import validate_architecture
from .joint_adapters import decoder_spec
from .joint_collector import load_native
from .local_single_aten_router_benchmark import select_router,validate_aten_smoke
from .local_single_aten_router_smoke import load_aten_backend
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_report import paired_bootstrap,summarize_events
from .local_single_async_v2 import ReusablePredictionStream
from .local_single_benchmark import _commit,_receipt,_stage_receipt
from .local_single_cpu_benchmark import LAYERS,REQUIRED_SOURCES,_csv,_history_bytes,_resources,_trial,assemble_input
from .local_single_cpu_core import CpuGateBank
from .local_single_cpu_native_ids_benchmark import ThreadAuditedHistory
from .local_single_cpu_packet_smoke import packet_transport,normalize_captured,compare_captured
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_cpu_prestage_benchmark import enforce_predictions,parse_events
from .local_single_cpp_projection import CppProjectionHistory
from .local_single_cpp_projection_benchmark import validate_projection_smoke
from .local_single_cpp_projection_equivalence_v2 import load_tested_extension
from .local_single_pipeline import PRIOR,budget,check_worker_receipt,validate_config,verify
from .local_single_thread_audit import inspect_threads,inspect_new_thread
from .local_single_thread_core_v3 import inputs

FOUR_SMOKE=Path('/opt/moe/data/results/local_single_cpp_projection_smoke_v1')
FOUR_REFERENCE=Path('/opt/moe/data/results/local_single_projection_reference4_v1')


def design():
    base=['pure','cpp_two_threads'];random.Random(17).shuffle(base)
    return [(rid,method,rnd) for rnd in range(4) for i,rid in enumerate(TIMING_IDS)
            for method in base[(rnd+i)%2:]+base[:(rnd+i)%2]]


def compare_four_sealed(rid,method,rows,base):
    token=hashlib.sha256(json.dumps([rid,method],separators=(',',':')).encode()).hexdigest()[:24]
    path=FOUR_SMOKE/'cpp_projection_smoke/trials'/token/'predictions.json'
    mismatches=compare_captured(read_json(path),rows)
    if mismatches:
        atomic_json(base/'mismatch.json',{'scope':'sealed_four_thread_candidate_state_top6',
            'request_id':rid,'method':method,'differences':mismatches})
        raise ValueError('Two-thread candidate/state/Top6 differs from sealed four-thread smoke')


def validate_four_reference(config):
    """Bind separately saved four-thread raw/key audit; implementation-specific manifest."""
    from .local_single_cpp_four_thread_adapter import validate_reference
    return validate_reference(config,FOUR_REFERENCE)


def run(job):
    import torch
    n=job.get('threads');stage=job['stage'];root=Path(job['output_dir']);config=read_json(job['run_config_path'])
    smoke=stage=='cpp_two_thread_smoke';benchmark=stage=='cpp_two_thread_benchmark'
    if n!=2 or type(n) is not int or not (smoke or benchmark) or job.get('gpu') is not True:
        raise ValueError('Expected guarded two-thread smoke/benchmark')
    required=set(REQUIRED_SOURCES)|{'moe_am/local_single_cpp_two_thread_worker.py',
        'moe_am/local_single_cpp_two_thread_core.py','moe_am/local_single_cpp_four_thread_adapter.py',
        'moe_am/local_single_cpp_projection.py','moe_am/local_single_cpp_projection_smoke.py',
        'tests/check_local_single_cpp_two_thread_core.py'}
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=root.resolve() or
            not required.issubset(config.get('sources',{}))):raise ValueError('Two-thread source identity incomplete')
    verify(config,root);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    main_before=inspect_threads(2);four_reference=validate_four_reference(config)
    four_smoke=validate_projection_smoke(config);aten_smoke=validate_aten_smoke(config)
    projection,projection_proof=load_tested_extension(config);router,router_proof=load_aten_backend(config)
    if (projection_proof['binary_sha256']!=four_smoke['projection_binary_sha256']
            or router_proof['extension_sha256']!=four_smoke['router_binary_sha256']):
        raise ValueError('Two-thread binaries differ from sealed four-thread smoke')
    if benchmark:
        check_worker_receipt(root,'cpp_two_thread_smoke',job['identity'])
        prior=read_json(root/'cpp_two_thread_smoke/summary.json')
        if (prior.get('passed') is not True or prior.get('compared_events')!=400
                or prior.get('four_thread_mismatches')!=0 or prior.get('raw_and_key_mismatches')!=0):
            raise ValueError('Strict two-thread real-forward smoke incomplete')
    records,gpu_gate,manifest,prompts,items,_,precision,settings=inputs(job)
    t=time.perf_counter_ns();gate=CpuGateBank.from_checkpoint(job['model_path']);gate_ms=(time.perf_counter_ns()-t)/1e6
    from .local_single_cpp_four_thread_adapter import validate_gate
    validate_gate(gate,four_reference)
    t=time.perf_counter_ns();original=PrestagedCpuHistory(records,gate,history_gate=gpu_gate,
        layers=LAYERS,lease_path=job['lease_path']);torch.cuda.synchronize();history_ms=(time.perf_counter_ns()-t)/1e6
    cpp=CppProjectionHistory.__new__(CppProjectionHistory);cpp.__dict__.update(original.__dict__);cpp.projection_extension=projection
    t=time.perf_counter_ns();model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
        'revision':REVISION,'lease_path':job['lease_path']});model_ms=(time.perf_counter_ns()-t)/1e6
    if proof!=manifest['model_proof']:raise ValueError('Model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gpu_gate=None;gc.collect();torch.cuda.synchronize();stream=ReusablePredictionStream(torch,device='cuda:0')
    main_after=inspect_threads(2);representative_thread=inspect_new_thread(2)
    base=root/stage;base.mkdir(parents=True,exist_ok=True);by_id={str(r['id']):r for r in records}
    entries=([(rid,m,0) for rid in TIMING_IDS[:2] for m in ('original_projection','cpp_projection')]
             if smoke else design())
    rows=[];outputs=[];warmed=set();captures={}
    for rid,method,rnd in entries:
        check_lease(job['lease_path']);budget(2<<20,execution=execution);inspect_threads(2)
        token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
        folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
        done=_receipt(folder/'complete.json',identity)
        if done is None:
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            record,_=_load_diagnostic(items[rid],plain,PRIOR) if smoke else (dict(by_id[rid],**plain),None)
            engine='pure' if method=='pure' else 'cpu_async';warmup=None
            selected=original if method=='original_projection' else cpp
            history=ThreadAuditedHistory(selected,probe=lambda _ignored:inspect_threads(2))
            with packet_transport(method!='pure'),select_router('pure' if method=='pure' else 'cpu_aten_router',router):
                if benchmark and (rid,method) not in warmed:
                    t=time.perf_counter_ns();warm,*_=_trial(model,tokenizer,spec,modules,history,record,
                        prompts[rid]['prompt'],meta,method=engine,maximum=9,lease=job['lease_path'],
                        round_index=-1,prediction_stream=stream,diagnostic=False)
                    if warm['real_decode_forwards']!=8:raise ValueError('Warmup requires eight decode steps')
                    warmup={'wall_ms':(time.perf_counter_ns()-t)/1e6,'decode_forwards':8,'outside_request_wall':True}
                    if method!='pure':warmup['actor_thread_audit']=history.one_observation()
                    warmed.add((rid,method))
                history.observations.clear()
                trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,history,record,
                    prompts[rid]['prompt'],meta,method=engine,maximum=9 if smoke else 65,lease=job['lease_path'],
                    round_index=rnd,prediction_stream=stream,diagnostic=smoke)
            if smoke and trial['real_decode_forwards']!=8:raise ValueError('Smoke requires eight decode steps')
            if benchmark and captured:raise ValueError('Diagnostic capture entered formal timing')
            if method!='pure':
                trial['actor_thread_audit']=history.one_observation()
                quality=compare_recorded_predictions(rid,events,trial['real_decode_forwards'])
                enforce_predictions(quality);trial['reference_quality']=quality
            trial['projection_method']=method;trial['warmup_outside_formal_timing']=warmup
            trial['thread_audit_after']=inspect_threads(2)
            folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'request.json',trial);atomic_json(folder/'clock.json',clock)
            _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
            names=['request.json','clock.json','events.csv','maintenance.csv']
            if smoke:
                predictions=normalize_captured(captured)
                if len(predictions)!=200:raise ValueError('Smoke capture incomplete')
                compare_four_sealed(rid,method,predictions,base)
                atomic_json(folder/'predictions.json',predictions);names.append('predictions.json')
            done=_commit(folder,identity,{'request_id':rid,'method':method,'round':rnd},names)
        trial=read_json(folder/'request.json')
        if (trial.get('projection_method')!=method or trial.get('token_ids_equal') is not True
                or (benchmark and trial.get('stop_reason_equal') is not True)):
            raise ValueError('Resumed trial generation differs')
        if method!='pure':enforce_predictions(trial['reference_quality'])
        if smoke:captures[(rid,method)]=read_json(folder/'predictions.json')
        rows.append(trial);outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
        stream.require_idle();gc.collect()
    thread_final=inspect_threads(2)
    if smoke:
        from .local_single_cpp_four_thread_adapter import compare_two_thread_geometry
        geometry=[]
        for rid in TIMING_IDS[:2]:
            mismatches=compare_captured(captures[(rid,'original_projection')],captures[(rid,'cpp_projection')])
            if mismatches:
                atomic_json(base/'mismatch.json',{'scope':'two_thread_same_query','request_id':rid,'differences':mismatches})
                raise ValueError('Same-thread original/C++ prediction differs')
            record,_=_load_diagnostic(items[rid],assemble_input(prompts[rid],items[rid],read_json(items[rid]['metadata_path'])),PRIOR)
            geometry.append(compare_two_thread_geometry(rid,record,gate,projection,four_reference,base,
                                                        trace_sha=items[rid]['trace_sha256']))
        if len(rows)!=4:raise ValueError('Expected four live smoke trials')
        summary={'passed':True,'trials':4,'requests':2,'compared_events':400,
            'four_thread_mismatches':0,'raw_and_key_mismatches':0,'geometry':geometry,
            'all_native_branch_gate_and_token_checks_passed':True,'all_actors_drained':True}
    else:
        if len(rows)!=40:raise ValueError('Expected 5 requests × 2 methods × 4 rounds')
        means={m:{rid:statistics.mean(r['request_wall_ms'] for r in rows if r['request_id']==rid and r['projection_method']==m)
                  for rid in TIMING_IDS} for m in ('pure','cpp_two_threads')}
        grouped=[]
        for rid,method,rnd in entries:
            if method=='pure':continue
            token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
            trial=next(r for r in rows if (r['request_id'],r['projection_method'],r['round'])==(rid,method,rnd))
            grouped.append({'request_id':rid,'round':rnd,'events':parse_events(base/'trials'/token/'events.csv',
                rid,rnd,trial['real_decode_forwards'],trial['clock_calibrated'])})
        layers,request_layers,request_rows,overall=summarize_events(grouped)
        for name,data in (('by_layer',layers),('by_request_layer',request_layers),('by_request',request_rows)):
            path=base/(name+'.csv');_csv(path,data);outputs.append(path)
        summary={'passed':True,'trials':40,'requests':rows,
            'request_mean_ms':{m:statistics.mean(means[m].values()) for m in means},
            'paired_vs_pure':paired_bootstrap([(means['cpp_two_threads'][rid],means['pure'][rid]) for rid in TIMING_IDS]),
            'main_accuracy_and_gate_entry_deadline':overall}
    summary.update({'threads':2,'main_thread_before':main_before,'main_thread_after_load':main_after,
        'representative_thread':representative_thread,'main_thread_final':thread_final,
        'four_thread_smoke':four_smoke,'four_thread_raw_reference':four_reference,
        'aten_smoke':aten_smoke,'projection_binary':projection_proof,'router_binary':router_proof,
        'setup':{'gate_load_ms':gate_ms,'history_build_ms':history_ms,'model_load_ms':model_ms,
                 'history_cpu_key_bytes':_history_bytes(original),'resources':_resources(torch),
                 'precision':precision,'precision_settings':settings},
        'note':'Four-thread raw projection was reconstructed from SHA-bound traces; candidate/state/Top6 compare the sealed prior live smoke. Same-worker two-thread pure and predictor; every formal Top6 checked.'})
    atomic_json(base/'summary.json',summary);outputs.append(base/'summary.json')
    return _stage_receipt(job,outputs,trials=len(rows),threads=2)
