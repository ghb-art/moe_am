"""Per-process 1/2/4-thread CPU packet smoke and paired request timing."""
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
from .five_core_live import _load_diagnostic
from .history_capture_v2 import runtime_precision,validate_architecture
from .joint_adapters import decoder_spec
from .joint_collector import load_native
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_report import paired_bootstrap,summarize_events
from .local_single_async_v2 import ReusablePredictionStream
from .local_single_benchmark import _checked,_commit,_receipt,_stage_receipt
from .local_single_cpu_benchmark import LAYERS,REQUIRED_SOURCES,_csv,_resources,_trial,assemble_input
from .local_single_cpu_core import CpuGateBank
from .local_single_cpu_packet_benchmark import validate_packet_smoke
from .local_single_cpu_packet_smoke import packet_transport,normalize_captured,compare_captured
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_cpu_prestage_benchmark import enforce_predictions,parse_events,validate_smoke
from .local_single_pipeline import PRIOR,budget,check_worker_receipt,validate_config,verify
from .local_single_thread_audit import inspect_threads,inspect_new_thread
from .noextra_precision import settings


def inputs(job):
    """The existing fixed-input checks, parameterized only by thread count."""
    import torch
    from .five_core_evaluation import load_context
    n=job['threads']
    if (job.get('model_revision')!=REVISION or torch.__version__!='2.11.0+cu130'
            or not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='NVIDIA L20'
            or torch.get_num_threads()!=n):raise ValueError('Pinned model/runtime/thread configuration differs')
    config=read_json(job['run_config_path'])
    if config.get('identity')!=job['identity']:raise ValueError('Worker config identity differs')
    verify(config,job['output_dir'])
    context={'output_dir':str(PRIOR),'model_path':job['model_path'],'model_key':'deepseek',
             'revision':REVISION,'lease_path':job['lease_path']}
    old=read_json(PRIOR/'run_config.json');precision_path=Path(old['precision_settings_path'])
    _checked(precision_path,old['precision_settings_sha256'])
    if read_json(precision_path).get('settings')!=settings():raise ValueError('Precision settings differ')
    _,records,gate,invalid,binding=load_context(context,'local_first')
    if invalid or len(records)!=50:raise ValueError('Frozen truth has invalid states')
    manifest=read_json(PRIOR/'source_manifest.json')
    prompts={str(x['id']):x for x in (json.loads(line) for line in Path(manifest['prompt_path']).read_text().splitlines() if line.strip())}
    items={str(x['id']):x for x in manifest['traces']}
    if len(items)!=50 or set(items)!=set(prompts) or any(x not in items for x in TIMING_IDS):
        raise ValueError('Frozen request manifest differs')
    return records,gate,manifest,prompts,items,binding,runtime_precision(),settings()


def design():
    base=['pure','cpu_packet'];random.Random(17).shuffle(base)
    return [(rid,method,rnd) for rnd in range(4) for i,rid in enumerate(TIMING_IDS)
            for method in base[(rnd+i)%2:]+base[:(rnd+i)%2]]


def validate_sealed_four_thread(rid,method,rows,n,base,*,prior_root=None):
    prior_root=prior_root or Path('/opt/moe/data/results/local_single_cpu_packet_smoke_v1/cpu_packet_smoke/trials')
    token=hashlib.sha256(json.dumps([rid,method],separators=(',',':')).encode()).hexdigest()[:24]
    prior_path=prior_root/token/'predictions.json'
    differences=compare_captured(read_json(prior_path),rows)
    if differences:
        atomic_json(base/'mismatch.json',{'scope':'sealed_four_thread_smoke','request_id':rid,
            'threads':n,'method':method,'prior_path':str(prior_path),'differences':differences})
        raise ValueError('Compared to sealed four-thread candidate/state/Top6: '+json.dumps(differences[:4]))


def run(job):
    import torch
    n=job.get('threads');stage=job['stage'];root=Path(job['output_dir'])
    smoke=stage==f'threads_{n}_smoke';benchmark=stage==f'threads_{n}_benchmark'
    if n not in (1,2,4) or not (smoke or benchmark) or job.get('gpu') is not True:
        raise ValueError('Expected guarded thread-specific smoke or benchmark')
    config=read_json(job['run_config_path'])
    required=set(REQUIRED_SOURCES)|{'moe_am/local_single_thread_worker_v3.py','moe_am/local_single_thread_core_v3.py',
        'moe_am/local_single_thread_audit.py','tests/test_local_single_thread_audit.py',
        'tests/test_local_single_thread_core.py','tests/check_local_single_thread_v3.py'}
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=root.resolve() or
            not required.issubset(config.get('sources',{}))):raise ValueError('Thread worker identity incomplete')
    verify(config,root);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    before=inspect_threads(n); prior_packet=validate_packet_smoke(config);prior_prestage=validate_smoke(config)
    if benchmark:
        check_worker_receipt(root,f'threads_{n}_smoke',job['identity'])
        prior=read_json(root/f'threads_{n}_smoke/summary.json')
        if (prior.get('passed') is not True or prior.get('compared_events')!=400
                or prior.get('candidate_state_top6_mismatches')!=0 or prior.get('threads')!=n
                or prior.get('sealed_4_thread_candidate_state_top6_match') is not True):
            raise ValueError('Thread-specific exact real-model smoke incomplete')
    records,gpu_gate,manifest,prompts,items,_,precision,precision_settings=inputs(job)
    t=time.perf_counter_ns();cpu_gate=CpuGateBank.from_checkpoint(job['model_path']);gate_load=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();history=PrestagedCpuHistory(records,cpu_gate,history_gate=gpu_gate,
        layers=LAYERS,lease_path=job['lease_path']);torch.cuda.synchronize();history_build=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
        'revision':REVISION,'lease_path':job['lease_path']});model_load=(time.perf_counter_ns()-t)/1e6
    if proof!=manifest['model_proof']:raise ValueError('Model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gpu_gate=None;gc.collect();torch.cuda.synchronize();after_load=inspect_threads(n)
    worker_preflight=inspect_new_thread(n)
    blas_sha={row['path']:sha_file(Path(row['path'])) for row in after_load['openblas']}
    stream=ReusablePredictionStream(torch,device='cuda:0');base=root/stage;base.mkdir(parents=True,exist_ok=True)
    by_id={str(r['id']):r for r in records}
    entries=([(rid,method,0) for rid in TIMING_IDS[:2] for method in ('cpu_original','cpu_packet')]
             if smoke else design())
    rows=[];outputs=[];warmed=set();captures={}
    for rid,method,rnd in entries:
        check_lease(job['lease_path']);budget(2<<20,execution=execution)
        if {row['path'] for row in inspect_threads(n)['openblas']}!=set(blas_sha):
            raise ValueError('Loaded OpenBLAS identity changed between trials')
        token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
        folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
        done=_receipt(folder/'complete.json',identity)
        if done is None:
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            record,_=_load_diagnostic(items[rid],plain,PRIOR) if smoke else (dict(by_id[rid],**plain),None)
            engine='pure' if method=='pure' else 'cpu_async';warmup=None
            with packet_transport(method=='cpu_packet'):
                if benchmark and (rid,method) not in warmed:
                    t=time.perf_counter_ns();warm,*_=_trial(model,tokenizer,spec,modules,history,record,
                        prompts[rid]['prompt'],meta,method=engine,maximum=9,lease=job['lease_path'],
                        round_index=-1,prediction_stream=stream,diagnostic=False)
                    if warm['real_decode_forwards']!=8:raise ValueError('Warmup must have eight decode steps')
                    warmup={'wall_ms':(time.perf_counter_ns()-t)/1e6,'decode_forwards':8,'outside_request_wall':True}
                    warmed.add((rid,method))
                trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,history,record,
                    prompts[rid]['prompt'],meta,method=engine,maximum=9 if smoke else 65,
                    lease=job['lease_path'],round_index=rnd,prediction_stream=stream,diagnostic=smoke)
            if smoke and trial['real_decode_forwards']!=8:raise ValueError('Smoke requires eight decode steps')
            if not smoke and captured:raise ValueError('Diagnostic capture entered formal timing')
            if method!='pure':
                quality=compare_recorded_predictions(rid,events,trial['real_decode_forwards'])
                enforce_predictions(quality);trial['reference_quality']=quality
            trial['transport']=method;trial['threads']=n;trial['warmup_outside_formal_timing']=warmup
            trial['thread_audit_after']=inspect_threads(n)
            folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'request.json',trial);atomic_json(folder/'clock.json',clock)
            _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
            names=['request.json','clock.json','events.csv','maintenance.csv']
            if smoke:
                predictions=normalize_captured(captured)
                if len(predictions)!=8*len(LAYERS):raise ValueError('Incomplete diagnostic events')
                atomic_json(folder/'predictions.json',predictions);names.append('predictions.json')
            done=_commit(folder,identity,{'request_id':rid,'method':method,'round':rnd,'threads':n},names)
        trial=read_json(folder/'request.json')
        if (trial.get('transport')!=method or trial.get('threads')!=n or trial.get('token_ids_equal') is not True
                or (benchmark and trial.get('stop_reason_equal') is not True)):
            raise ValueError('Resumed trial identity or generated tokens differ')
        if method!='pure':enforce_predictions(trial['reference_quality'])
        if smoke:captures[(rid,method)]=read_json(folder/'predictions.json')
        rows.append(trial);outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
        stream.require_idle();gc.collect()
    final=inspect_threads(n)
    if ({row['path'] for row in final['openblas']}!=set(blas_sha)
            or any(sha_file(Path(path))!=digest for path,digest in blas_sha.items())):
        raise ValueError('Loaded OpenBLAS file changed')
    if smoke:
        for rid in TIMING_IDS[:2]:
            differences=compare_captured(captures[(rid,'cpu_original')],captures[(rid,'cpu_packet')])
            if differences:
                atomic_json(base/'mismatch.json',{'scope':'same_thread_packet_vs_original','request_id':rid,
                                                  'threads':n,'differences':differences})
                raise ValueError('Packet candidate/state/Top6 differs: '+json.dumps(differences[:4]))
            for method in ('cpu_original','cpu_packet'):
                validate_sealed_four_thread(rid,method,captures[(rid,method)],n,base)
        report={'passed':True,'threads':n,'trials':len(rows),'compared_events':400,
                'candidate_state_top6_mismatches':0,'sealed_4_thread_candidate_state_top6_match':True,
                'sealed_4_thread_comparisons':800,'requests':rows}
    else:
        means={m:{rid:statistics.mean(r['request_wall_ms'] for r in rows if r['request_id']==rid and r['transport']==m)
                  for rid in TIMING_IDS} for m in ('pure','cpu_packet')}
        grouped=[]
        for rid,method,rnd in entries:
            if method!='cpu_packet':continue
            token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
            trial=next(r for r in rows if (r['request_id'],r['transport'],r['round'])==(rid,method,rnd))
            grouped.append({'request_id':rid,'round':rnd,'events':parse_events(base/'trials'/token/'events.csv',
                rid,rnd,trial['real_decode_forwards'],trial['clock_calibrated'])})
        layer,request_layer,request_rows,overall=summarize_events(grouped)
        for name,data in (('by_layer',layer),('by_request_layer',request_layer),('by_request',request_rows)):
            _csv(base/(name+'.csv'),data);outputs.append(base/(name+'.csv'))
        report={'passed':True,'threads':n,'trials':len(rows),'requests':rows,
            'request_mean_ms':{m:statistics.mean(means[m].values()) for m in means},
            'paired_vs_pure':paired_bootstrap([(means['cpu_packet'][rid],means['pure'][rid]) for rid in TIMING_IDS]),
            'main_accuracy_and_gate_entry_deadline':overall}
    report.update({'thread_audit_before':before,'thread_audit_after_model_load':after_load,
        'fresh_python_worker_preflight':worker_preflight,'thread_audit_final':final,
        'prior_packet_smoke':prior_packet,'prior_prestage_smoke':prior_prestage,
        'setup':{'model_load_ms':model_load,'cpu_gate_load_ms':gate_load,'history_build_ms':history_build,
                 'resources':_resources(torch),'precision':precision,'precision_settings':precision_settings,
                 'openblas_library_sha256':blas_sha,
                 'cgroup_cpu_max':Path('/sys/fs/cgroup/cpu.max').read_text().strip()},
        'note':'Limits were inspected in model thread and a fresh representative Python worker, not in every actual actor. They are not a measure of active CPU concurrency. Cross-thread configurations run in separate guarded processes.'})
    atomic_json(base/'summary.json',report);outputs.append(base/'summary.json')
    return _stage_receipt(job,outputs,trials=len(rows),threads=n)
