"""Single-worker guarded live trials; no CUDA is initialized on import.

An interrupted run is never resumed into a new model worker: its individual
receipts remain forensic evidence, while the next attempt repeats all trials.
"""
from __future__ import annotations
import argparse
import contextlib
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from .common import atomic_json, check_lease, now, read_json, sha_file
from .gamma_async_report import METHODS, REQUEST_IDS, frozen_schedule, _trial_index

REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
ROOT = Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
PRIOR = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
LAYERS = tuple(range(2,27))


def validate_job(job):
    if (not isinstance(job,dict) or job.get('stage') not in ('smoke','request','profile','report')
            or job.get('gpu') is not (job.get('stage') != 'report') or job.get('model_revision') != REVISION
            or not isinstance(job.get('identity'),str) or not job['identity']
            or not isinstance(job.get('model_path'),str) or not job['model_path']
            or not isinstance(job.get('lease_path'),str) or not job['lease_path']
            or not isinstance(job.get('execution_dir'),str) or not job['execution_dir']
            or Path(job.get('output_dir','')).resolve() != ROOT or ROOT.is_symlink()):
        raise ValueError('Invalid guarded live trial job')
    return True


def trial_key(rid, round_index, method):
    if rid not in REQUEST_IDS or type(round_index) is not int or round_index not in range(3) or method not in METHODS:
        raise ValueError('Invalid trial coordinate')
    return hashlib.sha256(json.dumps([rid,round_index,method],separators=(',',':')).encode()).hexdigest()[:24]


def _write_events(path, events):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('wb') as raw:
        # Fixed gzip header aids audit; filesystem commit is atomic.
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as stream:
            for item in events:
                stream.write((json.dumps(item,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode())
        raw.flush();os.fsync(raw.fileno())
    os.replace(tmp,path)


def _commit_trial(attempt, trial, events, identity):
    rid,rnd,method=trial['request_id'],trial['round'],trial['method']
    dest=attempt/'trials'/trial_key(rid,rnd,method)
    if dest.exists(): raise ValueError('Duplicate trial in same worker')
    dest.mkdir(parents=True)
    _write_events(dest/'events.jsonl.gz',events)
    atomic_json(dest/'trial.json',trial)
    atomic_json(dest/'complete.json',{'passed':True,'identity':identity,'request_id':rid,
        'round':rnd,'method':method,'trial_sha256':sha_file(dest/'trial.json'),
        'events_sha256':sha_file(dest/'events.jsonl.gz')})
    return dest/'complete.json'


def _verified_previous(root, stage, identity):
    path=root/stage/'complete.json'
    if not path.exists(): return None
    data=read_json(path)
    if data.get('passed') is not True or data.get('stage')!=stage or data.get('identity')!=identity:
        raise ValueError('Committed stage identity differs')
    outputs=data.get('outputs')
    if not isinstance(outputs,dict) or not outputs:raise ValueError('Committed stage has no outputs')
    for name,wanted in outputs.items():
        source=root/name;p=source.resolve()
        if source.is_symlink() or not p.is_relative_to(root.resolve()) or not p.is_file() or sha_file(p)!=wanted:
            raise ValueError('Committed output changed: '+str(name))
    return data


def _full_reference(root,rid):
    from .gamma_async_full_accuracy import _rows
    from .gamma_async_accuracy import request_key
    path=root/'accuracy'/'full_devices'/'requests'/request_key(rid)/'events.jsonl.gz'
    receipt=read_json(path.parent/'complete.json')
    if receipt.get('passed') is not True or receipt.get('request_id')!=rid or sha_file(path)!=receipt.get('events_sha256'):
        raise ValueError('Full-device request reference changed')
    refs={'gpu':{},'cpu':{}}
    for row in _rows(path):
        key=(row['decode_step'],row['target_layer'])
        for device in refs:
            refs[device][key]={'predicted_experts':row[device+'_ids'],
                'candidate':row[device+'_candidate'],'fallback_reason':row[device+'_fallback'],
                'predicted_state_sha256':row[device+'_state_sha256']}
    return refs


def _check_replay_receipt(receipt, *, identity, rid, trace_sha, reference_sha, sources, steps):
    """Only resume a completely audited request under identical source bytes."""
    if (not isinstance(receipt,dict) or receipt.get('passed') is not True
            or receipt.get('stage')!='synthetic_async_replay' or receipt.get('identity')!=identity
            or receipt.get('request_id')!=rid or receipt.get('trace_sha256')!=trace_sha
            or receipt.get('reference_events_sha256')!=reference_sha or receipt.get('sources')!=sources
            or type(steps) is not int or not 1<=steps<=64):
        raise ValueError('Synthetic replay checkpoint identity or inputs differ')
    results=receipt.get('results')
    if not isinstance(results,list) or len(results)!=2 or {x.get('method') for x in results}!={'B-A','B-C'}:
        raise ValueError('Synthetic replay checkpoint must contain both async methods')
    for result in results:
        if (result.get('passed') is not True or result.get('request_id')!=rid
                or result.get('decode_steps')!=steps or result.get('prediction_events')!=steps*len(LAYERS)
                or result.get('candidate_state_and_top6_match') is not True
                or result.get('actor_drained') is not True or result.get('consumer_drained') is not True
                or result.get('real_model_forward_executed') is not False
                or result.get('real_model_hook_provenance') is not False):
            raise ValueError('Synthetic replay checkpoint failed a coverage or drain invariant')
    return True


def _load_inputs(job):
    import torch
    from .five_core_evaluation import load_context
    from .five_core_live import assemble_input
    from .history_capture_v2 import runtime_precision
    from .noextra_precision import settings
    from .gamma_async_full_accuracy import _completed_stage
    if torch.__version__!='2.11.0+cu130' or not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='NVIDIA L20' or torch.get_num_threads()!=4:
        raise ValueError('Expected fixed image, GPU and four Torch threads')
    if _completed_stage(ROOT/'accuracy'/'full_devices',job['identity']) is None:
        raise ValueError('Full CPU/GPU accuracy and fixed GPU calibration required')
    old=read_json(PRIOR/'run_config.json');pp=Path(old['precision_settings_path'])
    if sha_file(pp)!=old['precision_settings_sha256'] or read_json(pp)['settings']!=settings():
        raise ValueError('Frozen precision settings differ')
    ctx={'output_dir':str(PRIOR),'model_path':job['model_path'],'model_key':'deepseek',
         'revision':REVISION,'lease_path':job['lease_path']}
    _,records,_,invalid,binding=load_context(ctx,'local_first',load_gate=False)
    if invalid:raise ValueError('Prior native state contains invalid routes')
    manifest=read_json(PRIOR/'source_manifest.json')
    if Path(job['model_path']).resolve()!=Path(manifest['model_path']).resolve():raise ValueError('Model path differs from audited model')
    items={str(x['id']):x for x in manifest['traces']}
    prompts={str(x['id']):x for x in (json.loads(s) for s in Path(manifest['prompt_path']).read_text().splitlines() if s.strip())}
    byid={r['id']:r for r in records}
    if len(byid)!=50 or set(byid)!=set(items) or set(items)!=set(prompts) or not set(REQUEST_IDS)<=set(byid):
        raise ValueError('Frozen inputs do not contain the prescribed 50 requests')
    prepared={}
    for rid in REQUEST_IDS:
        metadata=read_json(items[rid]['metadata_path'])
        source=assemble_input(prompts[rid],items[rid],metadata)
        prepared[rid]=(dict(byid[rid],**source),metadata)
    return records,prepared,binding,{'precision':runtime_precision(),'settings':settings()}


def _build(job, records):
    import torch
    from .joint_collector import load_native
    from .joint_adapters import decoder_spec
    from .history_capture_v2 import GateBank,validate_architecture
    from .local_first_rms_gate_proxy_v1 import PredictionGateBank
    from .local_single_final_adapter import FinalHistory
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate,SharedCpuGammaHistory
    from .gamma_async_lifecycle import (PinnedAsyncGraph,PinnedGraphDelivery,fork_gamma_graph,
                                         StableGpuArena,FullRequestPinnedPool)
    from .gamma_async_trial import SharedTrialContext
    from .deepseek_13gb_local_prefetch import verify_gatebank_against_native
    from . import five_core_live
    t=time.perf_counter_ns()
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
        'revision':REVISION,'lease_path':job['lease_path']})
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    load_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();gate=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    gate_audit=verify_gatebank_against_native(model,gate,observe=lambda:check_lease(job['lease_path']))
    gamma=PredictionGateBank(gate,'gamma_only',model=model)
    M=torch.cuda.current_stream(device=gate.device);P=torch.cuda.Stream(device=gate.device);C=torch.cuda.Stream(device=gate.device)
    gpu=FinalHistory(records,gate,layers=LAYERS,capacity=64,lease_path=job['lease_path'],backend='triton')
    cpu=SharedCpuGammaHistory(records,CpuGammaGate(CpuGateBank.from_checkpoint(job['model_path'])),
                               layers=LAYERS,capacity=64,lease_path=job['lease_path'])
    index_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();ready=torch.cuda.Event();ready.record(M);P.wait_event(ready);P.synchronize()
    delivery=PinnedGraphDelivery(P,'setup',consumer=lambda *_:None)
    ga={};gb={};first=records[0]
    for l in LAYERS:
        check_lease(job['lease_path'])
        a=PinnedAsyncGraph(gpu.index,gate,l,stream=P,setup_ready=ready,delivery=delivery)
        a.reset_request(first['id'],first['document_group']);a.capture();P.synchronize()
        b=fork_gamma_graph(a,gamma,delivery=delivery)
        b.reset_request(first['id'],first['document_group']);b.capture();P.synchronize()
        ga[l]=a;gb[l]=b
    arena=StableGpuArena(M);pool=FullRequestPinnedPool(transfer_stream=C,observer_token=object())
    context=SharedTrialContext(torch=torch,model=model,tokenizer=tokenizer,spec=spec,modules=modules,
        gpu_history=gpu,cpu_history=cpu,graphs_a=ga,graphs_b=gb,arena=arena,delivery=delivery,
        cpu_pool=pool,model_stream=M,prediction_stream=P,copy_stream=C,lease_path=job['lease_path'],
        revision=REVISION,diagnostic_source_sha256=sha_file(five_core_live.__file__))
    setup={'model_load_ms':load_ms,'history_build_ms':index_ms,'graph_capture_ms':(time.perf_counter_ns()-t)/1e6,
           'gate_audit':gate_audit,'proof':proof,'torch_threads':torch.get_num_threads(),
           'device_distribution':{str(d):sum(p.numel()*p.element_size() for p in model.parameters() if str(p.device)==str(d))
                                  for d in {p.device for p in model.parameters()}},
           'gpu_allocated_bytes':torch.cuda.memory_allocated(),'gpu_reserved_bytes':torch.cuda.memory_reserved(),
           'gpu_history_index_bytes':gpu.offline_bytes,
           'cpu_history_vectors_bytes':sum(r[k].untyped_storage().nbytes() for r in records for k in ('a','ffn')),
           'cpu_history_key_arrays_bytes':sum(
               sum(part.nbytes for part in value) if isinstance(value, tuple) else value.nbytes
               for layer in cpu.keys.values() for value in layer.values()),
           'gpu_snapshot_arena_bytes':arena.storage_bytes,
           'pinned_input_arena_bytes':pool.storage.untyped_storage().nbytes(),
           'pinned_id_arena_bytes':delivery.storage_bytes,
           'graph_capture_a':{str(l):ga[l].capture_metrics for l in LAYERS},
           'graph_capture_b':{str(l):gb[l].capture_metrics for l in LAYERS},
           'graph_memory_note':'A/B share static index and online storage; per-capture allocator figures are not additive.'}
    return context,setup


def _source_hashes():
    names=('gamma_async_experiment.py','gamma_async_trial.py','gamma_async_lifecycle.py',
           'gamma_async_cpu_index.py','gamma_async_report.py','local_single_graph.py',
           'local_single_graph_live.py','local_single_final_adapter.py','five_core_live.py')
    base=Path(__file__).parent
    return {name:sha_file(base/name) for name in names}



from .gamma_async_report import interval_overlap as _interval_overlap

def _arg(event,*names):
    args=event.get('args',{})
    return next((args[n] for n in names if n in args),None)


def _marker_stream(events, name):
    marks=[e for e in events if e.get('name')==name and e.get('ph')=='X'
           and isinstance(e.get('ts'),(float,int)) and isinstance(e.get('dur'),(float,int))]
    if len(marks)!=1:return None
    marker=marks[0];begin=marker['ts'];end=begin+marker['dur']
    # Only launches from this marker's exact host thread can establish mapping.
    correlations={_arg(e,'correlation','Correlation id') for e in events
        if e.get('ph')=='X' and e.get('tid')==marker.get('tid') and e.get('pid')==marker.get('pid')
        and e.get('cat') in ('cuda_runtime','cuda_driver') and begin<=e.get('ts',-1)<=end}
    correlations.discard(None)
    streams={_arg(e,'stream','Stream') for e in events if e.get('cat')=='kernel'
             and _arg(e,'correlation','Correlation id') in correlations}
    streams.discard(None)
    return next(iter(streams)) if len(streams)==1 else None


def analyze_trace(trace, method, *, expected_cpu_predictions=None):
    """Classify only with unambiguous per-stream GPU marker launches.

    Kineto GPU kernel/copy times use one trace clock; values converted from us
    to ns. Only CPU intervals recorded by Kineto itself share this trace clock;
    external monotonic worker timestamps are never mixed into these intervals.
    """
    events=trace.get('traceEvents')
    if not isinstance(events,list):raise ValueError('Kineto traceEvents missing')
    model=_marker_stream(events,'GAMMA_MODEL_STREAM_MARKER')
    predict=_marker_stream(events,'GAMMA_PREDICTION_STREAM_MARKER')
    ranges=[e for e in events if e.get('name')=='GAMMA_MEASURE_REQUEST' and e.get('ph')=='X']
    result={'method':method,'trace_verified':False,'same_clock_domain':False,
            'distinct_gpu_streams_verified':False,'model_stream_id':model,'prediction_stream_id':predict,
            'reason':None,'gpu_prediction_overlap_rate':None,'cpu_gpu_overlap_rate':None,
            'd2h_overlap_rate':None,'clock_note':'Kineto activity intervals only; external CPU monotonic timestamps are not assumed to share this clock.'}
    if model is None or predict is None or model==predict or len(ranges)!=1:
        result['reason']='ambiguous_stream_marker_or_request_range';return result
    r=ranges[0];start=r['ts'];end=start+r['dur']
    def inside(e):
        return (e.get('ph')=='X' and isinstance(e.get('ts'),(int,float)) and
                isinstance(e.get('dur'),(int,float)) and e['dur']>0 and start<=e['ts'] and e['ts']+e['dur']<=end)
    def intervals(rows):return [[int(e['ts']*1000),int((e['ts']+e['dur'])*1000)] for e in rows]
    kernels=[e for e in events if e.get('cat')=='kernel' and inside(e)]
    model_events=[e for e in kernels if _arg(e,'stream','Stream')==model]
    pred_events=[e for e in kernels if _arg(e,'stream','Stream')==predict]
    copies=[e for e in events if inside(e) and e.get('cat') in ('gpu_memcpy','memcpy')
            and any(x in str(e.get('name','')).lower() for x in ('dtoh','device to host','d2h'))]
    if not model_events:
        result['reason']='no_model_stream_kernel_activity';return result
    result.update(trace_verified=True,same_clock_domain=True,distinct_gpu_streams_verified=True,
                  model_gpu_kernel_intervals=intervals(model_events),d2h_copy_intervals=intervals(copies))
    if copies:
        overlap=_interval_overlap(result['model_gpu_kernel_intervals'],result['d2h_copy_intervals'])
        if overlap['right_union_ns']:result['d2h_overlap_rate']=overlap['intersection_ns']/overlap['right_union_ns']
    if method=='B-A':
        result['predict_gpu_kernel_intervals']=intervals(pred_events)
        if not pred_events:result['reason']='no_prediction_stream_kernel_activity';return result
        overlap=_interval_overlap(result['model_gpu_kernel_intervals'],result['predict_gpu_kernel_intervals'])
        result['gpu_prediction_overlap_rate']=overlap['intersection_ns']/overlap['right_union_ns']
    elif method=='B-C':
        cpu_events=[e for e in events if e.get('name')=='GAMMA_CPU_PREDICTOR_CORE' and inside(e)]
        model_markers=[e for e in events if e.get('name')=='GAMMA_MODEL_STREAM_MARKER' and e.get('ph')=='X']
        threads={(e.get('pid'),e.get('tid')) for e in cpu_events}
        model_thread=(model_markers[0].get('pid'),model_markers[0].get('tid')) if len(model_markers)==1 else (None,None)
        if (type(expected_cpu_predictions) is not int or expected_cpu_predictions!=200
                or len(cpu_events)!=expected_cpu_predictions or len(threads)!=1
                or any(v is None for t in threads for v in t) or model_thread in threads):
            result['reason']='cpu_core_marker_count_or_worker_thread_not_verified'
            result['cpu_core_markers_observed']=len(cpu_events)
            result['cpu_core_markers_required']=expected_cpu_predictions
            return result
        result['predict_cpu_compute_intervals']=intervals(cpu_events)
        overlap=_interval_overlap(result['model_gpu_kernel_intervals'],result['predict_cpu_compute_intervals'])
        if overlap['right_union_ns']<=0:
            result['reason']='empty_cpu_core_union';return result
        result['cpu_gpu_overlap_rate']=overlap['intersection_ns']/overlap['right_union_ns']
        result['cpu_core_scope']='SharedCpuGammaRequest.first wall intervals after D2H; excludes online history commit.'
    else:
        result['reason']='single_stream_or_no_prediction_overlap_not_applicable'
    return result


@contextlib.contextmanager
def _profile_cpu_core(torch, method):
    """Install one diagnostic-only worker probe; never used for formal trials."""
    if method!='B-C':
        yield
        return
    from .gamma_async_cpu_index import SharedCpuGammaRequest
    original=SharedCpuGammaRequest.first
    def profiled(request, *args, **kwargs):
        with torch.profiler.record_function('GAMMA_CPU_PREDICTOR_CORE'):
            return original(request,*args,**kwargs)
    SharedCpuGammaRequest.first=profiled
    try:
        yield
    finally:
        if SharedCpuGammaRequest.first is not profiled:
            raise RuntimeError('CPU profiler probe changed while installed')
        SharedCpuGammaRequest.first=original


def _run_profile(attempt,root,do,context,job):
    """Independent 8-decode diagnostic; keep Kineto traces even if NA.

    Markers link actual CUDA launch correlation IDs to stream IDs. No event
    interval is ever substituted for a kernel interval and the CPU actor's
    packet occupancy is not labelled CPU compute.
    """
    import torch
    from .gamma_async_accuracy import _space
    rid=REQUEST_IDS[0];outputs={};summaries=[];profiles=[]
    for method in METHODS:
        check_lease(job['lease_path']);_space(Path(job['execution_dir']),256<<20)
        do(rid,method,0,9)  # warm diagnostic only
        raw=attempt/('kineto_'+method+'.json')
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=False,profile_memory=False,
                                    with_stack=False) as profiler:
            with torch.profiler.record_function('GAMMA_MODEL_STREAM_MARKER'):
                with torch.cuda.stream(context.model_stream):
                    marker_m=torch.empty((1024,),device=context.model_stream.device);marker_m.fill_(1)
                context.model_stream.synchronize()
            with torch.profiler.record_function('GAMMA_PREDICTION_STREAM_MARKER'):
                with torch.cuda.stream(context.prediction_stream):
                    marker_p=torch.empty((1024,),device=context.prediction_stream.device);marker_p.fill_(2)
                context.prediction_stream.synchronize()
            with _profile_cpu_core(torch,method):
                with torch.profiler.record_function('GAMMA_MEASURE_REQUEST'):
                    trial,events=do(rid,method,0,9)
        profiler.export_chrome_trace(str(raw))
        _space(Path(job['execution_dir']),32<<20)
        with raw.open('r',encoding='utf-8') as stream:trace=json.load(stream)
        profile=analyze_trace(trace,method,expected_cpu_predictions=200 if method=='B-C' else None)
        profile.update(request_id=rid,decode_forwards=trial['decode_forwards'],
            note='Independent profiler run; not a formal timing observation. CPU worker intervals, if present, include packet preparation and waiting.')
        profiles.append(profile);summaries.append(trial)
        # Preserve real Chrome trace; gzip avoids retaining both final copies.
        compressed=raw.with_suffix('.json.gz')
        with raw.open('rb') as source,compressed.open('wb') as dest:
            with gzip.GzipFile(fileobj=dest,mode='wb',mtime=0) as gz:
                import shutil
                shutil.copyfileobj(source,gz,1024*1024)
            dest.flush();os.fsync(dest.fileno())
        raw.unlink()
        outputs[str(compressed.relative_to(root))]=sha_file(compressed)
        marker=_commit_trial(attempt,trial,events,job['identity'])
        for path in (marker,marker.parent/'trial.json',marker.parent/'events.jsonl.gz'):
            outputs[str(path.relative_to(root))]=sha_file(path)
    path=attempt/'profile_analysis.json';atomic_json(path,{'profiles':profiles,
        'reason_for_na':'No numerical overlap is emitted unless trace stream mapping and necessary common-clock activity intervals are verifiable.'})
    outputs[str(path.relative_to(root))]=sha_file(path)
    return summaries,outputs


def _report(job):
    """CPU-only aggregation of one verified, completed worker attempt."""
    from .gamma_async_report import write_report
    from .gamma_async_accuracy import _completed_stage as fixed_complete
    from .gamma_async_full_accuracy import _completed_stage as full_complete
    from .gamma_async_guard import run_budget
    check_lease(job['lease_path'])
    previous=_verified_previous(ROOT,'report',job['identity'])
    if previous:return previous
    done=_verified_previous(ROOT,'request',job['identity'])
    if done is None:raise ValueError('Complete single-worker request stage required')
    if (fixed_complete(ROOT/'accuracy'/'fixed_gpu',job['identity']) is None or
            full_complete(ROOT/'accuracy'/'full_devices',job['identity']) is None):
        raise ValueError('Both GPU and CPU accuracy evidence must be complete')
    run_budget(output=ROOT,execution=Path(job['execution_dir']),additional=128<<20)
    request=(ROOT/done['attempt']).resolve()
    if not request.is_relative_to((ROOT/'request'/'attempts').resolve()):raise ValueError('Invalid attempt path')
    trials=read_json(request/'trials.json');expected=set(_trial_index(trials))
    events=[];found=set()
    for marker in sorted((request/'trials').glob('*/complete.json')):
        receipt=read_json(marker);trial_path=marker.parent/'trial.json';event_path=marker.parent/'events.jsonl.gz'
        if (any(str(p.relative_to(ROOT)) not in done['outputs'] for p in (marker,trial_path,event_path))
                or receipt.get('passed') is not True or receipt.get('identity')!=job['identity']
                or sha_file(trial_path)!=receipt.get('trial_sha256') or sha_file(event_path)!=receipt.get('events_sha256')):
            raise ValueError('One measured trial changed after commit')
        trial=read_json(trial_path);key=(trial['request_id'],trial['round'],trial['method'])
        if key in found:raise ValueError('Duplicated formal trial')
        found.add(key)
        with gzip.open(event_path,'rt',encoding='utf-8') as f:
            events.extend(json.loads(line) for line in f if line.strip())
    if found!=expected:raise ValueError('Only the exact 75-trial completed attempt may be reported')
    profile_marker=_verified_previous(ROOT,'profile',job['identity']);profiles=None
    if profile_marker:
        data=read_json(ROOT/profile_marker['attempt']/'profile_analysis.json')
        profiles=[x for x in data['profiles'] if x.get('method') in ('B-A','B-C')]
        if {x['method'] for x in profiles}!={'B-A','B-C'}:raise ValueError('Profile coverage differs')
    fixed=read_json(ROOT/'accuracy'/'fixed_gpu'/'summary.json')
    full=read_json(ROOT/'accuracy'/'full_devices'/'summary.json')
    folder=ROOT/'report'/'attempts'/uuid.uuid4().hex;folder.mkdir(parents=True)
    out=folder/'result';write_report(out,trials=trials,events=events,profiles=profiles)
    import csv
    with (out/'cpu_memory_samples.csv').open('x',encoding='utf-8',newline='') as stream:
        columns=('request_id','round','method','cpu_rss_bytes','cpu_pss_bytes',
                 'cpu_sampled_peak_rss_bytes','cpu_rss_sample_interval_ms')
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for trial in trials:
            row={**{k:trial.get(k) for k in ('request_id','round','method')},**(trial.get('memory') or {})}
            writer.writerow({k:row.get(k) for k in columns})
    cpu_peaks={}
    for method in METHODS:
        values=[(t.get('memory') or {}).get('cpu_sampled_peak_rss_bytes') for t in trials if t['method']==method]
        values=[v for v in values if isinstance(v,int) and v>=0]
        cpu_peaks[method]={'trials_with_samples':len(values),'expected_trials':15,
                           'sampled_peak_rss_max_bytes':max(values) if values else None,
                           'interpretation':'Sampled RSS is a lower bound on the true instantaneous peak; missing samples are not zero.'}
    atomic_json(out/'cpu_memory_summary.json',cpu_peaks)
    accuracy={'fixed_gpu':fixed.get('gpu_fullrms_vs_gpu_gamma'),
              'full_devices_main':full.get('comparison'),
              'source_fixed_gpu_sha256':sha_file(ROOT/'accuracy'/'fixed_gpu'/'summary.json'),
              'source_full_devices_sha256':sha_file(ROOT/'accuracy'/'full_devices'/'summary.json'),
              'note':'fixed-zhat A/B and device-specific complete retrieval are separately scoped'}
    # Preserve the entire compact summaries so field labels and CIs stay auditable.
    accuracy['full_devices_summary']=full
    atomic_json(out/'accuracy_summary.json',accuracy)
    from .gamma_async_report import summarize_trials,quantile
    timing=summarize_trials(trials)
    fixed_means=fixed['gpu_fullrms_vs_gpu_gamma']['request_equal_layer_equal']
    full_means=full['comparison']['request_equal_layer_equal']
    quality={'A-S':(fixed_means['a_recall'],fixed_means['a_exact']),
             'B-S':(full_means['b_recall'],full_means['b_exact']),
             'B-A':(full_means['b_recall'],full_means['b_exact']),
             'B-C':(full_means['a_recall'],full_means['a_exact'])}
    with (out/'summary.md').open('a',encoding='utf-8') as f:
        f.write('\n准确率及 2000 次请求级配对 bootstrap 见 accuracy_summary.json；固定预测态 A/B 与 CPU/GPU 完整检索分开解释。\n')
        f.write('\n|组别|Recall@6|完整命中|单次提交至CPU接收均值/P95 μs|完整请求 ms|相对 Pure|\n|---|---:|---:|---:|---:|---:|\n')
        for method in METHODS:
            arm=timing['arms'][method]; q=quality.get(method)
            times=[(e['cpu_id_ready_ns']-e['cpu_e0_submit_ns'])/1000 for e in events if e['method']==method]
            import statistics
            latency=f'{statistics.mean(times):.2f}/{quantile(times,.95):.2f}' if times else '不适用'
            recalls=f'{q[0]:.4%}|{q[1]:.4%}' if q else '不适用|不适用'
            f.write(f"|{method}|{recalls}|{latency}|{arm['request_complete_ms']['mean']:.3f}|{arm['relative_to_pure_percent']:+.2f}%|\n")
        f.write('\n单次事件时间为 CPU 提交至 CPU ID 可用（事件池化口径），不等同合法 GPU 输入就绪至 CPU 交付；每 Token 独立维护总成本未单独计时，标为未测。\n')
        f.write('CPU RSS 采样峰值逐请求与逐组分别见 cpu_memory_samples.csv、cpu_memory_summary.json；由于离散采样，所记录峰值是真实瞬时峰值的下界。\n')
        f.write('\n同设备异步逐事件对齐范围：50 条已保存轨迹均通过真实异步预测 actor 的因果合成源回放；真实模型 hook 另覆盖两条短 smoke 和本表 5 条正式计时请求、每条 3 轮的全部事件。合成源回放不等同 50 条真实模型前向。\n')
        f.write('正式计时逐事件对齐数量：'+'；'.join(
            f"{method} {sum(1 for event in events if event['method']==method)}" for method in ('B-S','B-A','B-C'))+'。\n')
        f.write('\n相对 Pure 完整请求开销不超过 20%：')
        f.write('；'.join(f"{m} {'达到' if timing['arms'][m]['relative_to_pure_percent']<=20 else '未达到'}（{timing['arms'][m]['relative_to_pure_percent']:+.2f}%）" for m in ('B-A','B-C'))+'。\n')
        f.write('\n成对差值（请求先各自三轮平均，5 请求 bootstrap）：\n')
        for key,detail in timing['contrasts'].items():
            f.write(f"- {key}: {detail['expression']} = {detail['mean']:.3f} ms，95% CI [{detail['bootstrap_95'][0]:.3f}, {detail['bootstrap_95'][1]:.3f}] ms。\n")
        f.write('\n复现入口：`python3 -m moe_am.gamma_async_system run`；运行需满足相同资源守护与业务空闲条件。\n')
        if profiles is None:f.write('\n独立 profiler 未测；不可将预测事件包络充当 kernel 交集。\n')
    outputs={str(p.relative_to(ROOT)):sha_file(p) for p in sorted(out.rglob('*')) if p.is_file()}
    if not outputs:raise RuntimeError('Report generated no artifacts')
    check_lease(job['lease_path']);run_budget(output=ROOT,execution=Path(job['execution_dir']),additional=1<<20)
    result={'passed':True,'stage':'report','identity':job['identity'],
            'attempt':str(folder.relative_to(ROOT)),'outputs':outputs}
    atomic_json(ROOT/'report'/'complete.json',result)
    return result


def execute(job):
    validate_job(job)
    if job['stage']=='report':return _report(job)
    from .five_core_evaluation import load_request_record
    from safetensors import safe_open
    from .local_single_benchmark import _reference
    from .gamma_async_trial import run_trial
    from .gamma_async_accuracy import _space
    validate_job(job);check_lease(job['lease_path']);root=ROOT
    existing=_verified_previous(root,job['stage'],job['identity'])
    if existing:return existing
    if job['stage']=='profile' and _verified_previous(root,'request',job['identity']) is None:
        raise ValueError('Completed same-worker formal timing is required before profiling')
    if job['stage']=='request' and _verified_previous(root,'smoke',job['identity']) is None:
        raise ValueError('Two-request five-arm smoke must pass before formal timing')
    _space(Path(job['execution_dir']),128<<20)
    stage=job['stage'];attempt=root/stage/'attempts'/uuid.uuid4().hex
    attempt.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter_ns();hashes=_source_hashes()
    atomic_json(attempt/'attempt.json',{'identity':job['identity'],'stage':stage,'pid':os.getpid(),
        'started_at':now(),'source_sha256':hashes,'resume_policy':'a new worker reruns every trial'})
    records,prepared,binding,precision=_load_inputs(job)
    context,setup=_build(job,records)
    atomic_json(attempt/'setup.json',dict(setup,binding=binding,precision=precision,
                source_sha256=hashes,attempt=str(attempt.relative_to(root))))
    oldrefs={}; refs={};native_ids={}
    ids=REQUEST_IDS[:2] if stage=='smoke' else (REQUEST_IDS[:1] if stage=='profile' else REQUEST_IDS)
    for rid in ids:
        rec,meta=prepared[rid]
        with safe_open(rec['trace_file'],framework='pt',device='cpu') as fp:
            native_ids[rid]=fp.get_tensor('expert_ids')
        oldrefs[rid]=_reference(rid)[0];refs[rid]=_full_reference(root,rid)
    def do(rid,method,rnd,maximum,diagnostic=False):
        check_lease(job['lease_path']);_space(Path(job['execution_dir']),8<<20)
        rec,metadata=prepared[rid]
        expected=None if method=='Pure' else (oldrefs[rid] if method=='A-S' else
                    refs[rid]['cpu' if method=='B-C' else 'gpu'])
        trace=load_request_record(rec) if diagnostic else None
        return run_trial(context,method=method,round_index=rnd,record=rec,prompt=rec['prompt'],
            metadata=metadata,native_reference=native_ids[rid],maximum=maximum,
            diagnostic_trace=trace,reference_predictions=expected)
    if stage=='profile':
        summaries,outputs=_run_profile(attempt,root,do,context,job)
    elif stage=='smoke':
        summaries=[];outputs={}
        for rid in ids:
            for method in METHODS:
                trial,events=do(rid,method,0,9,diagnostic=True)
                marker=_commit_trial(attempt,trial,events,job['identity']);summaries.append(trial)
                
                for path in (marker,marker.parent/'trial.json',marker.parent/'events.jsonl.gz'):
                    outputs[str(path.relative_to(root))]=sha_file(path)
        if len(summaries)!=10:raise RuntimeError('Smoke request coverage incomplete')
        from .gamma_async_trial import replay_one
        from .gamma_async_accuracy import request_key
        replay_dir=root/'smoke'/'synthetic_async_replay'/'requests'
        if replay_dir.is_symlink():raise ValueError('Unsafe synthetic replay checkpoint directory')
        replay_dir.mkdir(parents=True,exist_ok=True)
        replay_count=0
        for record in records:
            check_lease(job['lease_path']);_space(Path(job['execution_dir']),8<<20)
            rid=record['id'];path=replay_dir/(request_key(rid)+'.json')
            if path.is_symlink():raise ValueError('Unsafe synthetic replay checkpoint')
            if sha_file(record['trace_file'])!=record['trace_sha256']:
                raise ValueError('Saved native trace changed before replay checkpoint')
            ref_path=root/'accuracy'/'full_devices'/'requests'/request_key(rid)/'events.jsonl.gz'
            ref_sha=sha_file(ref_path)
            # Re-validate the bound full-device event payload even on resume.
            references=_full_reference(root,rid)
            if path.exists():
                _check_replay_receipt(read_json(path),identity=job['identity'],rid=rid,
                    trace_sha=record['trace_sha256'],reference_sha=ref_sha,sources=hashes,steps=record['n_decode'])
                outputs[str(path.relative_to(root))]=sha_file(path);replay_count+=1
                continue
            trace=load_request_record(record)
            replay_results=[]
            for method,device in (('B-A','gpu'),('B-C','cpu')):
                result,_=replay_one(context,method=method,record=record,trace=trace,
                                    references=references[device])
                if (result.get('passed') is not True or result.get('request_id')!=rid
                        or result.get('method')!=method or result.get('decode_steps')!=record['n_decode']
                        or result.get('prediction_events')!=record['n_decode']*len(LAYERS)
                        or result.get('candidate_state_and_top6_match') is not True
                        or result.get('actor_drained') is not True or result.get('consumer_drained') is not True
                        or result.get('real_model_forward_executed') is not False):
                    raise ValueError('Synthetic async replay contract failed')
                replay_results.append(result)
            del trace,references
            check_lease(job['lease_path']);_space(Path(job['execution_dir']),1<<20)
            if (_source_hashes()!=hashes or sha_file(ref_path)!=ref_sha
                    or sha_file(record['trace_file'])!=record['trace_sha256']):
                raise ValueError('Source or reference changed while replay was running')
            checkpoint={'passed':True,'stage':'synthetic_async_replay','request_id':rid,
                'identity':job['identity'],'sources':hashes,'trace_sha256':record['trace_sha256'],
                'reference_events_sha256':ref_sha,'results':replay_results,
                'note':'synthetic packet producer, not a real model forward'}
            _check_replay_receipt(checkpoint,identity=job['identity'],rid=rid,
                trace_sha=record['trace_sha256'],reference_sha=ref_sha,sources=hashes,steps=record['n_decode'])
            atomic_json(path,checkpoint)
            outputs[str(path.relative_to(root))]=sha_file(path);replay_count+=1
        if replay_count!=50:raise RuntimeError('Async saved-trace coverage incomplete')
    else:
        # Warm each arm on each frozen request once, outside measured trials.
        warm=[]
        for rid in REQUEST_IDS:
            for method in METHODS:
                trial,_=do(rid,method,0,9);warm.append({'request_id':rid,'method':method,
                                                       'decode_forwards':trial['decode_forwards']})
        atomic_json(attempt/'warmup.json',{'passed':True,'trials':warm})
        summaries=[];outputs={}
        for batch in frozen_schedule():
            for method in batch['order']:
                trial,events=do(batch['request_id'],method,batch['round'],65)
                marker=_commit_trial(attempt,trial,events,job['identity']);summaries.append(trial)
                
                for path in (marker,marker.parent/'trial.json',marker.parent/'events.jsonl.gz'):
                    outputs[str(path.relative_to(root))]=sha_file(path)
        _trial_index(summaries)
    if _source_hashes()!=hashes:raise RuntimeError('Live implementation changed during experiment')
    atomic_json(attempt/'trials.json',summaries)
    atomic_json(attempt/'attempt_complete.json',{'passed':True,'stage':stage,'identity':job['identity'],
        'trial_count':len(summaries),'single_worker_pid':os.getpid(),'elapsed_ms':(time.perf_counter_ns()-started)/1e6})
    for path in (attempt/'setup.json',attempt/'trials.json',attempt/'attempt_complete.json'):
        outputs[str(path.relative_to(root))]=sha_file(path)
    if stage=='request':outputs[str((attempt/'warmup.json').relative_to(root))]=sha_file(attempt/'warmup.json')
    result={'passed':True,'stage':stage,'identity':job['identity'],'attempt':str(attempt.relative_to(root)),
            'single_worker_pid':os.getpid(),'outputs':outputs}
    check_lease(job['lease_path']);_space(Path(job['execution_dir']),1<<20)
    atomic_json(root/stage/'complete.json',result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    args=parser.parse_args();job=read_json(args.job)
    print(json.dumps(execute(job),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
