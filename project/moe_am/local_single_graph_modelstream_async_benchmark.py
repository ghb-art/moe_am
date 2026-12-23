"""Same-worker pure/serial/model-stream-async Graph request benchmark.

Shared model, full history, 25 Graph arenas and a fixed 1600-slot pinned bank;
no prediction diagnostics or snapshot clones in timed paths.  A worker retry
never mixes trial records across attempts.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
import uuid
from .common import BusinessBusy,atomic_json,check_lease,now,read_json,sha_file
from .five_core_prepare import TIMING_IDS
from .local_single_benchmark import _inputs,_reference,_stage_receipt
from .local_single_graph_serial_pinned_benchmark import REQUIRED_SOURCES as PRIOR_SOURCES,validate_priors as validate_base_priors
from .local_single_graph import SingleLayerGraph
from .local_single_graph_modelstream_async import AsyncModelStreamGraph
from .local_single_pipeline import REVISION,budget,check_worker_receipt,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_graph_modelstream_async_benchmark_v1')
STAGE='modelstream_async_benchmark'
SMOKE_ROOT=Path('/opt/moe/data/results/local_single_graph_modelstream_async_smoke_v1')
METHODS=('pure','serial_graph','modelstream_async')
LAYERS=tuple(range(2,27))
EXTRA=frozenset({'moe_am/local_single_graph_modelstream_async.py',
 'moe_am/local_single_graph_modelstream_async_smoke.py',
 'moe_am/local_single_graph_modelstream_async_benchmark.py',
 'moe_am/local_single_graph_modelstream_async_trial.py',
 'tests/test_local_single_graph_modelstream_async.py',
 'tests/test_local_single_graph_modelstream_async_smoke.py',
 'tests/test_local_single_graph_modelstream_async_trial.py',
 'tests/test_local_single_graph_modelstream_async_benchmark.py'})
REQUIRED_SOURCES=PRIOR_SOURCES|EXTRA


def design():
    methods=list(METHODS);random.Random(17).shuffle(methods);result=[]
    for rnd in range(3):
        for i,rid in enumerate(TIMING_IDS):
            shift=(rnd+i)%3
            result.extend((rid,m,rnd) for m in methods[shift:]+methods[:shift])
    return result


def validate_priors(config):
    result=validate_base_priors(config);old=read_json(SMOKE_ROOT/'run_config.json');verify(old,SMOKE_ROOT)
    receipt=check_worker_receipt(SMOKE_ROOT,'modelstream_async_smoke',old['identity'])
    path=SMOKE_ROOT/'modelstream_async_smoke/summary.json';data=read_json(path)
    for item in (SMOKE_ROOT/'run_config.json',receipt,path):
        if item.is_symlink() or config.get('inputs',{}).get(str(item))!=sha_file(item):
            raise ValueError('Model-stream async smoke evidence SHA differs')
    for name,digest in old['sources'].items():
        if config.get('sources',{}).get(name)!=digest:raise ValueError('Prior async source changed: '+name)
    requests=data.get('requests')
    if (data.get('passed') is not True or data.get('real_requests')!=2 or data.get('real_decode_tokens')!=16
            or data.get('prediction_events')!=400 or data.get('prediction_mismatches')!=0
            or not isinstance(requests,list) or len(requests)!=2
            or len({x.get('request_id') for x in requests})!=2):
        raise ValueError('Real model-stream async smoke incomplete')
    for item in requests:
        delivery=item.get('delivery') or {}
        if (item.get('events')!=200 or item.get('token_ids_equal') is not True or item.get('cache_checks')!=8
                or item.get('prediction_counts')!={'events':200,'mismatches':0}
                or item.get('consumer_sink_publications')!=200 or item.get('slot_is_pinned') is not True
                or item.get('request_graph_delivery_detached') is not True
                or delivery.get('submitted')!=200 or delivery.get('completed')!=200
                or delivery.get('pending')!=0 or delivery.get('failed_events')!=0
                or delivery.get('consumer_thread_alive') is not False):
            raise ValueError('Real async smoke request or CPU delivery incomplete')
    result['modelstream_async_smoke']={'identity':old['identity'],'receipt_sha256':sha_file(receipt),
                                       'summary_sha256':sha_file(path)}
    return result


class SwitchGraph(AsyncModelStreamGraph):
    mode='serial_graph'
    def first(self,z,*,producer_ready):
        if self.mode=='serial_graph':return SingleLayerGraph.first(self,z,producer_ready=producer_ready)
        if self.mode=='modelstream_async':return super().first(z,producer_ready=producer_ready)
        raise RuntimeError('Invalid delivery mode')


def validate_switch(graphs,pool,stream):
    if (set(graphs)!=set(LAYERS) or tuple(pool.shape)!=(1600,6) or not pool.is_pinned()
            or not pool.is_contiguous() or getattr(pool.device,'type',None)!='cpu'
            or str(pool.dtype)!='torch.int64' or pool.element_size()!=8):
        raise ValueError('Expected 25 graphs and a pinned 1600-slot bank')
    if (len({id(g.index) for g in graphs.values()})!=1 or
            any(g.schedule.step is not None or g.current or g.delivery is not None or
                g.poisoned or g.schedule.poisoned or g.stream!=stream or g.diagnostic is not False
                for g in graphs.values())):
        raise ValueError('Graph bank not idle, not shared or wrong stream')
    return True


def validate_residency(info):
    if (info.get('graph_count')!=25 or info.get('history_count')!=1 or info.get('pinned_slots')!=1600
            or info.get('slot_payload_bytes')!=76800 or info.get('slot_is_pinned') is not True
            or info.get('shared_all_methods') is not True or info.get('cache_cleared') is not False):
        raise ValueError('Common model/graph/history/pinned residency missing')
    for name in ('memory_before','memory_after'):
        values=info.get(name)
        if not isinstance(values,dict) or any(type(values.get(k)) is not int or values[k]<0 for k in
             ('allocated','reserved','peak_allocated','peak_reserved')):raise ValueError('GPU residency missing')
        cpu=values.get('process_cpu_memory')
        if not isinstance(cpu,dict) or any(type(cpu.get(k)) is not int or cpu[k]<0 for k in ('VmRSS_bytes','Pss_bytes')):
            raise ValueError('CPU RSS/PSS missing')
    for name in ('pinned_before','pinned_after'):
        values=info.get(name)
        if not isinstance(values,dict) or type(values.get('available')) is not bool or (
           values['available'] and not isinstance(values.get('values'),dict)) or (
           not values['available'] and not values.get('reason')):raise ValueError('Pinned telemetry missing')
    return True
def require_clear_failures(base,identity):
    """Require a hash-bound, separately produced diagnostic to retry failures."""
    if not isinstance(identity,str) or not identity:raise ValueError('Run identity required')
    attempts=Path(base)/'attempts'
    if not attempts.exists():return True
    if attempts.is_symlink():raise ValueError('Attempt directory must not be a symlink')
    for folder in attempts.iterdir():
        if folder.is_symlink() or not folder.is_dir():raise ValueError('Attempt must be a real directory')
        path=folder/'failure.json'
        if path.is_symlink():raise ValueError('Failure evidence must not be a symlink')
        if not path.is_file():
            summary=folder/'summary.json';receipt=Path(base).parent/'receipts'/f'{STAGE}.json'
            if summary.is_file() and not summary.is_symlink() and receipt.is_file() and not receipt.is_symlink():
                done=read_json(receipt);relative=str(summary.relative_to(Path(base).parent))
                if (done.get('passed') is True and done.get('attempt_id')==folder.name and
                        done.get('identity')==identity and done.get('stage')==STAGE and
                        done.get('outputs',{}).get(relative)==sha_file(summary)):
                    check_worker_receipt(Path(base).parent,STAGE,identity)
                    continue
            path=folder/'started.json'
            if not path.is_file() or path.is_symlink():
                raise RuntimeError('Unclassified incomplete attempt needs independent diagnosis: '+str(folder))
        failure=read_json(path)
        if (failure.get('requires_reaudit') is False and failure.get('exception_type')=='BusinessBusy'
                and failure.get('attempt_id')==path.parent.name and failure.get('cleanup_errors')==[]):continue
        resolution=path.parent/'resolution.json'
        if not resolution.is_file() or resolution.is_symlink():
            raise RuntimeError('Prior failure requires an independent diagnostic and resolution receipt: '+str(path))
        record=read_json(resolution);failure_sha=sha_file(path);evidence=Path(record.get('diagnostic_path',''))
        if (record.get('identity')!=identity or record.get('failure_sha256')!=failure_sha or
                record.get('passed') is not True or not evidence.is_absolute() or evidence.is_symlink() or
                not evidence.is_file() or evidence.resolve() in (path.resolve(),resolution.resolve()) or
                record.get('diagnostic_sha256')!=sha_file(evidence)):
            raise RuntimeError('Failure resolution identity or independent diagnostic SHA invalid: '+str(path))
        diagnostic=read_json(evidence)
        if (diagnostic.get('identity')!=identity or diagnostic.get('failure_sha256')!=failure_sha or
                diagnostic.get('passed') is not True or diagnostic.get('issue_explained') is not True or
                diagnostic.get('safe_to_retry') is not True or not isinstance(diagnostic.get('explanation'),str) or
                not diagnostic['explanation'].strip()):
            raise RuntimeError('Diagnostic does not establish this failure was explained: '+str(path))
    return True



def validate_request_cleanup(info):
    if any(info.get(x) is not True for x in ('model_stream_synchronized','request_released',
            'underlying_released','graph_state_idle','delivery_detached','consumer_thread_drained')):
        raise ValueError('Request and graph lifecycle did not fully release')
    return True


def validate_result(row,events):
    if (row.get('request_id') not in TIMING_IDS or row.get('method') not in METHODS
            or type(row.get('round')) is not int or not 0<=row['round']<3
            or row.get('token_ids_equal') is not True or row.get('stop_reason_equal') is not True
            or type(row.get('real_decode_forwards')) is not int or not 0<=row['real_decode_forwards']<=64
            or type(row.get('clock_valid')) is not bool):
        raise ValueError('Request identity, clock or native generation mismatch')
    method=row['method'];steps=row['real_decode_forwards']
    if method=='pure':
        if events or row.get('request_cleanup') is not None or row.get('delivery_drained') is not None:
            raise ValueError('Pure model cannot submit predictions')
        return True
    validate_request_cleanup(row.get('request_cleanup') or {})
    if method=='modelstream_async':
        stats=row.get('delivery_stats') or {}
        if (row.get('delivery_drained') is not True or stats.get('submitted')!=steps*25
                or stats.get('completed')!=steps*25 or stats.get('pending')!=0
                or stats.get('failed_events')!=0 or stats.get('consumer_thread_alive') is not False):
            raise ValueError('CPU async consumer did not completely drain')
    elif row.get('delivery_drained') is not None:raise ValueError('Synchronous method cannot claim async drain')
    expected={(t,l) for t in range(steps) for l in LAYERS};seen=set()
    for e in events:
        key=(e.get('decode_step'),e.get('target_layer'))
        if (key in seen or key not in expected or e.get('request_id')!=row['request_id']
                or e.get('method')!=method or e.get('round')!=row['round']
                or e.get('scope')!=('cold_start' if key[0]==0 else 'main')):
            raise ValueError('Prediction event coordinate or identity invalid')
        seen.add(key);ids=e.get('predicted_ids');native=e.get('native_selected_experts')
        for x in (ids,native):
            if (not isinstance(x,list) or len(x)!=6 or len(set(x))!=6
                    or any(type(v) is not int or not 0<=v<64 for v in x)):
                raise ValueError('Prediction or native expert IDs invalid')
        if (type(e.get('cpu_id_ready_ns')) is not int or e['cpu_id_ready_ns']<=0
                or e.get('reference_ordered_equal') is not True):
            raise ValueError('CPU-ready boundary or ordered old reference mismatch')
        recall=e.get('native_recall_at_6');exact=set(ids)==set(native)
        if (type(recall) not in (int,float) or not math.isfinite(recall)
                or abs(recall-len(set(ids)&set(native))/6)>1e-12 or e.get('native_exact_match') is not exact):
            raise ValueError('Native reference metrics invalid')
        cls=e.get('entry_classification')
        if cls not in ('on_time','late','uncertain','unmeasured') or (not row['clock_valid'] and cls!='unmeasured'):
            raise ValueError('Deadline classification or clock evidence invalid')
        deadline=e.get('deadline')
        if not isinstance(deadline,dict) or deadline.get('classification')!=cls:
            raise ValueError('Deadline bounds and classification differ')
        lo,hi=deadline.get('delta_low_ns'),deadline.get('delta_high_ns')
        if cls=='unmeasured':
            if lo is not None or hi is not None or not deadline.get('reason'):
                raise ValueError('Unmeasured deadline requires reason and missing bounds')
        elif (type(lo) is not int or type(hi) is not int or lo>hi or
              (cls=='on_time' and lo<=0) or (cls=='late' and hi>=0) or
              (cls=='uncertain' and not lo<=0<=hi)):
            raise ValueError('Deadline classification disagrees with interval bounds')
        for key in ('first_submission_to_cpu_ready_ms','e0_cpu_to_ready_ms'):
            elapsed=e.get(key)
            if type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed<0:
                raise ValueError('CPU delivery duration invalid: '+key)
    if seen!=expected:raise ValueError('Missing predictions')
    return True


def seal_events(rid,method,rnd,steps,events):
    reference,source_sha=_reference(rid,steps)
    if len(events)!=steps*25 or len(reference)!=steps*25:raise ValueError('Event/reference coverage incomplete')
    seen=set();out=[]
    for event in events:
        row=dict(event);key=(row['decode_step'],row['target_layer'])
        if key in seen or key not in reference:raise ValueError('Duplicate or unknown reference coordinate')
        seen.add(key);old=reference[key];ids=row['predicted_ids'];expected=old['predicted_experts']
        if ids!=expected:
            raise ValueError('Ordered reference ID mismatch: '+json.dumps({'request_id':rid,'method':method,
                'round':rnd,'step':key[0],'layer':key[1],'predicted_ids':ids,'reference_ids':expected}))
        native=[int(x) for x in old['native_selected_experts']]
        row.update({'request_id':rid,'method':method,'round':rnd,'scope':'cold_start' if key[0]==0 else 'main',
            'reference_ordered_equal':True,'native_selected_experts':native,
            'native_recall_at_6':len(set(ids)&set(native))/6,'native_exact_match':set(ids)==set(native)})
        out.append(row)
    if seen!=set(reference):raise ValueError('Reference coordinate set differs')
    return out,source_sha


def summarize(rows,events):
    if len(rows)!=45 or {(r['request_id'],r['method'],r['round']) for r in rows}!=set(design()):
        raise ValueError('Forty-five same-worker balanced trials required')
    for key in ('attempt_id','attempt_setup_sha256'):
        values={r.get(key) for r in rows}
        if len(values)!=1 or not isinstance(next(iter(values)),str) or not next(iter(values)):
            raise ValueError('Every trial must share one worker and setup SHA')
    if any(r.get('real_decode_forwards')!=64 for r in rows):raise ValueError('Timing panel requires 64 decode')
    grouped={k:[] for k in design()}
    for event in events:
        key=(event.get('request_id'),event.get('method'),event.get('round'))
        if key not in grouped:raise ValueError('Orphan event')
        grouped[key].append(event)
    for row in rows:validate_result(row,grouped[(row['request_id'],row['method'],row['round'])])
    for rid in TIMING_IDS:
        for rnd in range(3):
            sync={(e['decode_step'],e['target_layer']):e['predicted_ids'] for e in grouped[(rid,'serial_graph',rnd)]}
            async_={(e['decode_step'],e['target_layer']):e['predicted_ids'] for e in grouped[(rid,'modelstream_async',rnd)]}
            if sync!=async_:
                key=next(k for k in sorted(set(sync)|set(async_)) if sync.get(k)!=async_.get(k))
                raise ValueError('Paired ordered IDs differ: '+json.dumps({'request_id':rid,'round':rnd,
                    'step':key[0],'layer':key[1],'serial_ids':sync.get(key),'async_ids':async_.get(key)}))
    means={m:{rid:statistics.mean(r['request_wall_ms'] for r in rows if r['method']==m and r['request_id']==rid)
              for rid in TIMING_IDS} for m in METHODS}
    methods={}
    for method in METHODS:
        sample=[r for r in events if r['method']==method and r['scope']=='main']
        classifications={k:sum(e['entry_classification']==k for e in sample) for k in ('on_time','late','uncertain','unmeasured')}
        durations=sorted(e['first_submission_to_cpu_ready_ms'] for e in sample)
        e0_durations=sorted(e['e0_cpu_to_ready_ms'] for e in sample)
        per_layer={str(layer):{k:sum(e['target_layer']==layer and e['entry_classification']==k for e in sample)
                   for k in ('on_time','late','uncertain','unmeasured')} for layer in LAYERS} if sample else None
        methods[method]={'trials':sum(r['method']==method for r in rows),
            'request_equal_wall_ms':statistics.mean(means[method].values()),
            'request_values_ms':[means[method][r] for r in TIMING_IDS],
            'entry_deadline_counts':classifications if sample else None,
            'entry_deadline_counts_by_layer':per_layer,
            'submission_to_cpu_ready_mean_ms':statistics.mean(durations) if durations else None,
            'submission_to_cpu_ready_p50_ms':statistics.median(durations) if durations else None,
            'submission_to_cpu_ready_p95_ms':durations[int(.95*(len(durations)-1))] if durations else None,
            'e0_cpu_to_ready_mean_ms':statistics.mean(e0_durations) if e0_durations else None,
            'e0_cpu_to_ready_p50_ms':statistics.median(e0_durations) if e0_durations else None,
            'e0_cpu_to_ready_p95_ms':e0_durations[int(.95*(len(e0_durations)-1))] if e0_durations else None,
            'native_recall_at_6':statistics.mean(e['native_recall_at_6'] for e in sample) if sample else None,
            'native_exact_match':statistics.mean(e['native_exact_match'] for e in sample) if sample else None}
    rng=random.Random(17);comparisons={};target='modelstream_async'
    for baseline in ('pure','serial_graph'):
        samples=[[rng.randrange(5) for _ in TIMING_IDS] for _ in range(2000)]
        diffs=sorted(statistics.mean(means[target][TIMING_IDS[i]]-means[baseline][TIMING_IDS[i]] for i in s) for s in samples)
        ratios=sorted(100*(statistics.mean(means[target][TIMING_IDS[i]] for i in s)/
                           statistics.mean(means[baseline][TIMING_IDS[i]] for i in s)-1) for s in samples)
        comparisons[target+'_minus_'+baseline]={'paired_mean_ms':statistics.mean(means[target][r]-means[baseline][r] for r in TIMING_IDS),
            'ci95_ms':[diffs[49],diffs[1949]],'relative_percent':100*(statistics.mean(means[target].values())/
            statistics.mean(means[baseline].values())-1),'relative_percent_ci95':[ratios[49],ratios[1949]],
            'bootstrap_replicates':2000,'request_count':5}
    return {'methods':methods,'comparisons':comparisons,'ordered_serial_async_ids_equal':True,
        'statistics':'Five requests equally weighted after three balanced rounds; 2000 paired bootstrap samples.',
        'accuracy_scope':'All IDs compared in order to frozen LocalFirst reference; native experts from frozen trace.',
        'residency':'All methods retain one model, immutable history, 25 Graph arenas and a 1600-slot pinned bank.',
        'timing_scope':'CPU-ready means publication to CPU sink completed; async request includes full drain. '
                       'Separate clock probe runs for all methods. GPU/CPU overlap does not imply hidden cost. '
                       'E0-to-ready is measured from the same model-thread CPU hook boundary for both methods. '
                       'Submission elapsed starts before Graph call for serial but at D2H for async, so is not a matched comparison.'}


def _run(job):
    if (job.get('stage')!=STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected independently guarded model-stream benchmark')
    config=read_json(job['run_config_path'])
    if config.get('identity')!=job.get('identity') or not REQUIRED_SOURCES.issubset(config['sources']):
        raise ValueError('Model-stream benchmark source identity incomplete')
    require_clear_failures(ROOT/STAGE,config['identity'])
    attempt_id=uuid.uuid4().hex;base=ROOT/STAGE;attempt=base/'attempts'/attempt_id
    if attempt.exists() or attempt.is_symlink():raise ValueError('Attempt identity collision')
    attempt.mkdir(parents=True,exist_ok=False);job['_local_attempt']=str(attempt)
    atomic_json(attempt/'started.json',{'attempt_id':attempt_id,'identity':config['identity'],'started_at':now()})
    verify(config,ROOT)
    _,execution,_,_=validate_config(config['config']);check_lease(job['lease_path']);budget(128<<20,execution=execution)
    prior=validate_priors(config)
    from .local_single_incremental_async import configure_private_cache,cache_inventory
    cache,cache_before=configure_private_cache(ROOT)
    import gc,torch
    from .history_capture_v2 import validate_architecture,GateBank
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .history_live_b import _device_map
    from .five_core_live import assemble_input
    from .local_single_final_adapter import FinalHistory
    from .local_single_graph_serial import bind_graphs_to_model_stream
    from .local_single_graph_live_smoke import memory
    from .local_single_pinned_delivery import _host_pinned_stats
    from .local_single_graph_modelstream_async_smoke import memlock_observation
    from .local_single_graph_modelstream_async_trial import trial
    from .local_single_no_clone_v2 import audit_model_v2
    started=time.perf_counter_ns();records,gate,manifest,prompts,items,binding,precision,settings=_inputs(dict(job,stage='benchmark'))
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
                                         'revision':REVISION,'lease_path':job['lease_path']})
    if proof!=manifest['model_proof']:raise ValueError('Checkpoint proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    source_review,_=audit_model_v2(model,spec,modules,revision=REVISION,torch=torch)
    load_ms=(time.perf_counter_ns()-started)/1e6
    gate=None;gc.collect();torch.cuda.synchronize();model_only=memory(torch)
    build_start=time.perf_counter_ns();gate=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    torch.cuda.synchronize();after_gate=memory(torch)
    model_stream=torch.cuda.current_stream(device=gate.device);capture_stream=torch.cuda.Stream(device=gate.device)
    capture_stream.wait_stream(model_stream);graphs={};captures=[];outputs=[attempt/'started.json'];rows=[];all_events=[];warmups=[]
    try:
        with torch.cuda.stream(capture_stream):
            history=FinalHistory(records,gate,layers=LAYERS,capacity=64,lease_path=job['lease_path'],backend='triton')
            ready=torch.cuda.Event(enable_timing=False);ready.record(capture_stream)
        capture_stream.synchronize();after_history=memory(torch)
        byid={str(x['id']):x for x in records}
        if len(byid)!=50 or any(rid not in byid or byid[rid]['n_decode']!=64 for rid in TIMING_IDS):
            raise ValueError('Frozen 5-request timing panel differs')
        first=byid[TIMING_IDS[0]];host_before=_host_pinned_stats(torch);before_pool=memory(torch);ml_before=memlock_observation()
        pool=torch.empty((1600,6),dtype=torch.int64,device='cpu',pin_memory=True)
        host_after=_host_pinned_stats(torch);after_pool=memory(torch);ml_after=memlock_observation()
        with torch.inference_mode():
            for layer in LAYERS:
                check_lease(job['lease_path']);budget(2<<20,execution=execution)
                if torch.cuda.mem_get_info(0)[0]<(1<<30):raise RuntimeError('Graph GPU safety reserve reached')
                graph=SwitchGraph(history.index,gate,layer,stream=capture_stream,setup_ready=ready,capacity=64,
                                  delivery=None,diagnostic=False)
                graph.reset_request(str(first['id']),str(first['document_group']))
                captures.append({'layer':layer,**graph.capture()});graphs[layer]=graph
        transfer=bind_graphs_to_model_stream(graphs,capture_stream,model_stream)
        model_stream.synchronize();after_graphs=memory(torch);build_ms=(time.perf_counter_ns()-build_start)/1e6
        validate_switch(graphs,pool,model_stream)
        residency={'graph_count':25,'history_count':1,'pinned_slots':1600,'slot_payload_bytes':76800,
            'slot_is_pinned':pool.is_pinned(),'shared_all_methods':True,'cache_cleared':False,
            'pinned_before':host_before,'pinned_after':host_after,'memory_before':before_pool,'memory_after':after_pool,
            'memlock_before':ml_before,'memlock_after':ml_after}
        validate_residency(residency)
        setup={'passed':True,'attempt_id':attempt_id,'model_proof':proof,'source':binding,
            'source_review':source_review,'model_device_map':_device_map(model),'model_and_inputs_load_ms':load_ms,
            'model_only':model_only,'after_gate':after_gate,'after_history':after_history,'after_graphs':after_graphs,
            'immutable_history_bytes':history.offline_bytes,'graph_arena_unique_bytes':sum(x['arena_unique_storage_bytes'] for x in captures),
            'capture_metrics':captures,'capture_to_model_stream':transfer,'history_and_capture_ms':build_ms,
            'precision':precision,'precision_settings':settings,'prior':prior,'shared_residency':residency,
            'cache_before':cache_before,'cache_after_capture':cache_inventory(cache,with_sha=True),'allocator_cache_cleared':False,
            'capture_peak_scope':'Per-layer graph capture peaks are individual intervals, not whole-process peaks.',
            'residency':'Pure also retains full history, all graphs and the 1600-slot pinned bank.',
            'slot_scope':'Warmup delivery stats count only its 200-slot usable window; shared pool always remains 1600 slots / 76800 logical bytes.',
            'clock':'Every method uses the same clock probe and model-stream anchors; probe is separate calibration stream.',
            'event_memory_scope':'One completion event per async submission and peak_pending are counted. CUDA event runtime allocation is not exposed by PyTorch tensor allocator; device-free and allocated/reserved measurements are reported, not an invented per-event byte figure.',
            'order':[{'request_id':r,'method':m,'round':n} for r,m,n in design()]}
        setup_path=attempt/'setup.json';atomic_json(setup_path,setup);outputs.append(setup_path);setup_sha=sha_file(setup_path)
        warmed=set()
        for rid,method,rnd in design():
            check_lease(job['lease_path']);budget(4<<20,execution=execution);validate_switch(graphs,pool,model_stream)
            for graph in graphs.values():graph.mode='modelstream_async' if method=='modelstream_async' else 'serial_graph'
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            descriptor=byid[rid];prompt=prompts[rid]['prompt']
            if (rid,method) not in warmed:
                tick=time.perf_counter_ns()
                warm,we,_=trial(model,tokenizer,spec,modules,graphs,history.index.coordinates,descriptor,prompt,meta,
                    model_stream,pool,job['lease_path'],method,-1,maximum=9,plain=plain)
                if warm['real_decode_forwards']!=8 or not warm['token_ids_equal']:
                    raise ValueError('Warmup generation differs')
                checked,_=seal_events(rid,method,-1,8,we) if method!='pure' else ([],None)
                validate_result({**warm,'round':0},[{**e,'round':0} for e in checked])
                validate_switch(graphs,pool,model_stream)
                warmups.append({'request_id':rid,'method':method,'decode_tokens':8,
                    'outside_request_wall_ms':(time.perf_counter_ns()-tick)/1e6,
                    'reference_checked':method!='pure','attempt_id':attempt_id})
                warmed.add((rid,method))
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();before=memory(torch)
            summary,events,tokens=trial(model,tokenizer,spec,modules,graphs,history.index.coordinates,descriptor,prompt,meta,
                model_stream,pool,job['lease_path'],method,rnd,maximum=65,plain=plain)
            if summary['real_decode_forwards']!=64:raise ValueError('Frozen request did not use 64 decode forwards')
            validate_switch(graphs,pool,model_stream);gc.collect();after=memory(torch)
            events,reference_sha=seal_events(rid,method,rnd,64,events) if method!='pure' else ([],None)
            summary.update({'method':method,'attempt_id':attempt_id,'attempt_setup_sha256':setup_sha,
                'memory_before':before,'memory_after':after,'reference_events_sha256':reference_sha})
            validate_result(summary,events)
            token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
            folder=attempt/'trials'/token;folder.mkdir(parents=True,exist_ok=False)
            atomic_json(folder/'request.json',summary);atomic_json(folder/'events.json',events);atomic_json(folder/'tokens.json',tokens)
            files=('request.json','events.json','tokens.json')
            atomic_json(folder/'complete.json',{'passed':True,'attempt_id':attempt_id,'request_id':rid,'method':method,'round':rnd,
                'outputs':{name:sha_file(folder/name) for name in files}})
            outputs.extend([folder/'complete.json']+[folder/name for name in files]);rows.append(summary);all_events.extend(events)
        if len(warmed)!=15 or len(warmups)!=15:raise ValueError('Per-request warmups incomplete')
        report=summarize(rows,all_events)
        report.update({'passed':True,'attempt_id':attempt_id,'attempt_setup_sha256':setup_sha,
            'warmups':warmups,'trials':45,'request_count':5,'rounds':3,'prior':prior,
            'one_worker_policy':'All 45 trials from this attempt; interrupted attempts are never combined.',
            'cache_after':cache_inventory(cache,with_sha=True),'final_memory':memory(torch),
            'pinned_allocator_final':_host_pinned_stats(torch),'per_trial_timings':'Each request.json records prefill, decode and full request.'})
        path=attempt/'summary.json';atomic_json(path,report);outputs.append(path)
        return _stage_receipt(job,outputs,trials=45,requests=5,rounds=3,attempt_id=attempt_id)
    except BaseException as original:
        errors=list(getattr(original,'cleanup_errors',[]))
        for graph in graphs.values():
            try:graph.poisoned=True;graph.schedule.poison()
            except BaseException as exc:errors.append(repr(exc))
        for stream in (model_stream,capture_stream):
            try:stream.synchronize()
            except BaseException as exc:errors.append(repr(exc))
        job['_local_recorded_trials']=len(rows);job['_local_cleanup_errors']=errors
        if errors:original.add_note('Cleanup errors: '+repr(errors))
        raise


def run(job):
    try:return _run(job)
    except BaseException as original:
        errors=list(job.get('_local_cleanup_errors',[]));drain_error=None
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            try:torch.cuda.synchronize()
            except BaseException as drain:
                drain_error=drain;errors.append(repr(drain));original.add_note('CUDA drain failed: '+repr(drain))
        attempt_path=job.get('_local_attempt')
        if attempt_path:
            attempt=Path(attempt_path);failure=attempt/'failure.json'
            if not failure.exists():
                try:atomic_json(failure,{'attempt_id':attempt.name,'exception_type':type(original).__name__,
                    'message':str(original)[:1000],'preserved':True,'recorded_trials':job.get('_local_recorded_trials',0),
                    'cleanup_errors':errors,'requires_reaudit':not isinstance(original,BusinessBusy) or bool(errors),
                    'note':'Incomplete attempts excluded; failure or incomplete cleanup requires diagnosis.'})
                except BaseException as write_error:original.add_note('Could not write attempt failure: '+repr(write_error))
        if drain_error is not None:raise original from drain_error
        raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True)
    job=read_json(parser.parse_args().job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'modelstream_async_benchmark_error.json',{'stage':job.get('stage'),
            'identity':job.get('identity'),'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise

if __name__=='__main__':main()
