"""Guarded serial actual-model timing for a locked source-router predictor.

The caller supplies the existing business lease and resource-limited container;
this module never starts services. Request and episode clocks have distinct,
independently observed boundaries. Memory profiling is a separate phase.
"""
from __future__ import annotations
import argparse
import gc
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import uuid

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget
from . import simple_early_request as old
from . import local_cross_layer_request as previous
from . import source_router_experiment as experiment
from . import source_router_results as results

ROOT=experiment.ROOT
LIMIT=24 << 30
METHODS=old.METHODS
LAYERS=old.LAYERS
# A separate timing inventory binds every newly used helper without changing
# the accuracy run_config. The controller supplies this exact file -> SHA map.
SOURCE_NAMES=('source_router_request.py','source_router_online.py','source_router_experiment.py',
 'source_router_results.py','simple_early_request.py','local_cross_layer_request.py',
 'simple_early_stats.py','simple_early_online.py','simple_early_methods.py','simple_early_experiment.py',
 'local_cross_layer_index.py','noextra_candidates.py','noextra_equivalence.py','history_full_accuracy.py',
 'history_v2_finalize.py','history_common.py','history_live_b.py','history_capture_v2.py',
 'history_evaluation.py','joint_adapters.py','joint_collector.py','collector.py','adapters.py',
 'noextra_measure.py','noextra_precision.py','history_v2_budget.py','common.py')


def _sources(job):
    actual={name:sha_file(Path(__file__).parent/name) for name in SOURCE_NAMES}
    if job.get('request_source_sha256')!=actual:raise ValueError('Frozen timing source inventory differs')
    return actual


def _confirmation(job):
    ctx=results._context(ROOT)
    if job.get('protocol_sha256')!=results.PROTOCOL_SHA or job.get('source_sha256')!=ctx['sources']:
        raise ValueError('Frozen v2 scientific identity differs')
    exploration=results._phase(ctx,'gsm_explore')
    selection=results._selection(ctx,exploration)
    if old._safe(ROOT,'selection.json',job.get('selection_sha256')) is None:
        raise ValueError('Locked selection required')
    explore=results._complete(ROOT/'gsm8k/explore_summary',results._explore_expected(ctx,exploration,selection),results.SUMMARY_FILES)
    if explore is None:raise ValueError('Completed exploratory summary required')
    confirmation=results._phase(ctx,'gsm_confirm',selection)
    path=ROOT/'gsm8k/confirm_summary/complete.json'; marker=read_json(path)
    if (marker.get('passed') is not True or marker.get('phase')!='gsm_confirm_summary'
            or marker.get('dataset')!='gsm8k' or marker.get('winner')!=selection['winner']
            or marker.get('selection_sha256')!=job['selection_sha256']
            or marker.get('protocol_sha256')!=results.PROTOCOL_SHA
            or marker.get('confirmation_complete_sha256')!=confirmation['sha256']
            or marker.get('confirmation_manifest_sha256')!=confirmation['manifest_sha256']
            or marker.get('exploration_complete_sha256')!=exploration['sha256']
            or marker.get('exploration_summary_complete_sha256')!=sha_file(ROOT/'gsm8k/explore_summary/complete.json')
            or marker.get('source_sha256')!=ctx['sources'] or marker.get('run_config_sha256')!=ctx['run_config_sha256']
            or marker.get('coverage_verified') is not True or marker.get('coverage_complete') is not True
            or marker.get('requests_confirmation')!=25 or marker.get('requests_descriptive')!=50
            or marker.get('accuracy_only') is not True or marker.get('global_goal_complete') is not False):
        raise ValueError('Completed locked GSM confirmation and full descriptive panel required')
    for key,value in results._bound(ctx,exploration).items():
        if marker.get(key)!=value:raise ValueError('Confirmation source identity differs: '+key)
    if (marker.get('history_request_count')!=50 or marker.get('timing')!=results.TIMING_UNMEASURED
            or marker.get('real_model_timing_measured') is not False):
        raise ValueError('Confirmation must be a complete 50-bank accuracy-only receipt')
    outputs=marker.get('outputs')
    names=(*results.SUMMARY_FILES,'paired_by_request.csv','paired_request_layer.csv','paired_by_layer.csv',
           'paired_overall.csv','comparisons.json',*(f'full50_{n}' for n in results.SUMMARY_FILES if n!='summary.json'))
    if not isinstance(outputs,dict) or set(outputs)!=set(names):
        raise ValueError('GSM summary output SHA inventory incomplete')
    for name,wanted in outputs.items():old._safe(path.parent,name,wanted)
    return ctx,selection,exploration,confirmation,sha_file(path)


def _reference(phase,rid,method):
    item=next((x for x in phase['requests'] if x['id']==rid),None)
    if item is None:raise ValueError('Smoke request outside registered accuracy panel')
    path=old._safe(item['folder'],'events.jsonl.gz',item['events_sha256']);found={}
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row.get('method')!=method:continue
            key=(row['decode_step'],row['layer'],row['stage'])
            if row.get('request_id')!=rid or key in found:raise ValueError('Prediction reference coordinates differ')
            found[key]=row
    expected={(t,l,s) for t in range(item['n_decode']) for l in LAYERS for s in ('first','corrected')}
    if set(found)!=expected:raise ValueError('Prediction reference is incomplete')
    return found


class TimedPredictor(old.TimedPredictor):
    """Verify offline event identity only in real smoke, never in timed run."""
    def _verify(self,stage,layer,result):
        if self.reference is not None:
            from .noextra_equivalence import _tensor_hash
            expected=self.reference[(self.timer.step,layer,stage)]
            if (set(result['ids'])!=set(expected['predicted_experts'])
                    or result.get('fallback_reason')!=expected.get('fallback_reason')
                    or result.get('candidate')!=expected.get('candidate')
                    or _tensor_hash(result.get('state'))!=expected.get('state_sha256')):
                raise ValueError('Native-model prediction candidate, BF16 state, or Top-6 differs from offline replay')
            self.reference_checks+=1;self.state_checks+=1
        return result


def _trial(model,tokenizer,spec,modules,bank,predictor,row,prompt,meta,method,lease,maximum,*,timer,chosen,verify_inputs=False):
    """Same v1 request wall with the actual CPU text-ready timestamp exposed."""
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    original=previous.SerialObserver
    previous.SerialObserver=old.observer_class(timer,chosen)
    try:
        started=time.perf_counter_ns();ids=tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
        tensor=torch.tensor([ids],dtype=torch.long,device=input_device(model));reset_request_state(model);torch.manual_seed(17)
        observer=previous.SerialObserver(model,spec,modules,method,bank,predictor,lease,verify_inputs,
                            expected_trace=row if verify_inputs and method=='optimized_local' else None)
        with torch.inference_mode(),observer:
            output=model.generate(input_ids=tensor,attention_mask=torch.ones_like(tensor),generation_config=generation_config(model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            torch.cuda.current_stream().synchronize();generation_end=time.perf_counter_ns()
        text=tokenizer.decode(generated,skip_special_tokens=True);finished=time.perf_counter_ns()
        # Validate only after the measured text-ready endpoint.
        if ids!=row['input_ids'] or previous._text_sha(prompt)!=row['text_sha256']:
            raise ValueError('Actual timed question or input IDs differ')
        observed=torch.cat(observer.input_ids).cpu().tolist() if observer.input_ids else []
        if (generated!=meta['generated_token_ids'][:maximum] or observer.calls!=len(generated)
                or (verify_inputs and observed!=generated[:-1])):
            raise ValueError('Actual native generation or decode boundary differs')
        reason=previous._stop_reason(generated,model.generation_config.eos_token_id,maximum)
        if maximum==65 and reason!=meta['stop_reason']:raise ValueError('Natural EOS/stop reason differs')
        steps=len(generated)-1
        if method!='pure' and (observer.prediction_count!=steps*25*2 or observer.target_count!=steps*25):
            raise ValueError('Prediction and target Gate boundaries are incomplete')
        if observer.expected_trace is not None:
            wanted={k:steps*(27 if k in ('a','ffn') else 26) for k in observer.smoke_checks}
            if observer.smoke_checks!=wanted:raise ValueError('Real native bitwise smoke is incomplete')
        prefill=(observer.first_ready_ns-observer.prefill_start_ns)/1e6 if observer.first_ready_ns else None
        decode=(generation_end-observer.first_ready_ns)/1e6 if observer.first_ready_ns else None
        result={'request_id':row['id'],'generated_token_ids':generated,'stop_reason':reason,
            'real_decode_forwards':steps,'bitwise_native_smoke_checks':observer.smoke_checks if observer.expected_trace is not None else None,
            'prefill_first_token_ready_wall_ms':prefill,'prefill_gpu_ms':observer.prefill_start_event.elapsed_time(observer.prefill_end_event),
            'decode_wall_ms':decode,'decode_ms_per_token':decode/steps if decode is not None and steps else None,
            'request_wall_ms':(finished-started)/1e6,'input_prepare_wall_ms':(observer.prefill_start_ns-started)/1e6,
            'output_text_prepare_wall_ms':(finished-generation_end)/1e6,'output_text_sha256':previous._text_sha(text),
            'target_on_time_fraction':1.0 if observer.prediction_count else None,
            'exact_cpu_gpu_remaining_ms':None,'exact_cpu_gpu_remaining_reason':'CPU/GPU clocks were not calibrated',
            'boundary_synchronization':'one current-stream wait before first decode, same for all methods'}
        return result,observer.prediction_count,finished
    finally:previous.SerialObserver=original


def _phase_identity(ctx,selection,summary_sha,sources,mode,ids,parent_setup_sha,smoke_sha=None):
    return digest({'protocol_sha256':results.PROTOCOL_SHA,'accuracy_config_sha256':ctx['run_config_sha256'],
        'selection_sha256':sha_file(ROOT/'selection.json'),'confirmation_summary_sha256':summary_sha,
        'request_sources':sources,'mode':mode,'request_ids':ids,'winner':selection['winner'],
        'parent_setup_sha256':parent_setup_sha,'smoke_sha256':smoke_sha})


def _smoke(folder,identity,ids,winner):
    rec=old._validate_complete(folder,identity,ids,('A','selected'),1)
    if (rec.get('mode')!='request_smoke' or rec.get('winner')!=winner or rec.get('requests')!=2):
        raise ValueError('Source-router real-model smoke identity differs')
    for name,wanted in rec['trials_sha256'].items():
        trial=read_json(old._safe(folder/'trials',name,wanted));n=trial.get('real_decode_forwards')
        if type(n) is not int or n<1:raise ValueError('Source-router real-model smoke has no decode')
        wanted_counts={k:n*(27 if k in ('a','ffn') else 26)
                       for k in ('a','ffn','residual','logits','weights','ids')}
        if (trial.get('bitwise_native_smoke_checks')!=wanted_counts
                or trial.get('live_prediction_reference_checks')!=n*25*2
                or trial.get('live_prediction_state_checks')!=n*25*2
                or trial.get('live_prediction_candidate_checks')!=n*25*2):
            raise ValueError('Native-model smoke candidate, state, ID or raw trace coverage incomplete')
    return sha_file(folder/'complete.json')


def _csv(path,rows,fields):
    return old._csv(path,rows,fields)


def _episode_construct(factory):
    """Capture the genuine independent episode start before view construction."""
    started=time.perf_counter_ns()
    predictor=factory()
    return predictor,started,time.perf_counter_ns()


def _design(mode):
    """The diagnostic memory pass must reach the same full history capacity."""
    if mode=='request_smoke':return {'rounds':1,'maximum':9}
    if mode=='request_run':return {'rounds':4,'maximum':65}
    if mode=='request_memory':return {'rounds':3,'maximum':65}
    raise ValueError('Unknown request phase')


def run(job):
    import torch
    from .history_capture_v2 import checked_trace
    from .history_live_b import _device_map
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .history_capture_v2 import validate_architecture,runtime_precision
    from .noextra_precision import settings as precision_settings
    from .local_cross_layer_index import SharedLocalIndex
    from .noextra_candidates import candidate_for_request
    from .source_router_online import SourceRouterRequest
    from .noextra_measure import memory_snapshot,storage_inventory

    lease=job['lease_path'];check_lease(lease);v2_budget(32 << 20,limit_bytes=LIMIT)
    if (Path(job['output_dir']).resolve()!=ROOT.resolve() or job.get('result_limit_bytes')!=LIMIT
            or job.get('seed')!=17 or job.get('model_key')!='deepseek'
            or job.get('gpu_memory_gib',34)!=34 or job.get('cpu_memory_gib',48)!=48
            or job.get('mode') not in ('request_smoke','request_run','request_memory')):
        raise ValueError('Registered timing root, mode and limits required')
    experiment._protocol(job)
    ctx,selection,exploration,confirmation,summary_sha=_confirmation(job);p=ctx['protocol'];sources=_sources(job)
    # Reuse original A's full prompt receipts and native source precheck.
    pre,inputs,wanted_devices,parent_setup_sha=old._inputs(job,p)
    if pre['timing_request_ids']!=p['timing_request_ids'] or len(pre['timing_request_ids'])!=5:
        raise ValueError('Five registered timing requests differ')
    allids=pre['timing_request_ids'];smokeids=allids[:2];winner=selection['winner'];mode=job['mode']
    smoke_identity=_phase_identity(ctx,selection,summary_sha,sources,'request_smoke',smokeids,parent_setup_sha)
    smoke_sha=None if mode=='request_smoke' else _smoke(ROOT/'request_timing/smoke',smoke_identity,smokeids,winner)
    ids=smokeids if mode=='request_smoke' else allids
    methods=('A','selected') if mode=='request_smoke' else METHODS
    design=_design(mode);rounds=design['rounds']
    identity=smoke_identity if mode=='request_smoke' else _phase_identity(ctx,selection,summary_sha,sources,mode,ids,parent_setup_sha,smoke_sha)
    folder=ROOT/'request_timing'/('smoke' if mode=='request_smoke' else 'run' if mode=='request_run' else 'memory')
    if (folder/'complete.json').exists():
        return old._validate_complete(folder,identity,ids,methods,rounds)
    folder.mkdir(parents=True,exist_ok=True)
    for sub in ('groups','trials','sessions'): (folder/sub).mkdir(exist_ok=True)

    # One native GateBank and one full registered GSM history bank per process.
    started=time.perf_counter();records,bank=experiment._source(job,p,'gsm8k',p['datasets']['gsm8k']['history_request_ids'])
    trace_and_gate_load=time.perf_counter()-started
    byid={str(row['id']):row for row in records}
    if len(byid)!=50 or set(byid)!=set(inputs):raise ValueError('Original full50 bank differs')
    collect=read_json(Path(job['source_dir'])/'collect/complete.json');metas={}
    for rid in ids:
        meta=checked_trace(job['source_dir'],byid[rid],collect['identity'])
        if meta is None:raise ValueError('Missing timing request trace metadata')
        metas[rid]=meta
    started=time.perf_counter();model,tokenizer,loading,proof=load_native(job);model_load=time.perf_counter()-started
    if proof!=pre['model_proof']:raise ValueError('Official model proof differs')
    devices=_device_map(model)
    if devices.get('parameter_elements_by_device')!=wanted_devices:raise ValueError('Model parameter residency differs from A')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    started=time.perf_counter();shared=SharedLocalIndex(records,bank,lease_path=lease);index_build=time.perf_counter()-started
    session=uuid.uuid4().hex
    setup={'passed':True,'identity':identity,'session':session,'winner':winner,'actual_parameter_devices':devices,
        'invocation':{'executable':sys.executable,'argv':list(sys.argv),'job_sha256':digest(job),
                      'mode':mode,'output_dir':str(ROOT),'protocol_sha256':results.PROTOCOL_SHA},
        'trace_and_gate_load_seconds':trace_and_gate_load,'model_load_seconds':model_load,
        'shared_index_build_seconds':index_build,'original_parent_setup_sha256':parent_setup_sha,
        'request_sources_sha256':sources,'execution':'serial','consumer':'cpu',
        'model_revision':p['revision'],'model_proof':proof,'runtime_precision':runtime_precision(),
        'reduction_settings':precision_settings(),'torch_runtime':torch.__version__,
        'cuda_runtime':torch.version.cuda,'transformers_version':importlib.metadata.version('transformers'),
        'base_image':p['base_image'],'gpu_memory_gib':34,'cpu_memory_gib':48,
        'model_and_index_memory':memory_snapshot(),
        'timing_storage':'identical preallocated CPU arrays; no native GPU results queue',
        'memory_note':'Diagnostic snapshots and peaks are taken only in the separate memory phase'}
    session_path=folder/'sessions'/(session+'.json');atomic_json(session_path,setup)
    def make_predictor(method,row,timer,reference=None):
        if method not in ('A','selected'):return None
        view=candidate_for_request(shared,row,version='A',capacity=64,enabled=[])
        inner=view if method=='A' else SourceRouterRequest(view,neighbors=1 if winner==results.METHODS[0] else 3)
        return TimedPredictor(inner,timer,reference)

    groups={};trials={};sessions={}
    for rid in ids:
        check_lease(lease);row=byid[rid];meta=metas[rid];prompt=inputs[rid]
        group_name=hashlib.sha256(rid.encode()).hexdigest()[:24]+'.json';group_path=folder/'groups'/group_name
        if group_path.exists():
            group=read_json(group_path)
            if (not group.get('passed') or group.get('identity')!=identity or group.get('request_id')!=rid
                    or len(group.get('trials_sha256',{}))!=len(methods)*rounds):
                raise ValueError('Prior complete request group differs')
            sessions[group['session']+'.json']=group['setup_session_sha256']
            old._safe(folder/'sessions',group['session']+'.json',group['setup_session_sha256'])
            for name,wanted in group['trials_sha256'].items():old._safe(folder/'trials',name,wanted)
            groups[group_name]=sha_file(group_path);trials.update(group['trials_sha256']);continue
        warmups={}
        if mode!='request_smoke':
            for method in methods:
                check_lease(lease);timer=old.Timer();pred=make_predictor(method,row,timer)
                started=time.perf_counter_ns()
                sample,_,_=_trial(model,tokenizer,spec,modules,bank,pred,row,prompt,meta,
                    'optimized_local' if pred is not None else 'baseline' if method=='zero' else 'pure',
                    lease,9,timer=timer,chosen=winner if method=='selected' else None)
                warmups[method]={'wall_ms':(time.perf_counter_ns()-started)/1e6,
                    'decode_forwards':sample['real_decode_forwards'],'stop_reason':sample['stop_reason']}
                if sample['real_decode_forwards']!=8:raise ValueError('Natural EOS prevented required warmup')
                del pred,timer;gc.collect()
        group_trials={}
        for rnd in range(rounds):
            order=methods[rnd%len(methods):]+methods[:rnd%len(methods)]
            for position,method in enumerate(order):
                check_lease(lease);v2_budget(2 << 20,limit_bytes=LIMIT)
                timer=old.Timer()
                reference=None
                if mode=='request_smoke':
                    phase=exploration if rid in exploration['ids'] else confirmation
                    reference=_reference(phase,rid,'A' if method=='A' else winner)
                before=memory_snapshot() if mode=='request_memory' else None
                if mode=='request_memory':torch.cuda.reset_peak_memory_stats(0)
                pred,episode_start,constructor_end=_episode_construct(lambda:make_predictor(method,row,timer,reference))
                after_index=memory_snapshot() if mode=='request_memory' else None
                if mode=='request_memory' and pred is not None:
                    view=pred.inner.view if method=='selected' else pred.inner
                    private_storage=storage_inventory(offline=view.offline,online=view.online)
                    del view
                else:private_storage=None
                outer_start=time.monotonic_ns()
                sample,count,finished=_trial(model,tokenizer,spec,modules,bank,pred,row,prompt,meta,
                    'optimized_local' if pred is not None else 'baseline' if method=='zero' else 'pure',
                    lease,design['maximum'],
                    timer=timer,chosen=winner if method=='selected' else None,verify_inputs=mode=='request_smoke')
                outer_end=time.monotonic_ns()
                episode_ms=(finished-episode_start)/1e6
                peak={'allocated_bytes':torch.cuda.max_memory_allocated(0),'reserved_bytes':torch.cuda.max_memory_reserved(0)} if mode=='request_memory' else {}
                n=sample['real_decode_forwards'];timings=timer.snapshot(n,method!='pure')
                reference_checks=pred.reference_checks if mode=='request_smoke' else None
                state_checks=pred.state_checks if mode=='request_smoke' else None
                if mode=='request_smoke' and (reference_checks!=n*25*2 or state_checks!=n*25*2):
                    raise ValueError('Real-model prediction did not match all offline candidate/state events')
                for tok in timings:
                    if tok['maintenance_counts']['native_id_capture']!=0:
                        raise ValueError('Source NN must not install previous_ids capture')
                    if method in ('A','selected') and (tok['maintenance_counts']['begin']!=1 or tok['maintenance_counts']['commit']!=1):
                        raise ValueError('Online history lifecycle differs')
                started=time.perf_counter_ns();del pred;gc.collect();release=(time.perf_counter_ns()-started)/1e6
                after=memory_snapshot() if mode=='request_memory' else None;del timer
                # Memory observations contain intrusive snapshots and must never
                # be represented as episode or request timing measurements.
                if mode=='request_memory':
                    episode_ms=None
                    for key in ('request_wall_ms','prefill_first_token_ready_wall_ms','prefill_gpu_ms','decode_wall_ms',
                                'decode_ms_per_token','input_prepare_wall_ms','output_text_prepare_wall_ms'):
                        sample[key]=None
                    timings=[]
                item={**sample,'passed':True,'identity':identity,'session':session,'method':method,'round':rnd,
                    'execution_position':position,'trial_outer_start_monotonic_ns':outer_start,
                    'trial_outer_end_monotonic_ns':outer_end,'prediction_event_count':count,
                    'constructor_ms':(constructor_end-episode_start)/1e6 if mode!='request_memory' else None,
                    'episode_wall_ms':episode_ms,'episode_scope':'independent pre-constructor to CPU text ready',
                    'live_prediction_reference_checks':reference_checks,'live_prediction_state_checks':state_checks,
                    'live_prediction_candidate_checks':reference_checks,'direct_state_not_applicable':0 if mode=='request_smoke' else None,
                    'release_with_gc_ms':release if mode!='request_memory' else None,'timing_tokens':timings,
                    'memory_before':before or {},'memory_after_index':after_index or {},
                    'memory_after_release':after or {},'gpu_peak':peak,
                    'request_private_storage':private_storage,
                    'cpu_constructor_temporary_peak_bytes':None,
                    'cpu_peak_limitation':'RSS/PSS snapshots do not cover all temporary allocations or OpenBLAS pools',
                    'memory_scope':'separate diagnostic mode; includes constructor GPU peak' if mode=='request_memory' else 'unmeasured in timing run'}
                key=hashlib.sha256(f'{rid}\0{method}\0{rnd}'.encode()).hexdigest()[:24]
                path=folder/'trials'/(key+'_'+session+'.json');atomic_json(path,item);group_trials[path.name]=sha_file(path)
        check_lease(lease);atomic_json(group_path,{'passed':True,'identity':identity,'request_id':rid,
            'session':session,'setup_session_sha256':sha_file(session_path),'warmups':warmups,'trials_sha256':group_trials})
        sessions[session_path.name]=sha_file(session_path);groups[group_name]=sha_file(group_path);trials.update(group_trials)
        print(json.dumps({'mode':mode,'completed':len(groups),'total':len(ids),'request_id':rid}),flush=True)
    if len(groups)!=len(ids) or len(trials)!=len(ids)*len(methods)*rounds:
        raise ValueError('Timing request groups incomplete')
    full=[read_json(old._safe(folder/'trials',name,wanted)) for name,wanted in sorted(trials.items())]
    trial_rows=[];event_rows=[];token_rows=[]
    for item in full:
        common={k:item[k] for k in ('request_id','method','round','execution_position')}
        trial_rows.append({**common,**{k:item.get(k) for k in ('request_wall_ms','episode_wall_ms',
            'prefill_first_token_ready_wall_ms','decode_wall_ms','decode_ms_per_token','real_decode_forwards',
            'input_prepare_wall_ms','output_text_prepare_wall_ms','constructor_ms','release_with_gc_ms',
            'trial_outer_start_monotonic_ns','trial_outer_end_monotonic_ns')}})
        for tok in item['timing_tokens']:
            period='early' if tok['decode_step']<item['real_decode_forwards']/2 else 'late'
            token_rows.append({**common,'decode_step':tok['decode_step'],'token_period':period,
                'prediction_and_maintenance_active_ms':tok['prediction_and_maintenance_active_ms'],
                **{k+'_ms':v for k,v in tok['maintenance_ms'].items()}})
            for stage in ('first','corrected'):
                if tok[stage+'_ms'] is not None:
                    for layer,elapsed in zip(LAYERS,tok[stage+'_ms']):
                        event_rows.append({**common,'decode_step':tok['decode_step'],'token_period':period,
                                           'layer':layer,'stage':stage,'elapsed_ms':elapsed})
    timing_summary,request_summary=old._summaries(full,event_rows,token_rows)
    for r in request_summary:
        info=old._stats(row.get('episode_wall_ms') for row in full if row['method']==r['method'])
        r.update({'episode_wall_ms_'+k:v for k,v in info.items()})
    outputs={}
    check_lease(lease);v2_budget(64 << 20,limit_bytes=LIMIT)
    atomic_json(folder/'setup.json',{'passed':True,'identity':identity,'sessions_sha256':sessions,
        'scope':'one model and one history index; per-request views used sequentially'})
    for name,rows,fields in (
        ('request_latency.csv',trial_rows,list(trial_rows[0])),
        ('token_timing.csv',token_rows,list(token_rows[0]) if token_rows else ['request_id','method','round','decode_step']),
        ('event_timing.csv',event_rows,list(event_rows[0]) if event_rows else ['request_id','method','round','decode_step','layer','stage','elapsed_ms']),
        ('timing_summary.csv',timing_summary,list(timing_summary[0]) if timing_summary else ['method','stage','period','layer','n','mean','p50','p95']),
        ('request_summary.csv',request_summary,list(request_summary[0]) if request_summary else ['method','trials'])):
        check_lease(lease);v2_budget(sum(len(json.dumps(r,ensure_ascii=False))+64 for r in rows)+(1 << 20),limit_bytes=LIMIT)
        _csv(folder/name,rows,fields);outputs[name]=sha_file(folder/name)
    if tuple(methods)==METHODS:
        if mode=='request_run':
            paired={'request_wall':old._paired_request_ci(full,ids,methods),
                'episode_wall':old._paired_request_ci([{**r,'request_wall_ms':r['episode_wall_ms']} for r in full],ids,methods)}
        else:paired={'measured':False,'reason':'Independent diagnostic memory phase; no timing comparison.'}
        atomic_json(folder/'paired_request_ci.json',paired);outputs['paired_request_ci.json']=sha_file(folder/'paired_request_ci.json')
    done={'passed':True,'identity':identity,'mode':mode,'request_ids':ids,'requests':len(ids),
        'methods':list(methods),'rounds':rounds,'trials':len(trials),'winner':winner,'trials_sha256':trials,
        'groups_sha256':groups,'outputs':outputs,'setup_sha256':sha_file(folder/'setup.json'),
        'protocol_sha256':results.PROTOCOL_SHA,'accuracy_config_sha256':ctx['run_config_sha256'],
        'selection_sha256':job['selection_sha256'],'confirmation_summary_sha256':summary_sha,
        'smoke_sha256':smoke_sha,'request_source_sha256':sources,'completed_at':now(),
        'scope':'separate memory audit only' if mode=='request_memory' else
          'serial native request; CPU-ready expert IDs and independently observed constructor-to-text episode',
        'episode_note':'Episode is independently observed at real text-ready endpoint, not sum of two intervals.',
        'memory_note':'Memory audit is separate; CPU temporary peak and OpenBLAS pool are not fully observed.'}
    check_lease(lease);experiment._protocol(job);_sources(job);_confirmation(job)
    old._validate_complete(folder,identity,ids,methods,rounds,done=done)
    atomic_json(folder/'complete.json',done)
    return done


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    try:print(json.dumps(run(read_json(parser.parse_args().job)),ensure_ascii=False))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
