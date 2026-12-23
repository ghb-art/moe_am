"""Causal, independently wall-clocked replay timing of history predictors."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import statistics
import time
import uuid
import shutil

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .history_full_online import CausalPredictor, METHODS
from .history_v2_budget import v2_budget

LIMIT=24<<30
LAYERS=tuple(range(2,27))


def _elapsed(start):return (time.perf_counter_ns()-start)/1e6


def _rss_bytes():
    with open('/proc/self/status',encoding='ascii') as stream:
        for line in stream:
            if line.startswith('VmRSS:'):return int(line.split()[1])*1024
    return None


def _index_bytes(runtime):
    """Count unique backing NumPy arrays of already materialized indices."""
    import numpy as np
    seen=set();total=0
    def visit(value):
        nonlocal total
        if isinstance(value,np.ndarray):
            origin=value
            while isinstance(origin.base,np.ndarray):origin=origin.base
            key=id(origin)
            if key not in seen:seen.add(key);total+=origin.nbytes
        elif isinstance(value,dict):
            for item in value.values():visit(item)
        elif isinstance(value,(tuple,list)):
            for item in value:visit(item)
    for bank in (runtime.old_bank,runtime.full_bank):
        if bank is not None:
            visit(bank.features);visit(getattr(bank,'_candidate_cache',{}));visit(getattr(bank,'_keys',{}))
    visit(runtime._online_cache)
    return total


def _previous_events(source,request_id):
    base=source/'evaluation/gsm8k';entry=None
    with (base/'events_index.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['request_id']==request_id:entry=row;break
    if entry is None:raise ValueError('Missing prior event inventory for '+request_id)
    path=base/entry['file']
    if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()) or sha_file(path)!=entry['sha256']:
        raise ValueError('Previous event file SHA differs')
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        return {(e['decode_step'],e['target_layer']):e for e in map(json.loads,stream)}


def _check_prior(pred,prior,method,stage,step,layer):
    reference=prior[(step,layer)]
    if not reference.get('evaluable'):return None
    expected=reference['stages'][stage][method]
    actual={'candidate':pred['candidate'],'fallback_reason':pred['fallback_reason'],'predicted_experts':pred['ids']}
    wanted={key:expected[key] for key in actual}
    if actual!=wanted:
        return {'step':step,'layer':layer,'stage':stage,'method':method,'actual':actual,'expected':wanted}
    return None


def _full_events(root,request_id):
    base=root/'accuracy'/'requests';suffix='_'+hashlib.sha256(request_id.encode()).hexdigest()[:12]
    folders=[p for p in base.glob('*'+suffix) if p.is_dir()]
    if len(folders)!=1:raise ValueError('Missing full accuracy event receipt')
    receipt=read_json(folders[0]/'complete.json');path=folders[0]/'events.jsonl.gz'
    if receipt.get('passed') is not True or receipt.get('request_id')!=request_id or sha_file(path)!=receipt.get('events_sha256'):
        raise ValueError('Full accuracy event receipt differs')
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        return {(e['decode_step'],e['target_layer']):e for e in map(json.loads,stream)}


def _check_full(pred,prior,stage,step,layer):
    reference=prior[(step,layer)]
    if not reference.get('evaluable'):return None
    wanted=reference['full'][stage]
    actual={'candidate':pred['candidate'],'fallback_reason':pred['fallback_reason'],'predicted_experts':pred['ids']}
    expected={key:wanted[key] for key in actual}
    return None if actual==expected else {'step':step,'layer':layer,'stage':stage,'method':'full','actual':actual,'expected':expected}


def replay_request(runtime,record,*,round_id,kind='main',steps=None,prior=None,prior_full=None):
    """Reveal the trace in model order, never pass the full current trace to matcher."""
    rows=[];tokens=[];difference=[];count=int(record['a'].shape[0]);steps=count if steps is None else min(steps,count)
    runtime.reset()
    for step in range(steps):
        check_lease(runtime.lease_path)
        token_start=time.perf_counter_ns();maintenance=0.;runtime.begin_token(step)
        def reveal(branch,layer):
            nonlocal maintenance
            t=time.perf_counter_ns();runtime.reveal(branch,layer,record[branch][step,layer]);maintenance+=_elapsed(t)
        # Every reveal occurs at the corresponding simulated model boundary.
        if runtime.method=='full':reveal('a',0)
        if runtime.method!='baseline':reveal('ffn',0)
        token_rows=[]
        for layer in LAYERS:
            check_lease(runtime.lease_path)
            if runtime.method!='baseline':reveal('a',layer-1)
            z=record['router_residual'][step,layer-2]
            start=time.perf_counter_ns()
            snap=runtime.snapshot(layer,'first',z);first=runtime.predict(snap);total_first=_elapsed(start)
            if prior is not None and runtime.method!='full':
                diff=_check_prior(first,prior,runtime.method,'first',step,layer)
                if diff:difference.append(diff)
            if prior_full is not None and runtime.method=='full':
                diff=_check_full(first,prior_full,'first',step,layer)
                if diff:difference.append(diff)
            if runtime.method!='baseline':reveal('ffn',layer-1)
            true_m=record['ffn'][step,layer-1]
            start=time.perf_counter_ns()
            snap=runtime.snapshot(layer,'corrected',z,true_m=true_m,preserved=first['internal'])
            corrected=runtime.predict(snap);total_corrected=_elapsed(start)
            if prior is not None and runtime.method!='full':
                diff=_check_prior(corrected,prior,runtime.method,'corrected',step,layer)
                if diff:difference.append(diff)
            if prior_full is not None and runtime.method=='full':
                diff=_check_full(corrected,prior_full,'corrected',step,layer)
                if diff:difference.append(diff)
            for stage,pred,total in [('first',first,total_first),('corrected',corrected,total_corrected)]:
                gpu=pred.get('gpu_profile',{});profile=pred.get('profile',{})
                token_rows.append({'request_id':record['id'],'decode_step':step,'layer':layer,'method':runtime.method,
                    'stage':stage,'round':round_id,'run_kind':kind,'candidate_count':pred['valid_candidates'],
                    'raw_candidate_count':pred['raw_candidates'],'online_cutoff':step-1,
                    'trajectory_branches':pred['branch_count'],'total_ms':total,'predictor_ms':pred['predictor_ns']/1e6,
                    'consumer':'cpu','timing_device':'cpu_wall_cuda_synchronized_by_cpu_result',
                    'fallback_reason':pred['fallback_reason'] or '',
                    'candidate_audit':json.dumps(pred['candidate_audit'],sort_keys=True,separators=(',',':')),
                    'project_gpu_ms':gpu.get('project_gpu_ms',''),'route_gpu_ms':gpu.get('route_gpu_ms',''),
                    'transfer_gpu_ms':gpu.get('transfer_gpu_ms',''),
                    'current_state_transfer_wall_ms':profile.get('current_state_transfer_wall_ms',''),
                    'history_transfer_wall_ms':profile.get('history_transfer_wall_ms',''),
                    'query_projection_wall_ms':profile.get('query_projection_wall_ms',''),
                    'candidate_view_wall_ms':profile.get('candidate_view_wall_ms',''),
                    'select_transfer_route_wall_ms':profile.get('select_transfer_route_wall_ms',''),
                    'component_profile_status':'separate_instrumented_pass' if runtime.profile else 'not_profiled_main_wall'})
        if runtime.method!='baseline':reveal('a',26)
        t=time.perf_counter_ns();runtime.finish_token();append_ms=_elapsed(t)
        total=_elapsed(token_start)
        tokens.append({'request_id':record['id'],'decode_step':step,'method':runtime.method,'round':round_id,
                       'run_kind':kind,'maintenance_ms':maintenance,'history_append_ms':append_ms,'token_wall_ms':total})
        rows.extend(token_rows)
        if difference:break
    return rows,tokens,difference


def _csv(path,rows):
    if not rows:raise ValueError('Empty timing result')
    partial=path.with_name('.'+path.name+'.partial')
    with partial.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        stream.flush();os.fsync(stream.fileno())
    partial.replace(path)


def _quantile(values,q):
    values=sorted(values)
    if not values:return None
    index=(len(values)-1)*q;lo=math.floor(index);hi=math.ceil(index)
    return values[lo]+(values[hi]-values[lo])*(index-lo)


def summarize(rows,tokens):
    result=[]
    for method in METHODS:
        token_walls=[float(t['token_wall_ms']) for t in tokens if t['method']==method and t['run_kind']=='main']
        for stage in ('first','corrected'):
            for layer in [None,*LAYERS]:
                events=[r for r in rows if r['run_kind']=='main' and r['method']==method and r['stage']==stage and (layer is None or r['layer']==layer)]
                values=[float(r['total_ms']) for r in events]
                grouped={}
                for event in events:
                    key=(event['request_id'],event['round'],event['decode_step'])
                    grouped[key]=grouped.get(key,0.)+float(event['total_ms'])
                result.append({'kind':'replay','method':method,'stage':stage,'layer':'all' if layer is None else layer,
                    'n_events':len(values),'mean_ms':statistics.mean(values) if values else None,
                    'p50_ms':_quantile(values,.5),'p95_ms':_quantile(values,.95),
                    'mean_per_token_stage_event_sum_ms':statistics.mean(grouped.values()) if layer is None and grouped else None,
                    'mean_two_stage_token_wall_ms':statistics.mean(token_walls) if layer is None and token_walls else None,
                    'p50_two_stage_token_wall_ms':_quantile(token_walls,.5) if layer is None else None,
                    'p95_two_stage_token_wall_ms':_quantile(token_walls,.95) if layer is None else None})
    return result


def _validation_identity(root):
    return digest({'precheck_sha256':sha_file(root/'precheck.json'),'seed':17,
        'implementation_sha256':sha_file(__file__),
        'online_sha256':sha_file(Path(__file__).with_name('history_full_online.py')),
        'full_sha256':sha_file(Path(__file__).with_name('history_full_accuracy.py')),
        'methods':['baseline','time','space'],'layers':LAYERS})


def validate_online(records,gate,source,root,pre,lease,limit):
    """Require all50 native-token old predictions to replay with live queries."""
    import torch
    implementation=_validation_identity(root)
    base=root/'replay_validation';base.mkdir(parents=True,exist_ok=True);inventory={};total=0
    if (base/'mismatch.json').exists():
        raise RuntimeError('Previous online replay mismatch requires explicit diagnosis')
    for index,record in enumerate(sorted(records,key=lambda x:x['id'])):
        check_lease(lease);rid=record['id'];name=f'{index:04d}_{hashlib.sha256(rid.encode()).hexdigest()[:12]}.json';path=base/'requests'/name
        if path.is_file():
            receipt=read_json(path)
            if (not receipt.get('passed') or receipt.get('identity')!=implementation or receipt.get('request_id')!=rid):
                raise ValueError('Previous online replay validation receipt changed')
        else:
            prior=_previous_events(source,rid);other=[r for r in records if r['id']!=rid];counts={}
            with torch.inference_mode():
                for method in ('baseline','time','space'):
                    check_lease(lease)
                    runtime=CausalPredictor(other,gate,method,record,layers=LAYERS,lease_path=lease)
                    rows,tokens,diff=replay_request(runtime,record,round_id=0,kind='validation',prior=prior)
                    if diff:
                        failure={'passed':False,'identity':implementation,'request_id':rid,'method':method,
                            'count':len(diff),'examples':diff[:20],'reason':'Live query projection differs from previous event'}
                        atomic_json(base/'mismatch.json',failure)
                        raise RuntimeError('Online single-event replay mismatch; comparison is halted')
                    expected=len(record['a'])*len(LAYERS)*2
                    if len(rows)!=expected:raise ValueError('Online validation event count incomplete')
                    counts[method]=len(rows);del runtime
            receipt={'passed':True,'identity':implementation,'request_id':rid,'counts':counts,'completed_at':now()}
            check_lease(lease);v2_budget(1<<20,limit_bytes=limit);atomic_json(path,receipt)
        inventory[name]=sha_file(path);total+=sum(receipt['counts'].values())
        print(json.dumps({'phase':'online_original_validation_request','request_id':rid,'completed':index+1,'total':50}),flush=True)
    result={'passed':True,'identity':implementation,'request_count':len(inventory),'compared_method_stages':total,
        'precheck_sha256':sha_file(root/'precheck.json'),'request_receipt_sha256':inventory,'completed_at':now()}
    check_lease(lease);atomic_json(base/'complete.json',result);return result


def _require_validation(root):
    validation=read_json(root/'replay_validation'/'complete.json')
    if (validation.get('passed') is not True or validation.get('request_count')!=50
            or validation.get('identity')!=_validation_identity(root)
            or validation.get('precheck_sha256')!=sha_file(root/'precheck.json')):
        raise ValueError('All50 original online replay validation is required')
    inventory=validation.get('request_receipt_sha256',{})
    if len(inventory)!=50:raise ValueError('Online validation receipt inventory incomplete')
    for name,sha in inventory.items():
        if Path(name).name!=name or sha_file(root/'replay_validation'/'requests'/name)!=sha:
            raise ValueError('Online validation request receipt changed')
    return validation


def _require_smoke(output,identity):
    smoke=read_json(output/'smoke/complete.json')
    if (smoke.get('passed') is not True or smoke.get('identity')!=identity
            or smoke.get('events_sha256')!=sha_file(output/'smoke/events.csv')
            or smoke.get('tokens_sha256')!=sha_file(output/'smoke/tokens.csv')):
        raise ValueError('Causal timing smoke has not passed with current identity')
    return smoke


def run(job):
    import torch
    from safetensors.torch import load_file
    from .history_capture_v2 import GateBank, checked_trace, load_rows, runtime_precision, verify_official_assets
    from .history_common import MODEL_REVISION
    root=Path(job['output_dir']).resolve();source=Path(job['source_dir']).resolve();lease=job['lease_path']
    limit=job.get('result_limit_bytes',LIMIT)
    if limit!=LIMIT or job.get('seed',17)!=17:raise ValueError('Replay budget or seed differs from approved protocol')
    check_lease(lease);v2_budget(16<<20,limit_bytes=limit)
    pre=read_json(job.get('precheck_path',root/'precheck.json'))
    if (pre.get('passed') is not True or pre.get('source_dir')!=str(source)
            or pre.get('model_revision')!=MODEL_REVISION or pre.get('old_route_mode')!='native'
            or len(pre.get('timing_request_ids',[]))!=5):raise ValueError('Missing verified timing precheck')
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='NVIDIA L20':
        raise ValueError('Replay requires original CUDA device')
    source_collect=read_json(source/'collect/complete.json');audit=read_json(source/'route_replay_audit.json')
    proof=verify_official_assets({'model_key':'deepseek','model_path':job['model_path'],'revision':MODEL_REVISION})
    if (proof!=pre['model_proof'] or proof!=audit['official_asset_verification'] or audit['precision']!=runtime_precision()
            or sha_file(source/'route_replay_audit.json')!=pre['calibration_sha256']):
        raise ValueError('Replay model/calibration/precision identity differs')
    run_started=time.perf_counter();rss_initial=_rss_bytes()
    torch.cuda.reset_peak_memory_stats();gpu_initial=torch.cuda.memory_allocated()
    before=time.perf_counter();records=[]
    rows=[r for r in load_rows(source/'requests.jsonl') if r['dataset']=='gsm8k']
    if len(rows)!=50:raise ValueError('Replay requires exactly50 GSM8K traces')
    for row in rows:
        check_lease(lease);meta=checked_trace(source,row,source_collect['identity'])
        if meta is None:raise ValueError('Missing original GSM8K trace')
        trace=load_file(str(source/meta['trace_path']),device='cpu')
        records.append(dict(row,**trace,prompt_length=meta['prompt_length'],trace_sha256=meta['trace_sha256']))
    load_seconds=time.perf_counter()-before;t=time.perf_counter()
    bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0');gate_load_seconds=time.perf_counter()-t
    original_bytes=sum(v.numel()*v.element_size() for r in records for v in r.values() if isinstance(v,torch.Tensor))
    if job.get('mode','run')=='validate':
        return validate_online(records,bank,source,root,pre,lease,limit)
    if job.get('mode','run') not in ('smoke','run'):raise ValueError('Unknown replay worker mode')
    _require_validation(root)
    byid={r['id']:r for r in records};chosen=pre['timing_request_ids'];all_rows=[];all_tokens=[];setup=[]
    output=root/'replay';output.mkdir(parents=True,exist_ok=True)
    if (output/'old_replay_mismatch.json').exists():
        raise RuntimeError('Previous timing replay mismatch requires explicit diagnosis')
    identity=digest({'precheck':sha_file(job.get('precheck_path',root/'precheck.json')),'seed':17,
        'implementation':sha_file(__file__),'online_broker':sha_file(Path(__file__).with_name('history_full_online.py')),
        'full_matcher':sha_file(Path(__file__).with_name('history_full_accuracy.py')),
        'methods':METHODS,'layers':LAYERS,'rounds':3,'warmup_steps':8,'consumer':'cpu'})
    if job.get('mode')=='smoke':
        rid=chosen[0];record=byid[rid];other=[r for r in records if r['id']!=rid];prior=_previous_events(source,rid)
        smoke_rows=[];smoke_tokens=[]
        with torch.inference_mode():
            for method in METHODS:
                runtime=CausalPredictor(other,bank,method,record,layers=LAYERS,lease_path=lease)
                rows,tokens,diff=replay_request(runtime,record,round_id=0,kind='smoke',steps=8,prior=prior)
                if diff:
                    atomic_json(output/'old_replay_mismatch.json',{'request_id':rid,'count':len(diff),'examples':diff[:20]})
                    raise RuntimeError('Original prediction replay differs in smoke')
                runtime.profile=True
                profile,_,diff=replay_request(runtime,record,round_id=0,kind='profile',steps=8,prior=prior)
                if diff:raise RuntimeError('Original prediction differs in profiling smoke')
                smoke_rows.extend(rows);smoke_rows.extend(profile);smoke_tokens.extend(tokens)
                del runtime
        v2_budget(16<<20,limit_bytes=limit);directory=output/'smoke';directory.mkdir(parents=True,exist_ok=True)
        _csv(directory/'events.csv',smoke_rows);_csv(directory/'tokens.csv',smoke_tokens)
        result={'passed':True,'request_id':rid,'methods':list(METHODS),'steps':8,'profile_gpu_events':True,
                'consumer':'cpu','identity':identity,'events_sha256':sha_file(directory/'events.csv'),
                'tokens_sha256':sha_file(directory/'tokens.csv'),'completed_at':now()}
        check_lease(lease);atomic_json(directory/'complete.json',result);return result
    _require_smoke(output,identity)
    accuracy=read_json(root/'accuracy'/'complete.json')
    if accuracy.get('passed') is not True or accuracy.get('requests')!=50:
        raise ValueError('Full trajectory accuracy must finish before formal timing')
    def read_csv(path):
        with path.open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))
    with torch.inference_mode():
        for request_index,rid in enumerate(chosen):
            final=output/'requests'/f'{request_index:04d}_{hashlib.sha256(rid.encode()).hexdigest()[:12]}'
            if (final/'complete.json').is_file():
                receipt=read_json(final/'complete.json')
                if (not receipt.get('passed') or receipt.get('identity')!=identity or receipt.get('id')!=rid
                        or any(sha_file(final/name)!=sha for name,sha in receipt['output_sha256'].items())):
                    raise ValueError('Committed replay request identity or SHA differs')
                resumed_rows=read_csv(final/'events.csv');resumed_tokens=read_csv(final/'tokens.csv')
                for row in resumed_rows:
                    for name in ('decode_step','layer','round','candidate_count','raw_candidate_count','online_cutoff','trajectory_branches'):row[name]=int(row[name])
                    for name in ('total_ms','predictor_ms'):row[name]=float(row[name])
                for row in resumed_tokens:
                    for name in ('decode_step','round'):row[name]=int(row[name])
                    for name in ('maintenance_ms','history_append_ms','token_wall_ms'):row[name]=float(row[name])
                all_rows.extend(resumed_rows);all_tokens.extend(resumed_tokens);setup.extend(read_json(final/'setup.json'))
                continue
            if final.exists():raise ValueError('Uncommitted final replay request directory')
            final.parent.mkdir(parents=True,exist_ok=True)
            for stale in final.parent.glob('.'+final.name+'.*.partial'):
                if stale.is_dir() and not stale.is_symlink():shutil.rmtree(stale)
            record=byid[rid];other=[r for r in records if r['id']!=rid]
            prior=_previous_events(source,rid);prior_full=_full_events(root,rid)
            predictors={};request_rows=[];request_tokens=[];request_setup=[]
            for method in METHODS:
                check_lease(lease);t=time.perf_counter()
                predictors[method]=CausalPredictor(other,bank,method,record,layers=LAYERS,lease_path=lease)
                request_setup.append({'request_id':rid,'method':method,'offline_index_build_seconds':time.perf_counter()-t,
                    'excluded_offline_request_ids':sorted(r['id'] for r in records if r['id']==rid or r['document_group']==record['document_group']),
                    'online_policy':'only completed decode steps u>=1 and u<=t-1',
                    'offline_index_initial_bytes':_index_bytes(predictors[method])})
            for method in METHODS:
                t=time.perf_counter();_,_,diff=replay_request(predictors[method],record,round_id=-1,
                    kind='warmup',steps=8,prior=prior,prior_full=prior_full)
                next(v for v in request_setup if v['method']==method)['warmup_seconds']=time.perf_counter()-t
                if diff:
                    atomic_json(output/'old_replay_mismatch.json',{'request_id':rid,'count':len(diff),'examples':diff[:20],
                        'reason':'Single-event online query or candidate differs from preserved v2 results; stop comparison.'})
                    raise RuntimeError('Original prediction replay differs; timing stopped for diagnosis')
            # Separate, explicitly instrumented eight-token profiling run; its
            # added CUDA events/synchronization are excluded from wall summaries.
            for method in METHODS:
                runtime=predictors[method];runtime.profile=True
                try:profile_rows,_,diff=replay_request(runtime,record,round_id=-1,kind='profile',steps=8,prior=prior,prior_full=prior_full)
                finally:runtime.profile=False
                if diff:raise RuntimeError('Original prediction differs in profiling replay')
                request_rows.extend(profile_rows)
            for round_id in range(3):
                order=METHODS[round_id:]+METHODS[:round_id]
                for method in order:
                    check_lease(lease);t=time.perf_counter()
                    events,tokens,diff=replay_request(predictors[method],record,round_id=round_id,prior=prior,prior_full=prior_full)
                    if diff:
                        atomic_json(output/'old_replay_mismatch.json',{'request_id':rid,'count':len(diff),'examples':diff[:20],
                            'reason':'Single-event online query or candidate differs from preserved v2 results; stop comparison.'})
                        raise RuntimeError('Original prediction replay differs; timing stopped for diagnosis')
                    request_rows.extend(events);request_tokens.extend(tokens)
                    print(json.dumps({'phase':'replay_timing_completed','request_id':rid,'method':method,
                                      'round':round_id,'events':len(events),'elapsed_seconds':time.perf_counter()-t}),flush=True)
            for method in METHODS:
                next(v for v in request_setup if v['method']==method)['index_and_online_cache_bytes_after_run']=_index_bytes(predictors[method])
            del predictors
            v2_budget(64<<20,limit_bytes=limit);final.parent.mkdir(parents=True,exist_ok=True)
            staging=final.parent/('.'+final.name+'.'+uuid.uuid4().hex+'.partial');staging.mkdir()
            try:
                _csv(staging/'events.csv',request_rows);_csv(staging/'tokens.csv',request_tokens)
                atomic_json(staging/'setup.json',request_setup)
                hashes={name:sha_file(staging/name) for name in ('events.csv','tokens.csv','setup.json')}
                check_lease(lease);v2_budget(16<<20,limit_bytes=limit)
                atomic_json(staging/'complete.json',{'passed':True,'identity':identity,'id':rid,
                    'output_sha256':hashes,'completed_at':now()})
                staging.replace(final)
            finally:
                if staging.exists():shutil.rmtree(staging)
            all_rows.extend(request_rows);all_tokens.extend(request_tokens);setup.extend(request_setup)
            print(json.dumps({'phase':'replay_request_committed','request_id':rid,'index':request_index}),flush=True)
    check_lease(lease);v2_budget(64<<20,limit_bytes=limit)
    write_started=time.perf_counter()
    _csv(output/'timing_events.csv',all_rows);_csv(output/'timing_tokens.csv',all_tokens)
    _csv(output/'timing_summary.csv',summarize(all_rows,all_tokens))
    setup_value={'trace_load_seconds':load_seconds,'gate_load_seconds':gate_load_seconds,
        'original_history_cpu_tensor_bytes':original_bytes,'cpu_rss_initial_bytes':rss_initial,
        'cpu_rss_final_bytes':_rss_bytes(),'cpu_process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'gpu_allocated_initial_bytes':gpu_initial,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'timing_csv_write_seconds':time.perf_counter()-write_started,
        'replay_worker_elapsed_seconds_before_output':time.perf_counter()-run_started,
        'offline_indices':setup,'sample_request_ids':chosen,'rounds':3,
        'warmup_steps':8,'consumer':'cpu','model_revision':MODEL_REVISION,'route_mode':'native',
        'gpu_name':torch.cuda.get_device_name(0),'precision':runtime_precision(),
        'profiling':'Separate eight-token/request/method instrumented pass; CPU components can overlap; GPU event markers may include host submission gaps.',
        'precheck_sha256':sha_file(job.get('precheck_path',root/'precheck.json')),'recorded_at':now()}
    atomic_json(output/'setup_and_memory.json',setup_value)
    outputs=['timing_events.csv','timing_tokens.csv','timing_summary.csv','setup_and_memory.json']
    result={'passed':True,'schema':'history-full-replay-timing-v1','request_count':5,'rounds':3,
        'event_count':len(all_rows),'token_count':len(all_tokens),'mode':'native',
        'identity':identity,'output_sha256':{name:sha_file(output/name) for name in outputs},'completed_at':now()}
    check_lease(lease);v2_budget(limit_bytes=limit);atomic_json(output/'complete.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True,type=Path)
    args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
