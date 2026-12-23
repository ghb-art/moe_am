"""Audit and analyze the same-worker three-cache-policy timing experiment.

No services or GPU are started by import; the committed trial receipts are the
only timing source. Actual-Gate demand overlap is not part of this experiment.
"""
import argparse
import hashlib
import json
import random
import re
import statistics
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .local_single_pipeline import check_stage,check_worker_receipt,verify
from .deepseek_13gb_lru_timing_analysis_v4 import audit_memory,_quantile

ROOT=Path('/opt/moe/data/results/deepseek_layer_distance_timing_v3')
STAGE='layer_distance_timing'
POLICIES=('lru_first1','segmented192_first1','distance_first1')
STATS=('demand_hits','demand_inflight_hits','demand_misses','prefetch_started','prefetch_skipped','evictions','transfer_waits')


def _nat(x,name):
    if type(x) is not int or x<0:raise ValueError('Invalid nonnegative integer: '+name)
    return x


def _ids(x):
    if not isinstance(x,(tuple,list)) or len(x)!=6 or any(type(v) is not int or not 0<=v<64 for v in x) or len(set(x))!=6:
        raise ValueError('Invalid native or predicted Top6')
    return tuple(x)


def audit_trial(row,job):
    if (row.get('job')!=job or job.get('policy') not in POLICIES or row.get('tokens_equal_saved') is not True
            or row.get('native_gate_ids_equal_saved') is not True):
        raise ValueError('Trial identity, generated tokens, or native gate verification differs')
    attempt=row.get('attempt_id')
    if not isinstance(attempt,str) or re.fullmatch('[0-9a-f]{32}',attempt) is None:
        raise ValueError('Invalid trial attempt identity')
    steps=row.get('decode_forwards');ids=row.get('generated_token_ids')
    if (type(steps) is not int or steps<1 or not isinstance(ids,list) or len(ids)!=steps+1
            or any(type(x) is not int or x<0 for x in ids) or not isinstance(row.get('generated_text'),str)
            or row.get('stop_reason') not in ('eos','max_new_tokens')):
        raise ValueError('Incomplete generated output or stop reason')
    for name in ('request_wall_ns','prefill_ns','decode_ns'):
        if not _nat(row.get(name),name):raise ValueError('Zero timing: '+name)
    release=row.get('resource_release')
    if not isinstance(release,dict) or release.get('policy')!=job['policy']:
        raise ValueError('Missing trial resource release proof')
    for name in ('allocated_before_bytes','allocated_after_bytes','reserved_before_bytes',
                 'reserved_after_bytes','live_slot_tensors','live_cache_owners','python_gc_collected'):
        _nat(release.get(name),name)
    if (release['live_slot_tensors'] or release['live_cache_owners']
            or release['allocated_after_bytes']>release['allocated_before_bytes']):
        raise ValueError('Trial resources remain live after release')
    _nat(row.get('release_check_ns'),'release_check_ns')
    reference_sha=row.get('old_local_full_events_sha256')
    if (row.get('old_local_full_event_checks')!=steps*25 or not isinstance(reference_sha,str)
            or len(reference_sha)!=64 or any(c not in '0123456789abcdef' for c in reference_sha)):
        raise ValueError('Complete old prediction event verification is missing')
    token_rows=row.get('token_rows');events=row.get('prediction_events')
    if (not isinstance(token_rows,list) or len(token_rows)!=steps
            or [r.get('decode_step') for r in token_rows]!=list(range(steps)) or not isinstance(events,list)):
        raise ValueError('Incomplete token/prediction events')
    expected={(s,l) for s in range(steps) for l in range(2,27)};seen=set();starts=skips=0
    counts={layer:[0]*64 for layer in range(2,27)}
    # Frequency is derived only from native choices of prior completed tokens.
    for step in range(steps):
        rows=[x for x in events if x.get('step')==step]
        pending=[]
        for e in rows:
            layer=e.get('layer');key=(step,layer)
            if key not in expected or key in seen:raise ValueError('Duplicate/invalid prediction coordinate')
            seen.add(key);pred=_ids(e.get('predicted_ids'));native=_ids(e.get('native_ids'))
            if e.get('predicted_overlap')!=len(set(pred)&set(native)):raise ValueError('Incorrect prediction overlap')
            ranked=e.get('ranked_by_past_frequency');want=sorted(pred,key=lambda x:(-counts[layer][x],x))
            if ranked!=want:raise ValueError('Prediction ranking violates causal frequency order')
            present=e.get('already_present_or_inflight');chosen=e.get('chosen_nonresident');actions=e.get('actions')
            if (not isinstance(present,list) or len(set(present))!=len(present) or any(x not in pred for x in present)
                    or not isinstance(chosen,list) or chosen!=[x for x in ranked if x not in present][:1]
                    or not isinstance(actions,list) or len(actions)!=len(chosen)):
                raise ValueError('Invalid resident or predicted prefetch selection')
            for action,expert in zip(actions,chosen):
                if (action.get('expert')!=expert or type(action.get('started')) is not bool
                    or action.get('status') not in ('started_not_proven_complete','skipped')
                    or (action['status']=='started_not_proven_complete')!=action['started']):
                    raise ValueError('Invalid prefetch action')
                starts+=int(action['started']);skips+=int(not action['started'])
            for n in ('prediction_cpu_ready_ns','prefetch_submission_ns'):_nat(e.get(n),n)
            pending.append((layer,native))
        for layer,native in pending:
            for expert in native:counts[layer][expert]+=1
    if seen!=expected or len(events)!=len(expected):raise ValueError('Missing prediction events')
    native=row.get('decode_expert_demand',{})
    for name in STATS:_nat(native.get(name),name)
    if (native['demand_hits']+native['demand_misses']!=steps*26*6
            or native['demand_inflight_hits']>native['demand_hits']
            or native['prefetch_started']!=starts or native['prefetch_skipped']!=skips):
        raise ValueError('Demand or predicted cache accounting differs')
    accounting=row.get('prediction_accounting')
    if not isinstance(accounting,dict) or not isinstance(accounting.get('cache_delta'),dict):
        raise ValueError('Missing independent prediction/transport accounting')
    before=_nat(accounting.get('transport_before'),'transport_before')
    after=_nat(accounting.get('transport_after'),'transport_after')
    if after<before:raise ValueError('Transport counter decreased')
    cache_delta={name:native[name] for name in STATS}
    cache_delta['demand_ready_hits']=native['demand_hits']-native['demand_inflight_hits']
    rebuilt={'prediction_events':len(seen),'action_started':starts,'action_skipped':skips,
        'cache_delta':cache_delta,'transport_before':before,'transport_after':after,
        'transport_started':after-before}
    if after-before!=native['demand_misses']+starts or accounting!=rebuilt:
        raise ValueError('Predicted actions, cache delta or physical transfer accounting differs')
    for t in token_rows:
        demand=t.get('native_expert_demand',{})
        for name in STATS:_nat(demand.get(name),name)
        if demand['demand_hits']+demand['demand_misses']!=26*6:raise ValueError('Incomplete native demand per token')
        for name in ('prediction_cpu_ready_sum_ns','prefetch_submit_sum_ns','history_commit_ns'):_nat(t.get(name),name)
        es=[e for e in events if e['step']==t['decode_step']]
        if (t['prediction_cpu_ready_sum_ns']!=sum(e['prediction_cpu_ready_ns'] for e in es)
                or t['prefetch_submit_sum_ns']!=sum(e['prefetch_submission_ns'] for e in es)):
            raise ValueError('Event and token timing sums differ')
    for name in STATS:
        if sum(t['native_expert_demand'][name] for t in token_rows)!=native[name]:
            raise ValueError('Token and total cache counters differ: '+name)
    return {'events':len(seen),'prefetch_started':starts,'prefetch_skipped':skips}


def summarize(results,memories,ids,*,seed=17):
    if len(ids)!=5 or len(set(ids))!=5 or len(results)!=45 or len(memories)!=45:
        raise ValueError('Expected 5 requests × 3 rounds × 3 policies')
    expected={(rid,r,p) for rid in ids for r in range(3) for p in POLICIES};entries={}
    for row,mem in zip(results,memories):
        job=row['job']
        if mem.get('job')!=job:raise ValueError('Memory audit and trial identity differ')
        key=(job.get('request_id'),job.get('round'),job.get('policy'))
        if key in entries:raise ValueError('Duplicate trial')
        audit_trial(row,job);entries[key]=row
    if set(entries)!=expected:raise ValueError('Incomplete trial coverage')
    for rid in ids:
        ref=entries[(rid,0,POLICIES[0])]
        if len({entries[(rid,r,p)]['attempt_id'] for r in range(3) for p in POLICIES})!=1:
            raise ValueError('All nine paired trials must share one request attempt')
        for r in range(3):
            for p in POLICIES:
                cur=entries[(rid,r,p)]
                if any(cur[x]!=ref[x] for x in ('generated_token_ids','generated_text','stop_reason','decode_forwards')):
                    raise ValueError('Full model output differs across policies or rounds')
    groups={}
    for p in POLICIES:
        group=[entries[(rid,r,p)] for rid in ids for r in range(3)]
        req=[x['request_wall_ns']/1e6 for x in group];tok=[t for x in group for t in x['token_rows']]
        groups[p]={'trials':len(group),'request_ms_mean':statistics.mean(req),'request_ms_p50':_quantile(req,.5),
            'request_ms_p95':_quantile(req,.95),'prefill_ms_mean':statistics.mean(x['prefill_ns']/1e6 for x in group),
            'decode_ms_mean':statistics.mean(x['decode_ns']/1e6 for x in group),
            'ms_per_decode_mean':statistics.mean(x['decode_ns']/1e6/x['decode_forwards'] for x in group),
            'prediction_cpu_ready_ms_per_token':statistics.mean(x['prediction_cpu_ready_sum_ns']/1e6 for x in tok),
            'prefetch_submission_ms_per_token':statistics.mean(x['prefetch_submit_sum_ns']/1e6 for x in tok),
            'history_commit_ms_per_token':statistics.mean(x['history_commit_ns']/1e6 for x in tok),
            'demand_misses':sum(x['decode_expert_demand']['demand_misses'] for x in group),
            'demand_hits':sum(x['decode_expert_demand']['demand_hits'] for x in group),
            'demand_inflight_hits':sum(x['decode_expert_demand']['demand_inflight_hits'] for x in group),
            'predicted_prefetch_started':sum(x['decode_expert_demand']['prefetch_started'] for x in group)}
    contrasts=[]
    for i,(left,right) in enumerate(((POLICIES[2],POLICIES[0]),(POLICIES[2],POLICIES[1]),(POLICIES[1],POLICIES[0]))):
        paired=[]
        for rid in ids:
            rounds=[{'round':r,'request_delta_ms':(entries[(rid,r,left)]['request_wall_ns']-entries[(rid,r,right)]['request_wall_ns'])/1e6,
                     'decode_delta_ms':(entries[(rid,r,left)]['decode_ns']-entries[(rid,r,right)]['decode_ns'])/1e6} for r in range(3)]
            paired.append({'request_id':rid,'rounds':rounds,'request_delta_ms':statistics.mean(x['request_delta_ms'] for x in rounds),
                           'decode_delta_ms':statistics.mean(x['decode_delta_ms'] for x in rounds)})
        d=[x['request_delta_ms'] for x in paired];rng=random.Random(seed+i)
        boot=[statistics.mean(rng.choice(d) for _ in d) for _ in range(2000)]
        contrasts.append({'left':left,'right':right,'paired_requests':paired,'mean_request_delta_ms':statistics.mean(d),
                          'paired_request_bootstrap_95_ms':[_quantile(boot,.025),_quantile(boot,.975)]})
    memory={'trial_count':45,'minimum_device_samples':min(x['device_sample_count'] for x in memories),
        'minimum_process_samples':min(x['process_sample_count'] for x in memories),
        'max_device_sample_gap_ms':max(x['max_device_sample_gap_ms'] for x in memories),
        'max_process_sample_gap_ms':max(x['max_process_sample_gap_ms'] for x in memories),
        'sampled_device_peak_bytes':max(x['sampled_device_peak_bytes'] for x in memories),
        'sampled_compute_process_sum_peak_bytes':max(x['sampled_compute_process_sum_peak_bytes'] for x in memories),
        'torch_peak_allocated_bytes':max(x['gpu_after']['peak_allocated'] for x in results),
        'torch_peak_reserved_bytes':max(x['gpu_after']['peak_reserved'] for x in results)}
    memory['by_policy']={p:{'sampled_device_peak_bytes':max(m['sampled_device_peak_bytes'] for x,m in zip(results,memories) if x['job']['policy']==p),
        'sampled_compute_process_sum_peak_bytes':max(m['sampled_compute_process_sum_peak_bytes'] for x,m in zip(results,memories) if x['job']['policy']==p),
        'torch_peak_allocated_bytes':max(x['gpu_after']['peak_allocated'] for x in results if x['job']['policy']==p),
        'torch_peak_reserved_bytes':max(x['gpu_after']['peak_reserved'] for x in results if x['job']['policy']==p)} for p in POLICIES}
    return {'policies':groups,'contrasts':contrasts,'memory_coverage':memory,
        'bootstrap_scope':'Five paired requests, each averaged over three rounds; 2000 resamples are conditional and descriptive.',
        'interpretation':'Full-request differences are paired within the same request and worker attempt; different requests may use different attempts. No actual-Gate demand overlap was enabled; do not pool old experiments.',
        'memory_scope':'NVML samples are discrete, not a hard instantaneous limit; visible compute process sums are not automatically attributed to this worker.',
        'timing_scope':'Prediction, prefetch submission and history maintenance are components; their sum is not request or decode wall time.'}


def read_request_group(root,stage,identity,rid,jobs,group_ref,trial_key,checked_trial):
    """Validate the atomic nine-trial request group and all receipt/file SHAs."""
    root=Path(root);stage_root=root/stage
    marker=stage_root/'requests'/(hashlib.sha256(rid.encode()).hexdigest()[:24]+'.json')
    if (not isinstance(group_ref,dict) or group_ref.get('request_id')!=rid
            or group_ref.get('receipt')!=str(marker.relative_to(root)) or marker.is_symlink() or not marker.is_file()
            or group_ref.get('receipt_sha256')!=sha_file(marker)):
        raise ValueError('Missing or mismatched request group receipt')
    group=read_json(marker);attempt=group.get('attempt_id')
    if (group.get('passed') is not True or group.get('identity')!=identity or group.get('request_id')!=rid
            or group_ref.get('attempt_id')!=attempt or not isinstance(attempt,str)
            or re.fullmatch('[0-9a-f]{32}',attempt) is None):
        raise ValueError('Invalid request attempt identity')
    entries=group.get('trials')
    if not isinstance(entries,list) or len(entries)!=9 or len(jobs)!=9:
        raise ValueError('Request group must commit all nine trials')
    by_job={}
    for item in entries:
        job=item.get('job') if isinstance(item,dict) else None
        if not isinstance(job,dict):raise ValueError('Invalid group trial job')
        key=trial_key(job)
        if key in by_job:raise ValueError('Duplicate trial in request group')
        by_job[key]=item
    output=[]
    for job in jobs:
        key=trial_key(job);item=by_job.get(key);folder=stage_root/'attempts'/attempt/'trials'/key
        receipt=folder/'complete.json';data=folder/'trial.json';memory=folder/'memory_samples.json'
        if (item is None or item.get('job')!=job or item.get('receipt')!=str(receipt.relative_to(root))
                or any(path.is_symlink() for path in (stage_root/'requests',stage_root/'attempts',
                    stage_root/'attempts'/attempt,stage_root/'attempts'/attempt/'trials',folder,receipt,data,memory))
                or not receipt.is_file() or item.get('receipt_sha256')!=sha_file(receipt)):
            raise ValueError('Trial group path or receipt SHA differs')
        receipt_data=read_json(receipt);memory_data=read_json(memory)
        if receipt_data.get('attempt_id')!=attempt or memory_data.get('attempt_id')!=attempt:
            raise ValueError('Trial receipt or memory belongs to another attempt')
        row=checked_trial(folder,identity,job,attempt_id=attempt)
        if row is None or row.get('attempt_id')!=attempt:
            raise ValueError('Trial payload belongs to another attempt')
        output.append((job,row,memory_data,item))
    return group,output


def verify_safe_index(record,root,project=Path('/opt/moe/project')):
    """Require the declared safe index to be the verified current and snapshotted source."""
    name='moe_am/safe_local_index.py';root=Path(root);project=Path(project)
    sources=record.get('sources');config=record.get('config')
    if (not isinstance(sources,dict) or not isinstance(config,dict)
            or not isinstance(config.get('sources'),list) or name not in config['sources']):
        raise ValueError('Safe index source is absent from the frozen configuration')
    expected=sources.get(name)
    if not isinstance(expected,str) or re.fullmatch('[0-9a-f]{64}',expected) is None:
        raise ValueError('Safe index frozen SHA is missing or invalid')
    current=project/name;snapshot=root/'source_snapshot'/name
    if any(p.is_symlink() or not p.is_file() or sha_file(p)!=expected for p in (current,snapshot)):
        raise ValueError('Safe index current or snapshotted source SHA differs')
    return expected


def run():
    from .deepseek_layer_distance_timing_v3 import SOURCE,checked_trial,schedule,trial_key
    record=read_json(ROOT/'run_config.json');verify(record,ROOT)
    safe_index_sha=verify_safe_index(record,ROOT)
    if not check_stage(ROOT,STAGE,record['identity']):raise ValueError('Formal stage incomplete')
    check_worker_receipt(ROOT,STAGE,record['identity'])
    summary=read_json(ROOT/STAGE/'summary.json');setup=read_json(ROOT/STAGE/'setup.json')
    if summary.get('scope_tag')!='formal_full_requests' or summary.get('trial_count')!=45:
        raise ValueError('Expected 45 formal trials')
    ids=[]
    for job in setup['schedule']:
        if job['request_id'] not in ids:ids.append(job['request_id'])
    jobs=schedule(ids,list(POLICIES),rounds=3,seed=17)
    if jobs!=setup['schedule']:raise ValueError('Frozen schedule differs')
    base=SOURCE/'evaluation';overall=base/'complete.json';inputs=record.get('inputs',{})
    def check_bound(path):
        if path.is_symlink() or not path.is_file() or inputs.get(str(path))!=sha_file(path):
            raise ValueError('Prior prediction file is not bound to frozen run: '+str(path))
    check_bound(overall);complete=read_json(overall)
    if complete.get('passed') is not True:raise ValueError('Prior full event receipt is incomplete')
    references={}
    for rid in ids:
        folder=base/'local_first'/'requests'/hashlib.sha256(rid.encode()).hexdigest()[:24]
        marker=folder/'complete.json';events=folder/'events.jsonl.gz'
        check_bound(marker);check_bound(events);receipt=read_json(marker)
        if (complete.get('request_receipts',{}).get(str(marker.relative_to(base)))!=sha_file(marker)
                or receipt.get('passed') is not True or receipt.get('request_id')!=rid
                or receipt.get('method')!='local_first' or receipt.get('events_sha256')!=sha_file(events)):
            raise ValueError('Prior per-request prediction reference differs')
        references[rid]=receipt['events_sha256']
    uuid=setup['cuda_nvml_device_binding']['cuda_uuid'];rows=[];memory=[]
    groups=summary.get('request_groups');summary_trials=summary.get('trials')
    if not isinstance(groups,list) or len(groups)!=5 or not isinstance(summary_trials,list) or len(summary_trials)!=45:
        raise ValueError('Incomplete request groups or summary trial inventory')
    by_request={x.get('request_id'):x for x in groups if isinstance(x,dict)}
    if len(by_request)!=5 or set(by_request)!=set(ids):raise ValueError('Duplicate or unknown request group')
    group_items=[];group_attempts={}
    for rid in ids:
        group,outputs=read_request_group(ROOT,STAGE,record['identity'],rid,
            [job for job in jobs if job['request_id']==rid],by_request[rid],trial_key,checked_trial)
        group_attempts[rid]=group['attempt_id']
        for job,row,samples,item in outputs:
            if row.get('old_local_full_events_sha256')!=references[rid]:
                raise ValueError('Trial does not use its frozen prior prediction events')
            rows.append(row);memory.append({'job':job,**audit_memory(samples,job,uuid)});group_items.append(item)
    def canonical(items):return sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in items)
    if canonical(group_items)!=canonical(summary_trials):raise ValueError('Summary trial inventory differs from committed request groups')
    report=summarize(rows,memory,ids);report.update(identity=record['identity'],
        timing_config_sha256=sha_file(ROOT/'run_config.json'),formal_summary_sha256=sha_file(ROOT/STAGE/'summary.json'),
        frozen_timing_source_sha256=sha_file(ROOT/'source_snapshot/moe_am/deepseek_layer_distance_timing_v3.py'),
        request_attempt_ids=group_attempts,safe_index_sha256=safe_index_sha,
        per_trial_memory_audits=memory)
    out=ROOT/STAGE/'independent_analysis.json'
    if out.exists() and read_json(out)!=report:raise ValueError('Existing analysis differs')
    atomic_json(out,report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('run',));p.parse_args()
    report=run();print(json.dumps({'passed':True,'trials':report['memory_coverage']['trial_count']}))

if __name__=='__main__':main()
