"""Independently audit and summarize the same-worker paired overlap trial."""
import argparse
import json
import random
import statistics

from .common import atomic_json, read_json, sha_file
from .local_single_pipeline import check_stage, check_worker_receipt, verify
from .deepseek_13gb_lru_timing_analysis_v4 import audit_memory, _quantile
from .deepseek_13gb_demand_overlap_smoke import validate_policy_counts
from .deepseek_13gb_demand_overlap_timing import ROOT, STAGE, POLICIES, STATS, checked_trial, schedule, trial_key

OFF='segmented_local1_off'
ON='segmented_local1_on'


def audit_trial(row, job):
    if row.get('job')!=job or row.get('tokens_equal_saved') is not True:
        raise ValueError('Trial job or original Token verification differs')
    steps=row.get('decode_forwards'); tokens=row.get('generated_token_ids')
    if (type(steps) is not int or steps<1 or not isinstance(tokens,list) or len(tokens)!=steps+1
            or any(type(x) is not int or x<0 for x in tokens)
            or not isinstance(row.get('generated_text'),str)
            or row.get('stop_reason') not in ('eos','max_new_tokens')):
        raise ValueError('Incomplete generated output or stopping reason')
    for name in ('request_wall_ns','prefill_ns','decode_ns'):
        if type(row.get(name)) is not int or row[name]<=0:raise ValueError('Invalid timing: '+name)
    token_rows=row.get('token_rows');predicted=row.get('prediction_events');overlap=row.get('overlap_events')
    if (not isinstance(token_rows,list) or len(token_rows)!=steps or
            [x.get('decode_step') for x in token_rows]!=list(range(steps)) or
            not isinstance(predicted,list) or not isinstance(overlap,list)):
        raise ValueError('Per-token output coverage differs')
    seen=set();starts=skips=0
    for event in predicted:
        coord=(event.get('step'),event.get('layer'));actions=event.get('actions')
        if (coord in seen or type(coord[0]) is not int or not 0<=coord[0]<steps
                or type(coord[1]) is not int or not 2<=coord[1]<=26
                or not isinstance(actions,list) or len(actions)>1):
            raise ValueError('Invalid LocalFirst event coverage')
        for action in actions:
            if (not isinstance(action,dict) or type(action.get('expert')) is not int
                    or not 0<=action['expert']<64 or type(action.get('started')) is not bool
                    or action.get('status') not in ('started_not_proven_complete','skipped')
                    or (action['status']=='started_not_proven_complete')!=action['started']):
                raise ValueError('Invalid predicted prefetch action')
            starts+=int(action['started']);skips+=int(not action['started'])
        seen.add(coord)
    if seen!={(step,layer) for step in range(steps) for layer in range(2,27)}:
        raise ValueError('Missing LocalFirst prediction')
    for token in token_rows:
        demand=token.get('native_expert_demand',{})
        if (type(demand.get('demand_hits')) is not int or type(demand.get('demand_misses')) is not int
                or demand['demand_hits']+demand['demand_misses']!=26*6):
            raise ValueError('Native demand coverage differs')
    native=row.get('decode_expert_demand',{})
    if any(type(native.get(k)) is not int or native[k]<0 for k in STATS):
        raise ValueError('Missing logical native demand counters')
    if native['demand_hits']+native['demand_misses']!=steps*26*6:
        raise ValueError('Logical demand totals differ')
    if native['prefetch_started']!=starts or native['prefetch_skipped']!=skips:
        raise ValueError('Predicted prefetch actions do not match cache counters')
    if job['policy']==ON:
        saved=row.get('overlap_accounting',{})
        transport=saved.get('transport_started')
        reconstructed=validate_policy_counts(1,overlap,predicted,{k:0 for k in STATS},native,0,transport,steps=steps)
        if reconstructed!=saved:
            raise ValueError('Early actual miss / transport accounting does not reproduce')
        return reconstructed['actual_demand_lookahead']
    if job['policy']!=OFF or overlap or row.get('overlap_accounting',{}).get('actual_demand_lookahead') is not None:
        raise ValueError('Unexpected overlap data in off arm')
    return None


def summarize(results, memories, ids, *, seed=17):
    expected={(rid,r,p) for rid in ids for r in range(4) for p in POLICIES}
    entries={}
    if len(ids)!=5 or len(set(ids))!=5 or len(memories)!=40:
        raise ValueError('Expected five requests and 40 memory audits')
    for row in results:
        job=row['job']; key=(job['request_id'],job['round'],job['policy'])
        if key in entries:raise ValueError('Duplicate trial')
        audit_trial(row,job);entries[key]=row
    if set(entries)!=expected:raise ValueError('Expected 5 requests × 4 rounds × 2 arms')
    result={}
    for policy in (OFF,ON):
        group=[entries[(rid,r,policy)] for rid in ids for r in range(4)]
        request=[x['request_wall_ns']/1e6 for x in group]
        result[policy]={'trials':20,'request_ms_mean':statistics.mean(request),
            'request_ms_p50':_quantile(request,.5),'request_ms_p95':_quantile(request,.95),
            'prefill_ms_mean':statistics.mean(x['prefill_ns']/1e6 for x in group),
            'decode_ms_mean':statistics.mean(x['decode_ns']/1e6 for x in group),
            'ms_per_decode_mean':statistics.mean(x['decode_ns']/1e6/x['decode_forwards'] for x in group),
            'demand_hits':sum(x['decode_expert_demand']['demand_hits'] for x in group),
            'demand_misses':sum(x['decode_expert_demand']['demand_misses'] for x in group),
            'demand_inflight_hits':sum(x['decode_expert_demand']['demand_inflight_hits'] for x in group),
            'predicted_prefetch_started':sum(x['decode_expert_demand']['prefetch_started'] for x in group)}
        if policy==ON:
            names=group[0]['overlap_accounting']['actual_demand_lookahead'].keys()
            result[policy]['actual_demand_overlap_totals']={k:sum(x['overlap_accounting']['actual_demand_lookahead'][k]
                                                                  for x in group) for k in names}
    per_request=[]
    for rid in ids:
        pairs=[]
        for r in range(4):
            off=entries[(rid,r,OFF)];on=entries[(rid,r,ON)]
            if (off['generated_token_ids']!=on['generated_token_ids'] or off['generated_text']!=on['generated_text']
                    or off['stop_reason']!=on['stop_reason'] or off['decode_forwards']!=on['decode_forwards']):
                raise ValueError('Paired real model outputs differ')
            pairs.append({'round':r,'request_delta_ms':(on['request_wall_ns']-off['request_wall_ns'])/1e6,
                          'decode_delta_ms':(on['decode_ns']-off['decode_ns'])/1e6})
        per_request.append({'request_id':rid,'rounds':pairs,
            'mean_request_delta_ms':statistics.mean(x['request_delta_ms'] for x in pairs),
            'mean_decode_delta_ms':statistics.mean(x['decode_delta_ms'] for x in pairs)})
    delta=[x['mean_request_delta_ms'] for x in per_request];rng=random.Random(seed)
    boot=[statistics.mean(rng.choice(delta) for _ in delta) for _ in range(2000)]
    return {'policies':result,'paired_requests':per_request,
        'request_on_minus_off_ms':statistics.mean(delta),
        'paired_request_bootstrap_95_ms':[_quantile(boot,.025),_quantile(boot,.975)],
        'bootstrap_scope':'5 distinct paired requests, 4 repeats per request; conditional descriptive interval',
        'interpretation':'Only same-worker overlap on minus off is compared; prior four-arm timings are not pooled. '
                         'Request wall time is the primary outcome. Ready or inflight is not proof of hidden transfer.',
        'memory_coverage':{'trial_count':40,'minimum_device_samples':min(x['device_sample_count'] for x in memories),
            'minimum_process_samples':min(x['process_sample_count'] for x in memories),
            'max_device_sample_gap_ms':max(x['max_device_sample_gap_ms'] for x in memories),
            'max_process_sample_gap_ms':max(x['max_process_sample_gap_ms'] for x in memories),
            'sampled_device_peak_bytes':max(x['sampled_device_peak_bytes'] for x in memories),
            'sampled_compute_process_sum_peak_bytes':max(x['sampled_compute_process_sum_peak_bytes'] for x in memories),
            'torch_peak_allocated_bytes':max(x['gpu_after']['peak_allocated'] for x in results),
            'torch_peak_reserved_bytes':max(x['gpu_after']['peak_reserved'] for x in results)},
        'memory_scope':'NVML finite sampling is not a hard instantaneous process cap; visible compute process sums '
                       'are not automatically attributed to this worker; gaps include trial boundaries'}


def run():
    record=read_json(ROOT/'run_config.json');verify(record,ROOT)
    if not check_stage(ROOT,STAGE,record['identity']):raise ValueError('Paired formal stage incomplete')
    check_worker_receipt(ROOT,STAGE,record['identity'])
    summary=read_json(ROOT/STAGE/'summary.json');setup=read_json(ROOT/STAGE/'setup.json')
    if summary.get('scope_tag')!='formal_full_requests' or summary.get('trial_count')!=40:
        raise ValueError('Expected exactly 40 paired formal trials')
    ids=[]
    for job in setup['schedule']:
        if job['request_id'] not in ids:ids.append(job['request_id'])
    jobs=schedule(ids,list(POLICIES),rounds=4,seed=17)
    if jobs!=setup['schedule']:raise ValueError('Frozen timing schedule differs')
    uuid=setup['cuda_nvml_device_binding']['cuda_uuid'];results=[];memory=[]
    for job in jobs:
        folder=ROOT/STAGE/'trials'/trial_key(job)
        result=checked_trial(folder,record['identity'],job)
        if result is None:raise ValueError('Completed trial missing')
        results.append(result);memory.append(audit_memory(read_json(folder/'memory_samples.json'),job,uuid))
    report=summarize(results,memory,ids);report.update(identity=record['identity'],
        timing_config_sha256=sha_file(ROOT/'run_config.json'),formal_summary_sha256=sha_file(ROOT/STAGE/'summary.json'),
        frozen_timing_source_sha256=sha_file(ROOT/'source_snapshot/moe_am/deepseek_13gb_demand_overlap_timing.py'),
        per_trial_memory_audits=[{'job':job,**audit} for job,audit in zip(jobs,memory)])
    out=ROOT/STAGE/'independent_analysis.json'
    if out.exists() and read_json(out)!=report:raise ValueError('Existing paired analysis differs')
    atomic_json(out,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('run',));p.parse_args()
    result=run();print(json.dumps({'passed':True,'trials':result['memory_coverage']['trial_count']}))


if __name__=='__main__':main()
