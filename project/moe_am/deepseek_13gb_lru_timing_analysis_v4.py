"""Audit and summarize completed four-arm timing v4 trials without modifying them."""
import argparse
import json
import math
import random
import statistics
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .local_single_pipeline import check_stage,check_worker_receipt,verify
from .cuda_driver_uuid import normalize_uuid
from .deepseek_13gb_lru_timing_v4 import ROOT,STAGE,POLICIES,checked_trial,schedule,trial_key


def _gap_ms(times,start,end):
    if not times or times!=sorted(times):raise ValueError('Sample times are empty or non-monotonic')
    points=[start,*times,end]
    if any(a>b for a,b in zip(points,points[1:])):
        raise ValueError('Sample interval coverage is invalid')
    return max(b-a for a,b in zip(points,points[1:]))/1e6


def audit_memory(value,job,expected_uuid):
    """Validate each sampled value and report inter-sample/boundary gaps."""
    if value.get('job')!=job:raise ValueError('Memory belongs to another trial')
    start,end=value.get('trial_monotonic_start_ns'),value.get('trial_monotonic_end_ns')
    if type(start) is not int or type(end) is not int or not 0<start<end:
        raise ValueError('Invalid trial memory interval')
    devices=value.get('device_samples');processes=value.get('process_samples')
    if not isinstance(devices,list) or not devices or not isinstance(processes,list) or not processes:
        raise ValueError('Both device and process samples are required')
    device_times=[];process_times=[];device_peak=0;process_peak=0
    for row in devices:
        if not isinstance(row,dict):raise ValueError('Malformed device sample')
        t=row.get('sample_monotonic_ns');used=row.get('used_bytes');total=row.get('total_bytes');free=row.get('free_bytes')
        if (type(t) is not int or type(used) is not int or type(total) is not int or type(free) is not int
                or total<=0 or not 0<=used<=total or not 0<=free<=total or not start<=t<=end
                or normalize_uuid(row.get('uuid'))!=expected_uuid):
            raise ValueError('Invalid NVML device sample')
        if used+(1<<20)>13_000_000_000:raise ValueError('Observed device sample exceeded 13 GB policy')
        device_peak=max(device_peak,used);device_times.append(t)
    for row in processes:
        if not isinstance(row,dict):raise ValueError('Malformed compute process sample')
        t=row.get('sample_monotonic_ns');items=row.get('processes')
        if type(t) is not int or not start<=t<=end or not isinstance(items,list):
            raise ValueError('Invalid NVML compute process sample')
        pids=set();total=0
        for item in items:
            if (not isinstance(item,dict) or type(item.get('pid')) is not int or item['pid']<1
                    or type(item.get('used_bytes')) is not int or item['used_bytes']<0
                    or item['pid'] in pids):raise ValueError('Invalid/duplicate compute process data')
            pids.add(item['pid']);total+=item['used_bytes']
        process_peak=max(process_peak,total);process_times.append(t)
    return {'device_sample_count':len(devices),'process_sample_count':len(processes),
            'sampled_device_peak_bytes':device_peak,'sampled_compute_process_sum_peak_bytes':process_peak,
            'max_device_sample_gap_ms':_gap_ms(device_times,start,end),
            'max_process_sample_gap_ms':_gap_ms(process_times,start,end),
            'interval_ms':(end-start)/1e6}


def _quantile(values,q):
    if not values:raise ValueError('No values')
    ordered=sorted(values);x=(len(ordered)-1)*q;i=int(x);j=min(i+1,len(ordered)-1)
    return ordered[i]+(ordered[j]-ordered[i])*(x-i)


def summarize(results,memories,ids,*,seed=17):
    expected={(rid,r,p) for rid in ids for r in range(4) for p in POLICIES}
    entries={}
    for row in results:
        job=row['job'];key=(job['request_id'],job['round'],job['policy'])
        if key in entries:raise ValueError('Duplicate trial')
        for field in ('request_wall_ns','prefill_ns','decode_ns','decode_forwards'):
            if type(row.get(field)) is not int or row[field]<=0:raise ValueError('Invalid timing metric '+field)
        entries[key]=row
    if set(entries)!=expected or len(memories)!=len(expected):raise ValueError('Full 5×4×4 trial coverage is required')
    policies={}
    for policy in POLICIES:
        group=[entries[(rid,r,policy)] for rid in ids for r in range(4)]
        values=[x['request_wall_ns']/1e6 for x in group]
        decoded=[x['decode_ns']/1e6/x['decode_forwards'] for x in group]
        tokens=[t for x in group for t in x['token_rows']]
        if not tokens or any(len(x['token_rows'])!=x['decode_forwards'] for x in group):
            raise ValueError('Token-level timing coverage differs')
        def token_mean(key):return statistics.mean(t[key]/1e6 for t in tokens)
        def demand_mean(key):return statistics.mean(t['native_expert_demand'][key] for t in tokens)
        policies[policy]={'trials':len(values),'request_ms_mean':statistics.mean(values),
                          'request_ms_p50':_quantile(values,.5),'request_ms_p95':_quantile(values,.95),
                          'prefill_ms_mean':statistics.mean(x['prefill_ns']/1e6 for x in group),
                          'decode_ms_mean':statistics.mean(x['decode_ns']/1e6 for x in group),
                          'ms_per_decode_mean':statistics.mean(decoded),
                          'prediction_cpu_ready_ms_per_token':token_mean('prediction_cpu_ready_sum_ns'),
                          'prefetch_submission_ms_per_token':token_mean('prefetch_submit_sum_ns'),
                          'history_commit_ms_per_token':token_mean('history_commit_ns'),
                          'demand_ready_hits_per_token':demand_mean('demand_ready_hits'),
                          'demand_inflight_hits_per_token':demand_mean('demand_inflight_hits'),
                          'demand_misses_per_token':demand_mean('demand_misses')}
    pairs=(('lru_local1','lru'),('segmented192','lru'),
           ('segmented192_local1','segmented192'),('segmented192_local1','lru_local1'),
           ('segmented192_local1','lru'),('segmented192','lru_local1'))
    contrasts=[]
    for i,(left,right) in enumerate(pairs):
        paired=[]
        for rid in ids:
            a=statistics.mean(entries[(rid,r,left)]['request_wall_ns']/1e6 for r in range(4))
            b=statistics.mean(entries[(rid,r,right)]['request_wall_ns']/1e6 for r in range(4))
            paired.append({'request_id':rid,'left_mean_ms':a,'right_mean_ms':b,'left_minus_right_ms':a-b})
        diffs=[x['left_minus_right_ms'] for x in paired];rng=random.Random(seed+i)
        bootstrap=[statistics.mean(rng.choice(diffs) for _ in diffs) for _ in range(2000)]
        contrasts.append({'left':left,'right':right,'paired_requests':paired,
            'mean_paired_difference_ms':statistics.mean(diffs),
            'paired_request_bootstrap_95_ms':[_quantile(bootstrap,.025),_quantile(bootstrap,.975)]})
    coverage={'trial_count':len(memories),'minimum_device_samples':min(x['device_sample_count'] for x in memories),
        'minimum_process_samples':min(x['process_sample_count'] for x in memories),
        'max_device_sample_gap_ms':max(x['max_device_sample_gap_ms'] for x in memories),
        'max_process_sample_gap_ms':max(x['max_process_sample_gap_ms'] for x in memories),
        'sampled_device_peak_bytes':max(x['sampled_device_peak_bytes'] for x in memories),
        'sampled_compute_process_sum_peak_bytes':max(x['sampled_compute_process_sum_peak_bytes'] for x in memories),
        'torch_peak_allocated_bytes':max(x['gpu_after']['peak_allocated'] for x in results),
        'torch_peak_reserved_bytes':max(x['gpu_after']['peak_reserved'] for x in results)}
    coverage['by_policy']={p:{
        'sampled_device_peak_bytes':max(m['sampled_device_peak_bytes'] for r,m in zip(results,memories) if r['job']['policy']==p),
        'sampled_compute_process_sum_peak_bytes':max(m['sampled_compute_process_sum_peak_bytes'] for r,m in zip(results,memories) if r['job']['policy']==p),
        'torch_peak_allocated_bytes':max(r['gpu_after']['peak_allocated'] for r in results if r['job']['policy']==p),
        'torch_peak_reserved_bytes':max(r['gpu_after']['peak_reserved'] for r in results if r['job']['policy']==p)} for p in POLICIES}
    return {'policies':policies,'contrasts':contrasts,
        'bootstrap_scope':'five paired requests, 2000 resamples; repeated runs are not independent requests',
        'interpretation':'Optimization effects use paired full-request wall-time differences; the five-request '
                         'interval is conditional and descriptive. Ready/inflight are observed cache events '
                         'and do not establish that transfer or prediction latency was entirely hidden.',
        'component_scope':'Prediction, prefetch submission and history commit are instrumented components; '
                          'their sum does not replace the independently measured decode or request wall time.',
        'memory_coverage':coverage,
        'memory_scope':'peak over sampled complete-trial intervals only; finite NVML sampling is not a hard '
                       'instantaneous process limit; all visible compute-process sums are not automatically '
                       'attributed to this worker; largest gaps include both trial boundaries'}


def run():
    record=read_json(ROOT/'run_config.json');verify(record,ROOT)
    if not check_stage(ROOT,STAGE,record['identity']):raise ValueError('Formal timing stage is incomplete')
    check_worker_receipt(ROOT,STAGE,record['identity'])
    summary=read_json(ROOT/STAGE/'summary.json');setup=read_json(ROOT/STAGE/'setup.json')
    if summary.get('scope_tag')!='formal_full_requests' or summary.get('trial_count')!=80:
        raise ValueError('Expected exactly the complete 80-trial four-arm formal stage')
    ids=[]
    for item in setup['schedule']:
        if item['request_id'] not in ids:ids.append(item['request_id'])
    jobs=schedule(ids,list(POLICIES),rounds=4,seed=17)
    if jobs!=setup['schedule']:raise ValueError('Frozen timing order differs')
    expected_uuid=setup['cuda_nvml_device_binding']['cuda_uuid']
    results=[];memory=[]
    for job in jobs:
        folder=ROOT/STAGE/'trials'/trial_key(job)
        result=checked_trial(folder,record['identity'],job)
        if result is None:raise ValueError('A completed trial is missing')
        results.append(result);memory.append(audit_memory(read_json(folder/'memory_samples.json'),job,expected_uuid))
    report=summarize(results,memory,ids);report.update(identity=record['identity'],
        timing_config_sha256=sha_file(ROOT/'run_config.json'),
        frozen_timing_source_sha256=sha_file(ROOT/'source_snapshot/moe_am/deepseek_13gb_lru_timing_v4.py'),
        formal_summary_sha256=sha_file(ROOT/STAGE/'summary.json'),per_trial_memory_audits=memory)
    output=ROOT/STAGE/'independent_analysis.json'
    if output.exists() and read_json(output)!=report:raise ValueError('Existing analysis differs')
    atomic_json(output,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('run',));p.parse_args()
    result=run();print(json.dumps({'passed':True,'trials':result['memory_coverage']['trial_count']},ensure_ascii=False))


if __name__=='__main__':main()
