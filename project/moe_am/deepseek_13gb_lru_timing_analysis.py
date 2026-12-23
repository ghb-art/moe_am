"""Audit and summarize completed timing v2 trials without modifying them."""
import argparse
import json
import math
import random
import statistics
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .local_single_pipeline import check_stage,check_worker_receipt,verify
from .cuda_driver_uuid import normalize_uuid
from .deepseek_13gb_lru_timing_v2 import ROOT,STAGE,checked_trial,schedule,trial_key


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
    expected={(rid,r,p) for rid in ids for r in range(3) for p in ('lru','lru_local1')}
    entries={}
    for row in results:
        job=row['job'];key=(job['request_id'],job['round'],job['policy'])
        if key in entries:raise ValueError('Duplicate trial')
        for field in ('request_wall_ns','prefill_ns','decode_ns','decode_forwards'):
            if type(row.get(field)) is not int or row[field]<=0:raise ValueError('Invalid timing metric '+field)
        entries[key]=row
    if set(entries)!=expected or len(memories)!=len(expected):raise ValueError('Full 5×3×2 trial coverage is required')
    policies={}
    for policy in ('lru','lru_local1'):
        values=[entries[(rid,r,policy)]['request_wall_ns']/1e6 for rid in ids for r in range(3)]
        policies[policy]={'trials':len(values),'request_ms_mean':statistics.mean(values),
                          'request_ms_p50':_quantile(values,.5),'request_ms_p95':_quantile(values,.95)}
    paired=[]
    for rid in ids:
        a=statistics.mean(entries[(rid,r,'lru')]['request_wall_ns']/1e6 for r in range(3))
        b=statistics.mean(entries[(rid,r,'lru_local1')]['request_wall_ns']/1e6 for r in range(3))
        paired.append({'request_id':rid,'lru_mean_ms':a,'local1_mean_ms':b,'local_minus_lru_ms':b-a})
    diffs=[x['local_minus_lru_ms'] for x in paired];rng=random.Random(seed)
    bootstrap=[statistics.mean(rng.choice(diffs) for _ in diffs) for _ in range(2000)]
    coverage={'trial_count':len(memories),'minimum_device_samples':min(x['device_sample_count'] for x in memories),
        'minimum_process_samples':min(x['process_sample_count'] for x in memories),
        'max_device_sample_gap_ms':max(x['max_device_sample_gap_ms'] for x in memories),
        'max_process_sample_gap_ms':max(x['max_process_sample_gap_ms'] for x in memories),
        'sampled_device_peak_bytes':max(x['sampled_device_peak_bytes'] for x in memories),
        'sampled_compute_process_sum_peak_bytes':max(x['sampled_compute_process_sum_peak_bytes'] for x in memories),
        'torch_peak_allocated_bytes':max(x['gpu_after']['peak_allocated'] for x in results),
        'torch_peak_reserved_bytes':max(x['gpu_after']['peak_reserved'] for x in results)}
    return {'policies':policies,'paired_requests':paired,'mean_paired_local_minus_lru_ms':statistics.mean(diffs),
        'paired_request_bootstrap_95_ms':[_quantile(bootstrap,.025),_quantile(bootstrap,.975)],
        'bootstrap_scope':'five paired requests, 2000 resamples; repeated runs are not independent requests',
        'memory_coverage':coverage,
        'memory_scope':'peak over sampled complete-trial intervals only; finite NVML sampling is not a hard '
                       'instantaneous process limit; all visible compute-process sums are not automatically '
                       'attributed to this worker; largest gaps include both trial boundaries'}


def run():
    record=read_json(ROOT/'run_config.json');verify(record,ROOT)
    if not check_stage(ROOT,STAGE,record['identity']):raise ValueError('Formal timing stage is incomplete')
    check_worker_receipt(ROOT,STAGE,record['identity'])
    summary=read_json(ROOT/STAGE/'summary.json');setup=read_json(ROOT/STAGE/'setup.json')
    if summary.get('scope_tag')!='formal_full_requests' or summary.get('trial_count')!=30:
        raise ValueError('Expected exactly the complete 30-trial formal stage')
    ids=[]
    for item in setup['schedule']:
        if item['request_id'] not in ids:ids.append(item['request_id'])
    jobs=schedule(ids,['lru','lru_local1'],rounds=3,seed=17)
    if jobs!=setup['schedule']:raise ValueError('Frozen timing order differs')
    expected_uuid=setup['cuda_nvml_device_binding']['cuda_uuid']
    results=[];memory=[]
    for job in jobs:
        folder=ROOT/STAGE/'trials'/trial_key(job)
        result=checked_trial(folder,record['identity'],job)
        if result is None:raise ValueError('A completed trial is missing')
        results.append(result);memory.append(audit_memory(read_json(folder/'memory_samples.json'),job,expected_uuid))
    report=summarize(results,memory,ids);report.update(identity=record['identity'],
        formal_summary_sha256=sha_file(ROOT/STAGE/'summary.json'),per_trial_memory_audits=memory)
    output=ROOT/STAGE/'independent_analysis.json'
    if output.exists() and read_json(output)!=report:raise ValueError('Existing analysis differs')
    atomic_json(output,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('run',));p.parse_args()
    result=run();print(json.dumps({'passed':True,'trials':result['memory_coverage']['trial_count']},ensure_ascii=False))


if __name__=='__main__':main()
