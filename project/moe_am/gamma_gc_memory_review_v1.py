"""Correct non-increase gate: a decrease is allowed, equality is not required.

The earlier conservative reader retained raw values but used equality for
steady memory. Preserve it; this explicitly identified review corrects only
that interpretation and changes no model run or measured statistic.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from .common import atomic_json,check_lease,now,read_json,sha_file
from .gamma_gc_request_v1 import ROOT,EXECUTION,METHODS,VERSIONS,verify,stage_complete

def review(job):
    from .gamma_gc_report_v1 import csv_write
    c=verify(); check_lease(job['lease_path'])
    if job['identity']!=c['identity']: raise ValueError('Review identity differs')
    raw=list(csv.DictReader((ROOT/'acceptance_audit/memory_and_acceptance.csv').open()))
    rows=[]; inputs={str(ROOT/'acceptance_audit/memory_and_acceptance.csv'):sha_file(ROOT/'acceptance_audit/memory_and_acceptance.csv')}
    for r in raw:
        m=r['method']; v=r['version']; seq={}
        for version in ('A',v):
            d=stage_complete('benchmark_'+version+'_'+m)
            p=ROOT/d['attempt']/(version+'_'+m)/'sequence.json'
            seq[version]=read_json(p); inputs[str(p)]=sha_file(p)
        a=seq['A']['memory_after_final_full_gc']; b=seq[v]['memory_after_final_full_gc']
        steady_nonincrease=b['allocated_bytes']<=a['allocated_bytes'] and b['reserved_bytes']<=a['reserved_bytes']
        peaks_nonincrease=all(int(r[k])<=0 for k in ('rss_peak_delta_bytes','gpu_allocated_peak_delta_bytes','gpu_reserved_peak_delta_bytes'))
        rows.append({'method':m,'version':v,'steady_allocated_delta_bytes':b['allocated_bytes']-a['allocated_bytes'],
            'steady_reserved_delta_bytes':b['reserved_bytes']-a['reserved_bytes'],
            'rss_peak_delta_bytes':int(r['rss_peak_delta_bytes']),
            'gpu_allocated_peak_delta_bytes':int(r['gpu_allocated_peak_delta_bytes']),
            'gpu_reserved_peak_delta_bytes':int(r['gpu_reserved_peak_delta_bytes']),
            'observed_nonincrease_passed':steady_nonincrease and peaks_nonincrease,
            'strict_all_memory_peak_certified':False,
            'strict_peak_reason':'sampled RSS lower bound; CUDA Event/driver high-water unmeasured',
            'default_enabled':False})
    out=ROOT/'memory_gate_review';out.mkdir(exist_ok=True)
    csv_write(out/'corrected_gate.csv',rows)
    (out/'README.txt').write_text('纠正说明：此前 acceptance_audit 的 steady_allocated_reserved_equal 要求完全相等，比用户的“不增加”更严格。\n本复核以 <= 判断稳态不增加，保留原表和所有原始数值；C 两个预测组的峰值增加结论不变。\n采样与 driver 峰值限制仍存在，因此 observed_nonincrease_passed 不等于严格总峰值已证明。\n')
    atomic_json(out/'complete.json',{'passed':True,'identity':c['identity'],'source_sha256':sha_file(__file__),
        'corrects':'steady equality is not required for non-increase','inputs':inputs,
        'outputs':{str(p.relative_to(ROOT)):sha_file(p) for p in out.iterdir() if p.is_file() and p.name!='complete.json'},
        'completed_at':now()})
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--job');a=p.parse_args()
    if a.job: result=review(read_json(a.job))
    else:
        from .gamma_gc_request_v1 import guard_namespace
        from .history_prediction import configure
        from .local_single_pipeline import MODEL
        from .c4_guarded_docker_v1 import run_cpu_container
        c=verify()
        with guard_namespace() as guard, guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL);monitor.wait(gpu=False)
            path=EXECUTION/'jobs/memory_review.json';atomic_json(path,{'identity':c['identity'],'lease_path':str(monitor.path)})
            attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m',
                'moe_am.gamma_gc_memory_review_v1','--job',str(path)],label='gamma-gc-memory-review')
            atomic_json(ROOT/'memory_gate_review/guard_receipt.json',{'passed':True,'attempt':str(attempt),
                'complete_sha256':sha_file(attempt/'complete.json'),'release_sha256':sha_file(attempt/'release.json')})
            result={'passed':True}
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
