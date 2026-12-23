"""Guarded post-run lifecycle fixture and CPU-only result interpretation."""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
from .common import atomic_json, check_lease, now, read_json, sha_file
from .gamma_gc_request_v1 import ROOT, EXECUTION, METHODS, VERSIONS, guard_namespace, verify, stage_complete

def run():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .gamma_fullgpu_exit_guard_v3 import installed
    from .c4_guarded_docker_v1 import run_cpu_container
    c=verify()
    for v in VERSIONS:
        for m in METHODS:
            if stage_complete('benchmark_'+v+'_'+m) is None: raise ValueError('Formal comparison incomplete')
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with guard_namespace() as guard, guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL); monitor.wait(gpu=True)
            job={'identity':c['identity'],'lease_path':str(monitor.path)}
            p=EXECUTION/'jobs/pool_contracts.json'; atomic_json(p,job)
            with installed(guard,EXECUTION/'pool_contract_exit.json',lambda:guard.guard.running_allowed(monitor.state)):
                a=guard.run_gpu_container(monitor,['env','-u','OMP_WAIT_POLICY','python3','-m',
                    'moe_am.gamma_gc_pool_contracts_v1','--job',str(p)],label='gamma-gc-pool-contracts')
            if read_json(a/'release.json').get('gpu_release',{}).get('verified') is not True:
                raise RuntimeError('Fixture GPU release unverified')
            atomic_json(ROOT/'validation_addendum/guard_receipt.json',{'passed':True,'attempt':str(a),
                'complete_sha256':sha_file(a/'complete.json'),'release_sha256':sha_file(a/'release.json'),
                'fixture_sha256':sha_file(ROOT/'validation_addendum/pool_contracts.json'),'completed_at':now()})
        with guard_namespace() as guard, guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL); monitor.wait(gpu=False)
            p=EXECUTION/'jobs/additional_report.json'; atomic_json(p,{'identity':c['identity'],'lease_path':str(monitor.path)})
            a=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m',
                'moe_am.gamma_gc_finalize_v1','--cpu-job',str(p)],label='gamma-gc-additional-report')
            atomic_json(ROOT/'acceptance_audit/guard_receipt.json',{'passed':True,'attempt':str(a),
                'complete_sha256':sha_file(a/'complete.json'),'release_sha256':sha_file(a/'release.json'),
                'report_sha256':sha_file(ROOT/'acceptance_audit/complete.json'),'completed_at':now()})
    return {'passed':True,'identity':c['identity']}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--cpu-job'); a=p.parse_args()
    if a.cpu_job:
        job=read_json(a.cpu_job); check_lease(job['lease_path'])
        if verify()['identity']!=job['identity']: raise ValueError('Analysis identity changed')
        from .gamma_gc_adjudicate_v1 import analyze
        result=analyze(); check_lease(job['lease_path'])
    else: result=run()
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
