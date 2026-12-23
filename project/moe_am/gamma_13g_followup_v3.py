"""Independently contracted profile and report after guarded v3 micro."""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import unittest
from .common import BusinessBusy,atomic_json,now,read_json,sha_file
from .c4_guarded_docker_v1 import run_cpu_container
from .history_prediction import configure
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from .local_single_pipeline import MODEL
from . import gamma_13g_system_v3 as base
ROOT=base.ROOT
EXECUTION=base.EXECUTION
PROJECT=base.PROJECT
TEST_MODULES=('tests.test_gamma_13g_followup_v3','tests.test_gamma_13g_profile_v3','tests.test_gamma_13g_report_v3')
SOURCES=('moe_am/gamma_13g_followup_v3.py','tests/test_gamma_13g_followup_v3.py',
         'moe_am/gamma_13g_profile_v3.py','tests/test_gamma_13g_profile_v3.py',
         'moe_am/gamma_13g_report_v3.py','tests/test_gamma_13g_report_v3.py')

def sources():
    out={}
    for name in SOURCES:
        p=PROJECT/name
        if p.is_symlink() or not p.is_file():raise ValueError('Missing source '+name)
        out[name]=sha_file(p)
    return out

def prerequisites():
    from .gamma_13g_profile_v3 import verify_micro,verify_v2_request
    contract=base._verify_contract();identity=contract['identity']
    return identity,verify_micro(identity),verify_v2_request()

def verify_contract():
    identity,micro,request=prerequisites();data=read_json(ROOT/'receipts/profile_contracts.json')
    if (data.get('passed') is not True or data.get('identity')!=identity or data.get('sources')!=sources()
        or data.get('config_sha256')!=sha_file(ROOT/'system_config.json')
        or data.get('v2_request_audit_sha256')!=request['audit_sha256']
        or data.get('micro_complete_sha256')!=micro['complete_sha256']
        or data.get('micro_controller_receipt_sha256')!=micro['controller_receipt_sha256']
        or data.get('skipped')!=0):raise ValueError('Profile contract or prerequisites changed')
    for name,wanted in data['sources'].items():
        path=ROOT/'profile_source_snapshot'/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=wanted:raise ValueError('Followup source snapshot changed')
    for name in ('test_log','attempt_complete','release'):
        p=Path(data[name])
        if p.is_symlink() or not p.is_file() or sha_file(p)!=data[name+'_sha256']:raise ValueError('Followup contract evidence changed')
    return data

def prepare():
    from .gamma_async_system import _contract_log
    assert_host_io_cap();identity,micro,request=prerequisites()
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=ROOT/'receipts/profile_contracts.json'
        if marker.exists():return verify_contract()
        values=sources()
        for name,wanted in values.items():
            target=ROOT/'profile_source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if target.is_symlink() or sha_file(target)!=wanted:raise ValueError('Snapshot differs')
            else:shutil.copy2(PROJECT/name,target)
            if sha_file(target)!=wanted:raise ValueError('Snapshot copy differs')
        count=unittest.defaultTestLoader.loadTestsFromNames(TEST_MODULES).countTestCases()
        if count<1:raise ValueError('Empty test suite')
        with base.bound_guard_namespace() as guard:
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=128<<20)
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,MODEL)
                while True:
                    base._status('waiting_profile_contracts',identity=identity,lease_path=str(monitor.path));monitor.wait(gpu=False)
                    try:
                        attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m','unittest','-v',*TEST_MODULES],label='gamma-13g-v3-followup-contracts');break
                    except BusinessBusy:monitor.rearm()
                if values!=sources() or (identity,micro,request)!=prerequisites():raise ValueError('Inputs changed during tests')
                log=attempt/'worker.log';result=_contract_log(log.read_text(),count)
                result.update(identity=identity,sources=values,config_sha256=sha_file(ROOT/'system_config.json'),
                  v2_request_audit_sha256=request['audit_sha256'],micro_complete_sha256=micro['complete_sha256'],
                  micro_controller_receipt_sha256=micro['controller_receipt_sha256'],test_log=str(log),test_log_sha256=sha_file(log),
                  attempt_complete=str(attempt/'complete.json'),attempt_complete_sha256=sha_file(attempt/'complete.json'),
                  release=str(attempt/'release.json'),release_sha256=sha_file(attempt/'release.json'),completed_at=now())
                atomic_json(marker,result);base._status('profile_contracts_complete',identity=identity);return result

def run_phase(stage):
    assert_host_io_cap()
    if stage not in ('profile','report'):raise ValueError('Unknown followup stage')
    contract=verify_contract();identity=contract['identity']
    if stage=='report':
        if base.verify_stage('profile',identity) is None or base.controller_receipt('profile',identity) is None:
            raise ValueError('Guarded profile completion required')
    existing=base.verify_stage(stage,identity)
    if existing is not None:
        if base.controller_receipt(stage,identity) is None:raise RuntimeError('Worker completed without guard success; independent audit required')
        return existing
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with base.bound_guard_namespace() as guard:
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,MODEL)
                while True:
                    verify_contract();guard.run_budget(output=ROOT,execution=EXECUTION,additional=128<<20)
                    gpu=stage=='profile';base._status('waiting_'+stage,identity=identity,lease_path=str(monitor.path));monitor.wait(gpu=gpu)
                    job={'stage':stage,'gpu':gpu,'identity':identity,'model_path':str(MODEL),'model_revision':base.REVISION,
                         'lease_path':str(monitor.path),'output_dir':str(ROOT),'execution_dir':str(EXECUTION),
                         'run_config_path':str(ROOT/'system_config.json')}
                    job_path=EXECUTION/'jobs'/(stage+'.json');atomic_json(job_path,job)
                    try:
                        base._status(stage+'_running',identity=identity,lease_path=str(monitor.path))
                        argv=['python','-m','moe_am.gamma_13g_followup_v3','worker','--job',str(job_path)]
                        attempt=(guard.run_gpu_container(monitor,argv,label='gamma-13g-v3-profile') if gpu
                                 else run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=',*argv],label='gamma-13g-v3-report'));break
                    except BusinessBusy:monitor.rearm()
                verify_contract();result=base.verify_stage(stage,identity)
                if result is None:raise ValueError('Worker stage receipt missing')
                atomic_json(ROOT/'receipts'/(stage+'.json'),{'passed':True,'stage':stage,'identity':identity,
                    'stage_sha256':sha_file(ROOT/stage/'complete.json'),'attempt':str(attempt),
                    'attempt_sha256':sha_file(attempt/'complete.json'),'release_sha256':sha_file(attempt/'release.json'),
                    'memory_policy':result.get('memory_policy'),'completed_at':now()})
                base.controller_receipt(stage,identity);base._status(stage+'_complete',identity=identity);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','profile','report','run','status','worker'));p.add_argument('--job')
    args=p.parse_args()
    if args.command=='worker':
        if not args.job:raise ValueError('Missing job')
        job=read_json(args.job);verify_contract()
        if job.get('stage')=='profile':
            from .gamma_13g_profile_v3 import run
        elif job.get('stage')=='report':
            from .gamma_13g_report_v3 import run
        else:raise ValueError('Invalid worker stage')
        value=run(job)
    elif args.command=='prepare':value=prepare()
    elif args.command=='status':value=read_json(ROOT/'status.json') if (ROOT/'status.json').is_file() else {'phase':'not_started'}
    elif args.command=='run':prepare();run_phase('profile');value=run_phase('report')
    else:value=run_phase(args.command)
    print(json.dumps(value,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
