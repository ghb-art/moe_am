"""Guarded CPU-only GC analysis after successful full-GPU capture/release."""
from __future__ import annotations
import argparse
import fcntl
import io
import json
from pathlib import Path
import shutil
import unittest

from .common import atomic_json,check_lease,digest,now,read_json,sha_file
from .c4_guarded_docker_v1 import run_cpu_container
from .history_prediction import configure
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from . import gamma_fullgpu_tail_controller_v1 as parent

ROOT,EXECUTION,PROJECT=parent.ROOT,parent.EXECUTION,parent.PROJECT
SOURCES=('moe_am/gamma_fullgpu_tail_analysis_v1.py','moe_am/gamma_fullgpu_tail_analysis_control_v1.py',
         'tests/test_gamma_fullgpu_tail_analysis_v1.py')
COUNT=8
CONTRACT=ROOT/'analysis_contract_v1.json'
RECEIPT=ROOT/'receipts/analysis_v1.json'


def prior_proof():
    contract=parent.verify_contract()
    paths=[ROOT/'system_config.json',ROOT/'receipts/contracts.json']
    for stage in ('smoke','reproduce'):
        if parent.verify_stage(stage,contract['identity']) is None or parent.verify_controller(stage,contract['identity']) is None:
            raise ValueError('Full-GPU smoke/reproduction outer guard success is required')
        paths.extend((ROOT/stage/'complete.json',ROOT/'receipts'/(stage+'.json')))
    thread=EXECUTION/'thread_identity_reproduce.json'
    if thread.exists():paths.append(thread)
    return {'identity':contract['identity'],'files':{str(p):sha_file(p) for p in paths}}


def source_proof():
    values={}
    for name in SOURCES:
        path=PROJECT/name
        if path.is_symlink() or not path.is_file():raise ValueError('Unsafe analysis source')
        values[name]=sha_file(path)
    return values


def verify_contract():
    value=read_json(CONTRACT)
    if (value.get('prior')!=prior_proof() or value.get('sources')!=source_proof()
            or value.get('test_count')!=COUNT or value.get('gpu') is not False):
        raise ValueError('Full-GPU CPU analysis contract changed')
    if digest({k:v for k,v in value.items() if k!='identity'})!=value['identity']:
        raise ValueError('Analysis contract identity changed')
    for name,wanted in value['sources'].items():
        path=ROOT/'analysis_source_v1'/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=wanted:
            raise ValueError('Analysis snapshot changed')
    return value


def prepare():
    if CONTRACT.exists():return verify_contract()
    values,prior=source_proof(),prior_proof()
    for name,wanted in values.items():
        path=ROOT/'analysis_source_v1'/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            if path.is_symlink() or sha_file(path)!=wanted:raise ValueError('Analysis source already differs')
        else:shutil.copy2(PROJECT/name,path)
        if sha_file(path)!=wanted:raise ValueError('Analysis copy differs')
    value={'schema':'fullgpu-tail-cpu-analysis-v1','gpu':False,'prior':prior,'sources':values,
        'test_count':COUNT,'test_module':'tests.test_gamma_fullgpu_tail_analysis_v1',
        'output':str(ROOT/'analysis_v1'),'resource_policy':'2 CPU,4 GiB,60s idle,no GPU,original dual disk128/32MiB caps'}
    value['identity']=digest(value);atomic_json(CONTRACT,value)
    return verify_contract()


def stage_outputs():
    marker=ROOT/'analysis_v1/complete.json'
    if not marker.exists():return None
    result=read_json(marker)
    if (result.get('passed') is not True or result.get('trials')!=75 or result.get('events')!=96_000
            or result.get('same_method_semantics_equal') is not True):
        raise ValueError('Full-GPU tail analysis is incomplete')
    for name,wanted in result['outputs'].items():
        path=ROOT/'analysis_v1'/name
        if Path(name).name!=name or path.is_symlink() or not path.is_file() or sha_file(path)!=wanted:
            raise ValueError('Analysis output SHA changed')
    return result


def verify_job(job,contract):
    if (not isinstance(job,dict) or set(job)!={'gpu','identity','lease_path'}
            or job.get('gpu') is not False or job.get('identity')!=contract['identity']):
        raise ValueError('Expected bound CPU-only full-GPU analysis job')
    lease=Path(job['lease_path'])
    if (not lease.is_absolute() or lease.is_symlink() or not lease.is_file()
            or lease.resolve().parent!=(EXECUTION/'guard/leases').resolve()):
        raise ValueError('Analysis lease differs')
    return lease


def worker(job):
    from .gamma_async_system import _contract_log
    from .gamma_fullgpu_tail_analysis_v1 import run as analyze
    contract=verify_contract();lease=verify_job(job,contract);check_lease(lease)
    suite=unittest.defaultTestLoader.loadTestsFromName(contract['test_module'])
    if suite.countTestCases()!=COUNT:raise ValueError('Analysis test count changed')
    capture=io.StringIO();result=unittest.TextTestRunner(stream=capture,verbosity=2).run(suite)
    log=capture.getvalue();print(log,flush=True);tests=_contract_log(log,COUNT)
    if not result.wasSuccessful() or result.skipped:raise ValueError('Analysis focused tests failed')
    atomic_json(ROOT/'analysis_tests_v1.json',{'passed':True,'tests':tests,'log':log,
        'contract_sha256':sha_file(CONTRACT),'completed_at':now()})
    check_lease(lease);value=analyze();check_lease(lease)
    if stage_outputs()!=value:raise ValueError('Saved analysis marker differs')
    atomic_json(ROOT/'analysis_worker_v1.json',{'passed':True,'identity':contract['identity'],
        'analysis_complete_sha256':sha_file(ROOT/'analysis_v1/complete.json'),
        'tests_sha256':sha_file(ROOT/'analysis_tests_v1.json'),'completed_at':now()})
    return value


def run():
    limits=assert_host_io_cap()
    with (EXECUTION/'analysis_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract=prepare()
        if (ROOT/'analysis_v1').exists():raise RuntimeError('Existing analysis cannot be overwritten')
        with parent.bound_guard_namespace() as guard:
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=64<<20)
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,parent.MODEL)
                atomic_json(ROOT/'analysis_status_v1.json',{'phase':'waiting_cpu_analysis','at':now()})
                monitor.wait(gpu=False)
                job={'gpu':False,'identity':contract['identity'],'lease_path':str(monitor.path)}
                path=EXECUTION/'jobs/analysis_v1.json';atomic_json(path,job)
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m',
                    'moe_am.gamma_fullgpu_tail_analysis_control_v1','worker','--job',str(path)],label='fullgpu-tail-analysis-v1')
                verify_contract();analysis=stage_outputs()
                complete,release=read_json(attempt/'complete.json'),read_json(attempt/'release.json')
                if (analysis is None or complete.get('passed') is not True or complete.get('GPU') is not False
                        or release.get('released') is not True):raise ValueError('CPU guard or analysis failed')
                receipt={'passed':True,'stage':'analysis_v1','gpu':False,'identity':contract['identity'],
                    'contract_sha256':sha_file(CONTRACT),'sources':contract['sources'],
                    'analysis_complete_sha256':sha_file(ROOT/'analysis_v1/complete.json'),
                    'worker_sha256':sha_file(ROOT/'analysis_worker_v1.json'),'tests_sha256':sha_file(ROOT/'analysis_tests_v1.json'),
                    'attempt':str(attempt),'attempt_sha256':sha_file(attempt/'complete.json'),
                    'release_sha256':sha_file(attempt/'release.json'),'host_io_limits':limits,'completed_at':now()}
                atomic_json(RECEIPT,receipt)
                atomic_json(ROOT/'analysis_status_v1.json',{'phase':'analysis_complete','at':now()})
                return receipt


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','worker'))
    parser.add_argument('--job',type=Path);args=parser.parse_args()
    value=worker(read_json(args.job)) if args.command=='worker' else run()
    print(json.dumps(value,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
