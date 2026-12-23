"""CPU-only guarded final analysis; immutable diagnostic files stay read-only."""
from __future__ import annotations

import argparse
import fcntl
import io
import json
from pathlib import Path
import shutil
import unittest

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .c4_guarded_docker_v1 import run_cpu_container
from .history_prediction import configure
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from . import gamma_tail_controller_v1 as parent

ROOT=parent.ROOT
EXECUTION=parent.EXECUTION
PROJECT=parent.PROJECT
SOURCES=('moe_am/gamma_tail_analysis_v1.py','tests/test_gamma_tail_analysis_v1.py',
         'moe_am/gamma_tail_analysis_control_v1.py')
CONTRACT=ROOT/'analysis_contract_v1.json'
RECEIPT=ROOT/'receipts/analysis_v1.json'
COUNT=9


def prior_proof():
    contract=parent.verify_contract()
    if parent.verify_stage(contract['identity']) is None or parent.verify_controller(contract['identity']) is None:
        raise ValueError('Diagnostic stage lacks successful controller/guard evidence')
    paths=[ROOT/'system_config.json',ROOT/'receipts/contracts.json',
           ROOT/'receipts/diagnose.json',ROOT/'diagnose/complete.json']
    return {'identity':contract['identity'],'files':{str(p):sha_file(p) for p in paths}}


def source_proof():
    values={}
    for name in SOURCES:
        path=PROJECT/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Unsafe analysis source '+name)
        values[name]=sha_file(path)
    return values


def verify_contract():
    contract=read_json(CONTRACT)
    if (contract.get('prior')!=prior_proof() or contract.get('sources')!=source_proof()
            or contract.get('test_count')!=COUNT or contract.get('gpu') is not False):
        raise ValueError('CPU analysis contract changed')
    for name,wanted in contract['sources'].items():
        snapshot=ROOT/'analysis_source_v1'/name
        if snapshot.is_symlink() or not snapshot.is_file() or sha_file(snapshot)!=wanted:
            raise ValueError('Analysis source snapshot changed')
    unsigned={k:v for k,v in contract.items() if k!='identity'}
    if digest(unsigned)!=contract['identity']:
        raise ValueError('Analysis contract identity changed')
    return contract


def prepare():
    if CONTRACT.exists():
        return verify_contract()
    values=source_proof()
    prior=prior_proof()
    for name,wanted in values.items():
        dest=ROOT/'analysis_source_v1'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if sha_file(dest)!=wanted:
                raise ValueError('Preexisting source snapshot differs')
        else:
            shutil.copy2(PROJECT/name,dest)
    contract={'schema':'gamma-tail-cpu-analysis-v1','gpu':False,'sources':values,'prior':prior,
              'test_count':COUNT,'test_module':'tests.test_gamma_tail_analysis_v1',
              'resource_policy':'2 CPU, 4 GiB, existing dual disk 128/32 MiB/s limits, 60s idle, no GPU devices',
              'analysis_output':str(ROOT/'analysis_v1'),'new_bytes_reserve':64<<20}
    contract['identity']=digest(contract)
    atomic_json(CONTRACT,contract)
    return verify_contract()


def stage_outputs():
    marker=ROOT/'analysis_v1/complete.json'
    if not marker.exists():
        return None
    result=read_json(marker)
    if result.get('passed') is not True or result.get('trials')!=18:
        raise ValueError('Analysis output is incomplete')
    for name,wanted in result['outputs'].items():
        path=ROOT/'analysis_v1'/name
        if (Path(name).name!=name or path.is_symlink() or not path.is_file()
                or sha_file(path)!=wanted):
            raise ValueError('Analysis output SHA changed')
    return result


def worker(job):
    from .gamma_async_system import _contract_log
    from .gamma_tail_analysis_v1 import run as analyze
    contract=verify_contract()
    if job.get('gpu') is not False or job.get('identity')!=contract['identity']:
        raise ValueError('CPU analysis job identity differs')
    lease=Path(job['lease_path'])
    if lease.is_symlink() or lease.resolve().parent!=(EXECUTION/'guard/leases').resolve():
        raise ValueError('CPU analysis lease is unbound')
    check_lease(lease)
    suite=unittest.defaultTestLoader.loadTestsFromName(contract['test_module'])
    if suite.countTestCases()!=COUNT:
        raise ValueError('Analysis focused test count changed')
    capture=io.StringIO()
    result=unittest.TextTestRunner(stream=capture,verbosity=2).run(suite)
    log=capture.getvalue()
    print(log,flush=True)
    tests=_contract_log(log,COUNT)
    if not result.wasSuccessful() or result.skipped:
        raise ValueError('Analysis focused tests failed')
    atomic_json(ROOT/'analysis_tests_v1.json',{'passed':True,'test_result':tests,
        'log':log,'contract_sha256':sha_file(CONTRACT),'completed_at':now()})
    check_lease(lease)
    analyzed=analyze()
    check_lease(lease)
    if stage_outputs()!=analyzed:
        raise ValueError('Saved analysis marker differs')
    atomic_json(ROOT/'analysis_worker_v1.json',{'passed':True,'identity':contract['identity'],
        'analysis_complete_sha256':sha_file(ROOT/'analysis_v1/complete.json'),
        'tests_sha256':sha_file(ROOT/'analysis_tests_v1.json'),'completed_at':now()})
    return analyzed


def run():
    limits=assert_host_io_cap()
    with (EXECUTION/'analysis_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract=prepare()
        if (ROOT/'analysis_v1').exists():
            raise RuntimeError('Existing analysis output requires review; do not overwrite or rerun')
        with parent.bound_guard_namespace() as guard:
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=64<<20)
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,parent.MODEL)
                atomic_json(ROOT/'analysis_status_v1.json',{'phase':'waiting_cpu_analysis','at':now()})
                monitor.wait(gpu=False)
                job={'gpu':False,'identity':contract['identity'],'lease_path':str(monitor.path)}
                job_path=EXECUTION/'jobs/analysis_v1.json';atomic_json(job_path,job)
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m',
                    'moe_am.gamma_tail_analysis_control_v1','worker','--job',str(job_path)],
                    label='gamma-tail-cpu-analysis-v1')
                verify_contract()
                analyzed=stage_outputs()
                if analyzed is None:
                    raise ValueError('CPU analysis did not produce complete outputs')
                completion=read_json(attempt/'complete.json');release=read_json(attempt/'release.json')
                if (completion.get('GPU') is not False or completion.get('passed') is not True
                        or release.get('released') is not True):
                    raise ValueError('CPU analysis guard did not pass')
                receipt={'passed':True,'identity':contract['identity'],'stage':'analysis_v1','gpu':False,
                    'contract_sha256':sha_file(CONTRACT),'sources':contract['sources'],
                    'analysis_complete_sha256':sha_file(ROOT/'analysis_v1/complete.json'),
                    'worker_sha256':sha_file(ROOT/'analysis_worker_v1.json'),
                    'tests_sha256':sha_file(ROOT/'analysis_tests_v1.json'),
                    'attempt':str(attempt),'attempt_sha256':sha_file(attempt/'complete.json'),
                    'release_sha256':sha_file(attempt/'release.json'),
                    'controller_source_sha256':sha_file(__file__),'host_io_limits':limits,'completed_at':now()}
                atomic_json(RECEIPT,receipt)
                atomic_json(ROOT/'analysis_status_v1.json',{'phase':'analysis_complete','at':now()})
                return receipt


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','worker'))
    parser.add_argument('--job',type=Path)
    args=parser.parse_args()
    result=worker(read_json(args.job)) if args.command=='worker' else run()
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
