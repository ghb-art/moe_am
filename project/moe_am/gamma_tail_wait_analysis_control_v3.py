"""CPU-only comparison; two independent audits never become GPU guard success."""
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
from . import gamma_tail_wait_passive_v2 as parent

ROOT, EXECUTION, PROJECT = parent.ROOT, parent.EXECUTION, parent.PROJECT
SOURCES = ('moe_am/gamma_tail_wait_analysis_v3.py', 'tests/test_gamma_tail_wait_analysis_v3.py',
           'moe_am/gamma_tail_wait_analysis_control_v3.py', 'moe_am/gamma_tail_analysis_v1.py',
           'moe_am/gamma_tail_passive_audit_v3.py')
CONTRACT = ROOT/'analysis_contract_v3.json'
RECEIPT = ROOT/'receipts/analysis_v3.json'
COUNT = 8


def prior_proof():
    from .gamma_tail_passive_audit_v3 import verify_audit
    contract = parent.verify_contract()
    audit = parent.verify_default_evidence()
    if (audit.get('passed') is not True or audit.get('original_guard_passed') is not False
            or audit.get('checked_trials') != 6 or audit.get('checked_events') != 9600
            or audit.get('worker_exit_code') != 0 or audit.get('worker_oom_killed') is not False
            or audit.get('gpu_release_verified') is not True or audit.get('business_revoked') is not False):
        raise ValueError('Read-only baseline evidence audit is incomplete')
    passive = verify_audit()
    if (passive.get('passed') is not True or passive.get('original_guard_passed') is not False
            or passive.get('checked_trials') != 6 or passive.get('checked_events') != 9600
            or passive.get('worker_exit_code') != 0 or passive.get('worker_oom_killed') is not False
            or passive.get('gpu_release_verified') is not True or passive.get('business_revoked') is not False
            or parent.verify_stage(contract['identity']) is None):
        raise ValueError('Independent PASSIVE evidence audit is incomplete')
    paths = [ROOT/'system_config.json', ROOT/'receipts/contracts.json',
             ROOT/'recovery/default_evidence.json', ROOT/'passive/complete.json',ROOT/'recovery/passive_evidence_v3.json']
    return {'identity': contract['identity'],'default_original_guard_passed':False,
            'passive_original_guard_passed':False,'audits_are_not_gpu_guard_success':True,
            'files': {str(p): sha_file(p) for p in paths}}


def source_proof():
    values = {}
    for name in SOURCES:
        path = PROJECT/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Unsafe wait-policy analysis source '+name)
        values[name] = sha_file(path)
    return values


def verify_contract():
    contract = read_json(CONTRACT)
    if (contract.get('prior') != prior_proof() or contract.get('sources') != source_proof()
            or contract.get('test_count') != COUNT or contract.get('gpu') is not False):
        raise ValueError('CPU wait-policy analysis contract changed')
    for name, wanted in contract['sources'].items():
        snapshot = ROOT/'analysis_source_v3'/name
        if snapshot.is_symlink() or not snapshot.is_file() or sha_file(snapshot) != wanted:
            raise ValueError('Wait-policy analysis snapshot changed')
    if digest({k:v for k,v in contract.items() if k != 'identity'}) != contract['identity']:
        raise ValueError('Wait-policy analysis identity changed')
    return contract


def prepare():
    if CONTRACT.exists():
        return verify_contract()
    values, prior = source_proof(), prior_proof()
    for name, wanted in values.items():
        dest = ROOT/'analysis_source_v3'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.is_symlink() or sha_file(dest) != wanted:
                raise ValueError('Preexisting analysis source differs')
        else:
            shutil.copy2(PROJECT/name, dest)
        if sha_file(dest) != wanted:
            raise ValueError('Analysis source copy differs')
    contract = {'schema':'gamma-tail-wait-cpu-analysis-v3-two-audits', 'gpu':False,
        'sources':values, 'prior':prior, 'test_count':COUNT,
        'test_module':'tests.test_gamma_tail_wait_analysis_v3',
        'resource_policy':'2 CPU, 4 GiB, existing dual disk 128/32 MiB/s, 60s idle, no GPU devices',
        'analysis_output':str(ROOT/'analysis_v3'), 'new_bytes_reserve':64<<20}
    contract['identity'] = digest(contract)
    atomic_json(CONTRACT, contract)
    return verify_contract()


def stage_outputs():
    marker = ROOT/'analysis_v3/complete.json'
    if not marker.exists():
        return None
    result = read_json(marker)
    if (result.get('passed') is not True or result.get('trial_count') != 12
            or result.get('paired_semantics_equal') is not True):
        raise ValueError('Wait-policy analysis output is incomplete')
    for name, wanted in result['outputs'].items():
        path = ROOT/'analysis_v3'/name
        if (Path(name).name != name or path.is_symlink() or not path.is_file()
                or sha_file(path) != wanted):
            raise ValueError('Wait-policy analysis output SHA changed')
    return result


def verify_job(job, contract):
    if (not isinstance(job,dict) or set(job) != {'gpu','identity','lease_path'}
            or job.get('gpu') is not False or job.get('identity') != contract['identity']):
        raise ValueError('Expected canonical CPU-only analysis job')
    lease = Path(job['lease_path'])
    if (not lease.is_absolute() or lease.is_symlink() or not lease.is_file()
            or lease.resolve().parent != (EXECUTION/'guard/leases').resolve()):
        raise ValueError('CPU analysis lease is not bound')
    return lease


def worker(job):
    from .gamma_async_system import _contract_log
    from .gamma_tail_wait_analysis_v3 import run as analyze
    contract = verify_contract()
    lease = verify_job(job,contract)
    check_lease(lease)
    suite = unittest.defaultTestLoader.loadTestsFromName(contract['test_module'])
    if suite.countTestCases() != COUNT:
        raise ValueError('Wait-policy analysis test count changed')
    capture = io.StringIO()
    result = unittest.TextTestRunner(stream=capture,verbosity=2).run(suite)
    log = capture.getvalue()
    print(log,flush=True)
    tests = _contract_log(log,COUNT)
    if not result.wasSuccessful() or result.skipped:
        raise ValueError('Wait-policy analysis focused tests failed')
    atomic_json(ROOT/'analysis_tests_v3.json', {'passed':True,'test_result':tests,
        'log':log,'contract_sha256':sha_file(CONTRACT),'completed_at':now()})
    check_lease(lease)
    analyzed = analyze()
    check_lease(lease)
    if stage_outputs() != analyzed:
        raise ValueError('Saved wait-policy analysis marker differs')
    atomic_json(ROOT/'analysis_worker_v3.json', {'passed':True,'identity':contract['identity'],
        'analysis_complete_sha256':sha_file(ROOT/'analysis_v3/complete.json'),
        'tests_sha256':sha_file(ROOT/'analysis_tests_v3.json'),'completed_at':now()})
    return analyzed


def run():
    limits = assert_host_io_cap()
    with (EXECUTION/'analysis_v3.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract = prepare()
        if (ROOT/'analysis_v3').exists():
            raise RuntimeError('Existing analysis requires review; never overwrite or rerun')
        with parent.bound_guard_namespace() as guard:
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=64<<20)
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,parent.MODEL)
                atomic_json(ROOT/'analysis_status_v3.json',{'phase':'waiting_cpu_analysis','at':now()})
                monitor.wait(gpu=False)
                job = {'gpu':False,'identity':contract['identity'],'lease_path':str(monitor.path)}
                job_path = EXECUTION/'jobs/analysis_v3.json'
                atomic_json(job_path,job)
                attempt = run_cpu_container(monitor, ['env','CUDA_VISIBLE_DEVICES=','python3','-m',
                    'moe_am.gamma_tail_wait_analysis_control_v3','worker','--job',str(job_path)],
                    label='gamma-tail-wait-cpu-analysis-v3')
                verify_contract()
                analyzed = stage_outputs()
                if analyzed is None:
                    raise ValueError('CPU wait-policy analysis did not complete')
                completion, release = read_json(attempt/'complete.json'), read_json(attempt/'release.json')
                if (completion.get('GPU') is not False or completion.get('passed') is not True
                        or release.get('released') is not True):
                    raise ValueError('CPU wait-policy analysis guard did not pass')
                receipt = {'passed':True,'identity':contract['identity'],'stage':'analysis_v3','gpu':False,
                    'contract_sha256':sha_file(CONTRACT),'sources':contract['sources'],
                    'analysis_complete_sha256':sha_file(ROOT/'analysis_v3/complete.json'),
                    'worker_sha256':sha_file(ROOT/'analysis_worker_v3.json'),
                    'tests_sha256':sha_file(ROOT/'analysis_tests_v3.json'),'attempt':str(attempt),
                    'attempt_sha256':sha_file(attempt/'complete.json'),
                    'release_sha256':sha_file(attempt/'release.json'),'controller_source_sha256':sha_file(__file__),
                    'host_io_limits':limits,'completed_at':now()}
                atomic_json(RECEIPT,receipt)
                atomic_json(ROOT/'analysis_status_v3.json',{'phase':'analysis_complete','at':now()})
                return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=('run','worker'))
    parser.add_argument('--job',type=Path)
    args=parser.parse_args()
    result = worker(read_json(args.job)) if args.command=='worker' else run()
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
