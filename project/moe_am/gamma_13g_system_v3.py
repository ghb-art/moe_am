"""Guarded independently identified rerun of the 13G GPU microbenchmark.

The v2 worker's failed guard and microbenchmark evidence remain unchanged.
An independently verified audit of the 75 v2 request trials is a prerequisite.
The GPU bound is an allocator cap plus finite-frequency samples, not a hard cap.
"""
from __future__ import annotations
import argparse
import contextlib
import fcntl
import json
from pathlib import Path
import shutil
import unittest
from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from .c4_guarded_docker_v1 import run_cpu_container
from .history_prediction import configure
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from .local_single_pipeline import MODEL
from . import gamma_13g_system_v2 as old

ROOT=Path('/opt/moe/data/results/deepseek_gamma_13g_micro_v3')
EXECUTION=Path('/opt/moe/data/execution/deepseek_gamma_13g_micro_v3')
PROJECT=Path('/opt/moe/project')
SCHEMA='deepseek-gamma-13g-micro-sampled-v3'
REVISION=old.REVISION
FAILED=old.EXECUTION/'guard/attempts/gamma-13g-micro_20261101T195851_84662c70'
TEST_MODULES=('tests.test_gamma_13g_system_v3','tests.test_gamma_13g_micro_v3')
NEW_SOURCES=('moe_am/gamma_13g_system_v3.py','moe_am/gamma_13g_guard_v3.py',
             'moe_am/gamma_13g_micro_v3.py','tests/test_gamma_13g_system_v3.py',
             'tests/test_gamma_13g_micro_v3.py','moe_am/gamma_13g_recovery_v2.py',
             'tests/test_gamma_13g_recovery_v2.py')
_bound=False

@contextlib.contextmanager
def bound_guard_namespace():
    global _bound
    from . import gamma_async_guard as guard
    if _bound:raise RuntimeError('Nested guard binding forbidden')
    original=guard.OUTPUT,guard.EXECUTION
    if any(p.name!='deepseek_gamma_async_system_v1' for p in original):raise RuntimeError('Unexpected original guard namespace')
    _bound=True;guard.OUTPUT,guard.EXECUTION=ROOT,EXECUTION
    try:yield guard
    finally:guard.OUTPUT,guard.EXECUTION=original;_bound=False

def verify_stage(stage,identity,*,root=ROOT):
    if stage not in ('micro','profile','report'):raise ValueError('Unknown stage')
    return old.verify_stage(stage,identity,root=root)

def _sources():
    sources=old._sources()
    for name in NEW_SOURCES:
        p=PROJECT/name
        if p.is_symlink() or not p.is_file():raise ValueError('Missing source: '+name)
        sources[name]=sha_file(p)
    return dict(sorted(sources.items()))

def validate_failed_attempt(outcome,terminal,release,log):
    if (outcome.get('passed') is not False or outcome.get('exit_code')!=1
        or outcome.get('GPU') is not True or outcome.get('business_revoked') is not False
        or terminal.get('ExitCode')!=1 or terminal.get('OOMKilled') is not False
        or terminal.get('Running') is not False or release.get('released') is not True
        or release.get('gpu_release',{}).get('verified') is not True
        or release.get('gpu_release',{}).get('remaining_owned_gpu')!=[]
        or 'Microbenchmark Top-6 differs from same-state reference' not in log):
        raise ValueError('Previous micro failure or GPU release evidence differs')
    return True

def _prior():
    from .gamma_13g_recovery_v2 import verify_audit
    audit=verify_audit();contract=old._verify_contract()
    outcome=read_json(FAILED/'complete.json');terminal=read_json(FAILED/'terminal.json');release=read_json(FAILED/'release.json')
    validate_failed_attempt(outcome,terminal,release,(FAILED/'worker.log').read_text())
    return {'v2_identity':contract['identity'],
            'v2_config_sha256':sha_file(old.ROOT/'system_config.json'),
            'v2_request_audit_sha256':sha_file(old.ROOT/'recovery/request_audit.json'),
            'v2_request_complete_sha256':sha_file(old.ROOT/'request/complete.json'),
            'v2_micro_failure_sha256':sha_file(FAILED/'complete.json'),
            'v2_micro_terminal_sha256':sha_file(FAILED/'terminal.json'),
            'v2_micro_release_sha256':sha_file(FAILED/'release.json'),
            'v2_micro_worker_log_sha256':sha_file(FAILED/'worker.log'),
            'limitations':audit['limitations']}

def _snapshot(sources):
    for name,wanted in sources.items():
        p=ROOT/'source_snapshot'/name;p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():
            if p.is_symlink() or sha_file(p)!=wanted:raise ValueError('Snapshot differs: '+name)
        else:
            shutil.copy2(PROJECT/name,p)
            if sha_file(p)!=wanted:raise ValueError('Snapshot copy differs: '+name)

def _status(phase,**extra):
    value={'schema':SCHEMA,'phase':phase,'updated_at':now(),**extra}
    atomic_json(ROOT/'status.json',value);print(json.dumps(value,ensure_ascii=False),flush=True)

def _verify_contract():
    value=read_json(ROOT/'receipts/contracts.json')
    if (value.get('passed') is not True or value.get('skipped')!=0 or value.get('sources')!=_sources()
        or value.get('prior')!=_prior() or value.get('config_sha256')!=sha_file(ROOT/'system_config.json')):
        raise ValueError('Contract identity changed')
    for name,wanted in value['sources'].items():
        p=ROOT/'source_snapshot'/name
        if p.is_symlink() or not p.is_file() or sha_file(p)!=wanted:raise ValueError('Snapshot differs: '+name)
    for name in ('test_log','attempt_complete','release'):
        p=Path(value[name])
        if p.is_symlink() or not p.is_file() or sha_file(p)!=value[name+'_sha256']:raise ValueError('Contract evidence differs: '+name)
    if read_json(ROOT/'system_config.json').get('identity')!=value['identity']:raise ValueError('Configuration identity differs')
    return value

def controller_receipt(stage,identity):
    path=ROOT/'receipts'/(stage+'.json')
    if not path.exists():return None
    value=read_json(path);marker=ROOT/stage/'complete.json'
    if (value.get('passed') is not True or value.get('stage')!=stage or value.get('identity')!=identity
        or not marker.is_file() or value.get('stage_sha256')!=sha_file(marker)):raise ValueError('Controller receipt differs')
    attempt=Path(value.get('attempt',''))
    if attempt.is_symlink() or not attempt.is_dir() or not attempt.resolve().is_relative_to((EXECUTION/'guard/attempts').resolve()):raise ValueError('Unsafe guard attempt')
    for key,name in (('attempt_sha256','complete.json'),('release_sha256','release.json')):
        p=attempt/name
        if p.is_symlink() or not p.is_file() or sha_file(p)!=value.get(key):raise ValueError('Guard evidence changed')
    complete,release=read_json(attempt/'complete.json'),read_json(attempt/'release.json')
    gpu=stage!='report'
    if (complete.get('passed') is not True or complete.get('GPU') is not gpu or complete.get('exit_code')!=0
        or complete.get('business_revoked') is not False or release.get('released') is not True
        or gpu and (release.get('gpu_release',{}).get('verified') is not True or release.get('gpu_release',{}).get('remaining_owned_gpu')!=[])):
        raise ValueError('Guard success or release unverified')
    return value

def prepare():
    from .gamma_async_system import _contract_log
    assert_host_io_cap()
    if ROOT.is_symlink() or EXECUTION.is_symlink():raise ValueError('Unsafe output path')
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=ROOT/'receipts/contracts.json'
        if marker.exists():return _verify_contract()
        sources=_sources();prior=_prior();_snapshot(sources)
        count=unittest.defaultTestLoader.loadTestsFromNames(TEST_MODULES).countTestCases()
        if count<1:raise ValueError('Empty contract suite')
        old_config=read_json(old.ROOT/'system_config.json')
        config={**old_config,'schema':SCHEMA,'prior_v2':prior,
                'source_v2_identity':prior['v2_identity'],
                'source_v2_request_audit_sha256':prior['v2_request_audit_sha256']}
        config.pop('identity',None)
        identity=digest({'schema':SCHEMA,'sources':sources,'prior':prior,'config':config,'tests':TEST_MODULES,'test_count':count})
        config['identity']=identity
        with bound_guard_namespace() as guard:
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=128<<20)
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,MODEL)
                while True:
                    _status('waiting_contracts',identity=identity,lease_path=str(monitor.path));monitor.wait(gpu=False)
                    try:
                        attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m','unittest','-v',*TEST_MODULES],label='gamma-13g-v3-contracts');break
                    except BusinessBusy:monitor.rearm()
                if sources!=_sources() or prior!=_prior():raise ValueError('Inputs changed during contracts')
                log=attempt/'worker.log';result=_contract_log(log.read_text(),count)
                result.update(identity=identity,sources=sources,prior=prior,modules=list(TEST_MODULES),
                    test_log=str(log),test_log_sha256=sha_file(log),attempt_complete=str(attempt/'complete.json'),
                    attempt_complete_sha256=sha_file(attempt/'complete.json'),release=str(attempt/'release.json'),
                    release_sha256=sha_file(attempt/'release.json'),completed_at=now())
                guard.run_budget(output=ROOT,execution=EXECUTION,additional=1<<20)
                atomic_json(ROOT/'system_config.json',config);result['config_sha256']=sha_file(ROOT/'system_config.json')
                atomic_json(marker,result);_status('contracts_complete',identity=identity);return result

def run_phase(stage):
    assert_host_io_cap()
    if stage!='micro':raise ValueError('This frozen controller only launches v3 micro; later stages require separate contracts')
    contract=_verify_contract();identity=contract['identity']
    existing=verify_stage(stage,identity)
    if existing is not None:
        if controller_receipt(stage,identity) is None:raise RuntimeError('Completed worker lacks guard success; independent audit required')
        return existing
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with bound_guard_namespace() as guard:
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,MODEL)
                while True:
                    _verify_contract();guard.run_budget(output=ROOT,execution=EXECUTION,additional=128<<20)
                    _status('waiting_micro',identity=identity,lease_path=str(monitor.path));monitor.wait(gpu=True)
                    job={'stage':'micro','gpu':True,'identity':identity,'model_path':str(MODEL),'model_revision':REVISION,
                         'lease_path':str(monitor.path),'output_dir':str(ROOT),'execution_dir':str(EXECUTION),
                         'run_config_path':str(ROOT/'system_config.json')}
                    job_path=EXECUTION/'jobs/micro.json';atomic_json(job_path,job)
                    try:
                        _status('micro_running',identity=identity,lease_path=str(monitor.path))
                        attempt=guard.run_gpu_container(monitor,['python','-m','moe_am.gamma_13g_micro_v3','--job',str(job_path)],label='gamma-13g-v3-micro');break
                    except BusinessBusy:monitor.rearm()
                _verify_contract();result=verify_stage(stage,identity)
                if result is None:raise ValueError('Worker did not commit micro receipt')
                atomic_json(ROOT/'receipts/micro.json',{'passed':True,'stage':stage,'identity':identity,
                    'stage_sha256':sha_file(ROOT/'micro/complete.json'),'attempt':str(attempt),
                    'attempt_sha256':sha_file(attempt/'complete.json'),'release_sha256':sha_file(attempt/'release.json'),
                    'memory_policy':result.get('memory_policy'),'completed_at':now()})
                controller_receipt(stage,identity);_status('micro_complete',identity=identity);return result

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('prepare','micro','run','status'))
    cmd=parser.parse_args().command
    if cmd=='status':value=read_json(ROOT/'status.json') if (ROOT/'status.json').is_file() else {'phase':'not_started'}
    elif cmd=='prepare':value=prepare()
    elif cmd=='micro':value=run_phase('micro')
    else:prepare();value=run_phase('micro')
    print(json.dumps(value,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
