"""Independent guarded CPU report retry after the preserved v3 report failure."""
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
from . import gamma_13g_system_v3 as base
from . import gamma_13g_profile_recovery_v3 as audit
from . import gamma_13g_profile_recovery_control_v3 as prior
ROOT=base.ROOT;EXECUTION=base.EXECUTION
FAILED=EXECUTION/'guard/attempts/gamma-13g-recovered-report_20261101T201638_f1b0eac7'
TESTS=('tests.test_gamma_13g_report_control_v5','tests.test_gamma_13g_report_recovered_v5')
SOURCES=('moe_am/gamma_13g_report_control_v5.py','tests/test_gamma_13g_report_control_v5.py',
         'moe_am/gamma_13g_report_recovered_v5.py','tests/test_gamma_13g_report_recovered_v5.py')

def sources():
    out={}
    for name in SOURCES:
        p=base.PROJECT/name
        if p.is_symlink() or not p.is_file():raise ValueError('Missing v5 source '+name)
        out[name]=sha_file(p)
    return out

def failed_evidence(outcome,terminal,release,log):
    if (outcome.get('passed') is not False or outcome.get('GPU') is not False or outcome.get('exit_code')!=1
        or outcome.get('business_revoked') is not False or terminal.get('ExitCode')!=1 or terminal.get('OOMKilled') is not False
        or terminal.get('Running') is not False or release.get('released') is not True
        or release.get('name')!=outcome.get('container') or "KeyError: 'host_guard'" not in log):
        raise ValueError('Previous CPU report failure/release differs')
    return True

def prerequisites():
    a=audit.verify_audit();prior.verify_contract()
    attempt4=EXECUTION/'guard/attempts/gamma-13g-report-v4-contracts_20261101T201944_b93d9a8f'
    complete4=read_json(attempt4/'complete.json');release4=read_json(attempt4/'release.json');log4=(attempt4/'worker.log').read_text()
    if complete4.get('passed') is not True or complete4.get('GPU') is not False or complete4.get('exit_code')!=0 or release4.get('released') is not True or 'Ran 12 tests' not in log4 or '\nOK' not in log4:
        raise ValueError('Prior v4 CPU tests or release evidence changed')
    out=read_json(FAILED/'complete.json');terminal=read_json(FAILED/'terminal.json');release=read_json(FAILED/'release.json')
    failed_evidence(out,terminal,release,(FAILED/'worker.log').read_text())
    return {'identity':a['identity'],'profile_audit_sha256':sha_file(audit.AUDIT),
            'old_report_contract_sha256':sha_file(ROOT/'recovery/report_contracts.json'),
            'old_report_attempt_sha256':sha_file(FAILED/'complete.json'),
            'old_report_terminal_sha256':sha_file(FAILED/'terminal.json'),
            'old_report_release_sha256':sha_file(FAILED/'release.json'),
            'old_report_log_sha256':sha_file(FAILED/'worker.log'),
            'v4_tests_complete_sha256':sha_file(attempt4/'complete.json'),
            'v4_tests_release_sha256':sha_file(attempt4/'release.json'),
            'v4_tests_log_sha256':sha_file(attempt4/'worker.log')}

def verify_contract():
    pre=prerequisites();v=read_json(ROOT/'recovery/report_v5_contracts.json')
    if (v.get('passed') is not True or v.get('skipped')!=0 or v.get('prior')!=pre or v.get('sources')!=sources()):raise ValueError('V5 contract changed')
    for name,wanted in v['sources'].items():
        p=ROOT/'report_v5_source_snapshot'/name
        if p.is_symlink() or not p.is_file() or sha_file(p)!=wanted:raise ValueError('V5 source snapshot changed')
    for key in ('test_log','attempt_complete','release'):
        p=Path(v[key])
        if p.is_symlink() or not p.is_file() or sha_file(p)!=v[key+'_sha256']:raise ValueError('V5 test evidence changed')
    return v

def verify_report(identity):
    marker=ROOT/'recovered_report_v5/complete.json'
    if not marker.exists():return None
    d=read_json(marker)
    if (d.get('passed') is not True or d.get('stage')!='recovered_report_v5' or d.get('identity')!=identity
        or not isinstance(d.get('outputs'),dict) or not d['outputs']):raise ValueError('Report receipt differs')
    for rel,wanted in d['outputs'].items():
        p=ROOT/rel
        if Path(rel).is_absolute() or p.is_symlink() or not p.resolve().is_relative_to(ROOT.resolve()) or not p.is_file() or sha_file(p)!=wanted:raise ValueError('Report output changed')
    return d

def prepare():
    from .gamma_async_system import _contract_log
    base.assert_host_io_cap();pre=prerequisites();identity=pre['identity']
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=ROOT/'recovery/report_v5_contracts.json'
        if marker.exists():return verify_contract()
        values=sources()
        for name,wanted in values.items():
            p=ROOT/'report_v5_source_snapshot'/name;p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists():
                if p.is_symlink() or sha_file(p)!=wanted:raise ValueError('V5 snapshot differs')
            else:shutil.copy2(base.PROJECT/name,p)
            if sha_file(p)!=wanted:raise ValueError('V5 snapshot copy differs')
        expected=unittest.defaultTestLoader.loadTestsFromNames(TESTS).countTestCases()
        with base.bound_guard_namespace() as guard:
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=64<<20)
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,base.MODEL)
                while True:
                    base._status('waiting_report_v5_contracts',identity=identity,lease_path=str(monitor.path));monitor.wait(gpu=False)
                    try:
                        attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m','unittest','-v',*TESTS],label='gamma-13g-report-v5-contracts');break
                    except BusinessBusy:monitor.rearm()
                if prerequisites()!=pre or sources()!=values:raise ValueError('V5 inputs changed')
                log=attempt/'worker.log';v=_contract_log(log.read_text(),expected)
                v.update(identity=identity,prior=pre,sources=values,test_log=str(log),test_log_sha256=sha_file(log),
                         attempt_complete=str(attempt/'complete.json'),attempt_complete_sha256=sha_file(attempt/'complete.json'),
                         release=str(attempt/'release.json'),release_sha256=sha_file(attempt/'release.json'),completed_at=now())
                atomic_json(marker,v);return v

def run():
    base.assert_host_io_cap();v=verify_contract();identity=v['identity']
    if verify_report(identity) is not None:raise RuntimeError('Existing v5 report needs independently verified guard; do not overwrite')
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with base.bound_guard_namespace() as guard:
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,base.MODEL)
                while True:
                    verify_contract();guard.run_budget(output=ROOT,execution=EXECUTION,additional=64<<20)
                    base._status('waiting_report_v5',identity=identity,lease_path=str(monitor.path));monitor.wait(gpu=False)
                    job={'stage':'recovered_report_v5','gpu':False,'identity':identity,'model_path':str(base.MODEL),
                         'model_revision':base.REVISION,'lease_path':str(monitor.path),'output_dir':str(ROOT),
                         'execution_dir':str(EXECUTION),'run_config_path':str(ROOT/'system_config.json')}
                    path=EXECUTION/'jobs/recovered_report_v5.json';atomic_json(path,job)
                    try:
                        base._status('report_v5_running',identity=identity,lease_path=str(monitor.path))
                        attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m','moe_am.gamma_13g_report_recovered_v5','--job',str(path)],label='gamma-13g-report-v5');break
                    except BusinessBusy:monitor.rearm()
                verify_contract();result=verify_report(identity)
                if result is None:raise ValueError('V5 report did not commit')
                atomic_json(ROOT/'recovery/report_v5_controller.json',{'passed':True,'identity':identity,'stage':'recovered_report_v5',
                  'stage_sha256':sha_file(ROOT/'recovered_report_v5/complete.json'),'attempt':str(attempt),
                  'attempt_sha256':sha_file(attempt/'complete.json'),'release_sha256':sha_file(attempt/'release.json'),'completed_at':now()})
                base._status('report_v5_complete',identity=identity);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','report','run'));cmd=p.parse_args().command
    if cmd=='prepare':value=prepare()
    elif cmd=='report':value=run()
    else:prepare();value=run()
    print(json.dumps(value,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
