"""CPU-only independently audited report after the failed v3 profile guard."""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
import unittest
from .common import BusinessBusy,atomic_json,now,read_json,sha_file
from .c4_guarded_docker_v1 import run_cpu_container
from .history_prediction import configure
from . import gamma_13g_system_v3 as base
from . import gamma_13g_profile_recovery_v3 as audit
ROOT=base.ROOT;EXECUTION=base.EXECUTION
TESTS=('tests.test_gamma_13g_profile_recovery_v3','tests.test_gamma_13g_profile_recovery_control_v3','tests.test_gamma_13g_report_recovered_v3')

def verify_report(identity):
    marker=ROOT/'recovered_report/complete.json'
    if not marker.exists():return None
    d=read_json(marker)
    if (d.get('passed') is not True or d.get('stage')!='recovered_report' or d.get('identity')!=identity
        or not isinstance(d.get('outputs'),dict) or not d['outputs']):raise ValueError('Report receipt differs')
    for rel,wanted in d['outputs'].items():
        p=ROOT/rel
        if Path(rel).is_absolute() or p.is_symlink() or not p.resolve().is_relative_to(ROOT.resolve()) or not p.is_file() or sha_file(p)!=wanted:raise ValueError('Report output changed')
    return d

def verify_contract():
    a=audit.verify_audit();v=read_json(ROOT/'recovery/report_contracts.json')
    if (v.get('passed') is not True or v.get('skipped')!=0 or v.get('identity')!=a['identity']
        or v.get('audit_sha256')!=sha_file(audit.AUDIT) or v.get('sources')!=audit.sources()):raise ValueError('Recovery report contract changed')
    for key in ('test_log','attempt_complete','release'):
        p=Path(v[key])
        if p.is_symlink() or not p.is_file() or sha_file(p)!=v[key+'_sha256']:raise ValueError('Test evidence changed')
    return v

def prepare():
    from .gamma_async_system import _contract_log
    base.assert_host_io_cap();a=audit.audit();identity=a['identity']
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=ROOT/'recovery/report_contracts.json'
        if marker.exists():return verify_contract()
        expected=unittest.defaultTestLoader.loadTestsFromNames(TESTS).countTestCases()
        with base.bound_guard_namespace() as guard:
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=64<<20)
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,base.MODEL)
                while True:
                    base._status('waiting_recovered_report_contracts',identity=identity,lease_path=str(monitor.path));monitor.wait(gpu=False)
                    try:
                        attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m','unittest','-v',*TESTS],label='gamma-13g-recovered-contracts');break
                    except BusinessBusy:monitor.rearm()
                audit.verify_audit();log=attempt/'worker.log';v=_contract_log(log.read_text(),expected)
                v.update(identity=identity,sources=audit.sources(),audit_sha256=sha_file(audit.AUDIT),
                         test_log=str(log),test_log_sha256=sha_file(log),attempt_complete=str(attempt/'complete.json'),
                         attempt_complete_sha256=sha_file(attempt/'complete.json'),release=str(attempt/'release.json'),
                         release_sha256=sha_file(attempt/'release.json'),completed_at=now())
                atomic_json(marker,v);return v

def run():
    base.assert_host_io_cap();contract=verify_contract();identity=contract['identity']
    existing=verify_report(identity)
    if existing is not None:raise RuntimeError('Existing report needs independent guard audit; do not overwrite')
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with base.bound_guard_namespace() as guard:
            with guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,base.MODEL)
                while True:
                    verify_contract();guard.run_budget(output=ROOT,execution=EXECUTION,additional=64<<20)
                    base._status('waiting_recovered_report',identity=identity,lease_path=str(monitor.path));monitor.wait(gpu=False)
                    job={'stage':'recovered_report','gpu':False,'identity':identity,'model_path':str(base.MODEL),
                         'model_revision':base.REVISION,'lease_path':str(monitor.path),'output_dir':str(ROOT),
                         'execution_dir':str(EXECUTION),'run_config_path':str(ROOT/'system_config.json')}
                    path=EXECUTION/'jobs/recovered_report.json';atomic_json(path,job)
                    try:
                        base._status('recovered_report_running',identity=identity,lease_path=str(monitor.path))
                        attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m','moe_am.gamma_13g_report_recovered_v3','--job',str(path)],label='gamma-13g-recovered-report');break
                    except BusinessBusy:monitor.rearm()
                verify_contract();result=verify_report(identity)
                if result is None:raise ValueError('Report did not commit')
                atomic_json(ROOT/'recovery/report_controller.json',{'passed':True,'identity':identity,'stage':'recovered_report',
                    'stage_sha256':sha_file(ROOT/'recovered_report/complete.json'),'attempt':str(attempt),
                    'attempt_sha256':sha_file(attempt/'complete.json'),'release_sha256':sha_file(attempt/'release.json'),'completed_at':now()})
                base._status('recovered_report_complete',identity=identity);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('audit','prepare','report','run'));cmd=p.parse_args().command
    if cmd=='audit':value=audit.audit()
    elif cmd=='prepare':value=prepare()
    elif cmd=='report':value=run()
    else:prepare();value=run()
    print(json.dumps(value,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
