"""Guarded entry point for the five-core GSM8K experiment.

The controller never modifies platform services. Scientific phases fail closed
unless their own preceding receipts and frozen identities are present.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .five_core_prepare import ROOT, MODEL, SOURCE, REVISION, budget
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor

EXECUTION = Path('/opt/moe/data/execution/deepseek_five_core_comparison_v1')
COMMANDS = ('audit','prepare','smoke','accuracy','replay','request','native','profile','report','run','status','_worker')


def _status(phase, monitor=None, **fields):
    data={'schema':'five-core-status-v1','phase':phase,'updated_at':now(),**fields}
    if monitor is not None:data['lease_path']=str(monitor.path)
    atomic_json(ROOT/'status.json',data)
    print(json.dumps(data,ensure_ascii=False),flush=True)


def status():
    path=ROOT/'status.json';data=read_json(path) if path.exists() else {'phase':'not_started'}
    lease_path=data.get('lease_path');lease={}
    if lease_path and Path(lease_path).is_file():
        try:lease=read_json(lease_path)
        except (OSError,ValueError):lease={}
    try:pid=int(Path(lease_path).stem.split('_',1)[0]) if lease_path else 0
    except ValueError:pid=0
    alive=bool(pid and Path('/proc',str(pid)).exists())
    fresh=bool(alive and time.time()<=lease.get('expires_at',0))
    return {'recorded':data,'controller_alive':alive,'lease_fresh':fresh,
            'business_idle':lease.get('idle') if fresh else None,
            'idle_seconds':lease.get('idle_seconds') if fresh else None,
            'blockers':lease.get('gpu_service_blockers',[]) if fresh else [],
            'sidecars_committed':len(list((ROOT/'sidecars').glob('*.json'))) if (ROOT/'sidecars').exists() else 0,
            'source_audit_complete':(ROOT/'source_manifest.json').is_file(),
            'sidecars_complete':(ROOT/'sidecars.complete.json').is_file(),
            'final_complete':(ROOT/'complete.json').is_file(),'output_dir':str(ROOT)}


def _prepare(monitor, command):
    EXECUTION.mkdir(parents=True,exist_ok=True)
    if command in ('audit','prepare'):
        _status('auditing_inputs',monitor)
        attempt=retry_container(monitor,['python','-m','moe_am.five_core_prepare','audit',
            '--lease-path',str(monitor.path)],gpu=False,label='five-core-audit')
        receipt=read_json(ROOT/'source_manifest.json')
        if receipt.get('passed') is not True or receipt.get('request_count')!=50:
            raise ValueError('Scientific input audit did not pass')
        atomic_json(EXECUTION/'audit.complete.json',{'passed':True,'attempt':str(attempt),
            'attempt_sha256':sha_file(attempt/'complete.json'),
            'manifest_sha256':sha_file(ROOT/'source_manifest.json'),'completed_at':now()})
        if command=='audit':_status('audit_complete',monitor);return
    if not (ROOT/'source_manifest.json').is_file():raise ValueError('Audit receipt missing')
    _status('preparing_probability_embedding_sidecars',monitor)
    attempt=retry_container(monitor,['python','-m','moe_am.five_core_prepare','prepare',
        '--lease-path',str(monitor.path)],gpu=True,label='five-core-sidecars')
    receipt=read_json(ROOT/'sidecars.complete.json')
    if (receipt.get('passed') is not True or receipt.get('requests')!=50
            or receipt.get('decode_tokens')!=3200 or receipt.get('probability_native_smoke_verified') is not False):
        raise ValueError('Expected complete but not yet smoke-validated sidecars')
    atomic_json(EXECUTION/'prepare.complete.json',{'passed':True,'attempt':str(attempt),
        'attempt_sha256':sha_file(attempt/'complete.json'),
        'sidecars_sha256':sha_file(ROOT/'sidecars.complete.json'),'completed_at':now()})
    _status('sidecars_complete_awaiting_native_smoke',monitor,
        probability_native_smoke_verified=False)


def _job(monitor, mode):
    return {'mode':mode,'output_dir':str(ROOT),'source_dir':str(SOURCE),
        'model_path':str(MODEL),'model_key':'deepseek','revision':REVISION,
        'lease_path':str(monitor.path),'seed':17,'rounds':3,'result_limit_bytes':24<<30,
        'gpu_memory_gib':34,'cpu_memory_gib':48,
        'run_config_sha256':sha_file(ROOT/'run_config.json'),
        'source_manifest_sha256':sha_file(ROOT/'source_manifest.json'),
        'sidecars_sha256':sha_file(ROOT/'sidecars.complete.json')}


def _worker(job):
    from .five_core_protocol import verify
    check_lease(job['lease_path']);budget(32 << 20);config=verify()
    if job['run_config_sha256']!=sha_file(ROOT/'run_config.json'):
        raise ValueError('Frozen configuration changed before worker launch')
    mode=job['mode']
    if mode!='report':
        import torch
        from .history_capture_v2 import runtime_precision
        from .noextra_precision import settings
        expected=read_json(SOURCE/'route_replay_audit.json')['precision']
        precision_path=Path(config['precision_settings_path'])
        if (sha_file(precision_path)!=config['precision_settings_sha256']
                or read_json(precision_path).get('settings')!=settings()
                or runtime_precision()!=expected or torch.get_num_threads()!=4):
            raise ValueError('Pinned precision, software or four-thread worker setting differs')
    if mode in ('profile','report'):
        from .five_core_protocol import verify_late
        verify_late(mode,job.get('late_source_manifest_sha256'))
    if mode in ('smoke','validate','requests','native','original_times'):
        from .five_core_live import run
        result=run(job)
    elif mode=='profile':
        from .five_core_profile import run
        result=run(job)
    elif mode in ('accuracy','replay'):
        from . import five_core_evaluation as evaluation
        result=evaluation.run_accuracy(job) if mode=='accuracy' else evaluation.run_replay(job)
        if mode=='accuracy':evaluation.summarize(ROOT,lease_path=job['lease_path'])
    elif mode=='report':
        from .five_core_report import run
        result=run(job)
    else:raise ValueError('Unknown five-core worker mode')
    print(json.dumps({'worker_mode':mode,'passed':result.get('passed')},ensure_ascii=False),flush=True)


def _check_stage(mode):
    paths={'smoke':ROOT/'smoke/complete.json','accuracy':ROOT/'accuracy.complete.json',
        'validate':ROOT/'live_validation/complete.json',
        'replay':ROOT/'timing/replay/complete.json','requests':ROOT/'timing/requests/complete.json',
        'native':ROOT/'timing/native/complete.json','original_times':ROOT/'timing/original_times/complete.json',
        'profile':ROOT/'timing/profile/complete.json','report':ROOT/'complete.json'}
    path=paths[mode]
    if not path.is_file():raise ValueError('Required stage receipt missing: '+str(path))
    result=read_json(path)
    if result.get('passed') is not True:raise ValueError('Stage failed: '+mode)
    if mode=='smoke' and any(result.get(k) is not True for k in
        ('probabilities_equal','embedding_equal','tokens_equal','native_routes_equal','hook_boundaries_equal')):
        raise ValueError('Actual native smoke evidence incomplete')
    if mode=='smoke' and (result.get('trials')!=18 or result.get('request_count')!=2):
        raise ValueError('Smoke must cover two real requests in all nine groups')
    if mode=='accuracy' and result.get('requests')!=50:
        raise ValueError('Accuracy must cover all fifty fixed requests')
    if mode=='replay' and len(result.get('trial_receipts',{}))!=120:
        raise ValueError('Expected 120 independent replay trials')
    if mode=='requests' and result.get('trials')!=135:
        raise ValueError('Expected 135 real request trials')
    if mode=='validate' and result.get('trials')!=16:
        raise ValueError('Expected two real request checks for eight prediction methods')
    if mode=='native' and result.get('trials')!=45:
        raise ValueError('Expected three native scopes over five requests and three rounds')
    if mode=='original_times' and result.get('trials')!=8:
        raise ValueError('Expected both native-time requests for four method variants')
    return path,result


def _stage(monitor, mode):
    from .five_core_protocol import verify, freeze_late, verify_late
    verify();budget(32<<20)
    prerequisites={'accuracy':['smoke'],'replay':['smoke','accuracy'],
        'validate':['smoke','accuracy'],'requests':['smoke','accuracy','replay','validate'],
        'native':['smoke','accuracy','replay','validate','requests'],
        'original_times':['smoke','accuracy','replay','validate','requests','native'],
        'profile':['smoke','accuracy','replay','validate','requests','native','original_times'],
        'report':['smoke','accuracy','replay','validate','requests','native','original_times','profile']}
    for previous in prerequisites.get(mode,[]):_check_stage(previous)
    path=EXECUTION/'jobs'/(mode+'.json');path.parent.mkdir(parents=True,exist_ok=True)
    from .pipeline import save_job
    job=_job(monitor,mode)
    if mode in ('profile','report'):
        manifest=freeze_late(mode);source_sha=sha_file(manifest)
        test_marker=EXECUTION/('late_'+mode+'_tests.complete.json')
        if not test_marker.is_file() or read_json(test_marker).get('late_source_manifest_sha256')!=source_sha:
            _status('testing_'+mode+'_contracts',monitor)
            attempt=retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
                '-p','test_five_core_'+mode+'.py','-v'],gpu=False,label='five-core-'+mode+'-tests')
            output=(attempt/'worker.log').read_text()
            if 'skipped=' in output:raise ValueError('Pinned '+mode+' tests skipped')
            verify_late(mode,source_sha)
            atomic_json(test_marker,{'passed':True,'attempt':str(attempt),
                'attempt_sha256':sha_file(attempt/'complete.json'),
                'log_sha256':sha_file(attempt/'worker.log'),
                'late_source_manifest_sha256':source_sha,'completed_at':now()})
        job['late_source_manifest_sha256']=source_sha
    save_job(path,job)
    _status(mode,monitor)
    attempt=retry_container(monitor,['python','-m','moe_am.five_core_comparison','_worker',
        '--job',str(path)],gpu=mode!='report',label='five-core-'+mode)
    receipt,_=_check_stage(mode)
    atomic_json(EXECUTION/(mode+'.complete.json'),{'passed':True,'attempt':str(attempt),
        'attempt_sha256':sha_file(attempt/'complete.json'),'output_path':str(receipt),
        'output_sha256':sha_file(receipt),'run_config_sha256':sha_file(ROOT/'run_config.json'),
        'completed_at':now()})


def _tests(monitor):
    from .five_core_protocol import verify
    config=verify();_status('pinned_cpu_contract_tests',monitor);results={}
    for name in sorted(config['tests']):
        attempt=retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p',name,'-v'],gpu=False,label='five-core-'+name)
        output=(attempt/'worker.log').read_text()
        if 'skipped=' in output:
            raise ValueError('Pinned CPU scientific tests skipped; see '+str(attempt/'worker.log'))
        verify()
        results[name]={'attempt':str(attempt),'attempt_sha256':sha_file(attempt/'complete.json'),
                       'log_sha256':sha_file(attempt/'worker.log')}
    atomic_json(EXECUTION/'tests.complete.json',{'passed':True,'tests':results,
        'run_config_sha256':sha_file(ROOT/'run_config.json'),'completed_at':now()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=COMMANDS)
    parser.add_argument('--job',type=Path)
    args=parser.parse_args()
    if args.command=='_worker':
        if args.job is None:parser.error('_worker requires --job')
        _worker(read_json(args.job));return
    if args.command=='status':
        print(json.dumps(status(),ensure_ascii=False,indent=2));return
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    with (ROOT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            budget(128 << 20)
            with Monitor(directory=EXECUTION/'guard') as monitor:
                configure(monitor,ROOT,MODEL)
                if args.command in ('audit','prepare'):
                    _prepare(monitor,args.command);return
                if not (ROOT/'source_manifest.json').is_file() or not (ROOT/'sidecars.complete.json').is_file():
                    _prepare(monitor,'prepare')
                from .five_core_protocol import freeze, verify
                freeze();verify()
                test_receipt=EXECUTION/'tests.complete.json'
                if (not test_receipt.exists() or read_json(test_receipt).get('run_config_sha256')!=sha_file(ROOT/'run_config.json')):
                    _tests(monitor)
                if args.command=='run':
                    for mode in ('smoke','accuracy','replay','validate','requests','native','original_times','profile','report'):
                        _stage(monitor,mode)
                    _status('complete',monitor)
                else:
                    mode={'request':'requests'}.get(args.command,args.command)
                    _stage(monitor,mode)
                    if mode=='native':_stage(monitor,'original_times')
                    _status(mode+'_complete',monitor)
        except BaseException as exc:
            _status('stopped_error',error_type=type(exc).__name__,error=str(exc))
            raise


if __name__=='__main__':main()
