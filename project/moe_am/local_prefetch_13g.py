"""Guarded, resumable 13 GB pinned-LRU experiment entry point."""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
import shutil

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file

PROJECT=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_local_prefetch_13g_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_local_prefetch_13g_v1')
REV='604d5664dddd88a0433dbae533b7fe9472482de0'
STAGES=('contracts','smoke','count','timing','report')
SOURCES=('moe_am/local_prefetch_13g.py','moe_am/local_prefetch_13g_core.py',
         'moe_am/local_prefetch_13g_pinned.py','moe_am/local_prefetch_13g_runtime.py',
         'moe_am/local_prefetch_13g_worker.py','moe_am/local_prefetch_13g_report.py',
         'tests/test_local_prefetch_13g_core.py')


def set_status(phase, **extra):
    result={'phase':phase,'updated_at':now(),**extra}
    atomic_json(ROOT/'status.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


def audit():
    from .gamma_13g_system_v2 import _sources, _prior
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    assert_host_io_cap()
    prior=_prior();sources=_sources()
    for name in SOURCES:
        path=PROJECT/name
        if path.is_symlink() or not path.is_file():raise ValueError('Missing experiment source '+name)
        sources[name]=sha_file(path)
    full=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1/accuracy/full_devices/complete.json')
    receipt=read_json(full)
    if not receipt.get('passed'):raise ValueError('Fifty-request gamma reference incomplete')
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    config={'revision':REV,'sampled_gpu_target_bytes':13_000_000_000,
        'allocator_limit_bytes':11_000_000_000,'hard_gpu_limit':False,
        'slots':256,'expert_bytes':17_301_504,'pinned_expert_bytes':26*64*17_301_504,
        'policies':['demand','prefetch'],'target_layers':list(range(2,27)),
        'prefetch':'all missing predicted IDs in ascending expert-ID order',
        'predictor':'GPU Graph M1 gamma-only; one layer ahead',
        'requests_count':50,'timing_requests':5,'timing_rounds':3,'seed':17,
        'cache_initial_state':'cold per request; prefill fills cache',
        'run_limit_bytes':512<<20,'total_limit_bytes':24<<30,'free_reserve_bytes':20<<30,
        'prior':prior,'gamma_reference_sha256':sha_file(full),'sources':dict(sorted(sources.items()))}
    config['identity']=digest(config);path=ROOT/'run_config.json'
    if path.exists() and read_json(path)!=config:
        raise ValueError('Existing run configuration differs; preserve it and create a new identity')
    for name,wanted in config['sources'].items():
        destination=ROOT/'source_snapshot'/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists() and sha_file(destination)!=wanted:
            raise ValueError('Existing source snapshot differs: '+name)
        if not destination.exists():shutil.copy2(PROJECT/name,destination)
    atomic_json(path,config)
    atomic_json(ROOT/'audit/complete.json',{'identity':config['identity'],'passed':True,
        'config_sha256':sha_file(path),'sources':len(sources),'completed_at':now()})
    return config


def verify():
    config=read_json(ROOT/'run_config.json');audit_receipt=read_json(ROOT/'audit/complete.json')
    if not audit_receipt.get('passed') or audit_receipt.get('identity')!=config.get('identity') or \
            audit_receipt.get('config_sha256')!=sha_file(ROOT/'run_config.json'):
        raise ValueError('Experiment audit receipt differs')
    full=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1/accuracy/full_devices/complete.json')
    if sha_file(full)!=config['gamma_reference_sha256']:raise ValueError('Gamma reference changed')
    for name,wanted in config['sources'].items():
        if sha_file(PROJECT/name)!=wanted or sha_file(ROOT/'source_snapshot'/name)!=wanted:
            raise ValueError('Frozen source changed: '+name)
    return config


def completed(stage, config):
    path=ROOT/stage/'complete.json'
    if not path.exists():return False
    value=read_json(path)
    if not value.get('passed') or value.get('identity')!=config['identity']:
        raise ValueError('Existing stage receipt differs: '+stage)
    if stage in ('smoke','count','timing'):
        wanted={'smoke':4,'count':100,'timing':30}[stage]
        if value.get('trials')!=wanted or len(list((ROOT/stage/'requests').glob('*/complete.json')))!=wanted:
            raise ValueError('Stage trial count differs: '+stage)
    return True


def run(requested='run'):
    from . import dali_accuracy
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_fullgpu_exit_guard_v3 import installed
    if requested not in ('run',*STAGES):raise ValueError('Unknown stage')
    config=verify() if (ROOT/'run_config.json').exists() else audit()
    stages=STAGES if requested=='run' else (requested,)
    for stage in stages:
        for dependency in STAGES[:STAGES.index(stage)]:
            if dependency not in stages and not completed(dependency,config):
                raise ValueError('Required previous stage incomplete: '+dependency)
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            for stage in stages:
                if completed(stage,config):continue
                while True:
                    verify();guard.run_budget(output=ROOT,execution=EXECUTION,additional=32<<20)
                    set_status('waiting_'+stage,identity=config['identity'],lease_path=str(monitor.path))
                    try:
                        if stage in ('contracts','report'):
                            job={'identity':config['identity'],'output_dir':str(ROOT),'lease_path':str(monitor.path)}
                            path=EXECUTION/'jobs'/f'{stage}.json';path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,job)
                            argv=(['python3','-m','unittest','tests.test_local_prefetch_13g_core',
                                'tests.test_deepseek_13gb_native_smoke_v5','tests.test_gamma_13g_dispatch_v2',
                                'tests.test_expert_cache_runtime','-v'] if stage=='contracts' else
                                ['python3','-m','moe_am.local_prefetch_13g_report','--job',str(path)])
                            attempt=run_cpu_container(monitor,argv,label='local-prefetch-13g-'+stage)
                            if not read_json(attempt/'release.json').get('released'):
                                raise RuntimeError('CPU container release is unverified')
                            if stage=='contracts':atomic_json(ROOT/stage/'complete.json',{
                                'identity':config['identity'],'passed':True,
                                'log_sha256':sha_file(attempt/'worker.log'),'completed_at':now()})
                        else:
                            monitor.wait(gpu=True)
                            job={'identity':config['identity'],'stage':stage,'revision':REV,
                                'model_revision':REV,'model_path':str(MODEL),'output_dir':str(ROOT),
                                'execution_dir':str(EXECUTION),'lease_path':str(monitor.path),'gpu':True}
                            path=EXECUTION/'jobs'/f'{stage}.json';path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,job)
                            set_status(stage+'_running',identity=config['identity'],lease_path=str(monitor.path))
                            with installed(guard,EXECUTION/(stage+'_gpu_release.json'),
                                           lambda:guard.guard.running_allowed(monitor.state)):
                                attempt=guard.run_gpu_container(monitor,
                                    ['python3','-m','moe_am.local_prefetch_13g_worker','--job',str(path)],
                                    label='local-prefetch-13g-'+stage)
                            release=read_json(attempt/'release.json')
                            if not release.get('released') or not release.get('gpu_release',{}).get('verified'):
                                raise RuntimeError('GPU release is unverified')
                        if not completed(stage,config):raise RuntimeError('Worker receipt missing: '+stage)
                        break
                    except BusinessBusy:
                        monitor.rearm()
            set_status('complete' if requested=='run' else requested+'_complete',identity=config['identity'])
    except BaseException as exc:
        set_status('stopped_error',identity=config['identity'],error=repr(exc));raise
    finally:
        dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


def status():
    path=ROOT/'status.json';result=read_json(path) if path.exists() else {'phase':'not_started'}
    for stage in ('smoke','count','timing'):
        result[stage+'_trials_complete']=len(list((ROOT/stage/'requests').glob('*/complete.json')))
    print(json.dumps(result,ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('audit','smoke','count','timing','report','run','status'))
    args=parser.parse_args()
    if args.command=='status':status()
    elif args.command=='audit':audit()
    else:
        EXECUTION.mkdir(parents=True,exist_ok=True)
        with (EXECUTION/'controller.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args.command)


if __name__=='__main__':main()
