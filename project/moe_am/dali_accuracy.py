"""Protected, resumable DALI gate-input accuracy replay."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import shutil

from .common import atomic_json, digest, now, read_json, sha_file, BusinessBusy

ROOT=Path('/opt/moe/data/results/deepseek_dali_accuracy_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_dali_accuracy_v1')
PROJECT=Path('/opt/moe/project')
PREVIOUS=Path('/opt/moe/data/results/deepseek_local_split_v1')
REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
LIMIT=256<<20
FILES=('moe_am/dali_accuracy.py','moe_am/dali_core.py','moe_am/dali_worker.py',
       'moe_am/dali_report.py','tests/test_dali_core.py')
STAGES=('prepare','calibrate','smoke','accuracy','report')


def protocol():
    return {'schema':'dali-gate-input-v1','revision':REVISION,'requests':50,'decode_steps':64,
        'targets':list(range(1,27)),'main_targets':list(range(2,27)),
        'methods':['zero','fixed','online'],'source':'post_attention_layernorm(z)',
        'layer1':'dense0 post_attention_layernorm(e+a0), separately labeled extension',
        'sum':'FP32 differences, FP64 token-weighted sum, BF16 residual and BF16 addition',
        'route':'native target gate directly, no second normalization',
        'offline':'exclude same request or document group, include only decode >=1',
        'online':'current request completed tokens with 1<=u<=t-1, atomic per-token commit',
        'main_scope':'decode >=1','bootstrap':2000,'seed':17,'output_budget_bytes':LIMIT,
        'global_budget_bytes':24<<30,'free_disk_reserve_bytes':20<<30,'no_performance_or_generation':True}


def sources():return {name:sha_file(PROJECT/name) for name in FILES}


@contextmanager
def guard_namespace():
    from . import gamma_async_guard as guard
    from .gamma_gc_budget_guard_v1 import tree_bytes
    old=guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard._tree_bytes
    if old[0].name!='deepseek_gamma_async_system_v1':raise RuntimeError('Nested guard namespace')
    guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard._tree_bytes=ROOT,EXECUTION,LIMIT,tree_bytes
    try:yield guard
    finally:guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard._tree_bytes=old


def status(phase,**extra):
    d={'phase':phase,'updated_at':now(),**extra};atomic_json(ROOT/'status.json',d)
    print(json.dumps(d,ensure_ascii=False),flush=True)


def audit():
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_split_prediction import verify as previous_verify,complete as previous_complete
    assert_host_io_cap(); p=previous_verify()
    if previous_complete('prepare') is None or previous_complete('accuracy') is None:
        raise ValueError('Prior full trace and accuracy stages must be complete')
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    if (ROOT/'run_config.json').exists():return verify()
    snap=sources()
    for name,sha in snap.items():
        target=ROOT/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha_file(target)!=sha:raise ValueError('Source snapshot already differs')
        if not target.exists():shutil.copy2(PROJECT/name,target)
    old={str(p):sha_file(p) for p in (PREVIOUS/'run_config.json',PREVIOUS/'prepare/complete.json',
         PREVIOUS/'accuracy/complete.json',PREVIOUS/'report/summary.csv')}
    c={'protocol':protocol(),'sources':snap,'previous_identity':p['identity'],'previous_files':old,
       'model_path':str(MODEL),'created_at':now()}
    c['identity']=digest({k:v for k,v in c.items() if k!='created_at'});atomic_json(ROOT/'run_config.json',c)
    return c


def verify():
    c=read_json(ROOT/'run_config.json')
    if c['protocol']!=protocol() or c['sources']!=sources():raise ValueError('Frozen DALI source or protocol changed')
    for name,sha in c['sources'].items():
        if sha_file(ROOT/'source_snapshot'/name)!=sha:raise ValueError('DALI source snapshot changed')
    for name,sha in c['previous_files'].items():
        if sha_file(name)!=sha:raise ValueError('Previous result identity changed')
    return c


def complete(stage):
    path=ROOT/stage/'complete.json'
    if not path.exists():return None
    d=read_json(path);c=verify()
    if d.get('passed') is not True or d.get('identity')!=c['identity'] or d.get('stage')!=stage:
        raise ValueError('Stage identity invalid')
    for rel,sha in d['outputs'].items():
        q=ROOT/rel
        if q.is_symlink() or not q.resolve().is_relative_to(ROOT.resolve()) or sha_file(q)!=sha:
            raise ValueError('Stage output changed: '+rel)
    return d


def stage(name):
    from .history_prediction import configure
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_fullgpu_exit_guard_v3 import installed
    c=verify()
    if complete(name):return
    gpu=name in ('calibrate','smoke','accuracy')
    with guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=24<<20)
            status('waiting_'+name,identity=c['identity'],lease_path=str(monitor.path));monitor.wait(gpu=gpu)
            job={'stage':name,'identity':c['identity'],'lease_path':str(monitor.path),
                 'model_path':str(MODEL),'model_revision':REVISION}
            p=EXECUTION/'jobs'/(name+'.json');atomic_json(p,job)
            argv=['env','-u','OMP_WAIT_POLICY','python3','-m','moe_am.dali_worker','--job',str(p)]
            try:
                status(name+'_running',identity=c['identity'],lease_path=str(monitor.path))
                if gpu:
                    with installed(guard,EXECUTION/('exit_'+name+'.json'),lambda:guard.guard.running_allowed(monitor.state)):
                        attempt=guard.run_gpu_container(monitor,argv,label='dali-'+name)
                else:attempt=run_cpu_container(monitor,argv,label='dali-'+name)
                if complete(name) is None:raise RuntimeError('Stage did not commit')
                release=read_json(attempt/'release.json')
                if not release.get('released') or (gpu and not release.get('gpu_release',{}).get('verified')):
                    raise RuntimeError('Resource release not verified')
                atomic_json(ROOT/'receipts'/(name+'.json'),{'passed':True,'stage_sha256':sha_file(ROOT/name/'complete.json'),
                    'attempt':str(attempt),'attempt_sha256':sha_file(attempt/'complete.json'),
                    'release_sha256':sha_file(attempt/'release.json'),'completed_at':now()})
                status(name+'_complete',identity=c['identity']);return
            except BusinessBusy:
                if (ROOT/name/'complete.json').exists():raise RuntimeError('Interrupted commit needs audit')
                monitor.rearm()


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('audit','prepare','smoke','accuracy','report','run','status'))
    cmd=p.parse_args().command
    if cmd=='status':
        d=read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started'}
        d['completed_stages']=[x for x in STAGES if (ROOT/x/'complete.json').is_file()]
        d['calibration_requests']=len(list((ROOT/'calibrate/requests').glob('*/complete.json')))
        d['accuracy_requests']=len(list((ROOT/'accuracy/requests').glob('*/complete.json')))
        print(json.dumps(d,ensure_ascii=False));return
    c=audit()
    if cmd=='audit':print(json.dumps({'passed':True,'identity':c['identity']}));return
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        end={'prepare':'calibrate','smoke':'smoke','accuracy':'accuracy','report':'report','run':'report'}[cmd]
        try:
            for name in STAGES:
                stage(name)
                if name==end:break
            if end=='report':status('complete',identity=c['identity'])
        except BaseException as e:status('stopped_error',error=repr(e));raise


if __name__=='__main__':main()
