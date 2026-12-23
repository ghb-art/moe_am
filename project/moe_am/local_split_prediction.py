"""Independent guarded local split-retrieval accuracy campaign."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import shutil
from .common import atomic_json,digest,now,read_json,sha_file,BusinessBusy

ROOT=Path('/opt/moe/data/results/deepseek_local_split_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_local_split_v1')
PROJECT=Path('/opt/moe/project');RUN_LIMIT=512<<20
REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
STAGES=('contracts','prepare','reproduce','smoke','accuracy','report')
FILES=('moe_am/local_split_prediction.py','moe_am/local_split_core.py','moe_am/local_split_kernels.py',
       'moe_am/local_split_worker.py','moe_am/local_split_live.py','moe_am/local_split_report.py',
       'tests/test_local_split_prediction.py')

def protocol():
    return {'schema':'local-split-v1','methods':['joint','split'],'route':'gamma_only',
        'layers':list(range(1,27)),'observation_layers':[2,12,25],'max_decode':64,'max_new_tokens':65,
        'requests':50,'seed':17,'main_excludes_first_decode':True,'bootstrap_requests':2000,
        'layer1_queries':{'attention':'a0','ffn':'current_token_embedding'},
        'layer1_values':{'attention':'a1','ffn':'dense_m0'},
        'queries_other_layers':['a[l-1]','ffn[l-2]'],'values':['a[l]','ffn[l-1]'],
        'split_failure':'failed branch zero; successful branch retained; nonfinite proposal original z',
        'history':'exclude request/group; online 1<=u<=t-1; atomic whole-token commit',
        'tie_break':'exact FP32 score then lexicographic request ID / decode index',
        'smoke_requests':2,'smoke_new_tokens':9,'smoke_methods':['pure','joint','split'],
        'prediction_events_per_request_limit':1664,'performance_experiment':False,
        'cpu_threads':4,'results_total_limit_bytes':24<<30,'new_limit_bytes':RUN_LIMIT,'free_reserve_bytes':20<<30}

def sources():
    from .gamma_gc_request_v1 import verify as previous
    frozen=dict(previous()['sources'])
    for path in FILES:frozen[path]=sha_file(PROJECT/path)
    return dict(sorted(frozen.items()))

@contextmanager
def guard_namespace():
    from . import gamma_async_guard as guard
    from .gamma_gc_budget_guard_v1 import tree_bytes
    old=guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard._tree_bytes
    if old[0].name!='deepseek_gamma_async_system_v1':raise RuntimeError('Nested guard namespace')
    guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard._tree_bytes=ROOT,EXECUTION,RUN_LIMIT,tree_bytes
    try:yield guard
    finally:guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard._tree_bytes=old

def status(phase,**kwargs):
    value={'phase':phase,'updated_at':now(),**kwargs};atomic_json(ROOT/'status.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True);return value

def audit():
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .gamma_gc_request_v1 import ROOT as previous
    from .local_single_pipeline import MODEL
    assert_host_io_cap()
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    if (ROOT/'run_config.json').exists():return verify()
    frozen=sources()
    for name,wanted in frozen.items():
        target=ROOT/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha_file(target)!=wanted:raise ValueError('Old snapshot differs')
        if not target.exists():shutil.copy2(PROJECT/name,target)
    config={'protocol':protocol(),'sources':frozen,'model_path':str(MODEL),'revision':REVISION,
        'parent_config':str(previous/'system_config.json'),'parent_config_sha256':sha_file(previous/'system_config.json'),
        'old_results_read_only':True,'created_at':now()}
    config['identity']=digest({k:v for k,v in config.items() if k!='created_at'})
    atomic_json(ROOT/'run_config.json',config)
    return config

def verify():
    c=read_json(ROOT/'run_config.json')
    if c['sources']!=sources() or c['protocol']!=protocol():raise ValueError('Frozen source or protocol differs')
    if sha_file(c['parent_config'])!=c['parent_config_sha256']:raise ValueError('Parent identity changed')
    for path,wanted in c['sources'].items():
        if sha_file(ROOT/'source_snapshot'/path)!=wanted:raise ValueError('Snapshot source changed')
    return c

def complete(stage):
    p=ROOT/stage/'complete.json'
    if not p.exists():return None
    d=read_json(p);c=verify()
    if not d.get('passed') or d['identity']!=c['identity']:raise ValueError('Stage identity differs')
    for rel,wanted in d['outputs'].items():
        q=ROOT/rel
        if q.is_symlink() or not q.resolve().is_relative_to(ROOT.resolve()) or sha_file(q)!=wanted:
            raise ValueError('Stage output missing or changed: '+rel)
    return d

def run_phase(stage):
    from .local_single_pipeline import MODEL
    from .history_prediction import configure
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_fullgpu_exit_guard_v3 import installed
    c=verify();done=complete(stage)
    if done:
        receipt=read_json(ROOT/'receipts'/(stage+'.json'))
        if receipt['stage_sha256']!=sha_file(ROOT/stage/'complete.json'):raise ValueError('Stage/guard binding differs')
        return done
    gpu=stage not in ('contracts','prepare','report')
    with guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=16<<20)
            status('waiting_'+stage,identity=c['identity'],lease_path=str(monitor.path));monitor.wait(gpu=gpu)
            job={'stage':stage,'identity':c['identity'],'model_path':str(MODEL),'model_revision':REVISION,
                 'lease_path':str(monitor.path),'output_dir':str(ROOT),'execution_dir':str(EXECUTION)}
            path=EXECUTION/'jobs'/(stage+'.json');atomic_json(path,job)
            argv=['env','-u','OMP_WAIT_POLICY','python3','-m','moe_am.local_split_worker','--job',str(path)]
            try:
                status(stage+'_running',identity=c['identity'],lease_path=str(monitor.path))
                if gpu:
                    with installed(guard,EXECUTION/('exit_'+stage+'.json'),lambda:guard.guard.running_allowed(monitor.state)):
                        attempt=guard.run_gpu_container(monitor,argv,label='local-split-'+stage)
                else:attempt=run_cpu_container(monitor,argv,label='local-split-'+stage)
                result=complete(stage)
                if result is None:raise RuntimeError('Worker did not commit')
                release=read_json(attempt/'release.json')
                if not release.get('released') or (gpu and not release.get('gpu_release',{}).get('verified')):
                    raise RuntimeError('Resource release is unverified')
                atomic_json(ROOT/'receipts'/(stage+'.json'),{'passed':True,'stage_sha256':sha_file(ROOT/stage/'complete.json'),
                    'attempt':str(attempt),'attempt_sha256':sha_file(attempt/'complete.json'),
                    'release_sha256':sha_file(attempt/'release.json'),'completed_at':now()})
                status(stage+'_complete',identity=c['identity']);return result
            except BusinessBusy:
                if (ROOT/stage/'complete.json').exists():raise RuntimeError('Interrupted commit requires audit')
                monitor.rearm()

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('audit','smoke','accuracy','report','run','status'))
    cmd=p.parse_args().command
    if cmd=='status':
        s=read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started'}
        s['completed_stages']=[p.parent.name for p in ROOT.glob('*/complete.json')]
        print(json.dumps(s,ensure_ascii=False));return
    c=audit()
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            end={'audit':'prepare','smoke':'smoke','accuracy':'accuracy','report':'report','run':'report'}[cmd]
            for stage in STAGES:
                run_phase(stage)
                if stage==end:break
            if end=='report':status('complete',identity=c['identity'])
        except BaseException as e:status('stopped_error',error=repr(e));raise

if __name__=='__main__':main()
