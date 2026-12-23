"""Guarded, resumable nine-cell serial-only GC experiment controller."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import random
import shutil
from .common import atomic_json, digest, now, read_json, sha_file, BusinessBusy

ROOT=Path('/opt/moe/data/results/gamma_gc_request_v1')
EXECUTION=Path('/opt/moe/data/execution/gamma_gc_request_v1')
PROJECT=Path('/opt/moe/project'); RUN_LIMIT=512<<20
REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
METHODS=('Pure','A-S','B-S'); VERSIONS=('A','B','C')
TESTS=('tests.test_gamma_gc_request_v1',)
FILES=('moe_am/gamma_gc_request_v1.py','moe_am/gamma_gc_worker_v1.py','moe_am/gamma_gc_trial_v1.py',
       'moe_am/gamma_gc_lifecycle_v1.py','moe_am/gamma_gc_reuse_v1.py','moe_am/gamma_gc_report_v1.py',
       'moe_am/gamma_gc_budget_guard_v1.py',
       'tests/test_gamma_gc_request_v1.py')

def schedule():
    # A must precede C for same-method peak comparisons. Method order is seeded
    # and Full/gamma alternate order by version; no simultaneous worker pools.
    base=list(METHODS); random.Random(17).shuffle(base)
    return [{'version':v,'method':m} for i,v in enumerate(VERSIONS)
            for m in (base if i%2==0 else list(reversed(base)))]

def protocol():
    from .gamma_async_report import REQUEST_IDS
    return {'methods':list(METHODS),'versions':list(VERSIONS),'worker_order':schedule(),
        'request_ids':list(REQUEST_IDS),'seed':17,'max_new_tokens':65,'max_decode':64,
        'target_layers':list(range(2,27)),'formal_requests':15,'stability_requests':30,
        'warmup_new_tokens':9,'warmup_requests':5,'max_extra_stability_requests':30,
        'gc_policy':{'request_end_generation':0,'full_after_requests':8,'full_after_rss_growth_bytes':128<<20,
                     'full_at_segment_end':True,'restore_original_state':True},
        'slots':{'predictions':1600,'protocol':1728,'no_in_request_reuse':True},
        'cpu_threads':4,'all_model_parameters_cuda_bytes':31412968448,
        'numerics':'frozen native BF16; same original A/B Graphs and serial CPU-ID consumer',
        'memory_acceptance':'C peak no greater than A same method; uncertain increase rejects reuse',
        'timing':'request text-ready; prediction CPU-ready; independent inclusive continuous wall',
        'new_artifact_limit_bytes':RUN_LIMIT,'total_results_limit_bytes':24<<30,'free_disk_reserve_bytes':20<<30}

def sources():
    from .gamma_fullgpu_tail_controller_v1 import sources as previous
    out=previous()
    for name in FILES: out[name]=sha_file(PROJECT/name)
    return dict(sorted(out.items()))

@contextmanager
def guard_namespace():
    from . import gamma_async_guard as guard
    old=guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT
    old_scanner=guard._tree_bytes
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if old[0].name!='deepseek_gamma_async_system_v1': raise RuntimeError('Nested guard binding')
    guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT=ROOT,EXECUTION,RUN_LIMIT
    guard._tree_bytes=tree_bytes
    try: yield guard
    finally:
        guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT=old
        guard._tree_bytes=old_scanner

def status(phase,**extra):
    value={'phase':phase,'updated_at':now(),**extra}; atomic_json(ROOT/'status.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True); return value

def verify():
    c=read_json(ROOT/'system_config.json')
    if c['sources']!=sources() or c['protocol']!=protocol(): raise ValueError('Frozen source/protocol changed')
    for path,wanted in c['sources'].items():
        if sha_file(ROOT/'source_snapshot'/path)!=wanted: raise ValueError('Frozen snapshot changed')
    return c

def audit():
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .gamma_fullgpu_tail_controller_v1 import prior_bindings
    assert_host_io_cap(); ROOT.mkdir(exist_ok=True,parents=True); EXECUTION.mkdir(exist_ok=True,parents=True)
    if (ROOT/'system_config.json').exists(): return verify()
    frozen=sources(); prior=prior_bindings()
    for name,wanted in frozen.items():
        dest=ROOT/'source_snapshot'/name; dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and sha_file(dest)!=wanted: raise ValueError('Existing snapshot differs')
        if not dest.exists(): shutil.copy2(PROJECT/name,dest)
    config={'schema':'gamma-gc-request-v1','sources':frozen,'prior':prior,'protocol':protocol(),
            'model_revision':REVISION,'cpu_quota':4,'memory_limit_bytes':64<<30,
            'old_sources_unchanged':True,'created_at':now()}
    config['identity']=digest({k:v for k,v in config.items() if k!='created_at'})
    atomic_json(ROOT/'system_config.json',config)
    atomic_json(ROOT/'source_manifest.json',{'files':frozen,'no_git':True,'snapshot':str(ROOT/'source_snapshot')})
    return config

def marker(stage): return ROOT/stage/'complete.json'
def stage_complete(stage):
    if not marker(stage).exists(): return None
    out=read_json(marker(stage)); config=verify()
    if not out.get('passed') or out.get('identity')!=config['identity']: raise ValueError('Stage identity differs')
    for name,wanted in out['outputs'].items():
        p=ROOT/name
        if p.is_symlink() or not p.resolve().is_relative_to(ROOT.resolve()) or sha_file(p)!=wanted:
            raise ValueError('Stage output differs: '+name)
    return out

def run_phase(stage):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .gamma_fullgpu_exit_guard_v3 import installed
    from .c4_guarded_docker_v1 import run_cpu_container
    config=verify(); done=stage_complete(stage)
    if done:
        r=read_json(ROOT/'receipts'/(stage+'.json'))
        if sha_file(marker(stage))!=r['stage_sha256']: raise ValueError('Guard receipt differs')
        return done
    with guard_namespace() as guard, guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            guard.run_budget(output=ROOT,execution=EXECUTION,additional=8<<20)
            status('waiting_'+stage,identity=config['identity'],lease_path=str(monitor.path))
            gpu=stage!='contracts'; monitor.wait(gpu=gpu)
            job={'stage':stage,'identity':config['identity'],'model_path':str(MODEL),'model_revision':REVISION,
                 'lease_path':str(monitor.path),'output_dir':str(ROOT),'execution_dir':str(EXECUTION)}
            path=EXECUTION/'jobs'/(stage+'.json'); atomic_json(path,job)
            try:
                status(stage+'_running',identity=config['identity'],lease_path=str(monitor.path))
                if gpu:
                    with installed(guard,EXECUTION/('exit_'+stage+'.json'),lambda:guard.guard.running_allowed(monitor.state)):
                        attempt=guard.run_gpu_container(monitor,['env','-u','OMP_WAIT_POLICY','python3','-m',
                            'moe_am.gamma_gc_worker_v1','--job',str(path)],label='gamma-gc-'+stage.lower())
                else:
                    attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m',
                        'moe_am.gamma_gc_worker_v1','--job',str(path)],label='gamma-gc-contracts')
                result=stage_complete(stage)
                if result is None: raise RuntimeError('Worker did not commit stage')
                release=read_json(attempt/'release.json')
                if release.get('released') is not True or (gpu and release.get('gpu_release',{}).get('verified') is not True):
                    raise RuntimeError('Worker resource release unverified')
                atomic_json(ROOT/'receipts'/(stage+'.json'),{'passed':True,'stage_sha256':sha_file(marker(stage)),
                    'guard_attempt':str(attempt),'guard_complete_sha256':sha_file(attempt/'complete.json'),
                    'guard_release_sha256':sha_file(attempt/'release.json'),'completed_at':now()})
                status(stage+'_complete',identity=config['identity']); return result
            except BusinessBusy:
                if marker(stage).exists(): raise RuntimeError('Preemption during commit needs independent review')
                monitor.rearm()

def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=('audit','trace','smoke','equivalence','benchmark','report','run','status'))
    cmd=p.parse_args().command
    if cmd=='status':
        value=read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started'}
        value['completed_stages']=[str(x.parent.relative_to(ROOT)) for x in ROOT.glob('*/complete.json')]
        print(json.dumps(value,ensure_ascii=False)); return
    audit()
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if cmd=='audit': run_phase('contracts')
            elif cmd in ('smoke','trace','equivalence'): run_phase(cmd)
            elif cmd=='report':
                from .gamma_gc_report_v1 import report
                report()
            else:
                for stage in ('contracts','smoke','equivalence','trace'): run_phase(stage)
                for cell in schedule(): run_phase('benchmark_'+cell['version']+'_'+cell['method'])
                from .gamma_gc_report_v1 import report
                report(); status('complete',identity=verify()['identity'])
        except BaseException as e:
            status('stopped_error',error=repr(e)); raise

if __name__=='__main__': main()
