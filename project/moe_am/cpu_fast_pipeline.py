"""Incremental execution optimization over the frozen CPU-background campaign.

The original campaign, scientific inputs and completed timing receipts remain
read-only. New smoke/timing data is stored separately; all GPU runs use the
existing platform-priority guard.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import random
import shutil
import uuid

from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_cpu_fast_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_cpu_fast_v1')
TEST_MODULES=('tests.test_cpu_fast_runner','tests.test_cpu_fast_cache',
              'tests.test_cpu_fast_runtime','tests.test_cpu_background_profile_recovery')


def test_sources():
    paths=[Path(__file__),*(Path(__file__).with_name(n) for n in (
        'cpu_fast_runner.py','cpu_fast_cache.py','cpu_fast_runtime.py',
        'cpu_background_profile_recovery.py'))]
    paths += [Path('/opt/moe/project')/(n.replace('.','/')+'.py') for n in TEST_MODULES]
    return {str(p):sha_file(p) for p in paths}


def space(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional>512<<20:
        raise RuntimeError('New execution optimization exceeds512MiB')
    if shutil.disk_usage('/opt/moe/data').free<(20<<30)+additional:
        raise RuntimeError('20GiB disk reserve reached')
    v2_budget(additional,limit_bytes=32<<30)


@contextmanager
def guarded():
    from . import gamma_async_guard as guard,local_single_pipeline as single
    from .gamma_gc_budget_guard_v1 import tree_bytes
    old=(guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard.run_budget,guard.budget,guard._tree_bytes,single.budget)
    guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT=ROOT,EXECUTION,512<<20
    guard._tree_bytes=tree_bytes
    def budget(additional=0,**_):space(additional);return {'checked':True}
    def run_budget(*,output=ROOT,execution=EXECUTION,additional=0,**_):
        if Path(output)!=ROOT or Path(execution)!=EXECUTION:raise ValueError('Unexpected result scope')
        return budget(additional)
    guard.run_budget=run_budget;guard.budget=single.budget=budget
    try:yield guard
    finally:
        (guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard.run_budget,guard.budget,guard._tree_bytes,single.budget)=old


def freeze():
    from .cpu_background import freeze as original_freeze,SOURCES as original_sources
    original_identity=original_freeze()
    names=tuple(original_sources)+('cpu_fast_pipeline.py','cpu_fast_runner.py','cpu_fast_runtime.py','cpu_fast_cache.py')
    sources={n:sha_file(Path(__file__).with_name(n)) for n in names}
    identity=digest({'original_identity':original_identity,'sources':sources,'threads':1,
                     'slots':256,'sample_limit':13000000000,'variants':['runner','cache']})
    config={'identity':identity,'sources':sources,'original_identity':original_identity,
            'threads':1,'slots':256,'sample_limit':13000000000,'at':now()}
    marker=ROOT/'run_config.json'
    if marker.exists():
        if read_json(marker)['identity']!=identity:raise ValueError('Frozen optimized source changed')
    else:
        space(2<<20);ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
        atomic_json(marker,config)
        for name in names:
            dest=EXECUTION/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(Path(__file__).with_name(name),dest)
        # Only tiny verification receipts are copied. The strict output scanner
        # forbids symlinks; all raw traces/history stay at their original paths.
        from .cpu_background_accuracy import ROOT as original_root
        for rel in ('accuracy/summary.json','async_replay/complete.json'):
            target=ROOT/rel;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(original_root/rel,target)
    return identity


def tests():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before=test_sources()
    with guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            try:
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                    'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3','-m','unittest','-v',
                    *TEST_MODULES],label='cpu-fast-contracts')
                break
            except BusinessBusy:monitor.rearm()
    if test_sources()!=before:raise ValueError('Tested source changed during CPU contracts')
    atomic_json(ROOT/'tests.json',{'passed':True,'attempt':str(attempt),'sources':before,
                                  'log_sha256':sha_file(attempt/'worker.log'),'at':now()})


def launch(stages):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .rolling_exit import installed
    identity=freeze()
    tests=read_json(ROOT/'tests.json')
    if not tests.get('passed') or tests.get('sources')!=test_sources():raise ValueError('Current CPU contracts required')
    with guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        for stage,variant,mode,rnd in stages:
            group=digest({'identity':identity,'stage':stage,'variant':variant,'mode':mode,'round':rnd})
            seal=ROOT/variant/stage/mode/str(rnd)/'release_complete.json'
            if seal.exists():
                previous=read_json(seal)
                if previous.get('identity')!=group or not previous.get('passed'):
                    raise ValueError('Existing release identity differs')
                continue
            while True:
                nonce=uuid.uuid4().hex;hint=EXECUTION/'tmp'/('done_'+nonce+'.json')
                job={'stage':stage,'variant':variant,'mode':mode,'round':rnd,'identity':group,
                     'threads':1,'lease_path':str(monitor.path),'model_path':str(MODEL),
                     'attempt_nonce':nonce,'completion_hint':str(hint)}
                path=EXECUTION/'tmp'/('job_'+nonce+'.json');atomic_json(path,job)
                atomic_json(ROOT/'status.json',{'phase':'waiting_gpu',**{k:job[k] for k in ('stage','variant','mode','round')},'at':now()})
                try:
                    with installed(guard,EXECUTION/('exit_'+nonce+'.json'),
                        lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                        nonce=nonce,identity=group,stage=stage):
                        attempt=guard.run_gpu_container(monitor,
                            ['python3','-m','moe_am.cpu_fast_pipeline','worker','--job',str(path)],
                            label='cpu-fast-'+variant+'-'+stage+'-'+mode)
                    release=read_json(attempt/'release.json');done=read_json(attempt/'complete.json')
                    report=read_json(seal.parent/'complete.json')
                    if (not release.get('released') or not release.get('gpu_release',{}).get('verified')
                            or not done.get('passed') or not report.get('passed') or report['identity']!=group):
                        raise RuntimeError('Completion or own GPU release unverified')
                    atomic_json(seal,{'passed':True,'identity':group,'attempt':str(attempt),
                                     'report_sha256':sha_file(seal.parent/'complete.json'),'at':now()})
                    break
                except BusinessBusy:monitor.rearm()


def worker(job):
    from .local_single_thread_worker import configure_environment
    configure_environment(job)
    import gc
    import torch
    torch.set_num_threads(1)
    from . import cpu_background_worker as original
    from .cpu_fast_runtime import installed
    original.ROOT=ROOT/job['variant'];original.space=space
    # The frozen worker checks source verification files below its output root.
    from .cpu_background_accuracy import ROOT as original_root
    for rel in ('accuracy/summary.json','async_replay/complete.json'):
        link=original.ROOT/rel;link.parent.mkdir(parents=True,exist_ok=True)
        if not link.exists():shutil.copyfile(original_root/rel,link)
        elif sha_file(link)!=sha_file(original_root/rel):raise ValueError('Verification receipt differs')
    with installed(job['variant'],job['mode'],torch):result=original.run(job)
    gc.collect();torch.cuda.synchronize()
    if result.get('resources_closed') is not True:raise RuntimeError('Worker resources remain active')
    atomic_json(job['completion_hint'],{'nonce':job['attempt_nonce'],'identity':job['identity'],
                'stage':job['stage'],'resources_closed':True,'at':now()})


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('tests','smoke','benchmark','worker','status'))
    p.add_argument('--variant',choices=('runner','cache'),default='cache');p.add_argument('--job')
    args=p.parse_args()
    if args.command=='worker':worker(read_json(args.job))
    elif args.command=='tests':tests()
    elif args.command=='smoke':launch([('smoke',args.variant,m,0) for m in ('demand','background')])
    elif args.command=='benchmark':
        for mode in ('demand','background'):
            if not read_json(ROOT/args.variant/'smoke'/mode/'0/release_complete.json').get('passed'):
                raise ValueError('Both real smoke arms required')
        modes=['demand','background'];random.Random(17).shuffle(modes)
        launch([('timing',args.variant,m,r) for r in range(3) for m in modes[r%2:]+modes[:r%2]])
    else:
        import json
        print(json.dumps(read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started'}))


if __name__=='__main__':main()
