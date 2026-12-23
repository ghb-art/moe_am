"""Guarded replacement campaign: demand, model-owned and background prefetch."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import random
import shutil
import uuid

from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file
from .cpu_background_accuracy import ROOT,space

EXECUTION=Path('/opt/moe/data/execution/deepseek_cpu_background_v1')
MODES=('demand','owner','background')
SOURCES=('cpu_background.py','cpu_background_accuracy.py','cpu_background_replay.py',
         'cpu_background_cache.py','cpu_background_runtime.py','cpu_background_actor.py',
         'cpu_background_model.py','cpu_background_inputs.py','cpu_background_live.py','cpu_background_worker.py',
         'cpu_background_profile.py','cpu_prefetch_core.py','cpu_prefetch_live.py')


def status(phase=None,**fields):
    import json
    path=ROOT/'status.json'
    if phase is not None:atomic_json(path,{'phase':phase,'at':now(),**fields})
    value=read_json(path) if path.exists() else {'phase':'not_started'}
    for stage in ('accuracy','async_replay'):
        value[stage+'_complete']=(ROOT/stage/('summary.json' if stage=='accuracy' else 'complete.json')).exists()
    for stage in ('smoke','timing'):
        value[stage+'_requests']=len(list((ROOT/stage).glob('*/*/*/complete.json')))
    print(json.dumps(value,ensure_ascii=False),flush=True);return value


@contextmanager
def guarded():
    from . import gamma_async_guard as guard,local_single_pipeline as single
    from .gamma_gc_budget_guard_v1 import tree_bytes
    previous=(guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard.run_budget,guard.budget,guard._tree_bytes,single.budget)
    guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT=ROOT,EXECUTION,512<<20
    guard._tree_bytes=tree_bytes
    def budget(additional=0,**_):
        used=tree_bytes(EXECUTION);space(additional+used)
        return {'execution_bytes':used}
    def run_budget(*,output=ROOT,execution=EXECUTION,additional=0,check_shared=True):
        if Path(output)!=ROOT or Path(execution)!=EXECUTION:raise ValueError('Unexpected resource scope')
        if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional>512<<20:raise RuntimeError('New run exceeds 512 MiB')
        return budget(additional) if check_shared else {'checked':True}
    guard.budget=single.budget=budget;guard.run_budget=run_budget
    try:yield guard
    finally:
        (guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard.run_budget,guard.budget,guard._tree_bytes,single.budget)=previous


def freeze():
    from .local_single_pipeline import REVISION
    for path in (ROOT/'accuracy/summary.json',ROOT/'async_replay/complete.json'):
        receipt=read_json(path)
        if receipt.get('passed') is not True or receipt.get('events')!=80000:
            raise ValueError('Complete serial and asynchronous CPU validation required')
    base=Path(__file__).parent;sources={name:sha_file(base/name) for name in SOURCES}
    content={'sources':sources,'accuracy_sha256':sha_file(ROOT/'accuracy/summary.json'),
             'replay_sha256':sha_file(ROOT/'async_replay/complete.json'),'threads':1,
             'revision':REVISION,'expert_slots':256,'gpu_sample_limit_bytes':13000000000,
             'seed':17,'modes':list(MODES),'timing_requests':5,'rounds':3,
             'reference':'FineMoE 80717e96e6f52aaad6032b8844d6973a2daccca6; Apache-2.0; architecture only'}
    content['identity']=digest(content);path=ROOT/'run_config.json'
    if path.exists() and read_json(path)!=content:raise ValueError('Frozen campaign source differs')
    if not path.exists():
        space(2<<20);atomic_json(path,content)
        for name in SOURCES:
            dest=EXECUTION/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(base/name,dest)
    return content['identity']


def launch(stages):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .rolling_exit import installed
    ident=freeze();EXECUTION.mkdir(parents=True,exist_ok=True)
    with guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        for stage,mode,rnd in stages:
            group=digest({'run':ident,'stage':stage,'mode':mode,'round':rnd})
            seal=ROOT/stage/mode/str(rnd)/'release_complete.json'
            if seal.exists():
                if read_json(seal).get('identity')!=group or not read_json(seal).get('passed'):
                    raise ValueError('Prior stage identity differs')
                continue
            while True:
                nonce=uuid.uuid4().hex;hint=EXECUTION/'tmp'/('done_'+nonce+'.json')
                job={'stage':stage,'mode':mode,'round':rnd,'identity':group,'threads':1,
                     'lease_path':str(monitor.path),'model_path':str(MODEL),
                     'attempt_nonce':nonce,'completion_hint':str(hint)}
                path=EXECUTION/'tmp'/('job_'+nonce+'.json');atomic_json(path,job)
                status('waiting_gpu',stage=stage,mode=mode,round=rnd)
                try:
                    with installed(guard,EXECUTION/('exit_'+nonce+'.json'),
                        lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                        nonce=nonce,identity=group,stage=stage):
                        attempt=guard.run_gpu_container(monitor,
                            ['python3','-m','moe_am.cpu_background','worker','--job',str(path)],
                            label='cpu-background-'+stage+'-'+mode)
                    release=read_json(attempt/'release.json');done=read_json(attempt/'complete.json')
                    report=read_json(ROOT/stage/mode/str(rnd)/'complete.json')
                    if (not release.get('released') or not release.get('gpu_release',{}).get('verified')
                            or not done.get('passed') or not report.get('passed') or report['identity']!=group):
                        raise RuntimeError('Stage completion or own GPU release not confirmed')
                    atomic_json(seal,{'passed':True,'identity':group,'attempt':str(attempt),
                                     'report_sha256':sha_file(ROOT/stage/mode/str(rnd)/'complete.json'),'at':now()})
                    break
                except BusinessBusy:monitor.rearm()
                except BaseException as error:
                    status('failed',stage=stage,mode=mode,round=rnd,error=repr(error));raise


def worker(job):
    from .local_single_thread_worker import configure_environment
    configure_environment(job)
    import gc
    import torch
    torch.set_num_threads(1)
    from .cpu_background_worker import run as execute
    result=execute(job);gc.collect();torch.cuda.synchronize()
    if result.get('resources_closed') is not True:raise RuntimeError('Worker resources remain active')
    atomic_json(job['completion_hint'],{'nonce':job['attempt_nonce'],'identity':job['identity'],
                'stage':job['stage'],'resources_closed':True,'at':now()})


def smoke():launch([('smoke',m,0) for m in MODES])


def run():
    smoke();order=list(MODES);random.Random(17).shuffle(order)
    launch([('timing',m,r) for r in range(3) for m in order[r:]+order[:r]])
    launch([('profile','background',0)])
    from .cpu_background_report import report
    report();status('complete')


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('smoke','run','report','status','worker'))
    p.add_argument('--job');args=p.parse_args()
    if args.command=='worker':worker(read_json(args.job))
    elif args.command=='report':
        from .cpu_background_report import report
        report()
    else:globals()[args.command]()


if __name__=='__main__':main()
