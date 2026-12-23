"""Guarded independent 13 GB CPU-prefetch experiment."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import sys
import uuid

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from .cpu_prefetch_accuracy import ROOT, space

EXECUTION=Path('/opt/moe/data/execution/deepseek_cpu_prefetch_v1')
MODES=('demand','gpu','cpu')


def status(phase=None,**fields):
    path=ROOT/'status.json'
    if phase is not None:atomic_json(path,{'phase':phase,'at':now(),**fields})
    value=read_json(path) if path.exists() else {'phase':'not_started'}
    value['accuracy_requests']=len(list((ROOT/'accuracy/requests').glob('*/complete.json')))
    value['async_replay_requests']=len(list((ROOT/'async_replay').glob('*/complete.json')))
    value['smoke_trials']=len(list((ROOT/'smoke').glob('*/*/*/complete.json')))
    value['timing_trials']=len(list((ROOT/'timing').glob('*/*/*/complete.json')))
    print(json.dumps(value,ensure_ascii=False),flush=True);return value


@contextmanager
def guard_namespace():
    from . import gamma_async_guard as guard,local_single_pipeline as single
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    previous=(guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard.run_budget,guard.budget,
              guard._tree_bytes,single.budget)
    guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT=ROOT,EXECUTION,512<<20
    guard._tree_bytes=tree_bytes
    def shared(additional=0,*,execution=EXECUTION):
        space(additional+tree_bytes(execution));return {'execution_bytes':tree_bytes(execution)}
    def run_budget(*,output=ROOT,execution=EXECUTION,additional=0,check_shared=True):
        if Path(output)!=ROOT or Path(execution)!=EXECUTION:raise ValueError('Unexpected budget scope')
        total=tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional
        if total>512<<20:raise RuntimeError('CPU prefetch exceeds 512 MiB')
        if check_shared:return shared(additional,execution=execution)
        return {'run_bytes':total}
    guard.budget=single.budget=shared;guard.run_budget=run_budget
    try:yield guard
    finally:
        (guard.OUTPUT,guard.EXECUTION,guard.RUN_LIMIT,guard.run_budget,guard.budget,
         guard._tree_bytes,single.budget)=previous


def identity():
    base=Path(__file__).parent
    files=('cpu_prefetch.py','cpu_prefetch_accuracy.py','cpu_prefetch_replay.py','cpu_prefetch_core.py',
           'cpu_prefetch_model.py','cpu_prefetch_live.py','cpu_prefetch_worker.py')
    return digest({'sources':{x:sha_file(base/x) for x in files},
        'accuracy':sha_file(ROOT/'accuracy/summary.json'),
        'replay':sha_file(ROOT/'async_replay/complete.json')})


def worker(job):
    import gc
    import torch
    from . import cpu_prefetch_worker as source
    hint=Path(job['completion_hint']);original=source.atomic_json;pending=[]
    def defer(path,value):
        if Path(path)==hint:pending.append(value)
        else:original(path,value)
    source.atomic_json=defer
    try:
        result=source.run(job)
        if len(pending)!=1 or result.get('resources_closed') is not True:
            raise RuntimeError('Worker did not close its resources')
        gc.collect();torch.cuda.synchronize();atomic_json(hint,pending[0]);return result
    finally:source.atomic_json=original


def launch(stages):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL,REVISION
    from .rolling_exit import installed
    for p in (ROOT/'accuracy/summary.json',ROOT/'async_replay/complete.json'):
        if not read_json(p).get('passed'):raise ValueError('CPU accuracy/replay has not passed')
    EXECUTION.mkdir(parents=True,exist_ok=True);ROOT.mkdir(parents=True,exist_ok=True)
    ident=identity();config=ROOT/'run_config.json'
    source=Path(__file__).parent
    names=('cpu_prefetch.py','cpu_prefetch_accuracy.py','cpu_prefetch_replay.py','cpu_prefetch_core.py',
           'cpu_prefetch_model.py','cpu_prefetch_live.py','cpu_prefetch_worker.py')
    binding={'identity':ident,'revision':REVISION,'history_requests':50,'top_k':6,
             'source_sha256':{name:sha_file(source/name) for name in names},
             'reference_commit':'f7c0eebc9648b0335c2f18a85acf88a438096480',
             'scope':'local retrieval on CPU; Fate execution architecture reference',
             'gpu_sample_limit_bytes':13000000000,'expert_slots':256,'seed':17}
    if config.exists() and read_json(config)!=binding:raise ValueError('Run identity changed')
    if not config.exists():atomic_json(config,binding)
    with guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        for stage,mode,round_index in stages:
            groupid=digest({'run':ident,'stage':stage,'mode':mode,'round':round_index})
            seal=ROOT/stage/mode/str(round_index)/'release_complete.json'
            if seal.exists():
                old=read_json(seal)
                if old.get('identity')!=groupid or old.get('passed') is not True:
                    raise ValueError('Prior group has different identity')
                continue
            while True:
                nonce=uuid.uuid4().hex;hint=EXECUTION/'tmp'/('done_'+nonce+'.json')
                job={'stage':stage,'mode':mode,'round':round_index,'identity':groupid,
                     'lease_path':str(monitor.path),'model_path':str(MODEL),
                     'output_dir':str(ROOT),'attempt_nonce':nonce,'completion_hint':str(hint)}
                path=EXECUTION/'tmp'/('job_'+nonce+'.json');atomic_json(path,job)
                status('waiting_gpu',stage=stage,mode=mode,round=round_index)
                try:
                    with installed(guard,EXECUTION/('exit_'+nonce+'.json'),
                        lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                        nonce=nonce,identity=groupid,stage=stage):
                        attempt=guard.run_gpu_container(monitor,
                            ['python3','-m','moe_am.cpu_prefetch','worker','--job',str(path)],
                            label='cpu-prefetch-'+stage+'-'+mode)
                    release=read_json(attempt/'release.json');done=read_json(attempt/'complete.json')
                    report=read_json(ROOT/stage/mode/str(round_index)/'complete.json')
                    if (not release.get('released') or not release.get('gpu_release',{}).get('verified')
                        or not done.get('passed') or not report.get('passed') or report['identity']!=groupid):
                        raise RuntimeError('Worker completion or GPU release was not verified')
                    atomic_json(seal,{'passed':True,'identity':groupid,'attempt':str(attempt),
                                      'report_sha256':sha_file(ROOT/stage/mode/str(round_index)/'complete.json'),
                                      'at':now()})
                    break
                except BusinessBusy:monitor.rearm()
                except BaseException as error:
                    status('failed',stage=stage,mode=mode,round=round_index,error=repr(error));raise
    status('stages_complete')


def smoke():launch([('smoke',mode,0) for mode in MODES])


def run():
    smoke()
    base=list(MODES);random.Random(17).shuffle(base)
    stages=[]
    for round_index in range(3):
        order=base[round_index:]+base[:round_index]
        stages.extend(('timing',mode,round_index) for mode in order)
    launch(stages)
    from .cpu_prefetch_report import report
    report()
    status('complete')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('smoke','run','report','status','worker'))
    parser.add_argument('--job');args=parser.parse_args()
    if args.command=='worker':worker(read_json(args.job))
    elif args.command=='report':
        from .cpu_prefetch_report import report
        report()
    else:globals()[args.command]()


if __name__=='__main__':main()
