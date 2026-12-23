"""Exactly eighty instrumented real requests, one optimized FIFO predictor."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil
import unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file
from . import wildchat_system_bench as old

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_wildchat_system80_v1')
EX=Path('/opt/moe/data/execution/deepseek_wildchat_system80_v1')
MODEL=old.MODEL
CATEGORIES=old.CATEGORIES
CAP=160<<20
PHASES=('audit','run','report')
FILES=tuple('moe_am/wildchat_system80_'+n+'.py' for n in ('bench','live','report'))+tuple(
    'tests/test_wildchat_system80_'+n+'.py' for n in ('bench','live','report'))
TESTS=tuple(n[:-3].replace('/','.') for n in FILES if n.startswith('tests/'))


def require(ok,message):
    if not ok:raise ValueError(message)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional>=0,'Nonnegative reservation required')
    used=tree_bytes(ROOT)+tree_bytes(EX)
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent);free=shutil.disk_usage('/opt/moe/data').free
    require(used+additional<=CAP and total+additional<=36<<30 and free-additional>=20<<30,
            'New160MiB/global36GiB/free20GiB budget reached')
    return dict(new_bytes=used,global_bytes=total,free_bytes=free,new_limit=CAP,
                global_limit=36<<30,disk_reserve=20<<30)


def plan(ids):
    require(len(ids)==len(set(ids))==80,'Exactly80 distinct requests required')
    return [dict(round=0,stream_position=i,request_id=rid,arm='fifo') for i,rid in enumerate(ids)]


def config():
    from .prefetch_first_complete import _merge
    prior=read_json(old.ROOT/'config.json')
    old.accepted('audit',prior);old.accepted('prepare',prior);old.accepted('smoke',prior)
    stopped=old.EX/'recovery/user_stop720.json'
    require(read_json(stopped)['passed'],'The cancelled720-request worker must be released')
    refs=old.ROOT/'prepare/complete.json';reference=read_json(refs)
    require(reference['passed'] and reference['binding']['ordered_request_ids']==prior['request_ids'],
            'Reuse the completed same-order CPU reference')
    sources={str(BASE/name):sha_file(BASE/name) for name in FILES}
    retained=_merge(prior['sources'],prior['retained'])
    require(all(sha_file(p)==wanted for p,wanted in retained.items()),'A frozen shared source changed')
    value=dict(sources=sources,retained=retained,model_path=str(MODEL),revision=prior['revision'],
        reference_config_identity=prior['identity'],reference_prepare_path=str(refs),
        reference_prepare_sha256=sha_file(refs),reference_smoke_sha256=sha_file(old.ROOT/'smoke/complete.json'),
        inputs_path=prior['inputs_path'],inputs_sha256=prior['inputs_sha256'],
        collection_path=prior['collection_path'],collection_sha256=prior['collection_sha256'],
        cancelled_campaign_stop_sha256=sha_file(stopped),request_ids=prior['request_ids'],
        smoke_ids=prior['smoke_ids'],diagnostic_ids=prior['diagnostic_ids'],
        timing_schedule=plan(prior['request_ids']),categories=list(CATEGORIES),
        category_order=list(CATEGORIES),category_cycles=10,seed=17,threads=1,
        methods=['fifo'],rounds=1,total_GPU_requests=80,additional_GPU_warmup_requests=0,
        additional_GPU_smoke_requests=0,coarse_records=1024,fifo_capacity=64,
        lead=1,top_k=6,targets=list(range(2,27)),max_new_tokens=65,max_decode=64,
        layout=prior['layout'],GPU_sample_target=prior['GPU_sample_target'],
        allocator_limit=prior['allocator_limit'],
        scope='Single optimized FIFO80 pass; real per-layer/core/copy diagnostics on these same requests',
        measured_with_probes=True,
        timing_limitation='Request/decode includes diagnostics; no clean-throughput or LRU speedup claim',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value)
    path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Frozen single80 source/configuration changed')
    else:
        budget(2<<20);atomic_json(path,value)
        for name in FILES:
            dest=EX/'source'/value['identity']/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/name,dest)
        order=read_json(old.ROOT/'inputs/request_order.json')
        atomic_json(ROOT/'inputs/request_order.json',dict(identity=value['identity'],
            original_order_sha256=sha_file(old.ROOT/'inputs/request_order.json'),
            category_order=order['category_order'],request_order=order['request_order']))
    return value


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    previous=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=previous


def accepted(phase,cfg):
    from .speculating_experts import usable
    receipt=read_json(ROOT/'receipts'/(phase+'.json'));path=ROOT/'phases'/(phase+'.json')
    value=read_json(path);attempt=Path(receipt['attempt'])
    require(value['passed'] and receipt['passed'] and value['identity']==receipt['identity']==cfg['identity']
        and receipt['output_sha256']==sha_file(path) and usable(attempt,phase=='run')
        and receipt['terminal_sha256']==sha_file(attempt/'terminal.json')
        and receipt['release_sha256']==sha_file(attempt/'release.json'),'Normal actual exit/release required')
    return value


def worker(phase,lease):
    import sys
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=config();experiment=sys.modules[__name__]
    if phase=='audit':
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        require(result.wasSuccessful() and not result.skipped and not torch.cuda.is_initialized(),
                'Single80 CPU contracts must pass without CUDA')
        value=dict(passed=True,tests=result.testsRun,cuda_initialized=False)
    elif phase=='run':
        from .wildchat_system80_live import run
        value=run(lease,experiment)
        require(value['trials']==80 and value['measured_with_probes'],'Exactly80 instrumented requests required')
    elif phase=='report':
        from .wildchat_system80_report import report
        value=report(experiment)
    else:raise ValueError('Unknown phase')
    require(value['passed'] and config()==cfg,'Frozen single80 identity changed')
    budget(1<<20)
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in PHASES,'Unknown single80 phase');cfg=config()
    for before in PHASES[:PHASES.index(phase)]:accepted(before,cfg)
    if (ROOT/'receipts'/(phase+'.json')).exists():accepted(phase,cfg);return
    gpu=phase=='run';output=ROOT/'phases'/(phase+'.json')
    atomic_json(ROOT/'status.json',dict(stage='waiting_admission',phase=phase,at=now()))
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MAX_JOBS=1']
            if not gpu:argv.append('CUDA_VISIBLE_DEVICES=')
            argv+=['python3','-m','moe_am.wildchat_system80_bench',phase,'--worker','--lease-path',str(monitor.path)]
            before=set((EX/'guard/attempts').glob('wildchat-system80-'+phase+'_*'))
            try:
                if gpu:
                    with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                        attempt=guard.run_gpu_container(monitor,argv,label='wildchat-system80-'+phase)
                else:attempt=run_cpu_container(monitor,argv,label='wildchat-system80-'+phase)
            except (BusinessBusy,RuntimeError):
                created=set((EX/'guard/attempts').glob('wildchat-system80-'+phase+'_*'))-before
                valid=[p for p in created if output.exists() and usable(p,gpu)]
                if len(valid)!=1:raise
                attempt=valid[0]
    value=read_json(output)
    require(value['passed'] and value['identity']==cfg['identity'] and usable(attempt,gpu),
            'Actual single80 completion/release failed')
    atomic_json(ROOT/'receipts'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],gpu=gpu,
        attempt=str(attempt),output_sha256=sha_file(output),terminal_sha256=sha_file(attempt/'terminal.json'),
        release_sha256=sha_file(attempt/'release.json')))


def status():
    value=read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else dict(stage='source_in_progress')
    value['phases']=[p for p in PHASES if (ROOT/'receipts'/(p+'.json')).exists()]
    value['requests_submitted']=len(list((ROOT/'timing').glob('round0/fifo/*/complete.json')))
    value['requests_planned']=80
    return value


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=(*PHASES,'campaign','status'))
    p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:worker(a.command,a.lease_path)
    elif a.command=='campaign':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'campaign_complete.json',dict(passed=True,identity=config()['identity'],
            science_complete=True,automatic_resume=False,at=now()))
        atomic_json(ROOT/'status.json',dict(stage='complete',at=now()))
    elif a.command=='status':print(json.dumps(status(),ensure_ascii=False))
    else:launch(a.command)


if __name__=='__main__':main()
