"""Isolated WildChat readiness optimization; no work starts on import."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil

from .common import atomic_json, check_lease, digest, now, read_json, sha_file

BASE = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_wildchat_ready_v1')
EX = Path('/opt/moe/data/execution/deepseek_wildchat_ready_v1')
MODEL = BASE/'models/DeepSeek-V2-Lite-604d5664'
PRIOR = ROOT.parent/'deepseek_wildchat_system80_v1'
REFERENCE = ROOT.parent/'deepseek_wildchat_system_v1/prepare/complete.json'
CATEGORIES = ('knowledge','math','code','writing','summary','translation','planning','chat')
PHASES = ('audit','accuracy','smoke','timing','diagnose','report')
FILES = tuple('moe_am/wildchat_ready_'+name+'.py' for name in
              ('bench','cpu','schedule','probe','live','report')) + (
    'moe_am/wildchat_ready_cpu.cpp',) + tuple('tests/test_wildchat_ready_'+name+'.py'
                                          for name in ('cpu','schedule','probe','bench'))


def require(ok, message):
    if not ok: raise ValueError(message)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size = tree_bytes(ROOT)+tree_bytes(EX)
    total = tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free = shutil.disk_usage('/opt/moe/data').free
    require(size+additional <= 128<<20 and total+additional <= 36<<30
            and free-additional >= 20<<30, 'New128MiB/global36GiB/free20GiB limit')
    return dict(new_bytes=size, global_bytes=total, free_bytes=free)


def config():
    previous = read_json(PRIOR/'config.json')
    seal = read_json(PRIOR/'final_complete.json')
    require(seal['passed'] and seal['science_complete'], 'Completed prior80 reference required')
    sources = {str(BASE/p):sha_file(BASE/p) for p in FILES}
    retained = {**previous['sources'], **previous['retained']}
    require(all(sha_file(p)==wanted for p,wanted in retained.items()), 'A frozen shared source changed')
    value = dict(sources=sources, retained=retained, prior_seal_sha256=sha_file(PRIOR/'final_complete.json'),
        reference_prepare_path=str(REFERENCE), reference_prepare_sha256=sha_file(REFERENCE),
        inputs_path=previous['inputs_path'], inputs_sha256=previous['inputs_sha256'],
        collection_path=previous['collection_path'], collection_sha256=previous['collection_sha256'],
        request_ids=previous['request_ids'], trial_ids=previous['request_ids'][:8],
        smoke_ids=previous['request_ids'][:2], categories=list(CATEGORIES),
        model_path=str(MODEL), revision=previous['revision'], threads=1, seed=17,
        lead=1, top_k=6, targets=list(range(2,27)), coarse_records=1024, fifo_capacity=64,
        layout=previous['layout'], GPU_sample_target=24_000_000_000, allocator_limit=22_000_000_000,
        arms=['demand','reference','optimized'], rounds=1,
        formal_requests=24, real_smoke_requests=6, separate_warmups=3,
        readiness_requests=16, accuracy_events=124175,
        settings=dict(original_Top6_unchanged=True, score_order='same_topk_values',
            identity_masks='existing_exact_OptimizedFineState',
            demand_submission='retain_actual_SubmittedBatchAdmission',
            new_missing_prefetch_cap=2, window='past_same_target_CPU_progress_conservative'),
        scope='Same80 CPU equivalence; eight-category small live comparison; no old controller resumes')
    value['identity'] = digest(value)
    path = ROOT/'config.json'
    if path.exists(): require(read_json(path)==value, 'Frozen readiness configuration changed')
    else:
        budget(2<<20); atomic_json(path,value)
        for rel in FILES:
            dest=EX/'source'/value['identity']/rel
            dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(BASE/rel,dest)
    return value


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    before = shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space = ROOT,EX,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT=128<<20; yield guard
    finally: shared.ROOT,shared.EXECUTION,shared.space=before


def accepted(phase,cfg):
    from .speculating_experts import usable
    receipt=read_json(ROOT/'receipts'/(phase+'.json'))
    output=ROOT/'phases'/(phase+'.json');value=read_json(output);attempt=Path(receipt['attempt'])
    require(value['passed'] and receipt['passed'] and value['identity']==cfg['identity']
            and receipt['output_sha256']==sha_file(output) and usable(attempt,phase in ('smoke','timing','diagnose')),
            'Actual normal completion/release required')
    return value


def worker(phase,lease):
    import sys
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=config()
    from . import wildchat_ready_live as live
    if phase in ('audit','accuracy'): value=getattr(live,phase)(lease,sys.modules[__name__])
    elif phase=='report':
        from .wildchat_ready_report import report
        value=report(sys.modules[__name__])
    else: value=live.run(phase,lease,sys.modules[__name__])
    require(value['passed'] and config()==cfg, 'Readiness worker identity or result changed')
    budget(1<<20)
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg=config()
    for before in PHASES[:PHASES.index(phase)]: accepted(before,cfg)
    if (ROOT/'receipts'/(phase+'.json')).exists(): accepted(phase,cfg);return
    gpu=phase in ('smoke','timing','diagnose');output=ROOT/'phases'/(phase+'.json')
    atomic_json(ROOT/'status.json',dict(stage='waiting_admission',phase=phase,at=now()))
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MAX_JOBS=1']
            if not gpu: argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.wildchat_ready_bench',phase,'--worker','--lease-path',str(monitor.path)]
            if gpu:
                with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                    attempt=guard.run_gpu_container(monitor,argv,label='wildchat-ready-'+phase)
            else: attempt=run_cpu_container(monitor,argv,label='wildchat-ready-'+phase)
    require(usable(attempt,gpu) and read_json(output)['passed'], 'Readiness phase failed or resources not released')
    atomic_json(ROOT/'receipts'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],attempt=str(attempt),
        output_sha256=sha_file(output), terminal_sha256=sha_file(attempt/'terminal.json'),
        release_sha256=sha_file(attempt/'release.json')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(*PHASES,'run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker: worker(args.command,args.lease_path)
    elif args.command=='status':
        print(json.dumps(read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'stage':'not_started'}))
    elif args.command=='run':
        for phase in PHASES: launch(phase)
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=config()['identity'],automatic_resume=False,at=now()))
        atomic_json(ROOT/'status.json',dict(stage='complete',at=now()))
    else: launch(args.command)


if __name__=='__main__':main()
