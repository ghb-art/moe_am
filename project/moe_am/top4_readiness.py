"""Independent, nonblocking readiness diagnosis for the sealed native Top4 policy."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil
import unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_top4_readiness_v1')
EX=Path('/opt/moe/data/execution/deepseek_top4_readiness_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PARENT=ROOT.parent/'deepseek_prefetch_residual_fused_system_v1'
CONFIRMATION=EX.parent/'deepseek_prefetch_residual_fused_v1/future_confirmation_requests.json'
CONFIRMATION_SHA256='08461ad80d26ae5dee5a0e32d288a67b979d00874990ff28af88bf64d0312455'
CAP=12<<20
PHASES=('audit','diagnose','report')
FILES=('moe_am/top4_readiness.py','moe_am/top4_readiness_probe.py',
       'moe_am/top4_readiness_gpu.py','moe_am/top4_readiness_report.py',
       'tests/test_top4_readiness.py','tests/test_top4_readiness_probe.py',
       'tests/test_top4_readiness_gpu.py','tests/test_top4_readiness_report.py')
TESTS=('tests.test_top4_readiness','tests.test_top4_readiness_probe',
       'tests.test_top4_readiness_gpu','tests.test_top4_readiness_report')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .prefetch_residual_bench import JOINT
    if type(additional) is not int or additional<0:
        raise ValueError('Expected nonnegative artifact reservation')
    counts={p.name:tree_bytes(p)+tree_bytes(EX.parent/p.name) for p in (*JOINT,ROOT)}
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if (counts[ROOT.name]+additional>CAP or sum(counts.values())+additional>128<<20
            or total+additional>36<<30 or free-additional<20<<30):
        raise RuntimeError('Diagnostic12MiB, joint128MiB, global36GiB or free20GiB protection reached')
    return dict(new_bytes=counts[ROOT.name],joint_bytes=sum(counts.values()),
                joint_roots=counts,global_bytes=total,free_bytes=free)


def parent_evidence():
    from .prefetch_residual_bench import config as parent_config,data_evidence
    previous=parent_config()
    sealed=read_json(PARENT/'final_complete.json')
    if not sealed['passed'] or sha_file(PARENT/'final_complete.json')!='efe980aed6d5e2b36547d50ac883023afe1648393bf18ceca3c3e706f7b0618e':
        raise ValueError('Sealed final policy proof differs')
    retained=dict(previous['retained'])
    retained.update(previous['sources'])
    if any(sha_file(path)!=sha for path,sha in retained.items()):
        raise ValueError('Sealed source changed')
    return dict(parent_identity=previous['identity'],retained=retained,
                parent_final_sha256=sha_file(PARENT/'final_complete.json'),
                parent_policy_sha256=sha_file(PARENT/'validated_policy.json'),**data_evidence())


def config():
    value=dict(sources={str(BASE/p):sha_file(BASE/p) for p in FILES},**parent_evidence(),
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',seed=17,threads=1,
        method='Sealed native CPU residual fusion, oneahead score-Top4, full50 history',
        slots=310,resident_layer=1,GPU_sample_target=13000000000,allocator_limit=11000000000,
        target_layers=list(range(2,27)),prefetch_prefix=4,native_topk=6,
        checkpoints=['gate_pre_cpu_cutoff','native_ids_ready_before_demand'],
        primary_checkpoint='native_ids_ready_before_demand',
        secondary_boundary='Gate-pre CPU hook before native Gate launch; not a GPU completion timestamp',
        readiness='All four predicted experts mapped, generation-correct and copy complete at checkpoint, including cached experts',
        denominator='Every actual decode token x target layer; no prediction and unknown retained, no native Top6 selection filter',
        diagnostic_only=True,formal_timing_rerun=False,smoke_requests=2,smoke_decode=8,
        warmup_requests=1,warmup_decode=8,diagnostic_requests=5,diagnostic_rounds=1,
        artifact_limit=CAP,joint_limit=128<<20,global_limit=36<<30,disk_reserve=20<<30)
    value=json.loads(json.dumps(value));value['identity']=digest(value)
    path=ROOT/'config.json'
    if path.exists():
        if read_json(path)!=value:raise ValueError('Frozen Top4 diagnostic source/config changed')
    else:
        budget();atomic_json(path,value)
        for name in FILES:
            dest=EX/'source'/value['identity']/name
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,dest)
    return value


def prediction_reference(arm,rid):
    if arm!='native':raise ValueError('This diagnosis runs the final native policy only')
    from .prefetch_residual_bench import prediction_reference as old
    return old('native',rid)


def save(path,value):
    from .fate_paper_run import save as write
    write(path,value)


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    previous=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=previous


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=config();check_lease(lease)
    if phase=='audit':
        suite=unittest.defaultTestLoader.loadTestsFromNames(TESTS)
        tests=unittest.TextTestRunner(verbosity=2).run(suite)
        if not tests.wasSuccessful() or tests.skipped or torch.cuda.is_initialized():
            raise RuntimeError('Readiness CPU contracts failed or initialized CUDA')
        value=dict(passed=True,tests=tests.testsRun,cuda_initialized=False)
    elif phase=='diagnose':
        from .top4_readiness_gpu import run
        value=run(phase,lease)
    elif phase=='report':
        from .top4_readiness_report import report
        value=report()
        if torch.cuda.is_initialized():raise RuntimeError('CPU report initialized CUDA')
    else:raise ValueError('Unknown stage')
    if not value['passed'] or config()!=cfg:raise ValueError('Diagnostic result/config failed')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg=config();gpu=phase=='diagnose'
    out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof=read_json(seal)
        if not proof['passed'] or proof['identity']!=cfg['identity'] or proof['output_sha256']!=sha_file(out):
            raise ValueError('Diagnostic stage receipt changed')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.top4_readiness',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'progress.json',dict(stage='waiting_'+phase,at=now()))
                previous=set((EX/'guard/attempts').glob('top4ready-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                            attempt=guard.run_gpu_container(monitor,argv,label='top4ready-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='top4ready-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    created=set((EX/'guard/attempts').glob('top4ready-'+phase+'_*'))-previous
                    accepted=[p for p in created if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,gpu):raise RuntimeError('Diagnostic worker exit/release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),
                         output_sha256=sha_file(out),terminal_sha256=sha_file(attempt/'terminal.json'),
                         release_sha256=sha_file(attempt/'release.json')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(*PHASES,'run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:return worker(args.command,args.lease_path)
    if args.command=='status' or (args.command=='run' and (ROOT/'complete.json').exists()):
        path=ROOT/'complete.json' if (ROOT/'complete.json').exists() else ROOT/'progress.json'
        print(json.dumps(read_json(path) if path.exists() else dict(stage='not_started'),ensure_ascii=False));return
    for phase in (PHASES if args.command=='run' else PHASES[:PHASES.index(args.command)+1]):launch(phase)
    if args.command=='run':
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=config()['identity'],
            automatic_resume=False,diagnostic_only=True,resources=budget(),at=now()))


if __name__=='__main__':main()
