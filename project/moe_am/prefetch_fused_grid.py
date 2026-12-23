"""Residual-fused lookahead1/2/3 x prefix6/4/3 with explicit resident layouts."""
from contextlib import ExitStack,contextmanager
from pathlib import Path
import argparse
import json
import shutil
import unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_prefetch_fused_grid_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_fused_grid_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PARENT=ROOT.parent/'deepseek_prefetch_residual_fused_system_v1'
CONFIRMATION=EX.parent/'deepseek_prefetch_residual_fused_v1/future_confirmation_requests.json'
CONFIRMATION_SHA256='08461ad80d26ae5dee5a0e32d288a67b979d00874990ff28af88bf64d0312455'
CAP=128<<20
PHASES=('audit','cpu','profile2','profile3','layout1','layout2','layout3','select','candidate','report')
FILES=('moe_am/prefetch_fused_grid.py','moe_am/prefetch_fused_grid_cache.py',
    'moe_am/prefetch_fused_grid_gpu.py','moe_am/prefetch_fused_grid_report.py',
    'moe_am/prefetch_fused_grid_probe.py','moe_am/prefetch_fused_grid_profile.py',
    'moe_am/prefetch_light_source0.py','moe_am/cpu_projection_compact.py',
    'moe_am/cpu_projection_compact.cpp','moe_am/cpu_projection_compact_profile.py',
    'tests/test_prefetch_fused_grid.py','tests/test_prefetch_fused_grid_cache.py',
    'tests/test_prefetch_fused_grid_gpu.py','tests/test_prefetch_fused_grid_report.py',
    'tests/test_prefetch_fused_grid_probe.py','tests/test_prefetch_fused_grid_profile.py',
    'tests/test_prefetch_light_source0.py','tests/test_cpu_projection_compact.py',
    'tests/test_cpu_projection_compact_torch.py')
TESTS=('tests.test_prefetch_fused_grid','tests.test_prefetch_fused_grid_cache',
    'tests.test_prefetch_fused_grid_gpu','tests.test_prefetch_fused_grid_report',
    'tests.test_prefetch_fused_grid_probe','tests.test_prefetch_fused_grid_profile',
    'tests.test_prefetch_light_source0','tests.test_cpu_projection_compact')
GPU_PHASES=('profile2','profile3','layout1','layout2','layout3','candidate')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    if type(additional) is not int or additional<0:raise ValueError('Invalid artifact reservation')
    size=tree_bytes(ROOT)+tree_bytes(EX)
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if size+additional>CAP or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('New128MiB, global36GiB or free20GiB protection reached')
    return dict(new_bytes=size,global_bytes=total,free_bytes=free)


def parent_evidence():
    from .top4_readiness import config as prior
    from .prefetch_multihop_bench import parent_sources
    last=prior();retained=dict(last['retained']);retained.update(last['sources'])
    quality,evidence=parent_sources()
    for path,sha in quality.items():
        if path in retained and retained[path]!=sha:raise ValueError('Conflicting retained source')
        retained[path]=sha
    if any(sha_file(path)!=sha for path,sha in retained.items()):raise ValueError('Old source changed')
    return dict(retained=retained,parents=evidence,
        parent_final_sha256=sha_file(PARENT/'final_complete.json'),
        parent_policy_sha256=sha_file(PARENT/'validated_policy.json'),
        readiness_final_sha256=sha_file(ROOT.parent/'deepseek_top4_readiness_v1/final_complete.json'),
        confirmation_path=str(CONFIRMATION),confirmation_sha256=CONFIRMATION_SHA256,
        confirmation_request_ids=last['confirmation_request_ids'],
        source_manifest_path=last['source_manifest_path'],source_manifest_sha256=last['source_manifest_sha256'])


def config():
    from .prefetch_fused_grid_cache import memory_evidence,memory_accounting
    if sha_file(CONFIRMATION)!=CONFIRMATION_SHA256:raise ValueError('Fixed five manifest changed')
    value=dict(sources={str(BASE/p):sha_file(BASE/p) for p in FILES},**parent_evidence(),
        memory_evidence=memory_evidence(),layouts={str(d):memory_accounting(d) for d in (1,2,3)},
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',seed=17,threads=1,
        GPU_sample_target=13000000000,allocator_limit=11000000000,
        prediction='CPU joint gamma-only once per physical target2..26, same full50, actual BF16 real residual native fusion for all leads',
        lead_and_cache='LeadD=1/2/3; physical MoE1..D all64 resident, remaining per-layer10/9 unchanged; dense0 GPU resident',
        prefetch='Rank prefixK6/4/3; no backfill; one expert H2D stream; at most2 speculative copies in flight; native demand priority',
        common_execution='All methods best nativeH2D+idempotentfinish/thin O1/demand-submit-before-shared/native expert computation order',
        grid=dict(requests=5,rounds=4,methods_per_layout=4,layouts=3,formal_requests=240,
            smokes_per_layout=8,warmups_per_layout=4,separate_diagnostics_per_layout=3,
            scope='Same final five conditional GSM8K requests; not independent held-out confirmation'),
        short_profiles=dict(depths=[2,3],methods=['base','light'],requests=1,decode=8,rounds=3,
            scope='Separate instrumented CPU/publishing costs; never mix with formal wall clocks'),
        selection='Min request-equal complete request mean among nine cells; exact tie decode, shorter lead, smaller K',
        candidate=dict(methods=['demand','base','optimized'],requests=5,rounds=3,
            scope='Exact compact-query candidate requires primitive benefit and all240000 reference checks; source0 light is separately validated for lead2/3; chosen layout gets an actual paired system comparison'),
        consumer='CPU expert IDs ready; request includes all prediction/D2H/H2D drain and final text',
        artifact_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value=json.loads(json.dumps(value));value['identity']=digest(value)
    path=ROOT/'config.json'
    if path.exists():
        if read_json(path)!=value:raise ValueError('Frozen fused-grid configuration changed')
    else:
        budget();atomic_json(path,value)
        for name in FILES:
            dest=EX/'source'/value['identity']/name
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,dest)
    return value


def prediction_reference(depth,rid):
    if type(depth) is not int or depth not in (1,2,3):raise ValueError('Unknown lead')
    from .prefetch_multihop_bench import prediction_reference as old
    return old(f'd{depth}k4',rid)


def save(path,value):
    from .fate_paper_run import save as write
    write(path,value)


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    before=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=before


def profile_plan(depth):
    if depth not in (2,3):raise ValueError('Source0 profile requires lead2/3')
    return dict(depth=depth,rounds=3,smokes=True,warmups=True,profile=True,diagnose=False,
        methods=[dict(name='base',lead=depth,k=4,candidate=False),
                 dict(name='light',lead=depth,k=4,candidate=True)])


@contextmanager
def optimization_scopes(ctx,lead,*,compact=False):
    """Switch only future request wrappers, keeping one existing history bank."""
    before=ctx.cpu_history.native_module
    with ExitStack() as stack:
        if compact:
            from .cpu_projection_compact import install,load
            install(ctx.cpu_history,load())
        light=None
        if lead>=2:
            from .prefetch_light_source0 import installed
            light=stack.enter_context(installed(ctx))
        try:yield dict(compact_projection=compact,light_source0=light,
                       additional_GPU_history_storage_bytes=0)
        finally:ctx.cpu_history.native_module=before


def candidate_plan():
    selection=read_json(ROOT/'selection.json');cpu=read_json(ROOT/'cpu/complete.json')
    cfg=config();chosen=selection['selected']
    if not selection['passed'] or selection['identity']!=cfg['identity'] or not cpu['passed']:
        raise ValueError('Selection/CPU evidence incomplete')
    compact=cpu['candidate_eligible_for_system_test']
    light=chosen['lead']>=2
    enabled=compact or light
    value=dict(passed=True,enabled=enabled,identity=cfg['identity'],
        selection_sha256=sha_file(ROOT/'selection.json'),cpu_complete_sha256=sha_file(ROOT/'cpu/complete.json'),
        depth=chosen['depth'],rounds=3,smokes=True,warmups=True,profile=False,diagnose=False,
        compact_projection=compact,light_source0=light,
        methods=[dict(name='demand',lead=0,k=0,candidate=False),
            dict(name='base',lead=chosen['lead'],k=chosen['k'],candidate=False),
            dict(name='optimized',lead=chosen['lead'],k=chosen['k'],candidate=True)],
        reason=None if enabled else 'CPU projection did not establish a faster exact candidate; source0 light does not apply to lead1',
        scope='Same five requests; conditional paired execution test, not independent configuration selection')
    path=ROOT/'candidate_plan.json'
    if path.exists():
        if read_json(path)!=value:raise ValueError('Frozen candidate plan changed')
    else:atomic_json(path,value)
    return value


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=config();check_lease(lease)
    if phase=='audit':
        from .prefetch_residual_native import load
        from .prefetch_direct_inputs import load as input_load
        from .prefetch_native_h2d import load as h2d_load
        from .oneahead_top3_policy import load as matcher_load
        load();input_load();h2d_load();matcher_load()
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        if not tests.wasSuccessful() or tests.skipped or torch.cuda.is_initialized():
            raise RuntimeError('Fused-grid CPU contracts failed')
        value=dict(passed=True,tests=tests.testsRun,cuda_initialized=False)
    elif phase=='cpu':
        from .cpu_projection_compact_profile import run
        value=run(lease,root=ROOT,model=MODEL,budget=budget,reference=prediction_reference)
    elif phase in ('profile2','profile3'):
        from .prefetch_fused_grid_gpu import run
        from .prefetch_fused_grid_profile import installed
        value=run(phase,lease,plan=profile_plan(int(phase[-1])),
            optimization_scopes=lambda ctx,lead:optimization_scopes(ctx,lead,compact=False),profile_scopes=installed)
    elif phase in ('layout1','layout2','layout3'):
        from .prefetch_fused_grid_gpu import run
        value=run(phase,lease)
    elif phase=='select':
        from .prefetch_fused_grid_report import select_grid
        value=select_grid()
    elif phase=='candidate':
        plan=candidate_plan()
        if plan['enabled']:
            from .prefetch_fused_grid_gpu import run
            value=run(phase,lease,plan=plan,
                optimization_scopes=lambda ctx,lead:optimization_scopes(ctx,lead,compact=plan['compact_projection']))
        else:value=dict(passed=True,skipped=True,reason=plan['reason'],plan_sha256=sha_file(ROOT/'candidate_plan.json'))
    elif phase=='report':
        from .prefetch_fused_grid_report import report
        value=report()
    else:raise ValueError('Unknown phase')
    if not value['passed'] or config()!=cfg:raise ValueError('Stage result or frozen source differs')
    if phase not in GPU_PHASES and torch.cuda.is_initialized():raise RuntimeError('CPU phase initialized CUDA')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg=config();gpu=phase in GPU_PHASES
    if phase=='candidate' and not candidate_plan()['enabled']:gpu=False
    out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof=read_json(seal)
        if not proof['passed'] or proof['identity']!=cfg['identity'] or proof['output_sha256']!=sha_file(out):
            raise ValueError('Stage receipt changed')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_fused_grid',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'progress.json',dict(stage='waiting_'+phase,at=now()))
                previous=set((EX/'guard/attempts').glob('fusedgrid-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                            attempt=guard.run_gpu_container(monitor,argv,label='fusedgrid-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='fusedgrid-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    created=set((EX/'guard/attempts').glob('fusedgrid-'+phase+'_*'))-previous
                    accepted=[p for p in created if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,gpu):raise RuntimeError('Actual worker exit/release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),gpu=gpu,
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
            automatic_resume=False,scope='All nine fused-residual grid cells and explicit CPU optimization tests complete; final readback pending',
            resources=budget(),at=now()))


if __name__=='__main__':main()
