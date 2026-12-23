"""Native expert H2D submission and completion proof for fair LRU/CPU-prefetch."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,unittest
from .common import atomic_json,read_json,sha_file,digest,now,check_lease,BusinessBusy

BASE=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/deepseek_prefetch_native_h2d_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_native_h2d_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
OLD=ROOT.parent/'deepseek_cpu_twoahead_v1';FIRST=ROOT.parent/'deepseek_first_layer_prefetch_v1'
PARENT=ROOT.parent/'deepseek_speculating_experts_v1'
ARMS=('demand','demand_new','prefetch','prefetch_new')
FILES=('moe_am/prefetch_h2d_bench.py','moe_am/prefetch_h2d_gpu.py','moe_am/prefetch_h2d_report.py',
 'moe_am/prefetch_native_h2d.py','moe_am/prefetch_native_h2d.cpp','moe_am/prefetch_transfer_finish.py','moe_am/expert_submit_profile.py',
 'tests/test_prefetch_native_h2d.py','tests/test_prefetch_native_h2d_torch.py','tests/test_prefetch_transfer_finish.py',
 'tests/test_expert_submit_profile.py','tests/test_prefetch_h2d_report.py')
PHASES=('audit','smoke','profile','timing','report')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if size+additional>128<<20 or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('128MiB new/36GiB total/20GiB free reserve reached')
    return dict(new_bytes=size,global_bytes=total,free_bytes=free)


def config():
    from .prefetch_twohop_bench import config as prior_config
    parent=prior_config()
    retained={**parent['sources'],**parent['retained']}
    from .prefetch_lifecycle_bench import config as budget_config
    budget_parent=budget_config()
    retained.update(budget_parent['sources']);retained.update(budget_parent['retained'])
    from .twoahead_resident import config as previous_two_config
    previous_two=previous_two_config()
    retained.update(previous_two['sources']);retained.update(previous_two['retained'])
    retained[str(BASE/'moe_am/prefetch_exit.py')]=sha_file(BASE/'moe_am/prefetch_exit.py')
    for name in ('twoahead_resident_gpu.py','shared_during_copy.py','cpu_klook_kernel.cpp','cpu_klook_core.py','cpu_klook_runtime.py'):
        p=BASE/'moe_am'/name;retained[str(p)]=sha_file(p)
    value=dict(sources={str(BASE/p):sha_file(BASE/p) for p in FILES},retained=retained,
        previous_complete_sha256=sha_file(ROOT.parent/'deepseek_prefetch_lifecycle_v1/final_complete.json'),
        inputs_sha256=sha_file(PARENT/'inputs.json'),
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',seed=17,threads=1,
        resident=dict(layer=1,experts=64,slots=310,payload_bytes=5363466240),
        GPU_sample_target=13000000000,allocator_limit=11000000000,
        selection='Full sorted6 CPU one-layer forecast; prefetch score ranks1..3 only; skip resident/inflight, no backfill; demand priority',
        real_routing='native BF16 Top6 unchanged',prediction='one-layer joint CPU single prediction; targets2..26; exact same math/history',
        common_execution='same thin O1 cache, shared after demand submission, original expert order, one H2D and at most2 prefetch copies; bothpredictionarms lightproducer/quietprefill',
        formal=dict(requests=5,rounds=4,arms=ARMS,trials=80),
        variants=dict(demand='current best thin O1 LRU',demand_new='same LRU plus native H2D and idempotent finish',
            prefetch='current one-layer Top3 with lightproducer/quietprefill',
            prefetch_new='same prefetch plus native H2D and idempotent finish'),
        optimization_contract='Two memcpyAsync H2D calls through one GIL-free C++ entry, same exact pinned weights/slot views/stream/two Events/token classes; completed shared-Event token waits once; fairbothLRUandprefetch',
        no_extra_GPU_or_pinned_storage=True,
        quality_proof=dict(path=str(ROOT.parent/'deepseek_twoahead_resident_v1/accuracy/summary.json'),sha256=sha_file(ROOT.parent/'deepseek_twoahead_resident_v1/accuracy/summary.json')),
        separate_diagnostic_phase='Four single-request64decode tail profiles; excluded from official timing',
        artifact_limit=128<<20,global_limit=36<<30,disk_reserve=20<<30)
    value=json.loads(json.dumps(value));value['identity']=digest(value);p=ROOT/'config.json'
    if p.exists():
        if read_json(p)!=value:raise ValueError('Frozen experiment changed')
    else:
        budget();atomic_json(p,value)
        for name in FILES:
            dest=EX/'source'/value['identity']/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,dest)
    return value


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    previous=shared.ROOT,shared.EXECUTION,shared.space;shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=128<<20;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=previous


def save(path,value):
    from .fate_paper_run import save as write
    write(path,value)


def prediction_reference(arm,rid):
    if arm.startswith('demand'):return {}
    from .twoahead_resident import prediction_reference as previous
    return previous('one',rid)


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=config();check_lease(lease)
    if phase=='audit':
        from .prefetch_direct_inputs import load
        load()
        from .prefetch_native_h2d import load as native_load,build,DEFAULT_BUILD
        if not (DEFAULT_BUILD/'build.json').exists():build()
        native_load()
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(['tests.test_prefetch_native_h2d','tests.test_prefetch_native_h2d_torch','tests.test_prefetch_transfer_finish','tests.test_expert_submit_profile','tests.test_prefetch_h2d_report','tests.test_prefetch_budget_policy','tests.test_prefetch_full_policy','tests.test_prefetch_full_policy_score']))
        if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():raise RuntimeError('CPU contracts failed')
        value=dict(passed=True,tests=result.testsRun,cuda_initialized=False)
    else:
        from .prefetch_h2d_gpu import run
        from .prefetch_h2d_report import report
        value=report() if phase=='report' else run(phase,lease)
    if config()!=cfg:raise ValueError('Source changed during stage')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg=config();gpu=phase in ('smoke','timing','profile');out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof=read_json(seal)
        if proof['identity']!=cfg['identity'] or proof['output_sha256']!=sha_file(out):raise ValueError('Stage receipt changed')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_h2d_bench',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                previous=set((EX/'guard/attempts').glob('nativeh2d-'+phase+'_*'))
                try:
                    if gpu:
                        def allowed():
                            check_lease(monitor.path);return True
                        with exit_control(guard,EX/(phase+'_exit.json'),allowed):
                            attempt=guard.run_gpu_container(monitor,argv,label='nativeh2d-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='nativeh2d-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    created=set((EX/'guard/attempts').glob('nativeh2d-'+phase+'_*'))-previous
                    accepted=[p for p in created if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,gpu):raise RuntimeError('Worker exit/release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),output_sha256=sha_file(out)))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=(*PHASES,'run','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:return worker(a.command,a.lease_path)
    if a.command=='status' or (a.command=='run' and (ROOT/'complete.json').exists()):
        path=ROOT/'complete.json' if (ROOT/'complete.json').exists() else ROOT/'progress.json'
        print(json.dumps(read_json(path) if path.exists() else dict(stage='not_started')));return
    if a.command=='run':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'complete.json',dict(passed=True,identity=config()['identity'],automatic_resume=False,resources=budget(),at=now()))
    else:
        for phase in PHASES[:PHASES.index(a.command)+1]:launch(phase)


if __name__=='__main__':main()
