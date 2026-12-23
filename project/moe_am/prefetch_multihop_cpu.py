"""Bounded CPU-only three/four-hop accuracy, with exact D2 compatibility."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,unittest
from .common import atomic_json,read_json,sha_file,digest,now,check_lease,BusinessBusy

BASE=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/deepseek_prefetch_multihop_quality_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_multihop_quality_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
OLD=ROOT.parent/'deepseek_cpu_twoahead_v1';FIRST=ROOT.parent/'deepseek_first_layer_prefetch_v1'
PARENT=ROOT.parent/'deepseek_speculating_experts_v1'
FILES=('moe_am/prefetch_multihop_cpu.py','moe_am/prefetch_multihop_core.py','moe_am/prefetch_multihop_quality.py',
 'tests/test_prefetch_multihop_core.py','tests/test_prefetch_multihop_quality.py')
PHASES=('audit','quality')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    future='deepseek_prefetch_multihop_v1'
    size=tree_bytes(ROOT)+tree_bytes(EX)+tree_bytes(ROOT.parent/future)+tree_bytes(EX.parent/future)
    total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if size+additional>128<<20 or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('128MiB new/36GiB total/20GiB free reserve reached')
    return dict(new_bytes=size,global_bytes=total,free_bytes=free)


def config():
    from .prefetch_h2d_bench import config as previous_config
    previous=previous_config()
    retained={**previous['sources'],**previous['retained']}
    value=dict(sources={str(BASE/name):sha_file(BASE/name) for name in FILES},retained=retained,
        previous_complete_sha256=sha_file(ROOT.parent/'deepseek_prefetch_native_h2d_v1/final_complete.json'),
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',seed=17,torch_threads=1,
        leads=[2,3,4],requests=50,decode_tokens=64,target_layers=list(range(2,27)),
        primary_excludes_first_decode=True,route='Original CPU BF16 gamma/FP32 Gate; fullsorted6 unchanged',
        scope='CPU-only newD2-core equivalence validation plus newD3/D4 quality. No generation/performance/GPU experiment.',
        true_source='source=max(0,target-max_lead), after real sourceattention; source0 a0/e; shallowdistance=min(target,max_lead)',
        history='Same full50 leave-one/group library; u>=1, completed true online tokens only',
        intermediate_gate='None except legitimate earlier deliveredtargets sharing source0prefix',
        budget_joint_roots=['deepseek_prefetch_multihop_quality_v1','deepseek_prefetch_multihop_v1'],
        artifact_limit=128<<20,global_limit=36<<30,disk_reserve=20<<30)
    value=json.loads(json.dumps(value));value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():
        if read_json(path)!=value:raise ValueError('Frozen multi-hop CPU configuration changed')
    else:
        budget();atomic_json(path,value)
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




def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=config();check_lease(lease)
    if phase=='audit':
        from .oneahead_top3_policy import load
        load()
        tests=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_prefetch_multihop_core','tests.test_prefetch_multihop_quality'])
        result=unittest.TextTestRunner(verbosity=2).run(tests)
        if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():raise RuntimeError('CPU contracts failed')
        value=dict(passed=True,tests=result.testsRun,cuda_initialized=False)
    else:
        from .prefetch_multihop_quality import run
        value=run(lease,root=ROOT,model=MODEL,config=config,budget=budget)
    if torch.cuda.is_initialized() or config()!=cfg:raise ValueError('CPU phase CUDA/source contract changed')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    cfg=config();out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof=read_json(seal)
        if proof['identity']!=cfg['identity'] or proof['output_sha256']!=sha_file(out):raise ValueError('Stage receipt changed')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_multihop_cpu',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                previous=set((EX/'guard/attempts').glob('multihopcpu-'+phase+'_*'))
                try:
                    attempt=run_cpu_container(monitor,argv,label='multihopcpu-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    created=set((EX/'guard/attempts').glob('multihopcpu-'+phase+'_*'))-previous
                    accepted=[p for p in created if out.exists() and usable(p,False)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,False):raise RuntimeError('Worker exit/release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),output_sha256=sha_file(out)))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=(*PHASES,'run','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:return worker(a.command,a.lease_path)
    if a.command=='status' or (a.command=='run' and (ROOT/'complete.json').exists()):
        path=ROOT/'complete.json'
        value=read_json(path) if path.exists() else dict(cpu_quality_only=True,
            stages_committed=[phase for phase in PHASES if (ROOT/'receipts'/(phase+'.json')).exists()],
            completed_requests_by_lead={str(lead):len(list((ROOT/'quality'/f'd{lead}'/'requests').glob('*.json'))) for lead in (2,3,4)},
            expected_requests_per_lead=50,note='Committed artifacts only; query the controller separately for liveness.')
        print(json.dumps(value));return
    if a.command=='run':
        for phase in PHASES:launch(phase)
        atomic_json(ROOT/'complete.json',dict(passed=True,cpu_quality_only=True,system_experiment_complete=False,identity=config()['identity'],automatic_resume=False,resources=budget(),at=now()))
    else:
        for phase in PHASES[:PHASES.index(a.command)+1]:launch(phase)


if __name__=='__main__':main()
