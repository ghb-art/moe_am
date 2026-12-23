"""Resident MoE1, genuine two-layer CPU forecast and separate copy diagnostics."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,unittest
from .common import atomic_json,read_json,sha_file,digest,now,check_lease,BusinessBusy

BASE=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/deepseek_twoahead_resident_v1')
EX=Path('/opt/moe/data/execution/deepseek_twoahead_resident_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
OLD=ROOT.parent/'deepseek_cpu_twoahead_v1';FIRST=ROOT.parent/'deepseek_first_layer_prefetch_v1'
PARENT=ROOT.parent/'deepseek_speculating_experts_v1'
ARMS=('demand','one','two')
FILES=('moe_am/twoahead_resident.py','moe_am/twoahead_resident_core.py',
       'moe_am/twoahead_resident_cache.py','moe_am/twoahead_resident_live.py',
       'moe_am/twoahead_resident_accuracy.py','tests/test_twoahead_resident.py')
PHASES=('audit','accuracy','smoke','timing','diagnose','report')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    size=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if size+additional>128<<20 or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('128MiB new/36GiB total/20GiB free reserve reached')
    return dict(new_bytes=size,global_bytes=total,free_bytes=free)


def config():
    old=read_json(OLD/'accuracy/config.json');retained={}
    for name,h in old['sources'].items():
        p=BASE/'tests'/(name[6:]+'.py') if name.startswith('tests.') else BASE/'moe_am'/name
        if sha_file(p)!=h:raise ValueError('Old two-hop source changed: '+name)
        retained[str(p)]=h
    first=read_json(FIRST/'config.json')
    for p,h in first['sources'].items():
        if sha_file(p)!=h:raise ValueError('Old first-layer source changed')
        retained[p]=h
    value=dict(sources={str(BASE/p):sha_file(BASE/p) for p in FILES},retained=retained,
        old_accuracy_sha256=sha_file(OLD/'accuracy/summary.json'),inputs_sha256=sha_file(PARENT/'inputs.json'),
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',seed=17,threads=1,
        resident=dict(physical_dense=0,physical_routed=1,experts=64,slots=310,payload_bytes=5363466240,
            initialization_only=True,other_layers='unchanged10/9-slot partitions,cold logical reset per request'),
        GPU_sample_target=13000000000,allocator_limit=11000000000,
        prediction='CPU joint/gamma-only/Top6,one delivery per target2..26; two-hop target2 starts at source0 a0/e',
        common_execution='Submit actual missing copies before shared computation; one compute stream/one H2D',
        formal=dict(requests=5,rounds=3,arms=ARMS,trials=45),diagnostic=dict(requests=5,rounds=1,trials=15),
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
    if arm=='demand':return {}
    from .cpu_twoahead_accuracy import cpu_reference
    if arm=='one':
        from .cpu_klook_accuracy import reference
        return reference('l1k6',rid)
    result=cpu_reference(rid)
    import gzip
    with gzip.open(ROOT/'accuracy/new_layer2'/(rid.replace(':','_')+'.json.gz'),'rt') as f:rows=json.load(f)
    for r in rows:
        result[r['decode_step'],2]=dict(candidate=r['cpu_candidate'],fallback_reason=r['cpu_fallback'],
            predicted_state_sha256=r['cpu_state_sha256'],predicted_experts=r['cpu_ids'])
    return result


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=config();check_lease(lease)
    if phase=='audit':
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_twoahead_resident'))
        if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():raise RuntimeError('CPU contracts failed')
        value=dict(passed=True,tests=result.testsRun,cuda_initialized=False)
    elif phase=='accuracy':
        from .twoahead_resident_accuracy import run
        value=run(lease)
    else:
        from .twoahead_resident_gpu import run,report
        value=report() if phase=='report' else run(phase,lease)
    if config()!=cfg:raise ValueError('Source changed during stage')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .qwen36_exit_control import exit_race_control
    from .speculating_experts import usable
    cfg=config();gpu=phase in ('smoke','timing','diagnose');out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof=read_json(seal)
        if proof['identity']!=cfg['identity'] or proof['output_sha256']!=sha_file(out):raise ValueError('Stage receipt changed')
        return
    if phase not in ('audit','accuracy'):
        from .twoahead_resident_gpu import config as gpu_config
        gpu_config()
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.twoahead_resident',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                previous=set((EX/'guard/attempts').glob('two-resident-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_race_control():attempt=guard.run_gpu_container(monitor,argv,label='two-resident-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='two-resident-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    created=set((EX/'guard/attempts').glob('two-resident-'+phase+'_*'))-previous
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
