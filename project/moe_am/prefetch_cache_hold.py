"""Explicit small real-GPU pilot for a new causal cache-hold heuristic.

Importing prepares nothing. No launch or configuration freeze until requested.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse,shutil,unittest
from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/deepseek_prefetch_cache_hold_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_cache_hold_v1')
STABLE=ROOT.parent/'deepseek_prefetch_stable_v1';STABLE_EX=EX.parent/'deepseek_prefetch_stable_v1'
CPU=ROOT.parent/'deepseek_cache_hold_cpu_v1'
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PILOT=EX.parent/'deepseek_prefetch_residual_fused_v1/future_confirmation_requests.json'
CAP=64<<20
FILES=('moe_am/prefetch_cache_hold.py','moe_am/prefetch_cache_hold_runtime.py',
    'moe_am/prefetch_cache_hold_report.py','tests/test_prefetch_cache_hold.py',
    'moe_am/prefetch_cache_hold_live.py','moe_am/prefetch_cache_hold_board.py',
    'tests/test_prefetch_cache_hold_live.py','tests/test_prefetch_cache_hold_board.py')
PHASES=('audit','pilot','select','report')


def require(ok,why):
    if not ok:raise ValueError(why)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    new=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    require(new+additional<=CAP and total+additional<=36<<30 and free-additional>=20<<30,
        'Cache-hold64MiB/global36GiB/free20GiB budget reached')
    return dict(new_bytes=new,global_bytes=total,free_bytes=free)


def config():
    stable=read_json(STABLE/'config.json');fair=read_json(ROOT.parent/'deepseek_prefetch_fair_v1/config.json')
    cpu=read_json(CPU/'complete.json');receipt=read_json(CPU/'release_receipt.json');cpu_cfg=read_json(CPU/'config.json')
    require(receipt['passed'] and cpu['passed'] and not cpu['cuda_initialized'] and cpu['events']==80000
        and cpu['baseline_events']==80000 and cpu['shared_storage_unchanged']
        and receipt['output_sha256']==sha_file(CPU/'complete.json')
        and cpu['identity']==cpu_cfg['identity'] and cpu['config_sha256']==sha_file(CPU/'config.json'),
        'Actual full50 CPU cache-hold proof missing')
    fresh=read_json(PILOT)
    require(len(fresh['requests'])==5 and fresh['request_ids']==[r['id'] for r in fresh['requests']]
        and sha_file(fresh['source_manifest_path'])==fresh['source_manifest_sha256'],
        'Pilot must retain the original full50 source manifest identity')
    retained={**stable['retained'],**stable['sources'],**stable['cpu_sources'],**fair['sources'],
              **cpu_cfg['sources'],**cpu_cfg['support_sources']}
    for path,wanted in retained.items():require(sha_file(path)==wanted,'Frozen implementation changed: '+path)
    value=dict(sources={str(BASE/name):sha_file(BASE/name) for name in FILES},retained=retained,
        cpu_complete_sha256=sha_file(CPU/'complete.json'),cpu_receipt_sha256=sha_file(CPU/'release_receipt.json'),
        pilot_manifest=str(PILOT),pilot_manifest_sha256=sha_file(PILOT),
        source_manifest_path=fresh['source_manifest_path'],source_manifest_sha256=fresh['source_manifest_sha256'],
        revision=stable['revision'],seed=17,threads=1,GPU_sample_target=13000000000,allocator_limit=11000000000,
        layout='310 slots, MoE1 all64 resident; other layers original10/9 partitions; physical slots reused and logical state cold per request',
        history='The same full50 CPU bank; same-group/self excluded; online true rows only; unchanged exact normal query path',
        methods='Untouched default-GC demand LRU; managed compact+finite base; managed compact+finite plus causal cache hold',
        held_semantics='NEW heuristic: after two completed native Tokens have the same real6 lease footprint and generations, verify present residency and return previous actual native6; still project keys but skip matching/compensation/Gate. Not gamma prediction equivalence.',
        plan='2requests x3arms x8decode smoke;3warmups;5fixed requests x3arms x3rounds formal',
        GC='Fair per-method policy: default demand has no forced request collection; base/hold include their own fullGC in service',
        scope='Small exploratory pilot only; no10-request confirmations and no stable2% goal claim',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Cache-hold frozen identity changed')
    else:
        budget(256<<10);atomic_json(path,value)
        for name in FILES:
            target=EX/'source'/value['identity']/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,target)
    return value


def plan_for(phase='pilot'):
    require(phase=='pilot','Only the explicit small pilot is authorized')
    return dict(depth=1,methods=[dict(name='demand',lead=0,k=0,candidate=False),
        dict(name='base',lead=1,k=4,candidate=True),dict(name='hold',lead=1,k=4,candidate=True)],
        rounds=3,smokes=True,warmups=True,profile=False,diagnose=False)


def prediction_reference(depth,rid):
    require(depth==1,'Cache hold fixes one-layer lead')
    from .prefetch_stable import prediction_reference as old
    return old(depth,rid)


def save(path,value):
    from .fate_paper_run import save as original
    from .prefetch_lossless_log import encode
    original(path,encode(value))


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space;shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=config()
    if phase=='audit':
        names=('tests.test_prefetch_cache_hold','tests.test_prefetch_cache_hold_live','tests.test_prefetch_cache_hold_board')
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),'Cache-hold CPU contracts failed')
        result=dict(passed=True,tests=tests.testsRun,cuda_initialized=False)
    elif phase in ('select','report'):
        from . import prefetch_cache_hold_report as reports
        result=getattr(reports,phase)()
    else:
        from .prefetch_cache_hold_runtime import run
        result=run(phase,lease,experiment=__import__('moe_am.prefetch_cache_hold',fromlist=['run']),plan=plan_for(),manifest=PILOT)
    require(result['passed'] and config()==cfg,'Cache-hold stage/source changed')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=result,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg=config();gpu=phase=='pilot';out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof=read_json(seal);require(proof['identity']==cfg['identity'] and proof['output_sha256']==sha_file(out),'Completed cache-hold receipt changed');return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_cache_hold',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                previous=set((EX/'guard/attempts').glob('cache-hold-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                            attempt=guard.run_gpu_container(monitor,argv,label='cache-hold-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='cache-hold-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    made=set((EX/'guard/attempts').glob('cache-hold-'+phase+'_*'))-previous
                    good=[p for p in made if out.exists() and usable(p,gpu)]
                    if len(good)==1:attempt=good[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    require(usable(attempt,gpu),'Cache-hold actual worker exit/release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),gpu=gpu,output_sha256=sha_file(out),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def main():
    import json
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(*PHASES,'run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:return worker(args.command,args.lease_path)
    if args.command=='status':
        print(json.dumps(read_json(ROOT/'progress.json') if (ROOT/'progress.json').exists() else dict(stage='prepared_not_started')));return
    for phase in (PHASES if args.command=='run' else PHASES[:PHASES.index(args.command)+1]):launch(phase)
    if args.command=='run':atomic_json(ROOT/'campaign_complete.json',dict(passed=True,identity=config()['identity'],
        pilot_complete=True,objective_complete=False,automatic_followup=False,at=now()))


if __name__=='__main__':main()
