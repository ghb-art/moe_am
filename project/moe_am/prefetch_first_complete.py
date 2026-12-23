"""Fresh small GPU test of CPU call fusion; importing never freezes or runs."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/deepseek_prefetch_first_complete_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_first_complete_v1')
CPU=ROOT.parent/'deepseek_first_complete_cpu_v1';CPU_EX=EX.parent/'deepseek_first_complete_cpu_v1'
STABLE=ROOT.parent/'deepseek_prefetch_stable_v1';STABLE_EX=EX.parent/'deepseek_prefetch_stable_v1'
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PILOT=EX.parent/'deepseek_prefetch_residual_fused_v1/future_confirmation_requests.json'
CAP=64<<20;PHASES=('audit','pilot','report')
FILES=('moe_am/prefetch_first_complete.py','moe_am/prefetch_first_complete_runtime.py',
       'moe_am/prefetch_first_complete_report.py','tests/test_prefetch_first_complete.py')


def require(ok,why):
    if not ok:raise RuntimeError(why)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional>=0,'Expected nonnegative artifact reservation')
    used=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    require(used+additional<=CAP and total+additional<=36<<30 and free-additional>=20<<30,
            'First-complete GPU64MiB/global36GiB/free20GiB protection reached')
    return dict(new_bytes=used,global_bytes=total,free_bytes=free)


def quiet_eligibility(cpu):
    """CPU quality/quiet admission is not a prediction of model speedup."""
    quiet=cpu['benchmark'];paired=quiet['first_complete_minus_reference']
    require(cpu['passed'] and cpu['requests']==50 and cpu['events']==80000 and not cpu['cuda_initialized']
        and cpu['storage_unchanged'] and cpu['actual_native_calls']==dict(match=80000,route=80000,first_complete=80000)
        and quiet['passed'] and quiet['rows']==30 and quiet['rounds']==3,
        'Full50 numerical/storage proof and fixed5 quiet comparison required')
    chosen={key:paired[key] for key in ('cpu_ready_mean_us','token_wall_mean_ms')}
    require(all(row['requests']==5 and row['bootstrap_repeats']==2000 and row['seed']==17
        and row['low']<=row['mean']<=row['high'] for row in chosen.values()),'CPU quiet interval scope differs')
    eligible=all(row['mean']<0 and row['high']<0 for row in chosen.values())
    return dict(candidate_eligible_for_system_test=eligible,CPU_only=True,
        rule='Both CPU-ready and true-token quiet paired2000-bootstrap upper95 difference below0; not GPU/model gain',
        paired=chosen,benchmark_request_ids=quiet['request_ids'])


def _merge(*inventories):
    output={}
    for inventory in inventories:
        for name,wanted in inventory.items():
            require(name not in output or output[name]==wanted,'Conflicting source identity: '+name)
            require(sha_file(name)==wanted,'Retained source changed: '+name);output[name]=wanted
    return output


def config():
    from .speculating_experts import usable
    stable=read_json(STABLE/'config.json');fair=read_json(ROOT.parent/'deepseek_prefetch_fair_v1/config.json')
    cpu=read_json(CPU/'complete.json');control=read_json(CPU/'control_config.json')
    stage=read_json(CPU/'config.json');receipt=read_json(CPU/'release_receipt.json');worker=read_json(CPU/'worker_complete.json')
    attempt=Path(receipt['attempt']);evidence=quiet_eligibility(cpu)
    require(receipt['passed'] and receipt['identity']==control['identity'] and worker['identity']==control['identity']
        and receipt['output_sha256']==worker['output_sha256']==sha_file(CPU/'complete.json')
        and receipt['worker_sha256']==sha_file(CPU/'worker_complete.json')
        and receipt['terminal_sha256']==sha_file(attempt/'terminal.json')
        and receipt['release_sha256']==sha_file(attempt/'release.json') and usable(attempt,False)
        and cpu['config_sha256']==sha_file(CPU/'config.json') and not worker['cuda_initialized'],
        'Actual CPU worker/source/release receipt is incomplete')
    require(evidence['candidate_eligible_for_system_test'],'CPU quiet benefit not established; GPU stage remains disabled')
    retained=_merge(stable['retained'],stable['sources'],stable['cpu_sources'],fair['sources'],
        control['sources'],control['retained'],stage['sources'],stage['support_sources'])
    fresh=read_json(PILOT)
    require(evidence['benchmark_request_ids']==fresh['request_ids'] and len(fresh['requests'])==5
        and fresh['request_ids']==[r['id'] for r in fresh['requests']]
        and sha_file(fresh['source_manifest_path'])==fresh['source_manifest_sha256'],'Original five input source binding differs')
    value=dict(sources={str(BASE/name):sha_file(BASE/name) for name in FILES},retained=retained,
        CPU_evidence=evidence,CPU_complete_sha256=sha_file(CPU/'complete.json'),
        CPU_release_sha256=sha_file(CPU/'release_receipt.json'),CPU_build_sha256=sha_file(CPU_EX/'native/build.json'),
        pilot_manifest=str(PILOT),pilot_manifest_sha256=sha_file(PILOT),
        source_manifest_path=fresh['source_manifest_path'],source_manifest_sha256=fresh['source_manifest_sha256'],
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',seed=17,threads=1,
        GPU_sample_target=13000000000,allocator_limit=11000000000,slots=310,resident_depth=1,
        prediction='Same full50 CPU joint gamma-only once/target2..26; full6 ranked ID output, prefetch prefix4',
        comparison='Default-GC demand LRU; compact+finite base; same plus one-native-entry CPU first_complete',
        gc_policy='original_auto_all',GC='All methods preserve original automatic GC and thresholds; common post-warmup fullGC once; no request or tail forced collection; natural GC remains inside wall',
        common='Same model/native route/residual/D2H/H2D/310 physical slots and logical request-cold cache; no new GPU history or Tensor payload',
        metadata='First-complete adds bounded CPU spans/handles; smoke samples actual capacity/retirement; formal does not add call counters or metadata samplers',
        plan='2real requests x3arms x8decode smoke;3warmups;5requests x3arms x3rotated rounds=45formal',
        scope='Exploratory small real-model test; CPU quiet numbers are not GPU gains, no automatic confirmation',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Frozen first-complete GPU configuration changed')
    else:
        budget(256<<10);atomic_json(path,value)
        for name in FILES:
            target=EX/'source'/value['identity']/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,target)
    return value


def plan_for():
    return dict(depth=1,methods=[dict(name='demand',lead=0,k=0,candidate=False),
        dict(name='base',lead=1,k=4,candidate=True),dict(name='first_complete',lead=1,k=4,candidate=True)],
        rounds=3,smokes=True,warmups=True,profile=False,diagnose=False)


def prediction_reference(depth,rid):
    require(depth==1,'This test fixes one-layer prediction')
    from .prefetch_stable import prediction_reference as prior
    return prior(depth,rid)


def save(path,value):
    from .fate_paper_run import save as prior
    from .prefetch_lossless_log import encode
    prior(path,encode(value))


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    before=shared.ROOT,shared.EXECUTION,shared.space;shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=before


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=config()
    if phase=='audit':
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_prefetch_first_complete'))
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),'First-complete GPU host contracts failed')
        result=dict(passed=True,tests=tests.testsRun,cuda_initialized=False)
    elif phase=='report':
        from .prefetch_first_complete_report import report
        result=report()
    else:
        from .prefetch_first_complete_runtime import run
        result=run(phase,lease,experiment=__import__('moe_am.prefetch_first_complete',fromlist=['run']),plan=plan_for(),manifest=PILOT)
    require(result['passed'] and config()==cfg,'Fresh source/configuration identity changed')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=result,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg=config();gpu=phase=='pilot';output=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        value=read_json(seal)
        require(value['passed'] and value['identity']==cfg['identity'] and value['output_sha256']==sha_file(output),
                'Completed phase identity changed');return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_first_complete',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                before=set((EX/'guard/attempts').glob('first-complete-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                            attempt=guard.run_gpu_container(monitor,argv,label='first-complete-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='first-complete-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    made=set((EX/'guard/attempts').glob('first-complete-'+phase+'_*'))-before
                    accepted=[p for p in made if output.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    require(usable(attempt,gpu),'Actual phase worker exit/release is unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),gpu=gpu,
        output_sha256=sha_file(output),terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(*PHASES,'run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:return worker(args.command,args.lease_path)
    if args.command=='status':
        print(json.dumps(read_json(ROOT/'progress.json') if (ROOT/'progress.json').exists() else dict(stage='prepared_not_started')));return
    for phase in (PHASES if args.command=='run' else PHASES[:PHASES.index(args.command)+1]):launch(phase)
    if args.command=='run':atomic_json(ROOT/'campaign_complete.json',dict(passed=True,identity=config()['identity'],
        pilot_complete=True,objective_complete=False,automatic_confirmation=False,at=now()))


if __name__=='__main__':main()
