"""Fresh default-GC speculative cold-insertion real-model small trial."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/deepseek_prefetch_cold_insert_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_cold_insert_v1')
PRIOR=ROOT.parent/'deepseek_prefetch_input_event_v1'
CPU=ROOT.parent/'deepseek_first_complete_cpu_v1';CPU_EX=EX.parent/'deepseek_first_complete_cpu_v1'
EVENT_CPU=ROOT.parent/'deepseek_input_event_cpu_v1';EVENT_CPU_EX=EX.parent/'deepseek_input_event_cpu_v1'
EVENT_BUILD=EVENT_CPU_EX/'native'
STABLE_EX=EX.parent/'deepseek_prefetch_stable_v1';MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PILOT=EX.parent/'deepseek_prefetch_residual_fused_v1/future_confirmation_requests.json'
CAP=64<<20;PHASES=('audit','pilot','report')
FILES=('moe_am/prefetch_cold_insert_bench.py','moe_am/prefetch_cold_insert_runtime.py',
       'moe_am/prefetch_cold_insert_report.py','tests/test_prefetch_cold_insert_bench.py',
       'moe_am/prefetch_cold_insert.py','tests/test_prefetch_cold_insert.py')


def require(ok,why):
    if not ok:raise RuntimeError(why)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional>=0,'Expected nonnegative artifact reservation')
    used=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    require(used+additional<=CAP and total+additional<=36<<30 and free-additional>=20<<30,
            'ColdInsertGPU64MiB/global36GiB/free20GiB protection reached')
    return dict(new_bytes=used,global_bytes=total,free_bytes=free)


def _merge(*inventories):
    output={}
    for inventory in inventories:
        for name,wanted in inventory.items():
            require(name not in output or output[name]==wanted,'Conflicting source identity: '+name)
            require(sha_file(name)==wanted,'Retained source changed: '+name);output[name]=wanted
    return output


def config():
    from .speculating_experts import usable
    from .prefetch_input_event import verify_source
    previous=read_json(PRIOR/'config.json');verify_source()
    # Bind the actual sealed CPU/Event source and release evidence; old model
    # timings are never used as this new trial's comparator.
    for phase in ('audit','pilot','report'):
        receipt=read_json(PRIOR/'receipts'/(phase+'.json'));output=PRIOR/'phases'/(phase+'.json')
        attempt=Path(receipt['attempt'])
        require(receipt['passed'] and receipt['identity']==previous['identity']
            and receipt['output_sha256']==sha_file(output)
            and receipt['terminal_sha256']==sha_file(attempt/'terminal.json')
            and receipt['release_sha256']==sha_file(attempt/'release.json')
            and usable(attempt,phase=='pilot'),'Sealed actual Event source/release evidence changed')
    retained=_merge(previous['retained'],previous['sources'])
    require(previous['gc_policy']=='original_auto_all' and previous['slots']==310 and previous['resident_depth']==1
        and previous['CPU_evidence']['candidate_eligible_for_system_test']
        and previous['Event_CPU_evidence']['passed'],'Actual original one-entry/Event/defaultGC binding missing')
    require(sha_file(EVENT_CPU/'complete.json')==previous['Event_CPU_complete_sha256']
        and sha_file(EVENT_CPU/'release_receipt.json')==previous['Event_CPU_release_sha256']
        and sha_file(EVENT_BUILD/'build.json')==previous['Event_build_sha256']
        and sha_file(CPU/'complete.json')==previous['CPU_complete_sha256'],
        'Reused validated CPU artifacts changed')
    fresh=read_json(PILOT)
    require(sha_file(PILOT)==previous['pilot_manifest_sha256'] and len(fresh['requests'])==5
        and fresh['request_ids']==[r['id'] for r in fresh['requests']]
        and sha_file(fresh['source_manifest_path'])==fresh['source_manifest_sha256'],
        'Original fixed5 complete input binding differs')
    value={key:value for key,value in previous.items() if key not in ('identity','sources','retained')}
    value.update(sources={str(BASE/name):sha_file(BASE/name) for name in FILES},retained=retained,
        prior_config_sha256=sha_file(PRIOR/'config.json'),
        prior_report_receipt_sha256=sha_file(PRIOR/'receipts/report.json'),
        methods='Fair demand LRU; original Event/FirstComplete prefetch; same predictor with speculative cold insertion',
        policy='Only speculative committed-slot _touch is skipped; real demand still promotes. Same layer-local victim selection and full-six protection.',
        prediction='Same full50 CPU joint gamma-only, full6 IDs/prefetchTop4/oneahead/target2..26. No canonical borrow.',
        accounting='Prepared submit derivative built once per GPU worker as setup. Per-request actual alias installation and restoration are charged in callback/service; no formal per-copy diagnostic probe.',
        scope='Fresh small exploratory replacement-policy test; no reused timing comparator or assumed stable2% win',
        plan='6real8Dsmokes+3warmups+fixed5x3armsx3rotated rounds=45formal;54fresh raw files',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Frozen cold-insertion configuration changed')
    else:
        budget(256<<10);atomic_json(path,value)
        for name in FILES:
            target=EX/'source'/value['identity']/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,target)
    return value


def plan_for():
    return dict(depth=1,methods=[dict(name='demand',lead=0,k=0,candidate=False),
        dict(name='event',lead=1,k=4,candidate=True),dict(name='cold',lead=1,k=4,candidate=True)],
        rounds=3,smokes=True,warmups=True,profile=False,diagnose=False)


def prediction_reference(depth,rid):
    require(depth==1,'Cold-insertion test fixes one-layer prediction')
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
        suite=unittest.defaultTestLoader.loadTestsFromNames(('tests.test_prefetch_cold_insert_bench','tests.test_prefetch_cold_insert'))
        tests=unittest.TextTestRunner(verbosity=2).run(suite)
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),'Cold-insertion host contracts failed')
        result=dict(passed=True,tests=tests.testsRun,cuda_initialized=False)
    elif phase=='report':
        from .prefetch_cold_insert_report import report
        result=report()
    else:
        from .prefetch_cold_insert_runtime import run
        result=run(phase,lease,experiment=__import__('moe_am.prefetch_cold_insert_bench',fromlist=['run']),plan=plan_for(),manifest=PILOT)
    require(result['passed'] and config()==cfg,'Cold-insertion source/configuration changed')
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
        proof=read_json(seal);require(proof['passed'] and proof['identity']==cfg['identity'] and proof['output_sha256']==sha_file(out),'Sealed phase changed');return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_cold_insert_bench',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                before=set((EX/'guard/attempts').glob('cold-insert-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                            attempt=guard.run_gpu_container(monitor,argv,label='cold-insert-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='cold-insert-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    made=set((EX/'guard/attempts').glob('cold-insert-'+phase+'_*'))-before
                    accepted=[p for p in made if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    require(usable(attempt,gpu),'Actual cold-insertion worker exit/release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),gpu=gpu,output_sha256=sha_file(out),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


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
