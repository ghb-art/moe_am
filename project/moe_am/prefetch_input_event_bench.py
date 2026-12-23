"""Fresh default-GC stream-vs-blocking-Event real-model small trial."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/deepseek_prefetch_input_event_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_input_event_v1')
PRIOR=ROOT.parent/'deepseek_prefetch_first_complete_v1'
CPU=ROOT.parent/'deepseek_first_complete_cpu_v1';CPU_EX=EX.parent/'deepseek_first_complete_cpu_v1'
EVENT_CPU=ROOT.parent/'deepseek_input_event_cpu_v1';EVENT_CPU_EX=EX.parent/'deepseek_input_event_cpu_v1'
EVENT_BUILD=EVENT_CPU_EX/'native'
STABLE_EX=EX.parent/'deepseek_prefetch_stable_v1';MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PILOT=EX.parent/'deepseek_prefetch_residual_fused_v1/future_confirmation_requests.json'
CAP=64<<20;PHASES=('audit','pilot','report')
FILES=('moe_am/prefetch_input_event_bench.py','moe_am/prefetch_input_event_runtime.py',
       'moe_am/prefetch_input_event_report.py','tests/test_prefetch_input_event_bench.py')


def require(ok,why):
    if not ok:raise RuntimeError(why)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional>=0,'Expected nonnegative artifact reservation')
    used=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    require(used+additional<=CAP and total+additional<=36<<30 and free-additional>=20<<30,
            'EventGPU64MiB/global36GiB/free20GiB protection reached')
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
    first=read_json(PRIOR/'config.json');event=read_json(EVENT_CPU/'complete.json')
    control=read_json(EVENT_CPU/'config.json');release=read_json(EVENT_CPU/'release_receipt.json')
    attempt=Path(release['attempt']);verify_source()
    require(event['passed'] and event['cuda_initialized'] is False and type(event['tests']) is int and event['tests']>0
        and event.get('compiled_contracts')
        and event['config_sha256']==sha_file(EVENT_CPU/'config.json') and event['cuda_copier_constructed'] is False
        and set(event['compiled_exports'])=={'Copier','validate_cpu_sources'}
        and event.get('event_abi',{}).get('passed') is True
        and event['build_sha256']==sha_file(EVENT_BUILD/'build.json') and release['passed']
        and release['identity']==control['identity'] and release['output_sha256']==sha_file(EVENT_CPU/'complete.json')
        and release['worker_sha256']==sha_file(EVENT_CPU/'worker_complete.json')
        and release['terminal_sha256']==sha_file(attempt/'terminal.json')
        and release['release_sha256']==sha_file(attempt/'release.json') and usable(attempt,False),
        'Actual compiled CPU Event contracts and normal exit/release are required')
    require(first['CPU_evidence']['candidate_eligible_for_system_test'] and first['gc_policy']=='original_auto_all',
            'Existing identical one-entry predictor/automatic-GC identity missing')
    # Reuse the sealed numerical proof, never the old model timings.
    require(sha_file(CPU/'complete.json')==first['CPU_complete_sha256']
        and sha_file(CPU/'release_receipt.json')==first['CPU_release_sha256']
        and sha_file(CPU_EX/'native/build.json')==first['CPU_build_sha256'],'Sealed one-entry CPU proof changed')
    retained=_merge(first['retained'],first['sources'],control['sources'],control.get('retained',{}))
    fresh=read_json(PILOT)
    require(sha_file(PILOT)==first['pilot_manifest_sha256'] and len(fresh['requests'])==5
        and fresh['request_ids']==[r['id'] for r in fresh['requests']]
        and sha_file(fresh['source_manifest_path'])==fresh['source_manifest_sha256'],'Original five complete input binding differs')
    value=dict(sources={str(BASE/name):sha_file(BASE/name) for name in FILES},retained=retained,
        CPU_evidence=first['CPU_evidence'],Event_CPU_evidence=dict(passed=True,cuda_initialized=False,tests=event['tests'],
            compiled_contracts=event['compiled_contracts'],event_abi=event['event_abi']),
        Event_CPU_complete_sha256=sha_file(EVENT_CPU/'complete.json'),Event_CPU_release_sha256=sha_file(EVENT_CPU/'release_receipt.json'),
        Event_CPU_config_sha256=sha_file(EVENT_CPU/'config.json'),Event_build_sha256=sha_file(EVENT_BUILD/'build.json'),
        prior_config_sha256=sha_file(PRIOR/'config.json'),CPU_complete_sha256=first['CPU_complete_sha256'],
        pilot_manifest=str(PILOT),pilot_manifest_sha256=sha_file(PILOT),
        source_manifest_path=fresh['source_manifest_path'],source_manifest_sha256=fresh['source_manifest_sha256'],
        revision=first['revision'],seed=17,threads=1,slots=310,resident_depth=1,
        GPU_sample_target=13000000000,allocator_limit=11000000000,gc_policy='original_auto_all',
        methods='Default demand LRU; identical first_complete predictor with original stream wait; same predictor with blocking completion Event',
        prediction='Same full50 local joint gamma-only, full6 IDs, rank-prefix4 prefetch once/target2..26; unchanged original labels/generation',
        event='Inside direct BorrowedArena on dedicated P input stream; one copied[0] replacement Event, original2/3 source DMA, mandatory CPU-ready wait; no success-path stream sync',
        accounting='One initialized Event is retained by the pool for the worker; first initialization occurs during the first smoke and remains in worker accounting. Per-request scope setup/drain and every EventRecord/completion wait remain in actual callback/service costs',
        common='Same pinned input/expert storage, native H2D, native BF16 residual, CPU one-entry math and310 slots; all default automatic GC',
        plan='6real8Dsmokes+3warmups+fixed5x3armsx3rotated rounds=45formal;54fresh raw files',
        scope='Small exploratory model test only; no reused timings, no default stable2% or overlap-causality claim',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Frozen Event GPU configuration changed')
    else:
        budget(256<<10);atomic_json(path,value)
        for name in FILES:
            target=EX/'source'/value['identity']/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,target)
    return value


def plan_for():
    return dict(depth=1,methods=[dict(name='demand',lead=0,k=0,candidate=False),
        dict(name='stream',lead=1,k=4,candidate=True),dict(name='event',lead=1,k=4,candidate=True)],
        rounds=3,smokes=True,warmups=True,profile=False,diagnose=False)


def prediction_reference(depth,rid):
    require(depth==1,'Event test fixes one-layer prediction')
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
        suite=unittest.defaultTestLoader.loadTestsFromNames(('tests.test_prefetch_input_event_bench','tests.test_prefetch_input_event'))
        tests=unittest.TextTestRunner(verbosity=2).run(suite)
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),'Event GPU host contracts failed')
        result=dict(passed=True,tests=tests.testsRun,cuda_initialized=False)
    elif phase=='report':
        from .prefetch_input_event_report import report
        result=report()
    else:
        from .prefetch_input_event_runtime import run
        result=run(phase,lease,experiment=__import__('moe_am.prefetch_input_event_bench',fromlist=['run']),plan=plan_for(),manifest=PILOT)
    require(result['passed'] and config()==cfg,'Event source/configuration changed')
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
            argv+=['python3','-m','moe_am.prefetch_input_event_bench',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                before=set((EX/'guard/attempts').glob('input-event-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                            attempt=guard.run_gpu_container(monitor,argv,label='input-event-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='input-event-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    made=set((EX/'guard/attempts').glob('input-event-'+phase+'_*'))-before
                    accepted=[p for p in made if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    require(usable(attempt,gpu),'Actual Event worker exit/release unverified')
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
