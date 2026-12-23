"""Fresh small default-GC Event comparison with canonical CPU borrowing."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/deepseek_prefetch_canonical_borrow_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_canonical_borrow_v1')
PRIOR=ROOT.parent/'deepseek_prefetch_input_event_v1'
CANONICAL_CPU=ROOT.parent/'deepseek_canonical_borrow_cpu_v1'
CPU_EX=EX.parent/'deepseek_first_complete_cpu_v1'
EVENT_BUILD=EX.parent/'deepseek_input_event_cpu_v1/native'
STABLE_EX=EX.parent/'deepseek_prefetch_stable_v1';MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PILOT=EX.parent/'deepseek_prefetch_residual_fused_v1/future_confirmation_requests.json'
CAP=64<<20;PHASES=('audit','pilot','report')
FILES=('moe_am/prefetch_canonical_borrow.py','moe_am/prefetch_canonical_borrow_runtime.py',
       'moe_am/prefetch_canonical_borrow_report.py','tests/test_prefetch_canonical_borrow.py')


def require(ok,why):
    if not ok:raise RuntimeError(why)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional>=0,'Expected nonnegative artifact reservation')
    used=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    require(used+additional<=CAP and total+additional<=36<<30 and free-additional>=20<<30,
            'CanonicalGPU64MiB/global36GiB/free20GiB protection reached')
    return dict(new_bytes=used,global_bytes=total,free_bytes=free)


def cpu_eligibility(value):
    quiet=value['benchmark'];paired=quiet['canonical_minus_first_complete']
    require(value['passed'] and value['requests']==50 and value['events']==80000
        and value['cuda_initialized'] is False and value['storage_unchanged']
        and value['actual_native_calls']==dict(first_complete=160000,match=0,route=0)
        and value['actual_borrow_calls_per_arm']==value['candidate_same_object_returns']==246400
        and value['true_input_vectors_unchanged'] and value['original_input_stats_equal']
        and quiet['passed'] and quiet['rows']==30 and quiet['rounds']==3,
        'Actual canonical full50 numerical/storage/borrow/quiet proof required')
    measures={name:paired[name] for name in ('token_wall_mean_ms','predictor_request_wall_ms')}
    require(all(r['requests']==5 and r['bootstrap_repeats']==2000 and r['seed']==17
        and r['low']<=r['mean']<=r['high'] for r in measures.values()),'CPU paired scope differs')
    return dict(candidate_eligible_for_system_test=all(r['mean']<0 and r['high']<0 for r in measures.values()),
        admission_metrics=measures,cpu_ready_difference=paired['cpu_ready_mean_us'],
        CPU_ready_improvement_required=False,request_ids=quiet['request_ids'],
        interpretation='Admission uses Token and complete CPU replay cost; CPU-ready interval may cross0. None is model speedup.')


def config():
    from .speculating_experts import usable
    from .prefetch_input_event_bench import _merge
    prior=read_json(PRIOR/'config.json');cpu=read_json(CANONICAL_CPU/'complete.json')
    control=read_json(CANONICAL_CPU/'control_config.json');stage=read_json(CANONICAL_CPU/'config.json')
    release=read_json(CANONICAL_CPU/'release_receipt.json');worker=read_json(CANONICAL_CPU/'worker_complete.json')
    pre=read_json(CANONICAL_CPU/'pre_data_audit.json');post=read_json(CANONICAL_CPU/'post_data_audit.json')
    attempt=Path(release['attempt']);evidence=cpu_eligibility(cpu)
    require(evidence['candidate_eligible_for_system_test'],'CPU Token/request quiet benefit not established; GPU disabled')
    require(release['passed'] and worker['passed'] and worker['cuda_initialized'] is False
        and release['identity']==worker['identity']==control['identity']
        and release['output_sha256']==worker['output_sha256']==sha_file(CANONICAL_CPU/'complete.json')
        and release['worker_sha256']==sha_file(CANONICAL_CPU/'worker_complete.json')
        and release['terminal_sha256']==sha_file(attempt/'terminal.json')
        and release['release_sha256']==sha_file(attempt/'release.json') and usable(attempt,False)
        and cpu['config_sha256']==sha_file(CANONICAL_CPU/'config.json')
        and pre['passed'] and post['passed'] and pre['sha256']==post['sha256']
        and worker['pre_data_audit_sha256']==sha_file(CANONICAL_CPU/'pre_data_audit.json')
        and worker['post_data_audit_sha256']==sha_file(CANONICAL_CPU/'post_data_audit.json'),
        'Actual CPU before/after identity and normal exit/release are unverified')
    retained=_merge(prior['retained'],prior['sources'],control['sources'],control['retained'],stage['sources'])
    fresh=read_json(PILOT)
    require(evidence['request_ids']==fresh['request_ids'] and sha_file(PILOT)==prior['pilot_manifest_sha256']
        and len(fresh['requests'])==5 and fresh['request_ids']==[r['id'] for r in fresh['requests']],
        'Original fixed five request identity changed')
    require(sha_file(CPU_EX/'native/build.json')==read_json(ROOT.parent/'deepseek_prefetch_first_complete_v1/config.json')['CPU_build_sha256']
        and sha_file(EVENT_BUILD/'build.json')==prior['Event_build_sha256'],'Reused actual native binaries changed')
    value=dict(sources={str(BASE/name):sha_file(BASE/name) for name in FILES},retained=retained,
        CPU_evidence=prior['CPU_evidence'],Event_CPU_evidence=prior['Event_CPU_evidence'],Canonical_CPU_evidence=evidence,
        Canonical_CPU_complete_sha256=sha_file(CANONICAL_CPU/'complete.json'),
        Canonical_CPU_release_sha256=sha_file(CANONICAL_CPU/'release_receipt.json'),
        Canonical_pre_audit_sha256=sha_file(CANONICAL_CPU/'pre_data_audit.json'),
        Canonical_post_audit_sha256=sha_file(CANONICAL_CPU/'post_data_audit.json'),
        prior_config_sha256=sha_file(PRIOR/'config.json'),pilot_manifest=str(PILOT),pilot_manifest_sha256=sha_file(PILOT),
        source_manifest_path=fresh['source_manifest_path'],source_manifest_sha256=fresh['source_manifest_sha256'],
        revision=prior['revision'],seed=17,threads=1,slots=310,resident_depth=1,
        GPU_sample_target=13000000000,allocator_limit=11000000000,gc_policy='original_auto_all',
        methods='Default demand LRU; first_complete+blockingEvent; identical prediction/Event with only canonical _borrow enabled',
        prediction='Same full50 CPU joint gamma-only, full6 IDs, one-layer ranked-prefix4 prefetch; native model unchanged',
        event='One initialized pool-owned Event across36 predictor requests, first smoke initialization only; all necessary wait/scope drain in actual cost',
        canonical='Same canonical pinned CPU rows/real residual objects returned by inherited _borrow; no new Tensor/key/history/queue. Smoke-only actual identity/call/counter probe; formal none.',
        plan='6real8Dsmokes+3warmups+fixed5x3armsx3rotated rounds=45formal;54fresh raw files',
        scope='Small exploratory system test only; old model timings not reused; no dispatch optimization/diagnostics added',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Frozen canonical GPU identity changed')
    else:
        budget(256<<10);atomic_json(path,value)
        for name in FILES:
            target=EX/'source'/value['identity']/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,target)
    return value


def plan_for():
    return dict(depth=1,methods=[dict(name='demand',lead=0,k=0,candidate=False),
        dict(name='event',lead=1,k=4,candidate=True),dict(name='canonical',lead=1,k=4,candidate=True)],
        rounds=3,smokes=True,warmups=True,profile=False,diagnose=False)


def prediction_reference(depth,rid):
    require(depth==1,'Canonical test fixes one-layer prediction')
    from .prefetch_stable import prediction_reference as prior
    return prior(depth,rid)


def save(path,value):
    from .prefetch_input_event_bench import save as prior
    prior(path,value)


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
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_prefetch_canonical_borrow'))
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),'Canonical GPU host contracts failed')
        result=dict(passed=True,tests=tests.testsRun,cuda_initialized=False)
    elif phase=='report':
        from .prefetch_canonical_borrow_report import report
        result=report()
    else:
        from .prefetch_canonical_borrow_runtime import run
        result=run(phase,lease,experiment=__import__('moe_am.prefetch_canonical_borrow',fromlist=['run']),plan=plan_for(),manifest=PILOT)
    require(result['passed'] and config()==cfg,'Source/configuration identity changed')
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
            argv+=['python3','-m','moe_am.prefetch_canonical_borrow',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                before=set((EX/'guard/attempts').glob('canonical-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                            attempt=guard.run_gpu_container(monitor,argv,label='canonical-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='canonical-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    made=set((EX/'guard/attempts').glob('canonical-'+phase+'_*'))-before
                    accepted=[p for p in made if out.exists() and usable(p,gpu)]
                    if len(accepted)==1:attempt=accepted[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    require(usable(attempt,gpu),'Actual canonical worker exit/release is unverified')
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
