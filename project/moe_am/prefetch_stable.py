"""Search for reproducible >=2% gains over the same best native demand LRU.

Separate results and reversible bindings; never edits or resumes old science.
"""
from pathlib import Path
from contextlib import contextmanager
import argparse,json,random,shutil,unittest
from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_prefetch_stable_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_stable_v1')
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PARENT=ROOT.parent/'deepseek_prefetch_fused_grid_v1'
PILOT=EX.parent/'deepseek_prefetch_residual_fused_v1/future_confirmation_requests.json'
CAP=128<<20
FILES=('moe_am/prefetch_stable.py','moe_am/prefetch_stable_runtime.py',
    'moe_am/prefetch_stable_report.py','moe_am/prefetch_stable_gc.py',
    'tests/test_prefetch_stable.py','tests/test_prefetch_stable_gc.py','tests/test_prefetch_stable_report.py')
PHASES=('audit','trace','pilot1','pilot2','pilot3','select','confirm1','confirm2','report')

def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    new=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if new+additional>CAP or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('New128MiB/global36GiB/free20GiB protection reached')
    return dict(new_bytes=new,global_bytes=total,free_bytes=free)

def prepare():
    """Freeze held-out request identities before using any new performance."""
    original=read_json(PILOT);manifest=read_json(original['source_manifest_path'])
    excluded={x['document_group'] for x in original['requests']}
    candidates=sorted((x for x in manifest['traces'] if x['document_group'] not in excluded),key=lambda x:x['id'])
    chosen=random.Random(171113).sample(candidates,10)
    rows=[]
    for row in chosen:
        row=dict(row);meta=read_json(row['metadata_path'])
        if sha_file(row['metadata_path'])!=row['metadata_sha256']:raise ValueError('Historical metadata changed')
        row['input_ids']=meta['input_ids'];rows.append(row)
    if len({r['document_group'] for r in rows})!=10:raise ValueError('Confirmation must use10 distinct groups')
    value=dict(seed=171113,planned_rounds=3,request_ids=[r['id'] for r in rows],requests=rows,
        source_manifest_path=original['source_manifest_path'],source_manifest_sha256=original['source_manifest_sha256'],
        excluded_pilot_ids=original['request_ids'],scope='Independent of this search selection, but still conditional on existing overlapping50-history')
    path=ROOT/'inputs/confirmation10.json'
    if path.exists():
        if read_json(path)!=value:raise ValueError('Preselected confirmation identities changed')
    else:budget(128<<10);atomic_json(path,value)
    return path

def config():
    confirmation=prepare();prior=read_json(PARENT/'config.json')
    if sha_file(PARENT/'final_complete.json')!='0937cf7128e5a45f5ed5257c34ff7646c5c7ac204eba199911482bda0a83feb4':
        raise ValueError('Prior science seal changed')
    retained={**prior['retained'],**prior['sources']}
    for path,wanted in retained.items():
        if sha_file(path)!=wanted:raise ValueError('Old frozen source changed')
    cpu=read_json(ROOT/'cpu/release_receipt.json')
    if not cpu['passed'] or cpu['output_sha256']!=sha_file(ROOT/'cpu/finite_complete.json'):
        raise ValueError('New finite CPU stage is incomplete')
    cpu_config=read_json(ROOT/'cpu/config.json')
    for path,wanted in cpu_config['sources'].items():
        if sha_file(path)!=wanted:raise ValueError('Verified CPU candidate source changed')
    value=dict(sources={str(BASE/p):sha_file(BASE/p) for p in FILES},retained=retained,
        prior_final_sha256=sha_file(PARENT/'final_complete.json'),cpu_receipt_sha256=sha_file(ROOT/'cpu/release_receipt.json'),
        cpu_complete_sha256=sha_file(ROOT/'cpu/finite_complete.json'),cpu_config_sha256=sha_file(ROOT/'cpu/config.json'),
        cpu_sources=cpu_config['sources'],
        pilot_manifest=str(PILOT),pilot_manifest_sha256=sha_file(PILOT),
        confirmation_manifest=str(confirmation),confirmation_manifest_sha256=sha_file(confirmation),
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',seed=17,threads=1,
        GPU_sample_target=13000000000,allocator_limit=11000000000,
        prediction='Existing full50 exact CPU joint gamma-only; once per target2..26; lead1/2/3 only; full Top6 forecast; prefetch K4 only in first search',
        GC='Identical LRU/prefetch: no automatic GC within service; fullGC after every request, charged in independent service_wall_ms; default GC trace is diagnostic only',
        optimization='Exact compact query preparation + newly validated finite commit batching; no new history or GPU storage; no light_source0 combined confound',
        plans='Three layouts310/364/418; each pilot same5 x3arms x3rounds; selected winner two fresh-worker confirmations on10 other requests x2arms x3rounds',
        selection='Maximize weakest of request-equal same-layout-LRU relative mean gains for core request, GC-inclusive service and decode; tie smaller service then shorter lead',
        acceptance='For EACH confirmation batch, request-equal mean speed gain lower95%paired-bootstrap bound >=2% for core request, service including fullGC and decode; not simply a negative difference',
        scope='No stable-speed claim before both confirmation batches pass; no cross-domain/theoretical-optimum claim',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value=json.loads(json.dumps(value));value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():
        if read_json(path)!=value:raise ValueError('Frozen stable experiment source changed')
    else:
        budget(128<<10);atomic_json(path,value)
        for name in FILES:
            p=EX/'source'/value['identity']/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,p)
    return value

def prediction_reference(depth,rid):
    from .prefetch_multihop_bench import prediction_reference as old
    return old(f'd{depth}k4',rid)

def save(path,value):
    from .fate_paper_run import save as old
    old(path,value)

def plan_for(phase):
    if phase=='trace':
        depth=1;methods=[dict(name='demand',lead=0,k=0,candidate=False),dict(name='base',lead=1,k=4,candidate=False)]
    elif phase.startswith('pilot'):
        depth=int(phase[-1]);methods=[dict(name='demand',lead=0,k=0,candidate=False),
            dict(name='base',lead=depth,k=4,candidate=False),dict(name='optimized',lead=depth,k=4,candidate=True)]
    elif phase.startswith('confirm'):
        selected=read_json(ROOT/'selection.json')['selected'];depth=selected['depth']
        methods=[dict(name='demand',lead=0,k=0,candidate=False),
            dict(name='optimized',lead=depth,k=4,candidate=True)]
    else:raise ValueError('Unknown GPU phase')
    return dict(depth=depth,methods=methods,rounds=3,smokes=True,warmups=True,profile=False,diagnose=False,trace=phase=='trace')

@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space;shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old

def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=config();check_lease(lease)
    if phase=='audit':
        names=('tests.test_prefetch_stable','tests.test_prefetch_stable_gc','tests.test_prefetch_stable_report')
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
        if not tests.wasSuccessful() or tests.skipped or torch.cuda.is_initialized():raise RuntimeError('Stable CPU contracts failed')
        value=dict(passed=True,tests=tests.testsRun,cuda_initialized=False)
    elif phase=='select':
        from .prefetch_stable_report import select
        value=select()
    elif phase=='report':
        from .prefetch_stable_report import report
        value=report()
    else:
        from .prefetch_stable_runtime import run
        value=run(phase,lease,experiment=__import__('moe_am.prefetch_stable',fromlist=['run']),plan=plan_for(phase),
            manifest=Path(cfg['confirmation_manifest']) if phase.startswith('confirm') else PILOT)
    if not value['passed'] or config()!=cfg:raise RuntimeError('Stage/source identity failed')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))

def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg=config();gpu=phase not in ('audit','select','report')
    out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        s=read_json(seal)
        if not s['passed'] or s['identity']!=cfg['identity'] or s['output_sha256']!=sha_file(out):raise RuntimeError('Completed stable receipt changed')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_stable',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'progress.json',dict(stage='waiting_'+phase,at=now()))
                previous=set((EX/'guard/attempts').glob('stable-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                            attempt=guard.run_gpu_container(monitor,argv,label='stable-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='stable-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    made=set((EX/'guard/attempts').glob('stable-'+phase+'_*'))-previous
                    good=[p for p in made if out.exists() and usable(p,gpu)]
                    if len(good)==1:attempt=good[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,gpu):raise RuntimeError('Worker exit and release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),gpu=gpu,
        output_sha256=sha_file(out),terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=(*PHASES,'run','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:return worker(a.command,a.lease_path)
    if a.command=='status':
        print(json.dumps(read_json(ROOT/'progress.json') if (ROOT/'progress.json').exists() else dict(stage='CPU_ready'),ensure_ascii=False));return
    for phase in (PHASES if a.command=='run' else PHASES[:PHASES.index(a.command)+1]):launch(phase)
    if a.command=='run':
        report=read_json(ROOT/'report/summary.json')
        atomic_json(ROOT/'campaign_complete.json',dict(passed=True,identity=config()['identity'],
            stable_two_percent_achieved=report['stable_two_percent_achieved'],automatic_resume=False,
            note='A completed campaign is not an achieved optimization goal unless both independent confirmation batches pass',resources=budget(),at=now()))

if __name__=='__main__':main()
