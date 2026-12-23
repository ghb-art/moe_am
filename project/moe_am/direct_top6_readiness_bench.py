"""Latest Direct lead3/Top6 readiness only; no search or performance campaign."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,unittest
from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file
from . import prefetch_compose_finite_bench as previous
BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_direct_top6_readiness_v1')
EX=Path('/opt/moe/data/execution/deepseek_direct_top6_readiness_v1')
MODEL,PILOT,REQUEST_IDS=previous.MODEL,previous.PILOT,previous.REQUEST_IDS
CPU,CPU_COMPLETE_EX=previous.CPU,previous.CPU_COMPLETE_EX
CPU_REFERENCE,CPU_EX=previous.CPU_REFERENCE,previous.CPU_EX
STABLE_EX,EVENT_BUILD=previous.STABLE_EX,previous.EVENT_BUILD
CAP=64<<20
PHASES=('audit','diagnose','report')
FILES=('moe_am/direct_top6_readiness_bench.py','moe_am/direct_top6_readiness_runtime.py',
       'moe_am/direct_top6_readiness_report.py','tests/test_direct_top6_readiness_bench.py',
       'tests/test_direct_top6_readiness_probe.py','tests/test_direct_top6_readiness_report.py')
TESTS=('tests.test_direct_top6_readiness_bench','tests.test_direct_top6_readiness_probe','tests.test_direct_top6_readiness_report')
require,save=previous.require,previous.save


def plan_for():
    return dict(depth=3,methods=[dict(name='native',lead=3,k=6,candidate=True)],rounds=1,
        smokes=True,warmups=True,profile=False,diagnose=True)


def request_plan(plan,items):
    # The retained GPU runner canonicalizes the explicit method list to tuple.
    plan=dict(plan,methods=list(plan['methods']))
    require(plan==plan_for() and len(items)==10 and tuple(x['id'] for x in items)==REQUEST_IDS,
        'Reuse all original fixed10 and only the latest lead3/Top6 method')
    method=plan['methods'][0]
    rows=[dict(kind='smoke',item=item,method=method,maximum=9,audit=True,repeat=0) for item in items[:2]]
    rows.append(dict(kind='warmup',item=items[0],method=method,maximum=9,audit=True,repeat=0))
    rows.extend(dict(kind='diagnose',item=item,method=method,maximum=65,audit=False,repeat=0) for item in items)
    return rows


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional>=0,'Nonnegative reservation')
    used=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    require(used+additional<=CAP and total+additional<=36<<30 and free-additional>=20<<30,
        'Readiness64MiB/global36GiB/free20GiB limit')
    return dict(new_bytes=used,global_bytes=total,free_bytes=free)


def config():
    from .prefetch_first_complete import _merge
    prior=read_json(previous.ROOT/'config.json');seal=read_json(previous.ROOT/'final_complete.json')
    require(sha_file(previous.ROOT/'final_complete.json')=='650b1d3fe37e86a3d1c3a46a3ed3774fab659b4111dadbc27f378ca865d92f83'
        and seal['passed'] and seal['science_complete'] and seal['identity']==prior['identity']
        and all(sha_file(p)==h for p,h in seal['files'].items()),'Retain the actual latest sealed Direct implementation')
    extra={str(BASE/name):sha_file(BASE/name) for name in ('moe_am/prefetch_fused_grid_probe.py','moe_am/top4_readiness_probe.py')}
    retained=_merge(prior['sources'],prior['retained'],extra)
    fresh=read_json(PILOT)
    require(sha_file(PILOT)==prior['pilot_manifest_sha256'] and tuple(fresh['request_ids'])==REQUEST_IDS
        and fresh['request_ids']==[x['id'] for x in fresh['requests']],'Same fixed10 requests')
    sources={str(BASE/name):sha_file(BASE/name) for name in FILES}
    value=dict(sources=sources,retained=retained,revision=prior['revision'],seed=17,threads=1,
        parent_root=str(previous.ROOT),parent_final_sha256=sha_file(previous.ROOT/'final_complete.json'),
        parent_identity=prior['identity'],pilot_manifest=str(PILOT),pilot_manifest_sha256=sha_file(PILOT),
        request_ids=list(REQUEST_IDS),source_manifest_path=fresh['source_manifest_path'],
        source_manifest_sha256=fresh['source_manifest_sha256'],
        cpu_final_sha256=prior['cpu_final_sha256'],cpu_complete_sha256=prior['cpu_complete_sha256'],
        cpu_independent_sha256=prior['cpu_independent_sha256'],cpu_receipt_sha256=prior['cpu_receipt_sha256'],
        cpu_build_sha256=prior['cpu_build_sha256'],reference_cpu_build_sha256=prior['reference_cpu_build_sha256'],
        Event_build_sha256=prior['Event_build_sha256'],plan=plan_for(),
        layout=dict(resident_depth=3,slots=418),GPU_sample_target=13000000000,allocator_limit=11000000000,
        definition='Same latest Direct single-search composed-finite native CPU path, full50 bank, gamma-only, one forecast per target; only prefetch eligible prefix changes4 to6.',
        scope='13 actual requests:2 smoke8decode +1 warm8decode +10 readiness64decode. Zero formal timing requests. No predictor search or old sealed science rerun.',
        readiness='Predicted Top6 full-prefix cached-ready at Gate-pre CPU cutoff and actual native IDs ready before demand; include cache hits, retain nopred and unknown, never filter by native selection.',
        interpretation='Primary nonresident physical layers4..26; all targets2..26 and decode0/1plus separately. Request-equal descriptive rates. Nonblocking GPU queries still add CPU probe cost; no throughput claim.',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Frozen readiness source changed')
    else:
        budget(2<<20);atomic_json(path,value)
        for name in FILES:
            out=EX/'source'/value['identity']/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,out)
    return value


def prediction_reference(depth,rid):
    require(depth==3,'Only latest Direct lead3 references')
    return previous.prediction_reference(depth,rid)


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    before=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=before


def sealed_phase(phase,cfg):
    from .speculating_experts import usable
    receipt=read_json(ROOT/'receipts'/(phase+'.json'));path=ROOT/'phases'/(phase+'.json');out=read_json(path)
    attempt=Path(receipt['attempt']);gpu=phase=='diagnose'
    require(out['passed'] and receipt['passed'] and out['identity']==receipt['identity']==cfg['identity']
        and receipt['gpu'] is gpu and receipt['output_sha256']==sha_file(path)
        and receipt['terminal_sha256']==sha_file(attempt/'terminal.json')
        and receipt['release_sha256']==sha_file(attempt/'release.json') and usable(attempt,gpu),
        'Actual matching normal exit/release required: '+phase)
    return out


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=config()
    if phase=='audit':
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        require(result.wasSuccessful() and not result.skipped and not torch.cuda.is_initialized(),'Readiness CPU contracts failed')
        value=dict(passed=True,tests=result.testsRun,cuda_initialized=False)
    elif phase=='diagnose':
        from .direct_top6_readiness_runtime import run
        value=run(phase,lease,experiment=__import__(__name__,fromlist=['config']),plan=plan_for(),manifest=PILOT)
        require(value['requests']==13 and value['formal_requests']==0,'Only13 diagnostic/smoke requests allowed')
    else:
        from .direct_top6_readiness_report import report
        value=report()
    require(value['passed'] and config()==cfg,'Actual readiness phase identity changed')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in PHASES,'Unknown readiness phase');cfg=config()
    receipt=ROOT/'receipts'/(phase+'.json');output=ROOT/'phases'/(phase+'.json');gpu=phase=='diagnose'
    if receipt.exists():sealed_phase(phase,cfg);return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv.append('CUDA_VISIBLE_DEVICES=')
            argv+=['python3','-c','from moe_am.direct_top6_readiness_bench import main; main()',phase,'--worker','--lease-path',str(monitor.path)]
            before=set((EX/'guard/attempts').glob('direct-top6-readiness-'+phase+'_*'))
            try:
                if gpu:
                    with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                        attempt=guard.run_gpu_container(monitor,argv,label='direct-top6-readiness-'+phase)
                else:attempt=run_cpu_container(monitor,argv,label='direct-top6-readiness-'+phase)
            except (BusinessBusy,RuntimeError):
                made=set((EX/'guard/attempts').glob('direct-top6-readiness-'+phase+'_*'))-before
                accepted=[p for p in made if output.exists() and usable(p,gpu)]
                if len(accepted)!=1:raise
                attempt=accepted[0]
    value=read_json(output);require(value['passed'] and value['identity']==cfg['identity'] and usable(attempt,gpu),'Readiness output/release failed')
    atomic_json(receipt,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),gpu=gpu,
        output_sha256=sha_file(output),terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def run_campaign():
    for phase in PHASES:launch(phase)
    atomic_json(ROOT/'campaign_complete.json',dict(passed=True,identity=config()['identity'],at=now(),
        science_complete=True,diagnostic_only=True,formal_performance_measured=False,automatic_resume=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=(*PHASES,'run','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:worker(a.command,a.lease_path)
    elif a.command=='run':run_campaign()
    elif a.command=='status':
        path=ROOT/'progress.json';print(json.dumps(read_json(path) if path.exists() else dict(stage='prepared_not_started')))
    else:launch(a.command)
if __name__=='__main__':main()
