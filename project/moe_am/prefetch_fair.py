"""Supplemental same-worker default-GC LRU versus managed CPU prefetch.

No old experiment is resumed or modified. Importing this entry does not
freeze configuration, build helpers or launch a scientific worker.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil
import unittest

from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_prefetch_fair_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_fair_v1')
STABLE=ROOT.parent/'deepseek_prefetch_stable_v1'
STABLE_EX=EX.parent/'deepseek_prefetch_stable_v1'
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PILOT=EX.parent/'deepseek_prefetch_residual_fused_v1/future_confirmation_requests.json'
CONFIRMATION=STABLE/'inputs/confirmation10.json'
CAP=64<<20
PHASES=('audit','pilot','select','confirm1','confirm2','report')
FILES=('moe_am/prefetch_fair.py','moe_am/prefetch_fair_runtime.py','moe_am/prefetch_fair_report.py',
    'tests/test_prefetch_fair.py','tests/test_prefetch_fair_report.py',
    'moe_am/prefetch_fair_gc.py','tests/test_prefetch_fair_gc.py',
    'moe_am/prefetch_lossless_log.py','tests/test_prefetch_lossless_log.py',
    'moe_am/prefetch_lazy_admission.py','tests/test_prefetch_lazy_admission.py')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    new=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if new+additional>CAP or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('New64MiB/global36GiB/free20GiB protection reached')
    return dict(new_bytes=new,global_bytes=total,free_bytes=free)


def config():
    prior=read_json(STABLE/'config.json');cpu=read_json(STABLE/'cpu/finite_complete.json')
    receipt=read_json(STABLE/'cpu/release_receipt.json')
    if (not receipt['passed'] or receipt['output_sha256']!=sha_file(STABLE/'cpu/finite_complete.json')
            or not cpu['passed'] or cpu['cuda_initialized'] or not cpu['candidate_eligible_for_system_test']
            or cpu['all_lead_equivalence']['events_by_lead']!={'1':80000,'2':80000,'3':80000}
            or cpu['build_sha256']!=sha_file(STABLE_EX/'cpu_finite/native/build.json')):
        raise ValueError('Existing exact CPU helper proof is incomplete')
    retained={**prior['retained'],**prior['sources'],**prior['cpu_sources']}
    for path,wanted in retained.items():
        if sha_file(path)!=wanted:raise ValueError('Retained implementation changed: '+path)
    inputs={name:dict(path=str(path),sha256=sha_file(path)) for name,path in
            (('pilot',PILOT),('confirmation',CONFIRMATION))}
    value=dict(sources={str(BASE/p):sha_file(BASE/p) for p in FILES},retained=retained,
        stable_config_sha256=sha_file(STABLE/'config.json'),
        cpu_complete_sha256=sha_file(STABLE/'cpu/finite_complete.json'),
        cpu_receipt_sha256=sha_file(STABLE/'cpu/release_receipt.json'),
        cpu_build_sha256=sha_file(STABLE_EX/'cpu_finite/native/build.json'),
        pilot_manifest=inputs['pilot']['path'],pilot_manifest_sha256=inputs['pilot']['sha256'],
        confirmation_manifest=inputs['confirmation']['path'],confirmation_manifest_sha256=inputs['confirmation']['sha256'],
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',seed=17,threads=1,lead=1,k=4,slots=310,
        GPU_sample_target=13000000000,allocator_limit=11000000000,
        prediction='Full50 CPU joint gamma-only once per target2..26; unchanged native residual, routing, candidates and ranked full6',
        methods='default demand; managed demand; managed base with exact compact+finite helpers; managed optimized with those helpers plus lazy admission',
        GC='One common post-warmup fullGC; default demand keeps original automatic GC/threshold and no per-request forced collection; managed requests include their own fullGC and restore in service wall',
        carryover='Same interpreter: preceding managed collection can benefit a following default request; conservative shared-process baseline, not independent interpreters',
        rotation='Seed17 fixed shuffled order and cyclic request/round shifts; four arms x3rounds cannot occupy all four positions per request; overall positions differ by at most one',
        selection='Choose base or optimized by maximum weakest mean request-paired relative gain across core/decode/service and all carried LRU baselines; tie lower service then method name',
        confirmation='Same10 previously preselected IDs disjoint from this pilot,3rounds in each of two fresh workers; default LRU always; include managed LRU if pilot is faster on any primary metric',
        acceptance='Every confirmation batch, against default LRU and any carried managed LRU, lower95 paired request bootstrap gain >=.02 for core request/decode/service',
        log_format='Full actual raw JSON lossless XZ envelope inside gzip; compression occurs after all timed request work; no event deletion or expected-label reconstruction',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value=json.loads(json.dumps(value));value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():
        if read_json(path)!=value:raise ValueError('Frozen supplemental configuration changed')
    else:
        budget(256<<10);atomic_json(path,value)
        for name in FILES:
            target=EX/'source'/value['identity']/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/name,target)
    return value


def prediction_reference(depth,rid):
    if depth!=1:raise ValueError('Supplement fixes one-layer prediction')
    from .prefetch_multihop_bench import prediction_reference as old
    return old('d1k4',rid)


def save(path,value):
    from .fate_paper_run import save as old
    from .prefetch_lossless_log import encode
    old(path,encode(value))


def plan_for(phase,selection=None):
    available={
        'demand':dict(name='demand',lead=0,k=0,candidate=False),
        'managed_demand':dict(name='managed_demand',lead=0,k=0,candidate=False),
        'base':dict(name='base',lead=1,k=4,candidate=True),
        'optimized':dict(name='optimized',lead=1,k=4,candidate=True)}
    if phase=='pilot':names=('demand','managed_demand','base','optimized')
    elif phase in ('confirm1','confirm2'):
        selection=read_json(ROOT/'selection.json') if selection is None else selection
        names=tuple(selection['baselines'])+(selection['selected']['method'],)
        if (not names or names[0]!='demand' or len(set(names))!=len(names)
                or set(names[:-1]) not in ({'demand'},{'demand','managed_demand'})
                or names[-1] not in ('base','optimized')):raise ValueError('Invalid frozen fair selection')
    else:raise ValueError('Unknown supplemental GPU phase')
    return dict(depth=1,methods=[available[name] for name in names],rounds=3,
                smokes=True,warmups=True,profile=False,diagnose=False)


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);cfg=config();check_lease(lease)
    if phase=='audit':
        names=('tests.test_prefetch_fair','tests.test_prefetch_fair_report','tests.test_prefetch_fair_gc',
               'tests.test_prefetch_lossless_log','tests.test_prefetch_lazy_admission')
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
        if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():raise RuntimeError('Fair CPU contracts failed')
        value=dict(passed=True,tests=result.testsRun,cuda_initialized=False)
    elif phase in ('select','report'):
        from . import prefetch_fair_report as reports
        value=getattr(reports,phase)()
    else:
        from .prefetch_fair_runtime import run
        value=run(phase,lease,experiment=__import__('moe_am.prefetch_fair',fromlist=['run']),
                  plan=plan_for(phase),manifest=CONFIRMATION if phase.startswith('confirm') else PILOT)
    if not value['passed'] or config()!=cfg:raise RuntimeError('Supplemental stage/source identity failed')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg=config();gpu=phase in ('pilot','confirm1','confirm2')
    output=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof=read_json(seal)
        if not proof['passed'] or proof['identity']!=cfg['identity'] or proof['output_sha256']!=sha_file(output):
            raise RuntimeError('Completed fair receipt changed')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_fair',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'progress.json',dict(stage='waiting_'+phase,at=now()))
                previous=set((EX/'guard/attempts').glob('fair-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                            attempt=guard.run_gpu_container(monitor,argv,label='fair-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='fair-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    made=set((EX/'guard/attempts').glob('fair-'+phase+'_*'))-previous
                    good=[p for p in made if output.exists() and usable(p,gpu)]
                    if len(good)==1:attempt=good[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,gpu):raise RuntimeError('Fair worker exit/release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),gpu=gpu,
        output_sha256=sha_file(output),terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(*PHASES,'run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:return worker(args.command,args.lease_path)
    if args.command=='status':
        print(json.dumps(read_json(ROOT/'progress.json') if (ROOT/'progress.json').exists() else dict(stage='not_started')));return
    for phase in (PHASES if args.command=='run' else PHASES[:PHASES.index(args.command)+1]):launch(phase)
    if args.command=='run':
        result=read_json(ROOT/'report/summary.json')
        atomic_json(ROOT/'campaign_complete.json',dict(passed=True,identity=config()['identity'],
            stable_two_percent_achieved=result['stable_two_percent_achieved'],automatic_resume=False,
            resources=budget(),at=now(),note='Completed is not achieved unless both fair confirmations pass all criteria'))


if __name__=='__main__':main()
