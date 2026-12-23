"""Same-row, single-search D2/D3 prefetch versus fair resident-layout LRU.

The separate CPU quality/reference campaign must complete first. Importing
this entry never freezes configuration, prepares history or launches work.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse,gzip,json,shutil,unittest
from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_prefetch_direct_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_direct_v1')
CPU=ROOT.parent/'deepseek_direct_lookahead_cpu_v1'
CPU_EX=EX.parent/'deepseek_direct_lookahead_cpu_v1'
STABLE=ROOT.parent/'deepseek_prefetch_stable_v1'
STABLE_EX=EX.parent/'deepseek_prefetch_stable_v1'
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
PILOT=EX.parent/'deepseek_prefetch_residual_fused_v1/future_confirmation_requests.json'
CONFIRMATION=STABLE/'inputs/confirmation10.json'
CPU_FINAL_SHA256='938d74d781628a13926f05e595b443b88474bd2b2525b92895225678c79eb8ff'
CAP=64<<20
PHASES=('audit','pilot2','pilot3','select','confirm1','confirm2','report')
FILES=('moe_am/prefetch_direct_bench.py','moe_am/prefetch_direct_bench_runtime.py',
    'moe_am/prefetch_direct_bench_report.py','tests/test_prefetch_direct_bench.py',
    'tests/test_prefetch_direct_bench_report.py','moe_am/prefetch_fair_gc.py',
    'tests/test_prefetch_fair_gc.py','moe_am/prefetch_lossless_log.py','tests/test_prefetch_lossless_log.py')


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    new=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    if new+additional>CAP or total+additional>36<<30 or free-additional<20<<30:
        raise RuntimeError('New64MiB/global36GiB/free20GiB protection reached')
    return dict(new_bytes=new,global_bytes=total,free_bytes=free)


def config():
    control=read_json(CPU/'control_config.json');quality=read_json(CPU/'complete.json')
    receipt=read_json(CPU/'release_receipt.json');cpu_cfg=read_json(CPU/'config.json')
    if (sha_file(CPU/'complete.json')!=CPU_FINAL_SHA256 or not receipt['passed']
            or receipt['output_sha256']!=CPU_FINAL_SHA256 or not quality['passed']
            or quality['cuda_initialized'] or quality['physical_GPU_work']
            or quality['config_sha256']!=sha_file(CPU/'config.json')
            or quality['full50_frozen_D1_checks']!=80000 or not quality['direct_lookahead_quality_is_new']):
        raise ValueError('Completed native direct CPU proof is missing or changed')
    if any(not quality['quality'][str(d)]['passed'] or quality['quality'][str(d)]['events']!=80000
           or quality['quality'][str(d)]['native_calls']['match']!=80000
           or quality['quality'][str(d)]['native_calls']['route']!=80000 for d in (1,2,3)):
        raise ValueError('Direct CPU search/Gate coverage is incomplete')
    retained={**control['retained'],**control['sources']}
    for path,wanted in retained.items():
        if sha_file(path)!=wanted:raise ValueError('Retained implementation changed: '+path)
    if cpu_cfg['composer_build_sha256']!=sha_file(CPU_EX/'native/build.json'):
        raise ValueError('Verified direct native composer build changed')
    value=dict(sources={str(BASE/p):sha_file(BASE/p) for p in FILES},retained=retained,
        cpu_control_sha256=sha_file(CPU/'control_config.json'),cpu_config_sha256=sha_file(CPU/'config.json'),
        cpu_complete_sha256=CPU_FINAL_SHA256,cpu_receipt_sha256=sha_file(CPU/'release_receipt.json'),
        composer_build_sha256=sha_file(CPU_EX/'native/build.json'),
        pilot_manifest=str(PILOT),pilot_manifest_sha256=sha_file(PILOT),
        confirmation_manifest=str(CONFIRMATION),confirmation_manifest_sha256=sha_file(CONFIRMATION),
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',seed=17,threads=1,leads=[2,3],k=4,
        GPU_sample_target=13000000000,allocator_limit=11000000000,
        prediction='ONE target-Gate exact joint search from real source a_s and m_(s-1), or a0/e; same historical row supplies full BF16 m/a path; one final gamma-only Gate',
        references='NEW direct CPU all50 event ledgers only; rolling D2/D3 references are forbidden',
        preparation='Same existing two CPU key matrices rekeyed once in place before timing; original base owns compact native module; first_history remains shared and unused for queries',
        methods='default-GC demand LRU; managed-GC demand LRU; managed-GC direct CPU lookahead Top4 prefetch',
        layouts='D2=364slots/front2resident;D3=418slots/front3resident; same-layout LRUs, transport and native model',
        GC='One common post-warmup fullGC; default LRU has no per-request forced GC; managed own fullGC is inside service wall',
        carryover='Same interpreter: managed cleanup can benefit following default requests; not independent-interpreter evidence',
        selection='Max weakest mean request-paired core/decode/service relative gain over default and any faster managed LRU; tie service then smaller lead; mean minimum>=.02 required before confirmation',
        confirmation='Same10 IDs disjoint from pilot but previously measured in other campaigns; chosen layout/candidate only,3rounds in each of two fresh workers',
        acceptance='For BOTH confirmation batches and EVERY retained LRU baseline, lower95 paired request bootstrap gain >=.02 for core request/decode/service',
        log_format='Full actual raw events, lossless XZ JSON envelope inside gzip; no expected-label reconstruction; scientific writing outside request service',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value=json.loads(json.dumps(value));value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():
        if read_json(path)!=value:raise ValueError('Frozen direct GPU configuration changed')
    else:
        budget(256<<10);atomic_json(path,value)
        for name in FILES:
            target=EX/'source'/value['identity']/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/name,target)
    return value


def prediction_reference(depth,rid):
    if depth not in (2,3):raise ValueError('Only new direct D2/D3 references are legal')
    result=read_json(CPU/'complete.json');stem=rid.replace(':','_');folder=CPU/'quality'/f'd{depth}'
    marker=folder/'requests'/(stem+'.json');events=folder/'events'/(stem+'.jsonl.gz')
    proof=read_json(marker)
    if (sha_file(CPU/'complete.json')!=CPU_FINAL_SHA256 or not proof['passed']
            or sha_file(marker)!=result['quality'][str(depth)]['request_receipts'][rid]
            or proof['identity']!=result['identity'] or proof['events_sha256']!=sha_file(events)
            or proof['events']!=1600 or proof['lead']!=depth):
        raise ValueError('New direct CPU request reference changed')
    with gzip.open(events,'rt') as stream:rows=[json.loads(line) for line in stream]
    index={(r['decode_step'],r['target_layer']):r for r in rows}
    if (len(rows)!=len(index) or set(index)!={(t,l) for t in range(64) for l in range(2,27)}
            or any(r['request_id']!=rid or r['max_lead']!=depth or r['matching_calls']!=1
                   or len(r['hops'])!=1 or r['hops'][0]['layer']!=r['target_layer']
                   or r['mechanism']!='direct_same_row_one_search' for r in rows)):
        raise ValueError('Direct reference is incomplete or incorrectly relabeled as rolling')
    return index


def save(path,value):
    from .fate_paper_run import save as old
    from .prefetch_lossless_log import encode
    old(path,encode(value))


def plan_for(phase,selection=None):
    if phase in ('pilot2','pilot3'):depth=int(phase[-1]);names=('demand','managed_demand','direct')
    elif phase in ('confirm1','confirm2'):
        selection=read_json(ROOT/'selection.json') if selection is None else selection
        if not selection['promising']:raise ValueError('Pilot is not promising; confirmation remains unmeasured')
        depth=selection['selected']['depth'];names=tuple(selection['baselines'])+('direct',)
        if names[0]!='demand' or len(set(names))!=len(names) or set(names[:-1]) not in ({'demand'},{'demand','managed_demand'}):
            raise ValueError('Untouched default LRU must remain in confirmation')
    else:raise ValueError('Unknown direct GPU phase')
    if depth not in (2,3):raise ValueError('Direct GPU layouts are D2/D3 only')
    methods=[dict(name=name,lead=depth if name=='direct' else 0,k=4 if name=='direct' else 0,
                  candidate=name=='direct') for name in names]
    return dict(depth=depth,methods=methods,rounds=3,smokes=True,warmups=True,profile=False,diagnose=False)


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
        names=('tests.test_prefetch_direct_bench','tests.test_prefetch_direct_bench_report',
               'tests.test_prefetch_direct_lookahead_live','tests.test_prefetch_fair_gc','tests.test_prefetch_lossless_log')
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
        if not tests.wasSuccessful() or tests.skipped or torch.cuda.is_initialized():raise RuntimeError('Direct GPU contracts failed')
        value=dict(passed=True,tests=tests.testsRun,cuda_initialized=False)
    elif phase in ('select','report'):
        from . import prefetch_direct_bench_report as reports
        value=getattr(reports,phase)()
    else:
        from .prefetch_direct_bench_runtime import run
        value=run(phase,lease,experiment=__import__('moe_am.prefetch_direct_bench',fromlist=['run']),
                  plan=plan_for(phase),manifest=CONFIRMATION if phase.startswith('confirm') else PILOT)
    if not value['passed'] or config()!=cfg:raise RuntimeError('Direct GPU stage/source identity failed')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg=config()
    if phase.startswith('confirm') and not read_json(ROOT/'selection.json')['promising']:
        atomic_json(ROOT/'progress.json',dict(stage='not_measured_'+phase,reason='Pilot weakest mean gain below2%',at=now()));return
    gpu=phase in ('pilot2','pilot3','confirm1','confirm2')
    out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof=read_json(seal)
        if not proof['passed'] or proof['identity']!=cfg['identity'] or proof['output_sha256']!=sha_file(out):
            raise RuntimeError('Completed direct GPU receipt changed')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_direct_bench',phase,'--worker','--lease-path',str(monitor.path)]
            while True:
                atomic_json(ROOT/'progress.json',dict(stage='waiting_'+phase,at=now()))
                previous=set((EX/'guard/attempts').glob('direct-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                            attempt=guard.run_gpu_container(monitor,argv,label='direct-'+phase)
                    else:attempt=run_cpu_container(monitor,argv,label='direct-'+phase)
                    break
                except (BusinessBusy,RuntimeError) as error:
                    made=set((EX/'guard/attempts').glob('direct-'+phase+'_*'))-previous
                    good=[p for p in made if out.exists() and usable(p,gpu)]
                    if len(good)==1:attempt=good[0];break
                    if isinstance(error,BusinessBusy):monitor.rearm();continue
                    raise
    if not usable(attempt,gpu):raise RuntimeError('Direct GPU worker exit/release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),gpu=gpu,
        output_sha256=sha_file(out),terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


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
            stable_two_percent_achieved=result['stable_two_percent_achieved'],automatic_resume=False,resources=budget(),at=now()))


if __name__=='__main__':main()
