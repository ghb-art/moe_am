"""Explicit default-GC real-model comparison for fused direct lookahead."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,unittest
from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file
from . import prefetch_direct_complete_bench as previous
BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_prefetch_compose_finite_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_compose_finite_v1')
MODEL,PILOT,REQUEST_IDS=previous.MODEL,previous.PILOT,previous.REQUEST_IDS
CPU=ROOT.parent/'deepseek_direct_compose_finite_cpu_v1'
CPU_REFERENCE_COMPLETE=ROOT.parent/'deepseek_direct_complete_cpu_v1'
CPU_REFERENCE_COMPLETE_EX=EX.parent/'deepseek_direct_complete_cpu_v1'
CPU_COMPLETE_EX=EX.parent/'deepseek_direct_compose_finite_cpu_v1'
CPU_REFERENCE=ROOT.parent/'deepseek_direct_lookahead_cpu_v1'
CPU_EX=EX.parent/'deepseek_direct_lookahead_cpu_v1'
STABLE_EX,EVENT_BUILD=previous.STABLE_EX,previous.EVENT_BUILD
CAP=128<<20
PHASES=('audit','lead1','report1','confirm1','reportconfirm1','lead2','report2','confirm2','reportconfirm2','lead3','report3','confirm3','reportconfirm3','report')
GPU_PHASES=('lead1','confirm1','lead2','confirm2','lead3','confirm3')
FILES=('moe_am/prefetch_compose_finite_bench.py','moe_am/prefetch_compose_finite_runtime.py',
       'moe_am/prefetch_compose_finite_live.py','moe_am/prefetch_compose_finite_report.py',
       'tests/test_prefetch_compose_finite_bench.py','tests/test_prefetch_compose_finite_runtime.py',
       'tests/test_prefetch_compose_finite_live.py','tests/test_prefetch_compose_finite_report.py')
TESTS=('tests.test_prefetch_compose_finite_bench','tests.test_prefetch_compose_finite_runtime',
       'tests.test_prefetch_compose_finite_live','tests.test_prefetch_compose_finite_report')
require,save=previous.require,previous.save


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional>=0,'Nonnegative reservation required')
    used=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    require(used+additional<=CAP and total+additional<=36<<30 and free-additional>=20<<30,
            'Direct-complete GPU128MiB/global36GiB/free20GiB budget reached')
    return dict(new_bytes=used,global_bytes=total,free_bytes=free)


def config():
    from .prefetch_first_complete import _merge
    from .speculating_experts import usable
    prev=read_json(previous.ROOT/'config.json');prev_final=read_json(previous.ROOT/'final_complete.json')
    require(prev_final['passed'] and prev_final['science_complete'] and prev_final['identity']==prev['identity']
        and all(sha_file(p)==h for p,h in prev_final['files'].items()),'Sealed current model runtime evidence changed')
    control=read_json(CPU/'control_config.json');cpu=read_json(CPU/'complete.json');release=read_json(CPU/'release_receipt.json')
    final=read_json(CPU/'final_complete.json');build=read_json(CPU_COMPLETE_EX/'native/build.json')
    require(final['passed'] and final['CPU_only'] and final['identity']==control['identity']
        and final['new_events']==240000 and not final['old_full50_replayed']
        and all(sha_file(p)==h for p,h in final['files'].items()) and usable(Path(release['attempt']),False)
        and release['passed'] and release['identity']==control['identity'] and release['output_sha256']==sha_file(CPU/'complete.json')
        and cpu['passed'] and cpu['events']==240000 and cpu['old_full50_replayed'] is False
        and read_json(CPU/'worker_complete.json')['tests']==18 and not cpu['cuda_initialized']
        and build['passed'] and build['extension_sha256']==sha_file(build['extension']),
        'Actual independently sealed CPU new240k/18-contract/binary proof required')
    for lead in ('1','2','3'):
        pairs=cpu['benchmark']['new_minus_reference'][lead]
        require(all(pairs[k]['high']<0 and pairs[k]['requests']==5 and pairs[k]['bootstrap_repeats']==2000
            for k in ('cpu_ready_mean_us','token_wall_mean_ms','predictor_request_wall_ms')),
            'CPU performance benefit must precede live comparison')
    retained=_merge(prev['sources'],prev['retained'],control['sources'],control['retained'])
    fresh=read_json(PILOT)
    require(tuple(fresh['request_ids'])==REQUEST_IDS==tuple(r['id'] for r in fresh['requests'])
        and sha_file(PILOT)==prev['pilot_manifest_sha256'],'Same original fixed10 including203 required')
    sources={str(BASE/name):sha_file(BASE/name) for name in FILES}
    value=dict(sources=sources,retained=retained,revision=control['revision'],seed=17,threads=1,
        pilot_manifest=str(PILOT),pilot_manifest_sha256=sha_file(PILOT),request_ids=list(REQUEST_IDS),
        source_manifest_path=fresh['source_manifest_path'],source_manifest_sha256=fresh['source_manifest_sha256'],
        cpu_final_sha256=sha_file(CPU/'final_complete.json'),cpu_complete_sha256=sha_file(CPU/'complete.json'),
        cpu_independent_sha256=final['independent_sha256'],cpu_receipt_sha256=sha_file(CPU/'release_receipt.json'),
        cpu_build_sha256=sha_file(CPU_COMPLETE_EX/'native/build.json'),old_direct_complete_sha256=sha_file(CPU_REFERENCE/'complete.json'),
        reference_cpu_final_sha256=sha_file(CPU_REFERENCE_COMPLETE/'final_complete.json'),
        reference_cpu_build_sha256=sha_file(CPU_REFERENCE_COMPLETE_EX/'native/build.json'),
        old_composer_build_sha256=sha_file(CPU_EX/'native/build.json'),Event_build_sha256=sha_file(EVENT_BUILD/'build.json'),
        plans={phase:plan_for(phase) for phase in GPU_PHASES},gc_policy='original_auto_all',GPU_sample_target=13000000000,
        allocator_limit=11000000000,definition='Existing direct same-row one-search D1/D2/D3; both arms one native entry. Only composed-state finite predicate differs. New240k exact old scores/candidates/BF16states/ranked6.',
        common='Within each fixed lead: same310/364/418 actual slots/front1/2/3 resident, full50 history/one key plan, original model/scoreTop4/no backfill/H2Dpipeline2/demand priority.',
        transports='D1 has ordinary53 true vectors only; D2/3 add original3 source0 real vectors. Both predictors same blockingEvent D2H/FIFO and CPU ID consumer. No CPU-ready copier change.',
        native_audit='All arms coverage-only native Gate entries, actual orderedI64 capture/validation retained; GPU entry timestamps unmeasured.',
        criterion='Only native qualifies: full10 request-equal 2000 bootstrap lower95>=2% for request/decode/service in two fresh workers at the same lead. No second after failed first. Never drop203.',
        interpretation='CPU quiet gains are not model gains; reference is the old one-entry DirectComplete, native is the new compose-finite one-entry. Both share the exact same history. LRU receives the same native execution improvements.',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Frozen direct-complete GPU source identity changed')
    else:
        budget(2<<20);atomic_json(path,value)
        for name in FILES:
            out=EX/'source'/value['identity']/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,out)
    return value


def plan_for(phase):
    require(phase in GPU_PHASES,'Only actual GPU phases have model plans')
    lead=int(phase[-1])
    methods=[dict(name=n,lead=0 if n=='demand' else lead,k=0 if n=='demand' else 4,candidate=n!='demand')
             for n in ('demand','reference','native')]
    return dict(depth=lead,methods=methods,rounds=3,smokes=True,warmups=True,profile=False,diagnose=False)


def prediction_reference(depth,rid):
    import gzip
    require(depth in (1,2,3),'Only verified old Direct lead1/2/3 ledgers')
    result=read_json(CPU_REFERENCE/'complete.json');stem=rid.replace(':','_');folder=CPU_REFERENCE/'quality'/f'd{depth}'
    marker=folder/'requests'/(stem+'.json');events=folder/'events'/(stem+'.jsonl.gz');proof=read_json(marker)
    require(sha_file(CPU_REFERENCE/'complete.json')==config()['old_direct_complete_sha256']
        and proof['passed'] and sha_file(marker)==result['quality'][str(depth)]['request_receipts'][rid]
        and proof['identity']==result['identity'] and proof['events_sha256']==sha_file(events)
        and proof['events']==1600 and proof['lead']==depth,'Stored Direct reference identity changed')
    with gzip.open(events,'rt') as stream:rows=[json.loads(line) for line in stream]
    index={(r['decode_step'],r['target_layer']):r for r in rows}
    require(len(rows)==len(index)==1600 and set(index)=={(t,l) for t in range(64) for l in range(2,27)}
        and all(r['request_id']==rid and r['max_lead']==depth and r['matching_calls']==1
            and len(r['hops'])==1 and r['hops'][0]['layer']==r['target_layer']
            and r['mechanism']=='direct_same_row_one_search' for r in rows),'Incomplete Direct reference')
    return index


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
    receipt=read_json(ROOT/'receipts'/(phase+'.json'));path=ROOT/'phases'/(phase+'.json')
    output=read_json(path);attempt=Path(receipt['attempt']);gpu=phase in GPU_PHASES
    require(receipt['passed'] and output['passed'] and receipt['identity']==output['identity']==cfg['identity']
        and receipt['gpu'] is gpu and receipt['output_sha256']==sha_file(path)
        and receipt['terminal_sha256']==sha_file(attempt/'terminal.json')
        and receipt['release_sha256']==sha_file(attempt/'release.json') and usable(attempt,gpu),
        'Actual matching normal exit/released phase required: '+phase)
    return output


def eligible(lead,*,confirm=False):
    from .prefetch_compose_finite_report import candidate_gate
    require(lead in (1,2,3),'Direct lead1/2/3 required')
    phase=('confirm' if confirm else 'lead')+str(lead)
    report_phase=('reportconfirm' if confirm else 'report')+str(lead)
    cfg=config();proof=sealed_phase(report_phase,cfg)
    value=read_json(ROOT/'report'/phase/'summary.json')
    require(value['identity']==cfg['identity'] and proof['result']['summary_sha256']==sha_file(ROOT/'report'/phase/'summary.json'),
            'Actual same-round CPU report proof required')
    return candidate_gate(value['paired'],phase=phase)


def decision(lead):
    cfg=config();selected=eligible(lead)
    value=dict(identity=cfg['identity'],lead=lead,eligible_native=selected,second_worker_enabled=bool(selected),
        request_ids=list(REQUEST_IDS),no_request_exclusion=True,first_phase='lead'+str(lead),
        report_sha256=sha_file(ROOT/'report'/('lead'+str(lead))/'summary.json'))
    path=ROOT/('decision'+str(lead)+'.json')
    if path.exists():require(read_json(path)==value,'Frozen direct lead decision changed')
    else:atomic_json(path,value)
    return value


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=config()
    if phase=='audit':
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        require(result.wasSuccessful() and not result.skipped and not torch.cuda.is_initialized(),'Actual CPU contracts failed')
        value=dict(passed=True,tests=result.testsRun,cuda_initialized=False)
    elif phase in GPU_PHASES:
        from .prefetch_compose_finite_runtime import run
        value=run(phase,lease,experiment=__import__(__name__,fromlist=['config']),plan=plan_for(phase),manifest=PILOT)
    else:
        from .prefetch_compose_finite_report import report,report_batch
        if phase=='report':value=report()
        else:
            target=('confirm' if phase.startswith('reportconfirm') else 'lead')+phase[-1]
            value=report_batch(target)
    require(value['passed'] and config()==cfg,'Actual direct phase source/data changed')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=value,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in PHASES,'Unknown direct-complete phase');cfg=config()
    if phase.startswith('confirm') or phase.startswith('reportconfirm'):
        require(decision(int(phase[-1]))['second_worker_enabled'],'Second worker forbidden after failed first bounds')
    receipt=ROOT/'receipts'/(phase+'.json');output=ROOT/'phases'/(phase+'.json');gpu=phase in GPU_PHASES
    if receipt.exists():sealed_phase(phase,cfg);return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv.append('CUDA_VISIBLE_DEVICES=')
            argv+=['python3','-c','from moe_am.prefetch_compose_finite_bench import main; main()',phase,'--worker','--lease-path',str(monitor.path)]
            before=set((EX/'guard/attempts').glob('compose-finite-'+phase+'_*'))
            try:
                if gpu:
                    with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                        attempt=guard.run_gpu_container(monitor,argv,label='compose-finite-'+phase)
                else:attempt=run_cpu_container(monitor,argv,label='compose-finite-'+phase)
            except (BusinessBusy,RuntimeError):
                made=set((EX/'guard/attempts').glob('compose-finite-'+phase+'_*'))-before
                accepted=[p for p in made if output.exists() and usable(p,gpu)]
                if len(accepted)!=1:raise
                attempt=accepted[0]
    value=read_json(output)
    require(value['passed'] and value['identity']==cfg['identity'] and usable(attempt,gpu),'Actual direct phase normal exit/release required')
    atomic_json(receipt,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),gpu=gpu,
        output_sha256=sha_file(output),terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def run_campaign():
    launch('audit')
    for lead in (1,2,3):
        launch('lead'+str(lead));launch('report'+str(lead))
        if decision(lead)['second_worker_enabled']:
            launch('confirm'+str(lead));launch('reportconfirm'+str(lead))
            if eligible(lead,confirm=True):break
    launch('report')
    summary=read_json(ROOT/'report/summary.json')
    atomic_json(ROOT/'campaign_complete.json',dict(passed=True,identity=config()['identity'],science_complete=True,
        objective_complete=False,stable_two_percent_achieved=summary['stable_two_percent_achieved'],at=now()))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(*PHASES,'run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:worker(args.command,args.lease_path)
    elif args.command=='run':run_campaign()
    elif args.command=='status':
        path=ROOT/'progress.json';print(json.dumps(read_json(path) if path.exists() else dict(stage='prepared_not_started')))
    else:launch(args.command)

if __name__=='__main__':main()
