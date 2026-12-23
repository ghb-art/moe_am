"""Current 13GB path isolation; diagnostics do not qualify the speedup goal."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,unittest
from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file
from . import prefetch_postcopy_cost_bench as previous
from .prefetch_path_isolation_runtime import METHODS
BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_prefetch_path_isolation_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_path_isolation_v1')
MODEL=previous.MODEL
BASE_PILOT=previous.PILOT
PILOT=ROOT/'inputs/diagnostic2.json'
REQUEST_IDS=('gsm8k:test:464','gsm8k:test:203')
CPU_POST,CPU_POST_EX=previous.CPU_POST,previous.CPU_POST_EX
CPU_FINITE,CPU_FINITE_EX=previous.CPU_FINITE,previous.CPU_FINITE_EX
EVENT_BUILD,STABLE_EX=previous.EVENT_BUILD,previous.STABLE_EX
CAP=64<<20
PHASES=('audit','diagnose','report')
FILES=('moe_am/prefetch_path_isolation_bench.py','moe_am/prefetch_path_isolation_runtime.py',
 'moe_am/prefetch_path_capture.py','moe_am/prefetch_path_isolation_report.py',
 'tests/test_prefetch_path_isolation_runtime.py','tests/test_prefetch_path_capture.py',
 'tests/test_prefetch_path_isolation_report.py')
TESTS=('tests.test_prefetch_path_isolation_runtime','tests.test_prefetch_path_capture',
 'tests.test_prefetch_path_isolation_report')
require,save=previous.require,previous.save


def prepare_inputs():
    original=read_json(BASE_PILOT)
    require(tuple(original['request_ids'])==previous.REQUEST_IDS and len(original['requests'])==10,
        'Original frozen ten-request manifest changed')
    by_id={r['id']:r for r in original['requests']}
    selected=dict(original,request_ids=list(REQUEST_IDS),requests=[by_id[rid] for rid in REQUEST_IDS],
        diagnostic_scope='Prespecified ordinary464 and difficult203; descriptive mechanism isolation, not speedup confirmation.',
        original_ten_manifest=str(BASE_PILOT),original_ten_manifest_sha256=sha_file(BASE_PILOT))
    if PILOT.exists():require(read_json(PILOT)==selected,'Frozen diagnostic inputs changed')
    else:
        budget(65536);atomic_json(PILOT,selected)
    return selected


def config():
    from .prefetch_first_complete import _merge
    from .prefetch_postcopy_cost_runtime import validate_finite_evidence
    from .speculating_experts import usable
    prior=read_json(previous.ROOT/'config.json');final=read_json(previous.ROOT/'final_complete.json')
    require(final['passed'] and final['science_complete'] and final['identity']==prior['identity']
        and all(sha_file(p)==h for p,h in final['files'].items()),'Original finite/Event system proof changed')
    control=read_json(CPU_FINITE/'control_config.json');finite=read_json(CPU_FINITE/'complete.json')
    release=read_json(CPU_FINITE/'release_receipt.json');seal=read_json(CPU_FINITE/'final_complete.json')
    validate_finite_evidence(finite);attempt=Path(release['attempt'])
    require(release['passed'] and seal['passed'] and seal['CPU_only']
        and release['identity']==control['identity']==seal['identity'] and usable(attempt,False)
        and release['output_sha256']==sha_file(CPU_FINITE/'complete.json')
        and release['worker_sha256']==sha_file(CPU_FINITE/'worker_complete.json')
        and release['terminal_sha256']==sha_file(attempt/'terminal.json')
        and release['release_sha256']==sha_file(attempt/'release.json')
        and all(sha_file(p)==h for p,h in seal['files'].items()),'Actual finite CPU proof/release changed')
    retained=_merge(prior['sources'],prior['retained'],control['sources'],control['retained'])
    fresh=prepare_inputs()
    require(sha_file(BASE_PILOT)==prior['pilot_manifest_sha256']
        and tuple(fresh['request_ids'])==REQUEST_IDS
        and sha_file(fresh['source_manifest_path'])==fresh['source_manifest_sha256'],'Actual input provenance changed')
    sources={str(BASE/name):sha_file(BASE/name) for name in FILES}
    value=dict(sources=sources,retained=retained,revision=prior['revision'],seed=17,threads=1,
        pilot_manifest=str(PILOT),pilot_manifest_sha256=sha_file(PILOT),request_ids=list(REQUEST_IDS),
        original_ten_manifest=str(BASE_PILOT),original_ten_manifest_sha256=sha_file(BASE_PILOT),
        source_manifest_path=fresh['source_manifest_path'],source_manifest_sha256=fresh['source_manifest_sha256'],
        CPU_post_complete_sha256=sha_file(CPU_POST/'complete.json'),
        CPU_finite_complete_sha256=sha_file(CPU_FINITE/'complete.json'),
        CPU_finite_final_sha256=sha_file(CPU_FINITE/'final_complete.json'),
        CPU_finite_build_sha256=sha_file(CPU_FINITE_EX/'native/build.json'),
        CPU_finite_independent_sha256=seal['independent_sha256'],Event_build_sha256=sha_file(EVENT_BUILD/'build.json'),
        plan=plan_for(),slots=310,resident_depth=1,GPU_sample_target=13000000000,
        allocator_limit=11000000000,gc_policy='original_auto_all',
        prediction='Only math/prefetch execute the original full50 joint gamma-only D1 once per target2..26. Math delivers actual CPU IDs but does not submit arbiter intents. Other diagnostic arms do not invent predictions.',
        common='Same310/residentMoE1, pinned experts, native expert order/BF16 sums/shared-before-demand-wait/oneH2D demand priority. Common history and snapshot capacity retained.',
        diagnostic='Five nested omission modes on two prespecified requests,3rounds. All actual native generation/routes and four non-prefetch physical demand sequences must match. Differences are descriptive and nonadditive.',
        hooks_lifetime='Only genuine eager native-M outputs, no CPU data read or side-stream tensor use; native allocator required. Ref release can precede M completion because reuse remains ordered on allocation M stream. Not a D2H completion proof.',
        timing='45raw=10real8Dsmokes+5warmups+30formal2x5x3. Actual forecast references20400, only math/prefetch. No profiler in timing.',
        goal='Diagnostic only; neither two requests nor omitted stages can qualify stable2%. Any future candidate must still pass original full-ten two-fresh-worker three-boundary criterion.',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value);path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Frozen path isolation source identity changed')
    else:
        budget(1<<20);atomic_json(path,value)
        for name in FILES:
            dest=EX/'source'/value['identity']/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/name,dest)
    return value


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional>=0,'Expected nonnegative reservation')
    used=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    require(used+additional<=CAP and total+additional<=36<<30 and free-additional>=20<<30,
        'Path isolation64MiB/global36GiB/free20GiB limit reached')
    return dict(new_bytes=used,global_bytes=total,free_bytes=free)


def plan_for():
    return dict(depth=1,rounds=3,smokes=True,warmups=True,profile=False,diagnose=False,
        methods=[dict(name=n,lead=l,k=k,candidate=c) for n,l,k,c in METHODS])


def prediction_reference(lead,rid):
    require(lead==1,'Only original one-layer reference is used')
    return previous.prediction_reference(lead,rid)


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    before = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EX, budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT = CAP
            yield guard
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = before

def sealed_phase(phase, cfg):
    """Read an existing receipt only with actual terminal/release hashes."""
    from .speculating_experts import usable
    proof = read_json(ROOT/'receipts'/(phase+'.json'))
    output = ROOT/'phases'/(phase+'.json')
    stage = read_json(output)
    attempt = Path(proof['attempt'])
    gpu = phase == 'diagnose'
    require(proof['passed'] and stage['passed'] and proof['identity'] == stage['identity'] == cfg['identity']
        and proof['gpu'] is gpu and proof['output_sha256'] == sha_file(output)
        and proof['terminal_sha256'] == sha_file(attempt/'terminal.json')
        and proof['release_sha256'] == sha_file(attempt/'release.json') and usable(attempt, gpu),
        'Actual sealed phase output/terminal/release changed: '+phase)
    return stage

def worker(phase,lease):
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=config()
    if phase=='audit':
        suite=unittest.defaultTestLoader.loadTestsFromNames(TESTS)
        tests=unittest.TextTestRunner(verbosity=2).run(suite)
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),
            'Actual fixed-image CPU definition contracts required')
        result=dict(passed=True,tests=tests.testsRun,cuda_initialized=False)
    elif phase=='report':
        from .prefetch_path_isolation_report import report
        result=report()
    else:
        from .prefetch_path_isolation_runtime import run
        result=run(phase,lease,experiment=__import__(__name__,fromlist=['config']),plan=plan_for(),manifest=PILOT)
    require(result['passed'] and config()==cfg,'Actual diagnostic/source identity changed')
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=result,at=now()))


def run_campaign():
    cfg=config()
    if (ROOT/'campaign_complete.json').exists():
        done=read_json(ROOT/'campaign_complete.json')
        require(done['passed'] and done['identity']==cfg['identity'],'Completed diagnostic identity changed')
        for phase in PHASES:sealed_phase(phase,cfg)
        return
    for phase in PHASES:launch(phase)
    atomic_json(ROOT/'campaign_complete.json',dict(passed=True,identity=cfg['identity'],science_complete=True,
        diagnostic_only=True,objective_complete=False,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in PHASES, 'Unknown postcopy system phase')
    cfg = config()
    gpu = phase == 'diagnose'
    output, seal = ROOT/'phases'/(phase+'.json'), ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        sealed_phase(phase, cfg)
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')), guarded() as guard:
        cls = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT, execution=EX, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
            if not gpu:
                argv.append('CUDA_VISIBLE_DEVICES=')
            argv += ['python3', '-c', 'from moe_am.prefetch_path_isolation_bench import main; main()', phase,
                     '--worker', '--lease-path', str(monitor.path)]
            while True:
                before = set((EX/'guard/attempts').glob('path-isolation-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard, EX/(phase+'_exit.json'), lambda: check_lease(monitor.path) or True):
                            attempt = guard.run_gpu_container(monitor, argv, label='path-isolation-'+phase)
                    else:
                        attempt = run_cpu_container(monitor, argv, label='path-isolation-'+phase)
                    break
                except (BusinessBusy, RuntimeError) as error:
                    created = set((EX/'guard/attempts').glob('path-isolation-'+phase+'_*')) - before
                    accepted = [p for p in created if output.exists() and usable(p, gpu)]
                    if len(accepted) == 1:
                        attempt = accepted[0]
                        break
                    if isinstance(error, BusinessBusy):
                        # Do not combine partial formal data from different model workers.
                        require(not list((ROOT/phase).rglob('*.json.gz')),
                                'Interrupted real requests preserved; review recovery without mixing workers')
                        monitor.rearm()
                        continue
                    raise
    stage = read_json(output)
    require(stage['passed'] and stage['identity'] == cfg['identity'] and usable(attempt, gpu),
            'Actual matching output/normal exit/noOOM/release required')
    atomic_json(seal, dict(passed=True, identity=cfg['identity'], attempt=str(attempt), gpu=gpu,
        output_sha256=sha_file(output), terminal_sha256=sha_file(attempt/'terminal.json'),
        release_sha256=sha_file(attempt/'release.json')))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=(*PHASES, 'run', 'status'))
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--lease-path')
    args = parser.parse_args()
    if args.worker:
        worker(args.command, args.lease_path)
    elif args.command == 'status':
        path = ROOT/'progress.json'
        print(json.dumps(read_json(path) if path.exists() else dict(stage='prepared_not_started')))
    elif args.command == 'run':
        run_campaign()
    else:
        launch(args.command)

if __name__=='__main__':main()
