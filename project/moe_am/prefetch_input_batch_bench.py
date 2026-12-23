"""Three same-layout D1 Top4 arms: finite Event versus CUDA13 batch; no completed science is rerun."""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,shutil,unittest
from .common import BusinessBusy,atomic_json,check_lease,digest,now,read_json,sha_file
from . import prefetch_postcopy_cost_bench as previous
from .prefetch_input_batch_runtime import METHODS
BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_prefetch_input_batch_v1')
EX=Path('/opt/moe/data/execution/deepseek_prefetch_input_batch_v1')
MODEL,PILOT,REQUEST_IDS=previous.MODEL,previous.PILOT,previous.REQUEST_IDS
CPU_POST,CPU_POST_EX=previous.CPU_POST,previous.CPU_POST_EX
CPU_FINITE=ROOT.parent/'deepseek_postcopy_finite_cpu_v1'
CPU_FINITE_EX=EX.parent/'deepseek_postcopy_finite_cpu_v1'
CPU_BATCH=ROOT.parent/'deepseek_input_batch_cpu_v1'
CPU_BATCH_EX=EX.parent/'deepseek_input_batch_cpu_v1'
BATCH_BUILD=CPU_BATCH_EX/'native'
EVENT_BUILD,STABLE_EX=previous.EVENT_BUILD,previous.STABLE_EX
CAP=128<<20
PHASES=('audit','confirm1','report1','confirm2','report2','report')
FILES=('moe_am/prefetch_input_batch_bench.py','moe_am/prefetch_input_batch_runtime.py',
       'moe_am/prefetch_input_batch_report.py','tests/test_prefetch_input_batch_runtime.py',
       'tests/test_prefetch_input_batch_report.py')
TESTS=('tests.test_prefetch_input_batch_runtime','tests.test_prefetch_input_batch_report')
require,save=previous.require,previous.save


def config():
    from .prefetch_first_complete import _merge
    from .prefetch_input_batch_runtime import validate_finite_evidence
    from .speculating_experts import usable
    prior=read_json(previous.ROOT/'config.json')
    final=read_json(previous.ROOT/'final_complete.json')
    control=read_json(CPU_FINITE/'control_config.json')
    finite=read_json(CPU_FINITE/'complete.json')
    release=read_json(CPU_FINITE/'release_receipt.json')
    seal=read_json(CPU_FINITE/'final_complete.json')
    validate_finite_evidence(finite)
    require(final['passed'] and final['science_complete'] and final['identity']==prior['identity']
        and all(sha_file(p)==h for p,h in final['files'].items()),'Previous actual postcopy system identity changed')
    attempt=Path(release['attempt'])
    require(release['passed'] and seal['passed'] and seal['CPU_only']
        and release['identity']==control['identity']==seal['identity']
        and release['output_sha256']==sha_file(CPU_FINITE/'complete.json')
        and release['worker_sha256']==sha_file(CPU_FINITE/'worker_complete.json')
        and release['terminal_sha256']==sha_file(attempt/'terminal.json')
        and release['release_sha256']==sha_file(attempt/'release.json') and usable(attempt,False)
        and all(sha_file(p)==h for p,h in seal['files'].items()),'Actual independently sealed finite CPU proof required')
    input_proof=read_json(CPU_FINITE/'worker_complete.json')
    require(input_proof['input_tests']==13 and input_proof['input_geometry_only']
        and not input_proof['production_pinned_D2H_verified'] and not input_proof['cuda_initialized']
        and finite['tests']==18 and finite['old_full50_replayed'] is False
        and finite['reference_ledgers_reused'],'Actual31 CPU contracts and honest input geometry scope required')
    build=read_json(CPU_FINITE_EX/'native/build.json')
    require(build['passed'] and not build['cuda_initialized']
        and sha_file(build['extension'])==build['extension_sha256']
        and sha_file(CPU_FINITE_EX/'native/build.json')==read_json(CPU_FINITE/'config.json')['new_build_sha256'],
        'Actual new CPU native binary identity changed')
    batch=read_json(CPU_BATCH/'complete.json')
    batch_control=read_json(CPU_BATCH/'control_config.json')
    batch_worker=read_json(CPU_BATCH/'worker_complete.json')
    batch_release=read_json(CPU_BATCH/'release_receipt.json')
    batch_attempt=Path(batch_release['attempt'])
    batch_build=read_json(BATCH_BUILD/'build.json')
    require(batch['passed'] and not batch['cuda_initialized'] and batch['tests']>0
        and batch_worker['passed'] and not batch_worker['cuda_initialized']
        and batch['identity']==batch_worker['identity']==batch_release['identity']==batch_control['identity']
        and batch_release['passed'] and usable(batch_attempt,False)
        and batch_release['output_sha256']==sha_file(CPU_BATCH/'complete.json')
        and batch_release['worker_sha256']==sha_file(CPU_BATCH/'worker_complete.json')
        and batch_release['terminal_sha256']==sha_file(batch_attempt/'terminal.json')
        and batch_release['release_sha256']==sha_file(batch_attempt/'release.json')
        and batch_worker['output_sha256']==sha_file(CPU_BATCH/'complete.json')
        and batch['build_sha256']==sha_file(BATCH_BUILD/'build.json')
        and batch_build['passed'] and not batch_build['cuda_initialized']
        and sha_file(batch_build['extension'])==batch_build['extension_sha256'],
        'Actual released CPU batch/header ABI contracts required; they do not prove live CUDA support')
    for path,wanted in batch_control['sources'].items():
        require(sha_file(path)==wanted,'Actual CPU batch source identity changed')
    retained=_merge(prior['sources'],prior['retained'],control['sources'],control['retained'],
        batch_control['sources'],batch_control['retained'])
    fresh=read_json(PILOT)
    require(sha_file(PILOT)==prior['pilot_manifest_sha256'] and tuple(fresh['request_ids'])==REQUEST_IDS
        and fresh['request_ids']==[r['id'] for r in fresh['requests']]
        and sha_file(fresh['source_manifest_path'])==fresh['source_manifest_sha256'],
        'All original fixed ten requests including203 required')
    sources={str(BASE/name):sha_file(BASE/name) for name in FILES}
    value=dict(sources=sources,retained=retained,revision=prior['revision'],seed=17,threads=1,
        pilot_manifest=str(PILOT),pilot_manifest_sha256=sha_file(PILOT),request_ids=list(REQUEST_IDS),
        source_manifest_path=fresh['source_manifest_path'],source_manifest_sha256=fresh['source_manifest_sha256'],
        CPU_post_complete_sha256=sha_file(CPU_POST/'complete.json'),
        CPU_finite_complete_sha256=sha_file(CPU_FINITE/'complete.json'),
        CPU_finite_final_sha256=sha_file(CPU_FINITE/'final_complete.json'),
        CPU_finite_build_sha256=sha_file(CPU_FINITE_EX/'native/build.json'),
        CPU_finite_independent_sha256=seal['independent_sha256'],
        CPU_batch_complete_sha256=sha_file(CPU_BATCH/'complete.json'),
        CPU_batch_control_sha256=sha_file(CPU_BATCH/'control_config.json'),
        CPU_batch_release_sha256=sha_file(CPU_BATCH/'release_receipt.json'),
        CPU_batch_build_sha256=sha_file(BATCH_BUILD/'build.json'),
        Event_build_sha256=sha_file(EVENT_BUILD/'build.json'),
        plan=plan_for(),slots=310,resident_depth=1,GPU_sample_target=13000000000,
        allocator_limit=11000000000,gc_policy='original_auto_all',
        prediction='Every prediction is the same original full50 joint gamma-only D1 once per physical target2..26; full6 forecast, ranked prefix4 prefetch/no backfill.',
        common='Same310/residentMoE1, pinned expert weights, native expert order/BF16 sums/shared-before-demand-wait/oneH2D pipeline2/demand priority/CPU IDs.',
        candidate='Both prediction arms use the same sealed finite Postcopy CPU math and original Python CPU vector views; Batch alone replaces independent CUDA13 input-copy submissions, preserving source waits, completion Event, pinned rows and pre/post CachedLease. 53 logical vectors versus26 batch API calls per real decode Token; no claim of DMA count.',
        criterion='Both fresh fixed-ten workers must have request-equal bootstrap lower95>=2% for request/decode/service. No second worker after failed first batch; never remove203.',
        timing='99raw per worker:6real8Dsmoke+3warmup+90formal10x3x3; no profiler/readiness probes in formal.',
        interpretation='CPU quiet is not model gain; fixed-ten uncertainty conditional on overlapping historical library.',
        new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value)
    path=ROOT/'config.json'
    if path.exists():require(read_json(path)==value,'Frozen postcopy CPU-cost source identity changed')
    else:
        budget(2<<20);atomic_json(path,value)
        for name in FILES:
            dest=EX/'source'/value['identity']/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/name,dest)
    return value


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional >= 0, 'Expected nonnegative artifact reservation')
    used = tree_bytes(ROOT) + tree_bytes(EX)
    total = tree_bytes(ROOT.parent) + tree_bytes(EX.parent)
    free = shutil.disk_usage('/opt/moe/data').free
    require(used + additional <= CAP and total + additional <= 36 << 30 and free-additional >= 20 << 30,
            'input batch128MiB/global36GiB/free20GiB budget reached')
    return dict(new_bytes=used, global_bytes=total, free_bytes=free)


def plan_for():
    return dict(depth=1, rounds=3, smokes=True, warmups=True, profile=False, diagnose=False,
                methods=[dict(name=n, lead=l, k=k, candidate=c) for n, l, k, c in METHODS])


def prediction_reference(lead, rid):
    require(lead == 1, 'Only the original one-layer reference ledger is used')
    from .prefetch_multihop_bench import prediction_reference as retained
    return retained(f'd{lead}k4', rid)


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
    gpu = phase in ('confirm1', 'confirm2')
    require(proof['passed'] and stage['passed'] and proof['identity'] == stage['identity'] == cfg['identity']
        and proof['gpu'] is gpu and proof['output_sha256'] == sha_file(output)
        and proof['terminal_sha256'] == sha_file(attempt/'terminal.json')
        and proof['release_sha256'] == sha_file(attempt/'release.json') and usable(attempt, gpu),
        'Actual sealed phase output/terminal/release changed: '+phase)
    return stage


def decision():
    from .prefetch_input_batch_report import candidate_gate
    cfg = config()
    phase = sealed_phase('report1', cfg)
    value = read_json(ROOT/'report/confirm1/summary.json')
    require(phase['identity'] == value['identity'] == cfg['identity']
            and phase['result']['summary_sha256'] == sha_file(ROOT/'report/confirm1/summary.json')
            and phase['result']['paired'] == value['paired'],
            'Actual first-batch CPU report receipt required')
    eligible = candidate_gate(value['paired'], phase='confirm1')
    result = dict(identity=cfg['identity'], all_ten_request_ids=list(REQUEST_IDS), no_request_exclusion=True,
        eligible_methods=eligible, second_worker_enabled=bool(eligible),
        report1_sha256=sha_file(ROOT/'report/confirm1/summary.json'),
        reason='Eligible first-batch all-boundary candidate requires one fresh repeat' if eligible else
               'No first-batch candidate passed all three lower95>=2% bounds; second worker unmeasured')
    path = ROOT/'confirmation_decision.json'
    if path.exists():
        require(read_json(path) == result, 'Frozen continuation decision changed')
    else:
        atomic_json(path, result)
    return result


def worker(phase, lease):
    import torch
    torch.set_num_threads(1)
    check_lease(lease)
    cfg = config()
    if phase == 'audit':
        suite = unittest.defaultTestLoader.loadTestsFromNames(TESTS)
        tests = unittest.TextTestRunner(verbosity=2).run(suite)
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),
                'Actual fixed-image CPU contracts required before model initialization')
        result = dict(passed=True, tests=tests.testsRun, cuda_initialized=False)
    elif phase in ('report', 'report1', 'report2'):
        from .prefetch_input_batch_report import report, report_batch
        result = report() if phase == 'report' else report_batch('confirm'+phase[-1])
    else:
        from .prefetch_input_batch_runtime import run
        result = run(phase, lease, experiment=__import__(__name__, fromlist=['config']), plan=plan_for(), manifest=PILOT)
    require(result['passed'] and config() == cfg, 'Actual input batch result/source identity changed')
    atomic_json(ROOT/'phases'/(phase+'.json'), dict(passed=True, identity=cfg['identity'], result=result, at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in PHASES, 'Unknown input batch phase')
    cfg = config()
    if phase in ('confirm2', 'report2'):
        require(decision()['second_worker_enabled'], 'Second worker forbidden after failed first-batch bounds')
    gpu = phase in ('confirm1', 'confirm2')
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
            argv += ['python3', '-c', 'from moe_am.prefetch_input_batch_bench import main; main()', phase,
                     '--worker', '--lease-path', str(monitor.path)]
            while True:
                before = set((EX/'guard/attempts').glob('input-batch-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard, EX/(phase+'_exit.json'), lambda: check_lease(monitor.path) or True):
                            attempt = guard.run_gpu_container(monitor, argv, label='input-batch-'+phase)
                    else:
                        attempt = run_cpu_container(monitor, argv, label='input-batch-'+phase)
                    break
                except (BusinessBusy, RuntimeError) as error:
                    created = set((EX/'guard/attempts').glob('input-batch-'+phase+'_*')) - before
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


def run_campaign():
    if (ROOT/'campaign_complete.json').exists():
        cfg=config()
        done=read_json(ROOT/'campaign_complete.json')
        require(done['passed'] and done['identity']==cfg['identity'], 'Completed campaign identity changed')
        phases=['audit','confirm1','report1']
        if done['second_worker_measured']:
            phases += ['confirm2','report2']
        for phase in [*phases,'report']:
            sealed_phase(phase,cfg)
        return
    for phase in ('audit', 'confirm1', 'report1'):
        launch(phase)
    continuation = decision()
    if continuation['second_worker_enabled']:
        for phase in ('confirm2', 'report2'):
            launch(phase)
    launch('report')
    atomic_json(ROOT/'campaign_complete.json', dict(passed=True, identity=config()['identity'],
        science_complete=True, objective_complete=False, second_worker_measured=continuation['second_worker_enabled'], at=now()))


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


if __name__ == '__main__':
    main()
