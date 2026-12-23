"""Explicit fixed-ten system test of validated original-D2 CPU call fusion.

No completed campaign is restarted. Only this new result namespace is used.
A second fresh worker is permitted only after first-batch all-boundary gain.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import shutil
import unittest

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from . import prefetch_cold_confirm as previous

BASE = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_prefetch_twohop_complete_v1')
EX = Path('/opt/moe/data/execution/deepseek_prefetch_twohop_complete_v1')
MODEL, PILOT, REQUEST_IDS = previous.MODEL, previous.PILOT, previous.REQUEST_IDS
CPU_ONE, CPU_ONE_EX = previous.CPU, previous.CPU_EX
CPU_TWO = ROOT.parent / 'deepseek_twohop_complete_cpu_v1'
CPU_TWO_EX = EX.parent / 'deepseek_twohop_complete_cpu_v1'
EVENT_CPU, EVENT_BUILD, STABLE_EX = previous.EVENT_CPU, previous.EVENT_BUILD, previous.STABLE_EX
CAP = 128 << 20
PHASES = ('audit', 'confirm1', 'report1', 'confirm2', 'report2', 'report')
FILES = ('moe_am/prefetch_twohop_complete_bench.py', 'moe_am/prefetch_twohop_complete_gpu.py',
         'moe_am/prefetch_twohop_complete_runtime.py', 'moe_am/prefetch_twohop_complete_report.py',
         'tests/test_prefetch_twohop_complete_runtime.py', 'tests/test_prefetch_twohop_complete_bench.py',
         'tests/test_prefetch_twohop_complete_report.py')
TESTS = ('tests.test_prefetch_twohop_complete_runtime', 'tests.test_prefetch_twohop_complete_bench',
         'tests.test_prefetch_twohop_complete_report')
require, save = previous.require, previous.save


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional >= 0, 'Expected nonnegative artifact reservation')
    used = tree_bytes(ROOT) + tree_bytes(EX)
    total = tree_bytes(ROOT.parent) + tree_bytes(EX.parent)
    free = shutil.disk_usage('/opt/moe/data').free
    require(used + additional <= CAP and total + additional <= 36 << 30 and free-additional >= 20 << 30,
            'D2 system128MiB/global36GiB/free20GiB budget reached')
    return dict(new_bytes=used, global_bytes=total, free_bytes=free)


def plan_for():
    from .prefetch_twohop_complete_gpu import METHODS
    return dict(depth=1, rounds=3, smokes=True, warmups=True, profile=False, diagnose=False,
                methods=[dict(name=n, lead=l, k=k, candidate=c) for n, l, k, c in METHODS])


def prediction_reference(lead, rid):
    require(lead in (1, 2), 'Only original D1/D2 reference ledgers are used')
    from .prefetch_multihop_bench import prediction_reference as retained
    return retained(f'd{lead}k4', rid)


def config():
    from .speculating_experts import usable
    from .prefetch_twohop_complete_runtime import validate_cpu_evidence
    from .prefetch_first_complete import _merge
    require((previous.ROOT/'final_complete.json').is_file(), 'Completed fixed-ten input identity required')
    prior = read_json(previous.ROOT/'config.json')
    control = read_json(CPU_TWO/'control_config.json')
    cpu, receipt, final = (read_json(CPU_TWO/name) for name in
                           ('complete.json', 'release_receipt.json', 'final_complete.json'))
    validate_cpu_evidence(cpu)
    require(sha_file(CPU_ONE/'complete.json') == prior['CPU_complete_sha256']
            and sha_file(EVENT_CPU/'complete.json') == prior['Event_CPU_complete_sha256']
            and sha_file(EVENT_BUILD/'build.json') == prior['Event_build_sha256']
            and sha_file(CPU_TWO_EX/'native/build.json') == read_json(CPU_TWO/'config.json')['native_build_sha256'],
            'Sealed numerical/build evidence changed')
    require(receipt['passed'] and final['passed'] and final['CPU_only']
            and final['candidate_eligible_for_GPU_system_test']
            and receipt['identity'] == control['identity'] == final['identity']
            and receipt['output_sha256'] == sha_file(CPU_TWO/'complete.json')
            and receipt['worker_sha256'] == sha_file(CPU_TWO/'worker_complete.json')
            and usable(Path(receipt['attempt']), False)
            and all(sha_file(p) == wanted for p, wanted in final['files'].items()),
            'Actual completed, released and independently audited D2 CPU evidence required')
    comparisons = cpu['benchmark']['native_minus_python']
    require(all(comparisons[k]['requests'] == 5 and comparisons[k]['bootstrap_repeats'] == 2000
                and comparisons[k]['seed'] == 17 and comparisons[k]['high'] < 0
                for k in ('cpu_ready_mean_us', 'token_wall_mean_ms')),
            'D2 CPU-ready and Token quiet costs must actually improve before model work')
    retained = _merge(prior['sources'], prior['retained'], control['sources'], control['retained'])
    fresh = read_json(PILOT)
    require(sha_file(PILOT) == previous.MANIFEST_SHA256
            and tuple(fresh['request_ids']) == REQUEST_IDS
            and fresh['request_ids'] == [r['id'] for r in fresh['requests']]
            and sha_file(fresh['source_manifest_path']) == previous.SOURCE_MANIFEST_SHA256,
            'Same full-ten prompt/trace/group identities required; never remove request203')
    sources = {str(BASE/name): sha_file(BASE/name) for name in FILES}
    value = dict(sources=sources, retained=retained, revision=prior['revision'], seed=17, threads=1,
        pilot_manifest=str(PILOT), pilot_manifest_sha256=sha_file(PILOT), request_ids=list(REQUEST_IDS),
        source_manifest_path=fresh['source_manifest_path'], source_manifest_sha256=fresh['source_manifest_sha256'],
        CPU_one_complete_sha256=sha_file(CPU_ONE/'complete.json'),
        CPU_two_complete_sha256=sha_file(CPU_TWO/'complete.json'),
        CPU_two_release_sha256=sha_file(CPU_TWO/'release_receipt.json'),
        CPU_two_final_sha256=sha_file(CPU_TWO/'final_complete.json'),
        CPU_two_independent_sha256=final['independent_sha256'],
        CPU_two_build_sha256=sha_file(CPU_TWO_EX/'native/build.json'),
        Event_CPU_complete_sha256=sha_file(EVENT_CPU/'complete.json'),
        Event_build_sha256=sha_file(EVENT_BUILD/'build.json'),
        plan=plan_for(), slots=310, resident_depth=1, GPU_sample_target=13000000000,
        allocator_limit=11000000000, gc_policy='original_auto_all',
        prediction='Full50 original local joint gamma-only. D1 and genuine rollingD2 once per physical target2..26. Full6 forecast, ranked-prefix4 prefetch, no backfill.',
        common='Same 310 persistent layer slots/residentMoE1, pinned experts, original order/BF16 sums, shared-before-demand-wait, oneH2D/pipeline2/demand priority and Event CPU-ready completion.',
        D2='Two actual per-layer Gates/two paired winners/four BF16 additions/final Gate only; source0 a0/e genuine target2; original56 real D2H vectors, no estimated online truth.',
        criterion='Both fresh fixed-ten workers must have request-equal bootstrap lower95>=2% for request/decode/service. No second worker if batch1 has no eligible candidate.',
        timing='Ten complete requests x3 methods x3 rotated rounds, plus6 real8D smoke and3 warmups =99 per worker; no readiness/profiler probe in formal.',
        interpretation='CPU quiet is not model speedup. Every system time is measured anew; no old time is substituted.',
        new_limit=CAP, global_limit=36 << 30, disk_reserve=20 << 30)
    value['identity'] = digest(value)
    path = ROOT/'config.json'
    if path.exists():
        require(read_json(path) == value, 'Frozen D2 system identity changed')
    else:
        budget(2 << 20)
        atomic_json(path, value)
        for name in FILES:
            dest = EX/'source'/value['identity']/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE/name, dest)
    return value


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


def decision():
    from .prefetch_twohop_complete_report import candidate_gate
    cfg = config()
    proof = read_json(ROOT/'receipts/report1.json')
    phase = read_json(ROOT/'phases/report1.json')
    value = read_json(ROOT/'report/confirm1/summary.json')
    require(proof['passed'] and proof['identity'] == phase['identity'] == value['identity'] == cfg['identity']
            and proof['output_sha256'] == sha_file(ROOT/'phases/report1.json')
            and phase['result']['summary_sha256'] == sha_file(ROOT/'report/confirm1/summary.json'),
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
        from .prefetch_twohop_complete_report import report, report_batch
        result = report() if phase == 'report' else report_batch('confirm'+phase[-1])
    else:
        from .prefetch_twohop_complete_gpu import run
        result = run(phase, lease, experiment=__import__(__name__, fromlist=['config']), plan=plan_for(), manifest=PILOT)
    require(result['passed'] and config() == cfg, 'Actual D2 system result/source identity changed')
    atomic_json(ROOT/'phases'/(phase+'.json'), dict(passed=True, identity=cfg['identity'], result=result, at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require(phase in PHASES, 'Unknown D2 system phase')
    cfg = config()
    if phase in ('confirm2', 'report2'):
        require(decision()['second_worker_enabled'], 'Second worker forbidden after failed first-batch bounds')
    gpu = phase in ('confirm1', 'confirm2')
    output, seal = ROOT/'phases'/(phase+'.json'), ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        proof = read_json(seal)
        require(proof['passed'] and proof['identity'] == cfg['identity']
                and proof['output_sha256'] == sha_file(output), 'Sealed D2 phase changed')
        return
    with installed(evidence_path=EX/(phase+'_ownership.json')), guarded() as guard:
        cls = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT, execution=EX, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
            if not gpu:
                argv.append('CUDA_VISIBLE_DEVICES=')
            argv += ['python3', '-m', 'moe_am.prefetch_twohop_complete_bench', phase,
                     '--worker', '--lease-path', str(monitor.path)]
            while True:
                before = set((EX/'guard/attempts').glob('twohop-complete-'+phase+'_*'))
                try:
                    if gpu:
                        with exit_control(guard, EX/(phase+'_exit.json'), lambda: check_lease(monitor.path) or True):
                            attempt = guard.run_gpu_container(monitor, argv, label='twohop-complete-'+phase)
                    else:
                        attempt = run_cpu_container(monitor, argv, label='twohop-complete-'+phase)
                    break
                except (BusinessBusy, RuntimeError) as error:
                    created = set((EX/'guard/attempts').glob('twohop-complete-'+phase+'_*')) - before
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
    require(usable(attempt, gpu), 'Actual normal exit/noOOM/release required')
    atomic_json(seal, dict(passed=True, identity=cfg['identity'], attempt=str(attempt), gpu=gpu,
        output_sha256=sha_file(output), terminal_sha256=sha_file(attempt/'terminal.json'),
        release_sha256=sha_file(attempt/'release.json')))


def run_campaign():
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
