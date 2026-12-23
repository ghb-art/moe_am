"""Four guarded real-system arms over the sealed borrowed-input CPU replay.

New implementation scopes are outside the unchanged v3 execution contexts.
Only one process uses GPU at a time; the common slot/model/prediction worker
retains its existing native checks, platform priority and completion boundary.
"""
import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import shutil
import time
import unittest

from .common import BusinessBusy, atomic_json, now, read_json, sha_file
from . import cpu_cache_iteration as previous
from . import cpu_specialized as campaign

ROOT = Path('/opt/moe/data/results/deepseek_cpu_borrow_v4/system')
EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_borrow_v4/system')
ARMS = ('demand', 'reference', 'borrowed', 'specialized')
FILES = ('cpu_borrow_system.py', 'cpu_borrow_system_report.py', 'cpu_borrowed_inputs.py',
         'cpu_fused_accounting.py', 'cpu_borrow_replay.py', 'cpu_cache_iteration.py',
         'cpu_cache_report.py', 'cpu_overlap_report.py', 'cpu_fast_report.py')
TESTS = ('tests.test_cpu_borrow_system', 'tests.test_cpu_borrow_system_report')
INPUT_STATS = ('borrowed_reveal_vectors', 'borrowed_residual_vectors',
               'noncontiguous_reveal_copies', 'noncontiguous_residual_copies',
               'logical_view_reveal_copies', 'logical_view_residual_copies')
_BASE_EXECUTION = previous.execution
_BASE_DECORATE = campaign.decorate_trial


def mode_for(arm):
    if arm not in ARMS:
        raise ValueError('Unknown borrowed-system arm')
    return 'demand' if arm == 'demand' else 'background'


def space(additional=0):
    """One512MiB scope for the entire v4 output and execution, not per stage."""
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if type(additional) is not int or additional < 0:
        raise ValueError('Invalid borrowed-system storage reservation')
    if tree_bytes(ROOT.parent)+tree_bytes(EXECUTION.parent)+additional > 512 << 20:
        raise RuntimeError('Combined v4 replay/system artifacts exceed512MiB')
    if shutil.disk_usage('/opt/moe/data').free < (20 << 30)+additional:
        raise RuntimeError('20GiB disk reserve reached')
    v2_budget(additional, limit_bytes=32 << 30)


def evidence():
    from . import cpu_borrow_replay as replay
    binding = replay.verified_binding()
    if not replay.completed(binding):
        raise ValueError('Fresh50-request80000-event borrowed replay must be sealed')
    summary_path, config_path = replay.ROOT/'summary.json', replay.ROOT/'config.json'
    summary, config = read_json(summary_path), read_json(config_path)
    contracts_path = replay.ROOT.parent/'tests.json'
    contracts = read_json(contracts_path)
    if (summary.get('passed') is not True or summary.get('requests') != 50
            or summary.get('events') != 80000 or summary.get('mismatch_events') != 0
            or summary.get('max_query_abs_error') != 0 or summary.get('max_selected_score_abs_error') != 0
            or summary.get('top6_order_differences') != 0 or any(summary.get('differences', {}).values())
            or summary.get('identity') != config.get('identity')
            or type(contracts.get('tests')) is not int or contracts['tests'] <= 0):
        raise ValueError('Complete exact borrowed replay and actual component count required')
    control = previous.evidence()
    return {'previous_v3': replay.evidence(), 'previous_control': control,
            'borrowed_binding': binding,
            'borrowed_component_contracts_sha256': sha_file(contracts_path),
            'borrowed_component_contract_tests': contracts['tests'],
            'borrowed_replay_identity': summary['identity'],
            'borrowed_replay_config_sha256': sha_file(config_path),
            'borrowed_replay_summary_sha256': sha_file(summary_path),
            'borrowed_replay_release_sha256': sha_file(replay.ROOT/'release_complete.json'),
            'cpu_replay_does_not_validate_d2h': True,
            'cpu_metadata_definition': control.get('cpu_metadata_definition'),
            'arm_definitions': {'demand': 'v3 demand_opt optimized LRU',
                'reference': 'v3 specialized optimized background',
                'borrowed': 'reference plus borrowed CPU inputs',
                'specialized': 'borrowed plus fused demand attribution'},
            'memory_budget_scope': 'Whole deepseek_cpu_borrow_v4 output+execution, including replay, <=512MiB; all results<=32GiB; disk free>=20GiB.',
            'actual_trial_wall_scope': 'Same v3 live.run call-through-return wall, including local finally cleanup; old request_ms retained.'}


@contextmanager
def execution(arm, torch):
    if arm not in ARMS:
        raise ValueError('Unknown borrowed-system arm')
    from .cpu_borrowed_inputs import installed as borrow
    from .cpu_fused_accounting import installed as fused
    base = 'demand_opt' if arm == 'demand' else 'specialized'
    with (borrow() if arm in ('borrowed', 'specialized') else nullcontext()), \
            (fused() if arm == 'specialized' else nullcontext()), _BASE_EXECUTION(base, torch):
        yield


@contextmanager
def input_stats_capture():
    """Keep six integers per ended request, never request/Tensor references."""
    from .cpu_borrowed_inputs import BorrowedNativeCpuRequest
    original = BorrowedNativeCpuRequest.end_request
    completed = []

    def end(request):
        result = original(request)
        value = {key: request.input_stats[key] for key in INPUT_STATS}
        if any(type(number) is not int or number < 0 for number in value.values()):
            raise ValueError('Borrowed input statistics must be nonnegative integer scalars')
        completed.append(value)
        return result

    BorrowedNativeCpuRequest.end_request = end
    try:
        yield completed
    finally:
        BorrowedNativeCpuRequest.end_request = original
        completed.clear()


def checked_input_stats(arm, steps, captures):
    if arm not in ('borrowed', 'specialized'):
        if captures:
            raise ValueError('A control arm unexpectedly executed borrowed inputs')
        return None
    if len(captures) != 1:
        raise ValueError('Exactly one borrowed request must finish before its trial returns')
    value = dict(captures[0])
    if (value['borrowed_reveal_vectors'] != 52*steps
            or value['borrowed_residual_vectors'] != 25*steps
            or any(value[key] != 0 for key in INPUT_STATS[2:])):
        raise ValueError('Actual decode did not execute the complete zero-materialization borrowed path')
    return value


@contextmanager
def trial_records(arm, captures):
    from . import cpu_background_live as live
    original = live.run

    def measured(*args, **kwargs):
        captures.clear()
        result = original(*args, **kwargs)
        result['borrowed_input_stats'] = checked_input_stats(arm, result['decode_steps'], captures)
        captures.clear()
        return result

    live.run = measured
    try:
        yield
    finally:
        live.run = original
        captures.clear()


def decorate_trial(result, arm):
    if result.get('mode') != mode_for(arm):
        raise ValueError('Borrowed-system trial mode differs')
    return _BASE_DECORATE(result, arm)


@contextmanager
def scope():
    from . import gamma_async_guard as guard, c4_guarded_docker_v1 as docker, cpu_fast_pipeline as budget
    values = {'ROOT': ROOT, 'EXECUTION': EXECUTION, 'ARMS': ARMS, 'FILES': FILES, 'TESTS': TESTS,
              'mode_for': mode_for, 'space': space, 'evidence': evidence,
              'execution': execution, 'decorate_trial': decorate_trial}
    saved = {name: getattr(campaign, name) for name in values}
    gpu, cpu, old_space = guard.run_gpu_container, docker.run_cpu_container, budget.space

    def redirect(argv):
        return ['moe_am.cpu_borrow_system' if value == 'moe_am.cpu_specialized' else value for value in argv]

    def gpu_run(monitor, argv, **kwargs):
        return gpu(monitor, redirect(argv), **kwargs)

    def cpu_run(monitor, argv, **kwargs):
        return cpu(monitor, redirect(argv), **kwargs)

    for name, value in values.items():
        setattr(campaign, name, value)
    guard.run_gpu_container, docker.run_cpu_container, budget.space = gpu_run, cpu_run, space
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(campaign, name, value)
        guard.run_gpu_container, docker.run_cpu_container, budget.space = gpu, cpu, old_space


def prepare_worker():
    import torch
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Fixed CPU-only integration contracts required')
    before, parent = campaign.sources(), evidence()
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if (not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized()
            or campaign.sources() != before or evidence() != parent):
        raise ValueError('Borrowed-system integration contracts failed or changed')
    atomic_json(ROOT/'prepare.json', {'passed': True, 'sources': before, 'parent_evidence': parent,
        'tests': result.testsRun, 'wall_seconds': time.monotonic()-started, 'at': now()})


def prepare():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    before, parent = campaign.sources(), evidence()
    with campaign.namespace() as budget, budget.guarded() as guard, \
            guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        while True:
            try:
                attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                    'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                    'python3', '-m', 'moe_am.cpu_borrow_system', 'prepare_worker'],
                    label='cpu-borrow-system-integration')
                break
            except BusinessBusy:
                monitor.rearm()
    proof = read_json(ROOT/'prepare.json')
    if (not proof.get('passed') or proof.get('sources') != before or proof.get('parent_evidence') != parent
            or campaign.sources() != before or evidence() != parent):
        raise ValueError('Current system integration proof required')
    atomic_json(ROOT/'tests.json', {'passed': True, 'sources': before, 'parent_evidence': parent,
        'tests': proof['tests'], 'attempt': str(attempt), 'log_sha256': sha_file(attempt/'worker.log'), 'at': now()})


def worker(job):
    # Capture is installed before the reused worker creates any request. The
    # exact v3 wall timer measures the original call; result formatting follows.
    with input_stats_capture() as captures, previous.trial_wall(), trial_records(job['arm'], captures):
        return campaign.worker(job)


def report_worker():
    from .cpu_borrow_system_report import report
    result = report(root=ROOT)
    if not result.get('passed') or not result.get('complete'):
        raise ValueError('All60 trials and12 resource-release seals required')


def run():
    parent = evidence()
    proof = read_json(ROOT/'tests.json') if (ROOT/'tests.json').exists() else {}
    if (not proof.get('passed') or proof.get('sources') != campaign.sources()
            or proof.get('parent_evidence') != parent):
        prepare()
    campaign.smoke()
    campaign.benchmark()
    campaign.report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'prepare_worker', 'smoke', 'benchmark',
                                           'report', 'report_worker', 'worker', 'run', 'status'))
    parser.add_argument('--job')
    args = parser.parse_args()
    with scope():
        if args.command == 'worker':
            worker(read_json(args.job))
        elif args.command in ('smoke', 'benchmark', 'report', 'status'):
            getattr(campaign, args.command)()
        else:
            globals()[args.command]()
