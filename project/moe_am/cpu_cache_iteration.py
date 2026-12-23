"""Four-arm exact-LRU/event-reuse iteration; frozen CPU prediction is reused.

No worker starts on import. The previous result must be complete and an
explicit base_selection.json must bind its SHA before this campaign prepares.
"""
import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import struct
import time
import unittest

from .common import BusinessBusy, atomic_json, now, read_json, sha_file
from . import cpu_overlap as previous
from . import cpu_specialized as campaign

ROOT = Path('/opt/moe/data/results/deepseek_cpu_cache_v3')
EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_cache_v3')
PARENT = Path('/opt/moe/data/results/deepseek_cpu_overlap_v2/run_config.json')
ARMS = ('demand', 'reference', 'demand_opt', 'specialized')
FILES = ('cpu_cache_iteration.py', 'cpu_cache_report.py', 'cpu_ordered_lru.py',
         'cpu_ordered_runtime.py', 'cpu_pooled_fences.py', 'cpu_pooled_runner.py',
         'cpu_overlap.py', 'cpu_overlap_report.py', 'cpu_fast_report.py')
TESTS = ('tests.test_cpu_cache_iteration', 'tests.test_cpu_cache_report',
         'tests.test_cpu_ordered_lru', 'tests.test_cpu_ordered_runtime',
         'tests.test_cpu_pooled_fences', 'tests.test_cpu_pooled_runner')
BASE_ARMS = ('reference', 'lean', 'specialized')
_BASE_DECORATE = campaign.decorate_trial
_BASE_EXECUTION = previous.execution


def mode_for(arm):
    if arm not in ARMS:
        raise ValueError('Unknown cache iteration arm')
    return 'demand' if arm in ('demand', 'demand_opt') else 'background'


def selection():
    selected = read_json(ROOT/'base_selection.json')
    if selected.get('arm') not in BASE_ARMS:
        raise ValueError('A measured v2 background arm must be explicitly selected')
    parent_summary = PARENT.parent/'report/summary.json'
    if selected.get('parent_summary_sha256') != sha_file(parent_summary):
        raise ValueError('Selected v2 summary SHA differs')
    return selected


def evidence():
    config = read_json(PARENT)
    for name, value in config['sources'].items():
        if sha_file(campaign.source_path(name)) != value:
            raise ValueError('Frozen v2 source changed: '+name)
    summary_path = PARENT.parent/'report/summary.json'
    summary = read_json(summary_path)
    if (summary.get('passed') is not True or summary.get('complete') is not True
            or summary.get('trials') != 60 or summary.get('release_groups') != 12
            or summary.get('identity') != config['identity']
            or summary.get('config_sha256') != sha_file(PARENT)
            or summary.get('native_generation_and_routing_equal') is not True
            or summary.get('cpu_prediction_candidate_fallback_and_ids_equal') is not True):
        raise ValueError('The complete verified v2 comparison is required')
    selected = selection()
    if selected['arm'] not in {row['arm'] for row in summary['groups']}:
        raise ValueError('Selected background arm is absent from the v2 report')
    return {'previous': previous.evidence(), 'parent_identity': config['identity'],
            'parent_config_sha256': sha_file(PARENT),
            'parent_summary_sha256': sha_file(summary_path),
            'base_selection_sha256': sha_file(ROOT/'base_selection.json'),
            'base_selection': selected,
            'arm_definitions': {
                'demand': 'Existing v2 stream-demand LRU',
                'reference': 'Selected measured v2 CPU background implementation',
                'demand_opt': 'Same demand LRU plus exact ordered links and pooled compute Events',
                'specialized': 'Selected background plus the same ordered links and pooled compute Events'},
            'cpu_metadata_definition': {
                'additional_cpu_metadata_is_zero': False,
                'ordered_slot_link_fields': 2, 'ordered_cache_link_fields': 2,
                'ordered_logical_link_reference_count': 514,
                'ordered_logical_link_reference_bytes': 514*struct.calcsize('P'),
                'pooled_event_capacity': 256, 'pooled_physical_identity_capacity': 256,
                'scope': 'Logical capacities only; not RSS/PSS or allocator peak measurements.',
                'additional_gpu_tensor_payload_bytes': 0,
                'additional_pinned_tensor_payload_bytes': 0,
                'additional_history_tensor_payload_bytes': 0},
            'actual_trial_wall_scope': 'Immediately before live.run through actual return, including its finally cleanup; no added CUDA query or synchronization.'}


@contextmanager
def execution(arm, torch):
    if arm not in ARMS:
        raise ValueError('Unknown cache iteration arm')
    base = 'demand' if mode_for(arm) == 'demand' else selection()['arm']
    if arm in ('demand', 'reference'):
        with _BASE_EXECUTION(base, torch):
            yield
    else:
        from .cpu_native_live import predictor_installed
        from .cpu_ordered_runtime import installed as ordered
        from .cpu_pooled_fences import installed as pooled
        from .cpu_fast_runtime import installed as fast
        from .cpu_lean_observer import installed as lean
        if base == 'specialized':
            from .cpu_native_input import installed as inputs
        else:
            from .cpu_special_d2h import installed as inputs
        # Both scopes are outside the frozen fast('cache', mode, torch), which
        # resolves its bound cache classes, completion factory and runner later.
        background = mode_for(arm) == 'background'
        with predictor_installed(), ordered(torch), \
                (inputs() if background else nullcontext()), \
                (lean() if base in ('lean', 'specialized') else nullcontext()), \
                (previous.input_wall() if background else nullcontext()), \
                pooled(), fast('cache', mode_for(arm), torch):
            yield


def decorate_trial(result, arm):
    if result.get('mode') != mode_for(arm):
        raise ValueError('Trial mode differs from its configured execution arm')
    return _BASE_DECORATE(result, arm)


@contextmanager
def trial_wall():
    """Time the actual function return without changing GPU completion rules."""
    from . import cpu_background_live as live
    original = live.run

    def measured(*args, **kwargs):
        started = time.perf_counter_ns()
        result = original(*args, **kwargs)
        result['actual_trial_wall_ms'] = (time.perf_counter_ns()-started)/1e6
        result['actual_trial_wall_scope'] = 'live.run call through return, including local finally cleanup'
        return result

    live.run = measured
    try:
        yield
    finally:
        live.run = original


@contextmanager
def scope():
    from . import gamma_async_guard as guard, c4_guarded_docker_v1 as docker
    values = {'ROOT': ROOT, 'EXECUTION': EXECUTION, 'ARMS': ARMS, 'FILES': FILES,
              'TESTS': TESTS, 'mode_for': mode_for, 'evidence': evidence,
              'execution': execution, 'decorate_trial': decorate_trial}
    saved = {name: getattr(campaign, name) for name in values}
    gpu, cpu = guard.run_gpu_container, docker.run_cpu_container

    def redirect(argv):
        return ['moe_am.cpu_cache_iteration' if value == 'moe_am.cpu_specialized' else value
                for value in argv]

    def gpu_run(monitor, argv, **kwargs):
        return gpu(monitor, redirect(argv), **kwargs)

    def cpu_run(monitor, argv, **kwargs):
        return cpu(monitor, redirect(argv), **kwargs)

    for name, value in values.items():
        setattr(campaign, name, value)
    guard.run_gpu_container, docker.run_cpu_container = gpu_run, cpu_run
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(campaign, name, value)
        guard.run_gpu_container, docker.run_cpu_container = gpu, cpu


def prepare_worker():
    import torch
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Fixed CPU-only contract environment required')
    before, parent_evidence = campaign.sources(), evidence()
    started = time.perf_counter_ns()
    # The v2 native extension is reused, never rebuilt in this iteration.
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():
        raise ValueError('Fixed-image CPU contracts failed')
    if before != campaign.sources() or parent_evidence != evidence():
        raise ValueError('Sources or measured parent changed during contracts')
    atomic_json(ROOT/'prepare.json', {'passed': True, 'sources': before,
        'parent_evidence': parent_evidence, 'tests': result.testsRun,
        'test_ms': (time.perf_counter_ns()-started)/1e6, 'native_recompiled': False, 'at': now()})


def prepare():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    before, parent_evidence = campaign.sources(), evidence()
    with campaign.namespace() as base, base.guarded() as guard, \
            guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        while True:
            try:
                attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                    'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                    'python3', '-m', 'moe_am.cpu_cache_iteration', 'prepare_worker'],
                    label='cpu-cache-v3-contracts')
                break
            except BusinessBusy:
                monitor.rearm()
    proof = read_json(ROOT/'prepare.json')
    if (not proof.get('passed') or proof.get('sources') != before or before != campaign.sources()
            or proof.get('parent_evidence') != parent_evidence or parent_evidence != evidence()):
        raise ValueError('Current fixed-image contracts are not verified')
    atomic_json(ROOT/'tests.json', {'passed': True, 'sources': before,
        'parent_evidence': parent_evidence, 'attempt': str(attempt),
        'log_sha256': sha_file(attempt/'worker.log'), 'at': now()})


def worker(job):
    # The common worker still configures OMP/Torch before importing/loading its
    # model. This surrounding timer imports neither Torch nor CUDA.
    with trial_wall():
        return campaign.worker(job)


def report_worker():
    from .cpu_cache_report import report
    result = report(root=ROOT)
    if not result.get('passed') or not result.get('complete'):
        raise ValueError('All60 formal trials and12 releases are required')


def run():
    parent_evidence = evidence()
    proof = read_json(ROOT/'tests.json') if (ROOT/'tests.json').exists() else {}
    if (not proof.get('passed') or proof.get('sources') != campaign.sources()
            or proof.get('parent_evidence') != parent_evidence):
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
