"""Validate incremental real-residual input for the retained CPU predictor.

No latency campaign: frozen50-request accuracy, actual FIFO replay and two
real-model eight-decode smoke requests. Existing platform/resource guards are
reused; old source, measurements and controllers stay untouched.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import time
import unittest

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from . import cpu_executor_system as previous
from . import cpu_specialized as campaign

ROOT = Path('/opt/moe/data/results/deepseek_cpu_incremental_z_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_incremental_z_v1')
PARENT = Path('/opt/moe/data/results/deepseek_cpu_twoahead_v1')
ARMS = ('specialized',)
FILES = ('cpu_incremental_iteration.py', 'cpu_incremental_input.py',
         'cpu_incremental_input.cpp', 'cpu_incremental_actor.py',
         'cpu_incremental_live.py', 'cpu_incremental_accuracy.py',
         'cpu_incremental_report.py', 'cpu_incremental_cpu_guard.py')
TESTS = ('tests.test_cpu_incremental_actor', 'tests.test_cpu_incremental_input',
         'tests.test_cpu_incremental_contract', 'tests.test_cpu_incremental_cpu_guard')


def mode_for(arm):
    if arm not in ARMS:
        raise ValueError('Unknown incremental-input arm')
    return 'background'


def space(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if type(additional) is not int or additional < 0:
        raise ValueError('Invalid byte reservation')
    if tree_bytes(ROOT) + tree_bytes(EXECUTION) + additional > 512 << 20:
        raise RuntimeError('Incremental-input artifacts reached512MiB')
    if shutil.disk_usage('/opt/moe/data').free < (20 << 30) + additional:
        raise RuntimeError('20GiB free disk reserve reached')
    v2_budget(additional, limit_bytes=32 << 30)


def evidence():
    config = read_json(PARENT/'run_config.json')
    summary = read_json(PARENT/'report/summary.json')
    if (not summary.get('passed') or not summary.get('complete')
            or summary.get('identity') != config['identity']
            or summary.get('config_sha256') != sha_file(PARENT/'run_config.json')):
        raise ValueError('Sealed parent comparison required')
    for name, expected in config['sources'].items():
        if sha_file(campaign.source_path(name)) != expected:
            raise ValueError('Frozen parent source changed: ' + name)
    return {'parent_identity': config['identity'],
            'parent_config_sha256': sha_file(PARENT/'run_config.json'),
            'parent_summary_sha256': sha_file(PARENT/'report/summary.json'),
            'native_v5': previous.evidence(),
            'method': 'Retained one-layer joint CPU retrieval, gamma-only. Seed real z1 once per token, then BF16(BF16(real_z + real_m) + real_a).',
            'capacity': {'slots': 256, 'target_layers': list(range(2, 27)),
                         'existing_snapshot_capacity_vectors_per_token': 77,
                         'transferred_vectors_per_token': 53,
                         'added_gpu_payload_bytes': 0, 'added_pinned_payload_bytes': 0},
            'scope': 'Accuracy and real D2H smoke only; no new full-request latency conclusion.'}


def freeze():
    content = {'sources': campaign.sources(), 'parent_evidence': evidence(),
               'arms': list(ARMS), 'mode_by_arm': {a: mode_for(a) for a in ARMS},
               'accuracy_requests': 50, 'events': 80000, 'main_events': 78750,
               'cold_events': 1250, 'smoke_requests': 2, 'smoke_decode_steps': 8,
               'seed': 17, 'threads': 1, 'slots': 256,
               'sample_limit': 13_000_000_000, 'stop_after_this_campaign': True}
    identity = digest(content)
    target = ROOT/'run_config.json'
    if target.exists():
        if read_json(target).get('identity') != identity:
            raise ValueError('Incremental-input frozen identity changed')
    else:
        space(2 << 20)
        ROOT.mkdir(parents=True, exist_ok=True)
        EXECUTION.mkdir(parents=True, exist_ok=True)
        atomic_json(target, {'identity': identity, **content, 'at': now()})
        for name in (*FILES, *TESTS):
            dest = EXECUTION/'source'/(name.replace('.', '_') if name.startswith('tests.') else name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(campaign.source_path(name), dest)
    return identity


def accuracy_evidence():
    path, replay = ROOT/'accuracy/summary.json', ROOT/'async_replay/complete.json'
    serial, actor = read_json(path), read_json(replay)
    identity = read_json(ROOT/'run_config.json')['identity']
    if (not serial.get('passed') or serial.get('requests') != 50
            or serial.get('events') != 80000 or serial.get('identity') != identity
            or not actor.get('passed') or actor.get('events') != 80000
            or actor.get('mismatch_events') != 0 or actor.get('identity') != identity
            or actor.get('serial_summary_sha256') != sha_file(path)):
        raise ValueError('New50/80000 serial and actual FIFO validation required')
    return {'accuracy_summary_sha256': sha_file(path),
            'actor_summary_sha256': sha_file(replay), 'identity': identity}


@contextmanager
def execution(arm, torch):
    mode_for(arm)
    from .cpu_incremental_live import installed
    from . import cpu_prefetch_worker as references
    from .cpu_incremental_accuracy import cpu_reference
    original = references.cpu_reference
    references.cpu_reference = cpu_reference
    try:
        with previous.execution('specialized', torch), installed():
            yield
    finally:
        references.cpu_reference = original


def decorate_trial(result, arm):
    mode_for(arm)
    stats, steps = result['queue']['inputs'], result['decode_steps']
    if (stats.get('d2h_packets') != 26*steps
            or stats.get('d2h_copy_calls') != 26*steps
            or stats.get('d2h_logical_vectors') != 53*steps
            or stats.get('d2h_fallback_packets') != 0):
        raise ValueError('Live model did not execute the complete incremental D2H path')
    result['execution_arm'] = arm
    result['prediction_distance'] = 1
    result['incremental_real_z'] = True
    return result


def scientific_worker(job):
    from .local_single_thread_worker import configure_environment
    configure_environment(job)
    import gc
    import torch
    torch.set_num_threads(1)
    frozen = read_json(ROOT/'run_config.json')
    if (job['arm'] not in ARMS or job['mode'] != mode_for(job['arm'])
            or frozen['sources'] != campaign.sources()
            or frozen['parent_evidence'] != evidence()):
        raise ValueError('Frozen input/source identity differs')
    proof = accuracy_evidence()
    from . import cpu_background_worker as original, cpu_background_live as live
    original.ROOT, original.space = ROOT/job['arm'], space
    for rel in ('accuracy/summary.json', 'async_replay/complete.json'):
        source, target = ROOT/rel, original.ROOT/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        elif sha_file(target) != sha_file(source):
            raise ValueError('Per-method accuracy proof changed')
    previous_run = live.run
    def trial(*args, **kwargs):
        return decorate_trial(previous_run(*args, **kwargs), job['arm'])
    live.run = trial
    try:
        with execution(job['arm'], torch):
            result = original.run(job)
    finally:
        live.run = previous_run
    gc.collect()
    torch.cuda.synchronize()
    if result.get('resources_closed') is not True:
        raise RuntimeError('Scientific resources remain active')
    atomic_json(job['completion_hint'], {'nonce': job['attempt_nonce'],
        'identity': job['identity'], 'stage': job['stage'], 'resources_closed': True,
        'accuracy_evidence': proof, 'at': now()})


def worker(job):
    with previous.native_counter_capture() as active, previous.original_execution.trial_wall(), \
            previous.native_trial_records('specialized', active):
        return scientific_worker(job)


@contextmanager
def scope():
    from . import gamma_async_guard as guard, c4_guarded_docker_v1 as docker, cpu_fast_pipeline as budget
    values = {'ROOT': ROOT, 'EXECUTION': EXECUTION, 'ARMS': ARMS, 'FILES': FILES,
              'TESTS': TESTS, 'mode_for': mode_for, 'space': space, 'evidence': evidence,
              'freeze': freeze, 'execution': execution, 'decorate_trial': decorate_trial}
    old = {name: getattr(campaign, name) for name in values}
    gpu, cpu, old_space = guard.run_gpu_container, docker.run_cpu_container, budget.space
    def redirect(argv):
        return ['moe_am.cpu_incremental_iteration' if v == 'moe_am.cpu_specialized' else v for v in argv]
    def gpu_run(monitor, argv, **kwargs): return gpu(monitor, redirect(argv), **kwargs)
    def cpu_run(monitor, argv, **kwargs): return cpu(monitor, redirect(argv), **kwargs)
    for name, value in values.items(): setattr(campaign, name, value)
    guard.run_gpu_container, docker.run_cpu_container, budget.space = gpu_run, cpu_run, space
    try:
        yield
    finally:
        for name, value in old.items(): setattr(campaign, name, value)
        guard.run_gpu_container, docker.run_cpu_container, budget.space = gpu, cpu, old_space


def prepare_worker():
    import torch
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Pinned CPU-only runtime required')
    from .cpu_incremental_input import build, load, DEFAULT_BUILD
    before, parent = campaign.sources(), evidence()
    start = time.monotonic()
    if (DEFAULT_BUILD/'build.json').exists(): load()
    else: build()
    built = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if (not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized()
            or before != campaign.sources() or parent != evidence()):
        raise ValueError('Incremental input build/contracts failed or changed')
    atomic_json(ROOT/'prepare.json', {'passed': True, 'sources': before,
        'parent_evidence': parent, 'tests': result.testsRun,
        'build_receipt_sha256': sha_file(DEFAULT_BUILD/'build.json'),
        'build_seconds': built-start, 'contract_seconds': time.monotonic()-built,
        'cuda_initialized': False, 'at': now()})


def cpu_stage(command, label):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    with campaign.namespace() as base, base.guarded() as guard:
        # This private lease is consumed exclusively by CPU Docker. GPU smoke
        # launches in campaign.launch with the original GPU monitor instead.
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT, execution=EXECUTION) as monitor:
            configure(monitor, ROOT, MODEL)
            while True:
                try:
                    return run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=', 'MAX_JOBS=1',
                        'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                        'python3', '-m', 'moe_am.cpu_incremental_iteration', command,
                        '--lease-path', str(monitor.path)], label=label)
                except BusinessBusy:
                    monitor.rearm()


def prepare():
    campaign.status('cpu_preparation')
    before, parent = campaign.sources(), evidence()
    attempt = cpu_stage('prepare_worker', 'cpu-incremental-input-contracts')
    proof = read_json(ROOT/'prepare.json')
    if not proof.get('passed') or proof['sources'] != before or proof['parent_evidence'] != parent:
        raise ValueError('Current incremental-input contracts required')
    atomic_json(ROOT/'tests.json', {**proof, 'attempt': str(attempt),
        'log_sha256': sha_file(attempt/'worker.log')})
    freeze()


def accuracy():
    freeze()
    campaign.status('cpu_accuracy')
    attempt = cpu_stage('accuracy_worker', 'cpu-incremental-z-accuracy')
    proof = accuracy_evidence()
    atomic_json(ROOT/'accuracy/release_complete.json', {'passed': True,
        'attempt': str(attempt), **proof, 'at': now()})


def report_worker():
    from .cpu_incremental_report import report
    report(ROOT)


def report():
    campaign.status('cpu_reporting')
    attempt = cpu_stage('report_worker', 'cpu-incremental-z-report')
    summary = read_json(ROOT/'report/summary.json')
    publication = read_json(ROOT/'report/publication.json')
    if not summary.get('passed') or not summary.get('complete') or not publication.get('passed'):
        raise ValueError('Incremental accuracy publication is incomplete')
    for name, expected in publication['outputs'].items():
        if sha_file(ROOT/'report'/name) != expected:
            raise ValueError('Published incremental result changed')
    atomic_json(ROOT/'report/release_complete.json', {'passed': True, 'attempt': str(attempt),
        'summary_sha256': sha_file(ROOT/'report/summary.json'), 'at': now()})
    campaign.status('complete', automatic_resume=False)


def status():
    import json
    value = read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase': 'not_started'}
    value['accuracy_requests'] = len(list((ROOT/'accuracy/requests').glob('*/complete.json')))
    value['actor_requests'] = len(list((ROOT/'async_replay').glob('*/complete.json')))
    value['smoke_requests'] = len(list((ROOT/'specialized/smoke').glob('*/*/*/complete.json')))
    print(json.dumps(value, ensure_ascii=False), flush=True)
    return value


def run():
    proof = read_json(ROOT/'tests.json') if (ROOT/'tests.json').exists() else {}
    if not proof.get('passed') or proof.get('sources') != campaign.sources() or proof.get('parent_evidence') != evidence():
        prepare()
    if not (ROOT/'accuracy/release_complete.json').exists(): accuracy()
    accuracy_evidence()
    campaign.smoke()
    report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'prepare_worker', 'accuracy',
        'accuracy_worker', 'smoke', 'worker', 'report_worker', 'report', 'run', 'status'))
    parser.add_argument('--job')
    parser.add_argument('--lease-path')
    args = parser.parse_args()
    with scope():
        if args.command == 'worker': worker(read_json(args.job))
        elif args.command == 'accuracy_worker':
            from .cpu_incremental_accuracy import run as replay
            replay(args.lease_path)
        elif args.command == 'smoke':
            getattr(campaign, args.command)()
        else:
            globals()[args.command]()
