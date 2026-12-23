"""CPU two-layer speculative lookahead versus selected LRU and one-layer CPU.

All runtime changes are opt-in and additive. The old campaigns stay sealed.
"""
import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import shutil
import time
import unittest

from .common import BusinessBusy, atomic_json, now, read_json, sha_file
from . import cpu_executor_system as previous
from . import cpu_specialized as campaign

ROOT = Path('/opt/moe/data/results/deepseek_cpu_twoahead_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_twoahead_v1')
PARENT = Path('/opt/moe/data/results/deepseek_cpu_traffic_v7')
ARMS = ('demand', 'reference', 'specialized')
MODES = {'demand': 'demand', 'reference': 'background', 'specialized': 'background'}
FILES = ('cpu_twoahead_iteration.py', 'cpu_twoahead_accuracy.py', 'cpu_twoahead_report.py',
         'cpu_twoahead_core.py', 'cpu_twoahead_actor.py', 'cpu_twoahead_live.py')
TESTS = ('tests.test_cpu_twoahead_core', 'tests.test_cpu_twoahead_actor',
         'tests.test_cpu_twoahead_iteration')
COMPARISONS = (('specialized', 'reference'), ('specialized', 'demand'), ('reference', 'demand'))
LABELS = {'demand': '已选LRU按需', 'reference': 'CPU提前一层', 'specialized': 'CPU提前两层'}
_BASE_DECORATE = campaign.decorate_trial


def mode_for(arm):
    if arm not in MODES: raise ValueError('Unknown two-layer comparison arm')
    return MODES[arm]


def space(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if type(additional) is not int or additional < 0: raise ValueError('Invalid reservation')
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional > 512 << 20:
        raise RuntimeError('Two-layer experiment reached512MiB')
    if shutil.disk_usage('/opt/moe/data').free < (20 << 30)+additional:
        raise RuntimeError('20GiB disk reserve reached')
    v2_budget(additional, limit_bytes=32 << 30)


def evidence():
    config, summary = read_json(PARENT/'run_config.json'), read_json(PARENT/'report/summary.json')
    if (not summary.get('passed') or not summary.get('complete') or summary.get('trials') != 45
            or summary.get('release_groups') != 9 or summary.get('identity') != config['identity']
            or summary.get('config_sha256') != sha_file(PARENT/'run_config.json')
            or not summary.get('native_generation_and_routing_equal')
            or not summary.get('cpu_prediction_candidate_fallback_and_ids_equal')):
        raise ValueError('Complete sealed v7 comparison required')
    for name, expected in config['sources'].items():
        if sha_file(campaign.source_path(name)) != expected:
            raise ValueError('Frozen v7 source changed: '+name)
    return {'parent_identity': config['identity'], 'parent_config_sha256': sha_file(PARENT/'run_config.json'),
        'parent_summary_sha256': sha_file(PARENT/'report/summary.json'), 'native_v5': previous.evidence(),
        'method': 'Actual source1 first delivers boundary target2, then composed two-layer target3. Sources2..24 deliver targets4..26; source25 maintains true keys only.',
        'capacity': {'slots': 256, 'target_layers': list(range(2, 27)), 'deliveries_per_token': 25,
                     'existing_snapshot_vectors_per_token': 77, 'added_gpu_payload_bytes': 0,
                     'added_history_payload_bytes': 0},
        'timing_scope': 'Existing actual live.run return and CPU-ID boundaries. LRU uses selected v6 two-Event completion; both CPU prediction arms selected v5 three-Event completion.'}


def accuracy_evidence():
    path, replay = ROOT/'accuracy/summary.json', ROOT/'async_replay/complete.json'
    summary, actor = read_json(path), read_json(replay)
    config = read_json(ROOT/'run_config.json')
    if (not summary.get('passed') or summary.get('requests') != 50 or summary.get('events') != 80000
            or summary.get('identity') != config['identity'] or not actor.get('passed')
            or actor.get('events') != 80000 or actor.get('mismatch_events') != 0
            or actor.get('identity') != config['identity'] or actor.get('serial_summary_sha256') != sha_file(path)):
        raise ValueError('Complete new50/80000 serial and actual-actor CPU validation required')
    return {'accuracy_summary_sha256': sha_file(path), 'actor_summary_sha256': sha_file(replay),
            'identity': config['identity']}


@contextmanager
def execution(arm, torch):
    from .cpu_shared_completion import installed as shared
    if arm not in ARMS: raise ValueError('Unknown two-layer arm')
    base = 'demand_native' if arm == 'demand' else 'specialized'
    with (shared() if arm == 'demand' else nullcontext()), previous.execution(base, torch):
        if arm == 'specialized':
            from .cpu_twoahead_live import installed
            from . import cpu_prefetch_worker as references
            from .cpu_twoahead_accuracy import cpu_reference
            original = references.cpu_reference
            references.cpu_reference = cpu_reference
            try:
                # Must be inside the old scope: it replaces the old native
                # one-layer factory/observer only after those are installed.
                with installed(): yield
            finally: references.cpu_reference = original
        else: yield


def decorate_trial(result, arm):
    if result.get('mode') != mode_for(arm): raise ValueError('Arm mode differs')
    result = _BASE_DECORATE(result, arm)
    result['prediction_distance'] = 0 if arm == 'demand' else 1 if arm == 'reference' else 2
    return result


def scientific_worker(job):
    """Reuse the established scientific worker, with method-correct proofs."""
    from .local_single_thread_worker import configure_environment
    configure_environment(job)
    import gc
    import torch
    torch.set_num_threads(1)
    arm = job['arm']; frozen = read_json(ROOT/'run_config.json')
    if (job['mode'] != mode_for(arm) or frozen['sources'] != campaign.sources()
            or frozen['parent_evidence'] != evidence()):
        raise ValueError('Frozen new runtime/source identity differs')
    proof = accuracy_evidence()
    from . import cpu_background_worker as original, cpu_background_live as live
    from .cpu_background_accuracy import ROOT as old_proof
    original.ROOT, original.space = ROOT/arm, space
    for rel in ('accuracy/summary.json', 'async_replay/complete.json'):
        source = (ROOT if arm == 'specialized' else old_proof)/rel
        target = original.ROOT/rel; target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists(): shutil.copyfile(source, target)
        elif sha_file(target) != sha_file(source): raise ValueError('Per-method CPU proof changed')
    previous_run = live.run
    def trial(*args, **kwargs): return decorate_trial(previous_run(*args, **kwargs), arm)
    live.run = trial
    try:
        with execution(arm, torch): result = original.run(job)
    finally: live.run = previous_run
    gc.collect(); torch.cuda.synchronize()
    if result.get('resources_closed') is not True: raise RuntimeError('Scientific resources remain active')
    atomic_json(job['completion_hint'], {'nonce': job['attempt_nonce'], 'identity': job['identity'],
        'stage': job['stage'], 'resources_closed': True, 'accuracy_evidence': proof, 'at': now()})


def worker(job):
    with previous.native_counter_capture() as active, previous.original_execution.trial_wall(), \
            previous.native_trial_records('specialized', active):
        return scientific_worker(job)


@contextmanager
def scope():
    from . import gamma_async_guard as guard, c4_guarded_docker_v1 as docker, cpu_fast_pipeline as budget
    values = {'ROOT': ROOT, 'EXECUTION': EXECUTION, 'ARMS': ARMS, 'FILES': FILES,
              'TESTS': TESTS, 'mode_for': mode_for, 'space': space, 'evidence': evidence,
              'execution': execution, 'decorate_trial': decorate_trial}
    old = {n: getattr(campaign, n) for n in values}
    gpu, cpu, old_space = guard.run_gpu_container, docker.run_cpu_container, budget.space
    def redirect(argv): return ['moe_am.cpu_twoahead_iteration' if v == 'moe_am.cpu_specialized' else v for v in argv]
    def gpu_run(monitor, argv, **kwargs): return gpu(monitor, redirect(argv), **kwargs)
    def cpu_run(monitor, argv, **kwargs): return cpu(monitor, redirect(argv), **kwargs)
    for n, v in values.items(): setattr(campaign, n, v)
    guard.run_gpu_container, docker.run_cpu_container, budget.space = gpu_run, cpu_run, space
    try: yield
    finally:
        for n, v in old.items(): setattr(campaign, n, v)
        guard.run_gpu_container, docker.run_cpu_container, budget.space = gpu, cpu, old_space


def prepare_worker():
    import torch
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Pinned CPU-only environment required')
    before, parent = campaign.sources(), evidence(); started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if (not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized()
            or before != campaign.sources() or parent != evidence()):
        raise ValueError('New CPU contracts failed or sources changed')
    atomic_json(ROOT/'prepare.json', {'passed': True, 'sources': before, 'parent_evidence': parent,
        'tests': result.testsRun, 'wall_seconds': time.monotonic()-started, 'cuda_initialized': False, 'at': now()})


def cpu_stage(command, label):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True, exist_ok=True); EXECUTION.mkdir(parents=True, exist_ok=True)
    with campaign.namespace() as base, base.guarded() as guard, \
            guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        while True:
            try:
                attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                    'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                    'python3', '-m', 'moe_am.cpu_twoahead_iteration', command, '--lease-path', str(monitor.path)], label=label)
                break
            except BusinessBusy: monitor.rearm()
    return attempt


def prepare():
    before, parent = campaign.sources(), evidence()
    attempt = cpu_stage('prepare_worker', 'cpu-twoahead-contracts')
    proof = read_json(ROOT/'prepare.json')
    if not proof.get('passed') or proof['sources'] != before or proof['parent_evidence'] != parent:
        raise ValueError('Fresh new CPU contracts required')
    atomic_json(ROOT/'tests.json', {**proof, 'attempt': str(attempt), 'log_sha256': sha_file(attempt/'worker.log')})
    campaign.freeze()


def accuracy():
    campaign.freeze()
    attempt = cpu_stage('accuracy_worker', 'cpu-twoahead-accuracy-replay')
    proof = accuracy_evidence()
    atomic_json(ROOT/'accuracy/release_complete.json', {'passed': True, 'attempt': str(attempt),
        'report_sha256': proof['accuracy_summary_sha256'], 'actor_sha256': proof['actor_summary_sha256'], 'at': now()})


def report_worker():
    from .cpu_twoahead_report import report
    report(ROOT)


def run():
    proof = read_json(ROOT/'tests.json') if (ROOT/'tests.json').exists() else {}
    if not proof.get('passed') or proof.get('sources') != campaign.sources() or proof.get('parent_evidence') != evidence(): prepare()
    if not (ROOT/'accuracy/release_complete.json').exists(): accuracy()
    accuracy_evidence(); campaign.smoke(); campaign.benchmark(); campaign.report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=(
        'prepare', 'prepare_worker', 'accuracy', 'accuracy_worker', 'smoke', 'benchmark',
        'worker', 'report_worker', 'report', 'run', 'status'))
    parser.add_argument('--job'); parser.add_argument('--lease-path'); args = parser.parse_args()
    with scope():
        if args.command == 'worker': worker(read_json(args.job))
        elif args.command == 'accuracy_worker':
            from .cpu_twoahead_accuracy import run as replay
            replay(args.lease_path)
        elif args.command in ('smoke', 'benchmark', 'report', 'status'): getattr(campaign, args.command)()
        else: globals()[args.command]()
