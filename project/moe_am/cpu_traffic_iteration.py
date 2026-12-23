"""One bounded test of speculative insertion age, over sealed v5/v6 code.

Prediction mathematics, native model, history, slot and transfer capacities
are unchanged. Imports do not start workers or load Torch.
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

ROOT = Path('/opt/moe/data/results/deepseek_cpu_traffic_v7')
EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_traffic_v7')
PARENT = Path('/opt/moe/data/results/deepseek_cpu_completion_v6')
ARMS = ('demand', 'reference', 'specialized')
MODES = {'demand': 'demand', 'reference': 'background', 'specialized': 'background'}
FILES = ('cpu_traffic_iteration.py', 'cpu_traffic_report.py', 'cpu_prefetch_cold.py',
         'cpu_shared_completion.py', 'cpu_executor_system.py')
TESTS = ('tests.test_cpu_prefetch_cold', 'tests.test_cpu_traffic_iteration')
COMPARISONS = (('specialized', 'reference'), ('specialized', 'demand'), ('reference', 'demand'))
LABELS = {'demand': '已选LRU按需', 'reference': '已选CPU后台',
          'specialized': 'CPU后台：预取保留受害槽年龄'}
_BASE_DECORATE = campaign.decorate_trial


def mode_for(arm):
    if arm not in MODES: raise ValueError('Unknown traffic comparison arm')
    return MODES[arm]


def space(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if type(additional) is not int or additional < 0: raise ValueError('Invalid reservation')
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional > 512 << 20:
        raise RuntimeError('Traffic iteration reached512MiB')
    if shutil.disk_usage('/opt/moe/data').free < (20 << 30)+additional:
        raise RuntimeError('20GiB disk reserve reached')
    v2_budget(additional, limit_bytes=32 << 30)


def evidence():
    from . import cpu_completion_iteration as parent
    config, summary = read_json(PARENT/'run_config.json'), read_json(PARENT/'report/summary.json')
    if (not summary.get('passed') or not summary.get('complete') or summary.get('trials') != 60
            or summary.get('release_groups') != 12 or summary.get('identity') != config['identity']
            or summary.get('config_sha256') != sha_file(PARENT/'run_config.json')
            or not summary.get('native_generation_and_routing_equal')
            or not summary.get('cpu_prediction_candidate_fallback_and_ids_equal')):
        raise ValueError('Complete native v6 comparison required')
    for name, expected in config['sources'].items():
        if sha_file(campaign.source_path(name)) != expected:
            raise ValueError('Frozen v6 source changed: '+name)
    if config['parent_evidence'] != parent.evidence():
        raise ValueError('Frozen v6 parent dependencies differ')
    return {'parent_identity': config['identity'], 'parent_config_sha256': sha_file(PARENT/'run_config.json'),
        'parent_summary_sha256': sha_file(PARENT/'report/summary.json'),
        'parent_final_report_sha256': sha_file(PARENT/'final_report/summary.json'),
        'native_v5': previous.evidence(), 'arm_definitions': LABELS,
        'cache_change': 'Speculative occupied-slot replacement retains victim age; initial empty fill and actual demand retain old touch behavior.',
        'capacity': {'slots': 256, 'added_gpu_tensor_bytes': 0, 'added_pinned_tensor_bytes': 0,
                     'added_history_bytes': 0},
        'timing_scope': 'Actual live.run return and CPU-ID boundaries unchanged. Demand uses selected v6 two-Event copy completion; both background arms retain selected v5 three-Event path.'}


@contextmanager
def execution(arm, torch):
    from .cpu_shared_completion import installed as shared
    from .cpu_prefetch_cold import installed as cold
    if arm not in ARMS: raise ValueError('Unknown traffic arm')
    base = 'demand_native' if arm == 'demand' else 'specialized'
    with (shared() if arm == 'demand' else nullcontext()), \
            (cold(torch) if arm == 'specialized' else nullcontext()), previous.execution(base, torch):
        yield


def decorate_trial(result, arm):
    if result.get('mode') != mode_for(arm): raise ValueError('Arm mode differs')
    return _BASE_DECORATE(result, arm)


def checked_path(arm, result):
    copies = result['transfers']
    if not copies: raise ValueError('Expected real expert transfers')
    if arm == 'demand':
        if any(r.get('completion_event_count') != 2 for r in copies):
            raise ValueError('Selected LRU completion path did not execute')
    elif any('completion_event_count' in r for r in copies):
        raise ValueError('Background arm unexpectedly changed transfer completion')
    count = result['cache_stats'].get('prefetch_cold_insertions')
    if arm == 'specialized':
        if type(count) is not int or count <= 0:
            raise ValueError('Candidate speculative age path did not execute')
    elif count is not None:
        raise ValueError('Control unexpectedly executed speculative age candidate')
    return result


@contextmanager
def trial_records(arm):
    from . import cpu_background_live as live
    from .cpu_background_runtime import BackgroundArbiter
    original = live.run
    original_finish = BackgroundArbiter.finish
    def finish(arbiter, **kwargs):
        records = original_finish(arbiter, **kwargs)
        # The arbiter is joined here; aggregate its existing accounting only.
        # No per-copy lists, input tensors or hot-path instrumentation added.
        arbiter.cache.stats.update(
            legacy_origin_markers=len(arbiter.origins),
            legacy_used_origin_markers=sum(marker in arbiter.used_origins for marker in arbiter.origins),
            legacy_eviction_before_use_records=sum(not row['used_before_eviction'] for row in arbiter.prefetch_evictions))
        return records
    def measured(*args, **kwargs):
        return checked_path(arm, original(*args, **kwargs))
    live.run, BackgroundArbiter.finish = measured, finish
    try: yield
    finally: live.run, BackgroundArbiter.finish = original, original_finish


def worker(job):
    with previous.native_counter_capture() as active, previous.original_execution.trial_wall(), \
            previous.native_trial_records('specialized', active), trial_records(job['arm']):
        return campaign.worker(job)


@contextmanager
def scope():
    from . import gamma_async_guard as guard, c4_guarded_docker_v1 as docker, cpu_fast_pipeline as budget
    values = {'ROOT': ROOT, 'EXECUTION': EXECUTION, 'ARMS': ARMS, 'FILES': FILES,
              'TESTS': TESTS, 'mode_for': mode_for, 'space': space, 'evidence': evidence,
              'execution': execution, 'decorate_trial': decorate_trial}
    old = {n: getattr(campaign, n) for n in values}
    gpu, cpu, old_space = guard.run_gpu_container, docker.run_cpu_container, budget.space
    def redirect(argv): return ['moe_am.cpu_traffic_iteration' if v == 'moe_am.cpu_specialized' else v for v in argv]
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
        raise ValueError('Pinned CPU-only contract environment required')
    before, parent = campaign.sources(), evidence()
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if (not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized()
            or before != campaign.sources() or parent != evidence()):
        raise ValueError('Traffic contracts failed or sources changed')
    atomic_json(ROOT/'prepare.json', {'passed': True, 'sources': before, 'parent_evidence': parent,
        'tests': result.testsRun, 'wall_seconds': time.monotonic()-started, 'cuda_initialized': False, 'at': now()})


def prepare():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True, exist_ok=True); EXECUTION.mkdir(parents=True, exist_ok=True)
    before, parent = campaign.sources(), evidence()
    with campaign.namespace() as base, base.guarded() as guard, \
            guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        while True:
            try:
                attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                    'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                    'python3', '-m', 'moe_am.cpu_traffic_iteration', 'prepare_worker'], label='cpu-traffic-contracts')
                break
            except BusinessBusy: monitor.rearm()
    proof = read_json(ROOT/'prepare.json')
    if not proof.get('passed') or proof['sources'] != before or proof['parent_evidence'] != parent:
        raise ValueError('Fresh traffic contracts required')
    atomic_json(ROOT/'tests.json', {**proof, 'attempt': str(attempt), 'log_sha256': sha_file(attempt/'worker.log')})


def report_worker():
    from .cpu_traffic_report import report
    report(ROOT)


def run():
    proof = read_json(ROOT/'tests.json') if (ROOT/'tests.json').exists() else {}
    if not proof.get('passed') or proof.get('sources') != campaign.sources() or proof.get('parent_evidence') != evidence(): prepare()
    campaign.smoke(); campaign.benchmark(); campaign.report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=(
        'prepare', 'prepare_worker', 'smoke', 'benchmark', 'worker', 'report_worker', 'report', 'run', 'status'))
    parser.add_argument('--job'); args = parser.parse_args()
    with scope():
        if args.command == 'worker': worker(read_json(args.job))
        elif args.command in ('smoke', 'benchmark', 'report', 'status'): getattr(campaign, args.command)()
        else: globals()[args.command]()
