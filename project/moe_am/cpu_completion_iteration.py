"""One-variable completion-Event coalescing over the sealed v5 runtime.

All four arms retain native expert submission and CPU-only prediction. No
worker starts on import; old source/results remain untouched.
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

ROOT = Path('/opt/moe/data/results/deepseek_cpu_completion_v6')
EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_completion_v6')
ARMS = ('demand', 'reference', 'demand_opt', 'specialized')
MODES = {a: 'demand' if a in ('demand', 'demand_opt') else 'background' for a in ARMS}
FILES = ('cpu_completion_iteration.py', 'cpu_shared_completion.py',
         'cpu_executor_system.py', 'cpu_cache_report.py', 'cpu_fast_report.py')
TESTS = ('tests.test_cpu_shared_completion', 'tests.test_cpu_completion_iteration')
COMPARISONS = (('specialized', 'reference'), ('demand_opt', 'demand'),
               ('specialized', 'demand_opt'))
LABELS = {'demand': 'v5最佳LRU', 'reference': 'v5最佳CPU后台',
          'demand_opt': 'LRU共享完成Event', 'specialized': 'CPU后台共享完成Event'}
_BASE_DECORATE = campaign.decorate_trial


def mode_for(arm):
    if arm not in MODES: raise ValueError('Unknown completion comparison arm')
    return MODES[arm]


def space(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if type(additional) is not int or additional < 0: raise ValueError('Invalid reservation')
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional > 512 << 20:
        raise RuntimeError('Completion iteration reached512MiB')
    if shutil.disk_usage('/opt/moe/data').free < (20 << 30)+additional:
        raise RuntimeError('20GiB disk reserve reached')
    v2_budget(additional, limit_bytes=32 << 30)


def evidence():
    root = previous.ROOT
    config, summary = read_json(root/'run_config.json'), read_json(root/'report/summary.json')
    if (not summary.get('passed') or not summary.get('complete') or summary.get('trials') != 60
            or summary.get('release_groups') != 12 or summary.get('identity') != config['identity']
            or summary.get('config_sha256') != sha_file(root/'run_config.json')
            or not summary.get('native_generation_and_routing_equal')
            or not summary.get('cpu_prediction_candidate_fallback_and_ids_equal')
            or not summary.get('native_expert_coverage_verified')):
        raise ValueError('Complete native v5 comparison required')
    for name, expected in config['sources'].items():
        if sha_file(campaign.source_path(name)) != expected:
            raise ValueError('Frozen v5 source changed: '+name)
    parent = previous.evidence()
    if config['parent_evidence'] != parent or previous.selection()['arm'] != 'reference':
        raise ValueError('Current experiment requires unchanged v5 reference CPU prediction')
    return {'parent_identity': config['identity'], 'parent_config_sha256': sha_file(root/'run_config.json'),
        'parent_summary_sha256': sha_file(root/'report/summary.json'), 'parent': parent,
        'hardware_observation_sha256': sha_file(ROOT/'hardware.json'),
        'arm_definitions': {a: LABELS[a] for a in ARMS},
        'fixed_native_execution': {'demand': 'demand_native', 'background': 'specialized'},
        'timing_scope': 'Same actual live.run return and CPU-ID boundaries. New GPU stream bracket ends at the shared completion marker; old/new bracket differences are not pure DMA savings.',
        'capacity': {'slots': 256, 'added_gpu_tensor_bytes': 0, 'added_pinned_tensor_bytes': 0,
                     'added_history_bytes': 0, 'completion_events_per_transfer': {'control': 3, 'candidate': 2}}}


@contextmanager
def execution(arm, torch):
    from .cpu_shared_completion import installed
    if arm not in ARMS: raise ValueError('Unknown completion arm')
    base = 'demand_native' if mode_for(arm) == 'demand' else 'specialized'
    with (installed() if arm in ('demand_opt', 'specialized') else nullcontext()), previous.execution(base, torch):
        yield


def decorate_trial(result, arm):
    if result.get('mode') != mode_for(arm): raise ValueError('Arm mode differs')
    return _BASE_DECORATE(result, arm)


@contextmanager
def trial_records(arm):
    from . import cpu_background_live as live
    original = live.run
    def measured(*args, **kwargs):
        result = original(*args, **kwargs)
        optimized = arm in ('demand_opt', 'specialized')
        copies = result['transfers']
        if not copies: raise ValueError('Expected real expert transfers')
        if optimized:
            if any(r.get('completion_event_count') != 2 for r in copies):
                raise ValueError('Shared completion path did not execute every transfer')
        elif any('completion_event_count' in r for r in copies):
            raise ValueError('Control unexpectedly executed shared completion')
        result['completion_events_per_transfer'] = 2 if optimized else 3
        result['completion_event_objects'] = len(copies)*(2 if optimized else 3)
        return result
    live.run = measured
    try: yield
    finally: live.run = original


def worker(job):
    # Every arm uses the proven native executor. No v4 borrowed input variant.
    with previous.native_counter_capture() as active, \
            previous.original_execution.trial_wall(), \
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
    def redirect(argv): return ['moe_am.cpu_completion_iteration' if v == 'moe_am.cpu_specialized' else v for v in argv]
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
        raise ValueError('Completion contracts failed or sources changed')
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
                    'python3', '-m', 'moe_am.cpu_completion_iteration', 'prepare_worker'], label='cpu-shared-completion-contracts')
                break
            except BusinessBusy: monitor.rearm()
    proof = read_json(ROOT/'prepare.json')
    if not proof.get('passed') or proof['sources'] != before or proof['parent_evidence'] != parent:
        raise ValueError('Fresh completion contracts required')
    atomic_json(ROOT/'tests.json', {**proof, 'attempt': str(attempt), 'log_sha256': sha_file(attempt/'worker.log')})


def report():
    from . import cpu_cache_report as helper
    names = ('ARMS', 'MODES', 'COMPARISONS'); old = {n: getattr(helper, n) for n in names}
    helper.ARMS, helper.MODES, helper.COMPARISONS = ARMS, MODES, COMPARISONS
    try: data = helper.collect(ROOT)
    finally:
        for n, v in old.items(): setattr(helper, n, v)
    if not data['complete']: raise ValueError('All60 trials and12 releases required')
    for row in data['trials']:
        previous.checked_native_counts('specialized', row['decode_steps'], row.get('native_expert_stats'))
        expected = 2 if row['arm'] in ('demand_opt', 'specialized') else 3
        if row.get('completion_events_per_transfer') != expected:
            raise ValueError('Transfer Event coverage differs')
    helper.ARMS, helper.MODES, helper.COMPARISONS = ARMS, MODES, COMPARISONS
    try: requests, groups, paired = helper.aggregate(data)
    finally:
        for n, v in old.items(): setattr(helper, n, v)
    out = ROOT/'report'; out.mkdir(parents=True, exist_ok=True); space(1 << 20)
    helper.helpers._csv(out/'summary.csv', groups); helper.helpers._csv(out/'by_request.csv', requests)
    result = {'passed': True, 'complete': True, 'identity': data['identity'],
        'config_sha256': data['config_sha256'], 'requests': 5, 'rounds': 3, 'trials': 60,
        'release_groups': 12, 'groups': groups, 'paired': paired, 'verified': data['verified'],
        'release_receipts': data['release_receipts'], 'setup_evidence': data['setups'],
        'native_generation_and_routing_equal': True, 'cpu_prediction_candidate_fallback_and_ids_equal': True,
        'completion_coverage_verified': True, 'at': now()}
    lines = ['# 专家搬运完成Event合并对照', '',
        '同轮5题各3次；真实生成、路由和CPU预测一致。所有组均使用v5原生专家提交，容量和预测规则不变。', '',
        '| 方法 | 实际完整请求ms | decode ms/Token | GPU采样峰值GB |', '|---|---:|---:|---:|']
    for row in groups:
        lines.append(f"| {LABELS[row['arm']]} | {row['actual_trial_wall_ms']:.2f} | {row['decode_ms_token']:.3f} | {row['sampled_gpu_peak_bytes']/1e9:.3f} |")
    for left, right in COMPARISONS:
        d = paired[left+'_minus_'+right]['actual_trial_wall_ms']
        lines.extend(['', f"{LABELS[left]}−{LABELS[right]}：{d['mean']:+.2f}ms，2000次请求级配对95%区间[{d['95ci'][0]:+.2f},{d['95ci'][1]:+.2f}]ms。"])
    lines += ['', '旧GPU stream bracket含第三Event之前的host提交间隔；新bracket到共享完成marker。两者不是相同的DMA本体口径，不能把该局部差值宣称为PCIe带宽提升。正式CPU-ID及完整请求终点不变。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n'); atomic_json(out/'summary.json', result)
    return result


def report_worker(): report()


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
