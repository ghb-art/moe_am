"""Unrun four-arm system candidate for GIL-free expert ATen submission.

The measured v4 parent and an explicit background selection are required
before preparing or freezing this campaign. Compilation/tests are CPU-only.
The native scope sits inside pooled completion and outside the fast runner;
prediction mathematics, cache policy, native Gate IDs and lease order remain
owned by the previous implementation.
"""
import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import shutil
import time
import unittest

from .common import BusinessBusy, atomic_json, now, read_json, sha_file
from . import cpu_borrow_system as previous
from . import cpu_cache_iteration as original_execution
from . import cpu_specialized as campaign

ROOT = Path('/opt/moe/data/results/deepseek_cpu_executor_v5/system')
EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_executor_v5/system')
PARENT = Path('/opt/moe/data/results/deepseek_cpu_borrow_v4/system')
ARMS = ('demand', 'reference', 'demand_native', 'specialized')
MODES = {'demand': 'demand', 'reference': 'background',
         'demand_native': 'demand', 'specialized': 'background'}
FILES = ('cpu_executor_system.py', 'cpu_native_expert.py', 'cpu_native_expert.cpp',
         'cpu_borrow_system.py', 'cpu_borrow_system_report.py', 'cpu_cache_iteration.py',
         'cpu_cache_report.py', 'cpu_overlap_report.py', 'cpu_fast_report.py')
TESTS = ('tests.test_cpu_executor_system', 'tests.test_cpu_native_expert')
COMPARISONS = (('specialized', 'reference'), ('demand_native', 'demand'),
               ('specialized', 'demand_native'))
LABELS = {'demand': 'v4优化LRU', 'reference': '选定v4后台版',
          'demand_native': 'LRU＋原生专家提交', 'specialized': '后台＋原生专家提交'}
NATIVE_STATS = ('native_decode_calls', 'native_expert_calls', 'unsupported_decode_calls',
                'prefill_fallback_calls', 'other_fallback_calls')
_BASE_DECORATE = campaign.decorate_trial


def mode_for(arm):
    if arm not in ARMS:
        raise ValueError('Unknown native-executor arm')
    return MODES[arm]


def space(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if type(additional) is not int or additional < 0:
        raise ValueError('Invalid native-executor storage reservation')
    if tree_bytes(ROOT.parent)+tree_bytes(EXECUTION.parent)+additional > 512 << 20:
        raise RuntimeError('Whole v5 build/system artifacts exceed512MiB')
    if shutil.disk_usage('/opt/moe/data').free < (20 << 30)+additional:
        raise RuntimeError('20GiB disk reserve reached')
    v2_budget(additional, limit_bytes=32 << 30)


def selection():
    value = read_json(ROOT.parent/'base_selection.json')
    if value.get('arm') not in ('reference', 'borrowed', 'specialized'):
        raise ValueError('An explicit measured v4 background arm is required')
    if value.get('parent_summary_sha256') != sha_file(PARENT/'report/summary.json'):
        raise ValueError('Selected v4 report SHA differs')
    return value


def parent_evidence():
    config_path, summary_path = PARENT/'run_config.json', PARENT/'report/summary.json'
    config, summary = read_json(config_path), read_json(summary_path)
    if (summary.get('passed') is not True or summary.get('complete') is not True
            or summary.get('trials') != 60 or summary.get('release_groups') != 12
            or summary.get('identity') != config.get('identity')
            or summary.get('config_sha256') != sha_file(config_path)
            or summary.get('native_generation_and_routing_equal') is not True
            or summary.get('cpu_prediction_candidate_fallback_and_ids_equal') is not True):
        raise ValueError('Complete verified v4 system results are required first')
    for name, expected in config['sources'].items():
        if sha_file(campaign.source_path(name)) != expected:
            raise ValueError('Frozen v4 source changed: '+name)
    selected = selection()
    if selected['arm'] not in {row['arm'] for row in summary['groups']}:
        raise ValueError('Selected background implementation is absent from the measured v4 report')
    return {'parent_identity': config['identity'], 'parent_config_sha256': sha_file(config_path),
            'parent_summary_sha256': sha_file(summary_path),
            'base_selection_sha256': sha_file(ROOT.parent/'base_selection.json'),
            'base_selection': selected, 'previous': previous.evidence(),
            'cpu_metadata_definition': config.get('parent_evidence', {}).get('cpu_metadata_definition'),
            'arm_definitions': {'demand': 'v4 optimized demand LRU',
                'reference': 'Selected measured v4 background',
                'demand_native': 'Same LRU plus native expert operator submission',
                'specialized': 'Same selected background plus native expert operator submission'},
            'memory_budget_scope': 'All v5 output/execution including native_build share512MiB; all results<=32GiB, disk free>=20GiB.'}


def build_evidence():
    from .cpu_native_expert import DEFAULT_BUILD
    path = DEFAULT_BUILD/'build.json'
    value = read_json(path)
    if (value.get('passed') is not True or value.get('torch') != '2.11.0+cu130'
            or value.get('cuda_initialized') is not False
            or value.get('source_sha256') != sha_file(Path(__file__).with_name('cpu_native_expert.cpp'))
            or Path(value['extension']).resolve().parent != DEFAULT_BUILD.resolve()
            or value.get('extension_sha256') != sha_file(value['extension'])):
        raise ValueError('Fixed-image CPU-built native expert artifact differs')
    return {'receipt_sha256': sha_file(path), 'extension_sha256': value['extension_sha256'],
            'source_sha256': value['source_sha256'], 'torch': value['torch'],
            'cuda_initialized': False}


def evidence():
    return {**parent_evidence(), 'native_expert_build': build_evidence()}


@contextmanager
def execution(arm, torch):
    if arm not in ARMS:
        raise ValueError('Unknown native-executor arm')
    from .cpu_borrowed_inputs import installed as borrow
    from .cpu_fused_accounting import installed as fused
    from .cpu_native_live import predictor_installed
    from .cpu_ordered_runtime import installed as ordered
    from .cpu_pooled_fences import installed as pooled
    from .cpu_native_expert import installed as expert
    from .cpu_fast_runtime import installed as fast
    from .cpu_lean_observer import installed as lean
    from . import cpu_overlap

    background = mode_for(arm) == 'background'
    parent = selection()['arm'] if background else 'demand'
    source = original_execution.selection()['arm']
    if source == 'specialized':
        from .cpu_native_input import installed as inputs
    else:
        from .cpu_special_d2h import installed as inputs
    with (borrow() if parent in ('borrowed', 'specialized') else nullcontext()), \
            (fused() if parent == 'specialized' else nullcontext()), \
            predictor_installed(), ordered(torch), \
            (inputs() if background else nullcontext()), \
            (lean() if background and source in ('lean', 'specialized') else nullcontext()), \
            (cpu_overlap.input_wall() if background else nullcontext()), pooled(), \
            (expert() if arm in ('demand_native', 'specialized') else nullcontext()), \
            fast('cache', mode_for(arm), torch):
        yield


def decorate_trial(result, arm):
    if result.get('mode') != mode_for(arm):
        raise ValueError('Native-executor trial mode differs')
    return _BASE_DECORATE(result, arm)


@contextmanager
def scope():
    from . import gamma_async_guard as guard, c4_guarded_docker_v1 as docker, cpu_fast_pipeline as budget
    values = {'ROOT': ROOT, 'EXECUTION': EXECUTION, 'ARMS': ARMS, 'FILES': FILES, 'TESTS': TESTS,
              'mode_for': mode_for, 'space': space, 'evidence': evidence,
              'execution': execution, 'decorate_trial': decorate_trial}
    old = {name: getattr(campaign, name) for name in values}
    gpu, cpu, old_space = guard.run_gpu_container, docker.run_cpu_container, budget.space

    def redirect(argv):
        return ['moe_am.cpu_executor_system' if value == 'moe_am.cpu_specialized' else value for value in argv]

    def gpu_run(monitor, argv, **kwargs): return gpu(monitor, redirect(argv), **kwargs)
    def cpu_run(monitor, argv, **kwargs): return cpu(monitor, redirect(argv), **kwargs)

    for name, value in values.items(): setattr(campaign, name, value)
    guard.run_gpu_container, docker.run_cpu_container, budget.space = gpu_run, cpu_run, space
    try: yield
    finally:
        for name, value in old.items(): setattr(campaign, name, value)
        guard.run_gpu_container, docker.run_cpu_container, budget.space = gpu, cpu, old_space


def prepare_worker():
    import torch
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Pinned CPU-only native-expert build environment required')
    from .cpu_native_expert import build, load, DEFAULT_BUILD
    before, parent = campaign.sources(), parent_evidence()
    started = time.monotonic()
    if (DEFAULT_BUILD/'build.json').exists(): load()
    else: build()
    compiled = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if (not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized()
            or before != campaign.sources() or parent != parent_evidence()):
        raise ValueError('Native-expert build/contracts failed or changed')
    atomic_json(ROOT/'prepare.json', {'passed': True, 'sources': before, 'parent_evidence': parent,
        'native_expert_build': build_evidence(), 'tests': result.testsRun,
        'build_seconds': compiled-started, 'contract_seconds': time.monotonic()-compiled,
        'cuda_initialized': False, 'at': now()})


def prepare():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    before, parent = campaign.sources(), parent_evidence()
    with campaign.namespace() as budget, budget.guarded() as guard, \
            guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        while True:
            try:
                attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=', 'MAX_JOBS=1',
                    'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                    'python3', '-m', 'moe_am.cpu_executor_system', 'prepare_worker'],
                    label='cpu-native-expert-build-contracts')
                break
            except BusinessBusy: monitor.rearm()
    proof = read_json(ROOT/'prepare.json')
    if (not proof.get('passed') or proof.get('sources') != before or proof.get('parent_evidence') != parent
            or proof.get('native_expert_build') != build_evidence()
            or before != campaign.sources() or parent != parent_evidence()):
        raise ValueError('Current native-expert CPU build/contracts required')
    atomic_json(ROOT/'tests.json', {'passed': True, 'sources': before, 'parent_evidence': parent,
        'native_expert_build': build_evidence(), 'tests': proof['tests'], 'attempt': str(attempt),
        'log_sha256': sha_file(attempt/'worker.log'), 'cuda_initialized': False, 'at': now()})


@contextmanager
def native_counter_capture():
    """Observe the native scope's five scalars without retaining model data."""
    from . import cpu_native_expert as native
    original = native.installed
    active = []

    @contextmanager
    def tracked(*args, **kwargs):
        with original(*args, **kwargs) as stats:
            if active:
                raise RuntimeError('Only one native-expert execution scope is supported')
            active.append(stats)
            try: yield stats
            finally: active.clear()

    native.installed = tracked
    try: yield active
    finally:
        native.installed = original
        active.clear()


def checked_native_counts(arm, steps, counts):
    if arm not in ('demand_native', 'specialized'):
        if counts is not None:
            raise ValueError('A control arm unexpectedly executed native expert submission')
        return None
    if (not isinstance(counts, dict) or set(counts) != set(NATIVE_STATS)
            or any(type(value) is not int or value < 0 for value in counts.values())):
        raise ValueError('Five actual native-expert integer counters are required')
    if (counts['native_decode_calls'] != 26*steps or counts['native_expert_calls'] != 156*steps
            or counts['unsupported_decode_calls'] or counts['other_fallback_calls']):
        raise ValueError('Actual decode did not execute the complete native expert candidate')
    return dict(counts)


@contextmanager
def native_trial_records(arm, active):
    from . import cpu_background_live as live
    original = live.run

    def measured(*args, **kwargs):
        before = dict(active[0]) if active else None
        result = original(*args, **kwargs)
        if active:
            if before is None:
                raise RuntimeError('Native expert scope changed during a request')
            counts = {key: active[0][key]-before[key] for key in NATIVE_STATS}
        else:
            if before is not None:
                raise RuntimeError('Native expert scope disappeared during a request')
            counts = None
        result['native_expert_stats'] = checked_native_counts(arm, result['decode_steps'], counts)
        return result

    live.run = measured
    try: yield
    finally: live.run = original


def worker(job):
    # Only background arms inherit input borrowing. Both LRU arms stay
    # prediction-free and must not acquire borrowed-input execution counters.
    borrowed = mode_for(job['arm']) == 'background' and selection()['arm'] in ('borrowed', 'specialized')
    statistics_arm = 'borrowed' if borrowed else 'demand'
    with native_counter_capture() as native_counts, previous.input_stats_capture() as captures, \
            original_execution.trial_wall(), previous.trial_records(statistics_arm, captures), \
            native_trial_records(job['arm'], native_counts):
        return campaign.worker(job)


@contextmanager
def report_namespace():
    from . import cpu_cache_report as report
    names = ('ARMS', 'MODES', 'COMPARISONS')
    old = {name: getattr(report, name) for name in names}
    report.ARMS, report.MODES, report.COMPARISONS = ARMS, MODES, COMPARISONS
    try: yield report
    finally:
        for name, value in old.items(): setattr(report, name, value)


def report(root=ROOT):
    root = Path(root)
    with report_namespace() as helper:
        data = helper.collect(root)
        result = {'passed': False, 'complete': False, 'at': now(), 'source_sha256': sha_file(__file__),
                  'helper_sha256': sha_file(helper.__file__)}
        out = root/'report'; out.mkdir(parents=True, exist_ok=True)
        if not data['complete']:
            result.update(status='incomplete', missing=data['missing'], sealed_trial_count=data.get('sealed_trial_count', 0))
            text = '# 原生专家提交系统对照\n\n60次正式请求及12组释放尚未齐全，未发布部分均值。\n'
        else:
            selected = read_json(root/'run_config.json')['parent_evidence']['base_selection']['arm']
            for row in data['trials']:
                checked_native_counts(row['arm'], row['decode_steps'], row.get('native_expert_stats'))
                uses_borrow = row['mode'] == 'background' and selected in ('borrowed', 'specialized')
                value = row.get('borrowed_input_stats')
                previous.checked_input_stats('borrowed' if uses_borrow else 'demand', row['decode_steps'],
                                             [] if value is None else [value])
            requests, groups, paired = helper.aggregate(data)
            count_fields = (*NATIVE_STATS, 'native_layer_calls_per_decode', 'native_experts_per_decode')
            for row in requests:
                trials = [trial for trial in data['trials']
                          if trial['arm'] == row['arm'] and trial['request_id'] == row['request_id']]
                for key in count_fields:
                    measured = []
                    for trial in trials:
                        stats = trial.get('native_expert_stats')
                        if stats is None: measured.append(None)
                        elif key == 'native_layer_calls_per_decode':
                            measured.append(stats['native_decode_calls']/trial['decode_steps'])
                        elif key == 'native_experts_per_decode':
                            measured.append(stats['native_expert_calls']/trial['decode_steps'])
                        else: measured.append(stats[key])
                    row[key] = sum(measured)/len(measured) if all(value is not None for value in measured) else None
            for row in groups:
                per_request = [request for request in requests if request['arm'] == row['arm']]
                for key in count_fields:
                    row[key] = helper.helpers._optional_mean(per_request, key)
            primary = paired['specialized_minus_demand_native']['actual_trial_wall_ms']
            result.update(passed=True, complete=True, status='measured', trials=60, release_groups=12,
                requests=5, rounds=3, identity=data['identity'], config_sha256=data['config_sha256'],
                groups=groups, paired=paired, verified=data['verified'], setup_evidence=data['setups'],
                release_receipts=data['release_receipts'], mode_by_arm=data['mode_by_arm'],
                primary_latency='actual_trial_wall_ms', primary_comparison='specialized_minus_demand_native',
                faster_than_fair_lru_with_ci=primary['95ci'][1] < 0,
                native_generation_and_routing_equal=True, cpu_prediction_candidate_fallback_and_ids_equal=True,
                native_expert_coverage_verified=True, native_experts_per_decode=156,
                native_layer_calls_per_decode=26, unsupported_decode_calls=0)
            helper.helpers._csv(out/'summary.csv', groups); helper.helpers._csv(out/'by_request.csv', requests)
            lines = ['# 原生专家提交系统对照', '',
                '四组同轮60次正式请求，固定5题各3轮；先请求内平均，再请求等权。主比较使用同样原生专家提交的后台与LRU。', '',
                '| 方法 | 外层实际墙钟ms | 原request_ms | decode ms/Token | 原生层调用／专家每Token | CPU RSS/PSS GiB | GPU allocated/reserved GiB | GPU采样峰值GB |',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
            for row in groups:
                coverage = '不使用' if row['native_experts_per_decode'] is None else f"{row['native_layer_calls_per_decode']:.0f}/{row['native_experts_per_decode']:.0f}"
                lines.append(f"| {LABELS[row['arm']]} | {row['actual_trial_wall_ms']:.2f} | {row['request_ms']:.2f} | {row['decode_ms_token']:.3f} | {coverage} | {row['cpu_rss_bytes']/(1<<30):.3f}/{row['cpu_pss_bytes']/(1<<30):.3f} | {row['gpu_allocated_bytes']/(1<<30):.3f}/{row['gpu_reserved_bytes']/(1<<30):.3f} | {row['sampled_gpu_peak_bytes']/1e9:.3f} |")
            for left, right in COMPARISONS:
                delta = paired[left+'_minus_'+right]['actual_trial_wall_ms']
                lines.extend(['', f"{LABELS[left]}−{LABELS[right]}：{delta['mean']:+.2f}ms，2000次请求配对bootstrap95%区间[{delta['95ci'][0]:+.2f}, {delta['95ci'][1]:+.2f}]ms。"])
            lines.extend(['', '本轮主比较支持快于同实现LRU。' if result['faster_than_fair_lru_with_ci'] else '本轮尚未证明后台预测快于同实现LRU。', '',
                '原始请求边界与实际函数返回墙钟分别保留；CPU-ID交付、必要等待与尾排空不移出成本。CPU合同不是GPU数值或性能证明，真实smoke与正式原生生成/路由核验由实际收据负责。'])
            text = '\n'.join(lines)+'\n'
        (out/'summary.md').write_text(text); atomic_json(out/'summary.json', result)
        return result


def report_worker():
    result = report()
    if not result.get('passed') or not result.get('complete'):
        raise ValueError('All60 native-executor trials/12 releases required')


def run():
    parent = parent_evidence()
    proof = read_json(ROOT/'tests.json') if (ROOT/'tests.json').exists() else {}
    if (not proof.get('passed') or proof.get('sources') != campaign.sources()
            or proof.get('parent_evidence') != parent):
        prepare()
    if read_json(ROOT/'tests.json').get('native_expert_build') != build_evidence():
        raise ValueError('Prepared native-expert artifact changed')
    campaign.smoke(); campaign.benchmark(); campaign.report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'prepare_worker', 'smoke', 'benchmark',
                                           'report', 'report_worker', 'worker', 'run', 'status'))
    parser.add_argument('--job'); args = parser.parse_args()
    with scope():
        if args.command == 'worker': worker(read_json(args.job))
        elif args.command in ('smoke', 'benchmark', 'status'): getattr(campaign, args.command)()
        elif args.command == 'report': campaign.report()
        else: globals()[args.command]()
