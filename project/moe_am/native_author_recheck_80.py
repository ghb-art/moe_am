"""Re-run the independent paper backends on the frozen WildChat 80 workload."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
from functools import lru_cache
from pathlib import Path
import shlex
import shutil
from statistics import fmean
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import native_baselines_80 as previous
from . import native_baselines_report as summaries
from .cache_followup_queue import checked_outputs
from .common import atomic_json, digest, now, read_json, sha_file
from .paper1600_run_control import require_controller_limits
from .shifted_rank6_cost import rebind


ENTRY = 'moe_am.native_author_recheck_80'
UNIT = 'moe-native-author-recheck-13g-80-v1'
BASE = Path('/opt/moe/project/data/five_paper_author_13g_80_v1')
ROOT, EXECUTION = BASE / 'results', BASE / 'execution'
SOURCE = Path(__file__)
ENGINES = ('moe_infinity', 'finemoe', 'fate', 'speculating_experts', 'dali')
LABELS = {'moe_infinity': 'MoE-Infinity', 'finemoe': 'FineMoE', 'fate': 'Fate',
          'speculating_experts': 'Speculating Experts / YALIS', 'dali': 'DALI / KTransformers'}
PAPER = {'moe_infinity': '6.45', 'finemoe': '约 4.0–5.0', 'fate': '8.9',
         'speculating_experts': '6.85–6.93', 'dali': '2.28/序列，batch 16'}
SHARED_ROOT = BASE.parent / 'five_paper_shared_13g_80_v2' / 'results'
FINE_ROOT = EXECUTION / 'finemoe-release'
FINE_FILES = ('finemoe/csrc/cache.cpp', 'finemoe/csrc/cache.h', 'finemoe/csrc/bindings.cpp',
              'finemoe/runtime/expert_cache.py', 'finemoe/kernels/experts.py')
REQUIRED_FREE = 41 << 29


def budget(additional=0):
    from .paper_predictors_shared_80 import ROOT_BUDGET

    free = shutil.disk_usage('/opt/moe/data').free
    if free < REQUIRED_FREE:
        raise RuntimeError('20 GiB free disk reserve would be violated')
    return rebind(ROOT_BUDGET, BASE=BASE)(additional)


def workload_config():
    path = previous.ROOT / 'cohort.json'
    cohort = read_json(path)
    frozen = previous.workload_config()
    if cohort != frozen:
        raise ValueError('Author-engine and shared-engine cohorts differ')
    return cohort


def edit(path, before, after):
    source = path.read_text()
    if source.count(before) != 1:
        raise ValueError(f'Unexpected released source at {path}')
    path.write_text(source.replace(before, after, 1))


def prepare_finemoe():
    upstream, commit = previous.ports.UPSTREAM['finemoe']
    library = 'finemoe/_cache.cpython-312-x86_64-linux-gnu.so'
    identity = dict(commit=commit, upstream={name: sha_file(upstream / name) for name in FINE_FILES},
                    adapter_sha256=sha_file(SOURCE))
    if FINE_ROOT.exists():
        build = read_json(FINE_ROOT / 'build.json')
        if build['identity'] != identity:
            raise ValueError('FineMoE staged build identity changed')
        checked_outputs(FINE_ROOT, build['files'])
        return
    budget(12 << 20)
    with TemporaryDirectory(prefix='fine-release-', dir=EXECUTION) as tmp:
        source = Path(tmp) / 'source'
        shutil.copytree(upstream, source, ignore=shutil.ignore_patterns('*.so', '__pycache__'))
        edit(source / 'finemoe/runtime/expert_cache.py', 'self.weight = first.new_ones(())',
             'self.weight = torch.ones((), device=first.device, dtype=torch.float32)')
        edit(source / 'finemoe/csrc/cache.cpp', 'cuda_.copy(workspace_.weight, weight, 2, 3, stream)',
             'cuda_.copy(workspace_.weight, weight, sizeof(float), 3, stream)')
        subprocess.run(['g++', '-O3', '-g0', '-std=c++17', '-fPIC', '-shared',
                        '-I/usr/include/python3.12', 'finemoe/csrc/cache.cpp',
                        'finemoe/csrc/bindings.cpp', '-ldl', '-o', library],
                       cwd=source, timeout=90, check=True)
        files = {name: sha_file(source / name) for name in (*FINE_FILES, library)}
        atomic_json(source / 'build.json', dict(identity=identity, files=files))
        source.replace(FINE_ROOT)


def configuration(engine, cohort):
    config = previous.configuration(engine, cohort)
    config['source_sha256'][SOURCE.name] = sha_file(SOURCE)
    if engine == 'finemoe':
        config['author_path'] = str(FINE_ROOT)
        config['author_sha256'] = dict(read_json(FINE_ROOT / 'build.json')['files'],
                                      **{'build.json': sha_file(FINE_ROOT / 'build.json')})
        for name in previous.ports.AUTHOR_FILES[engine]:
            config['author_sha256'][name] = sha_file(FINE_ROOT / name)
        config['routing_coefficients'] = 'FP32 at the author cache dispatch boundary'
    if engine == 'moe_infinity':
        config['eam_scope'] = 'next layer, positive historical frequency, upstream decode top-k'
        config['eam_submit'] = 'native prefetch_experts_list'
    if engine == 'dali':
        config['backend_provenance'] = 'independent PyTorch reproduction of published algorithms'
    return config


publish = rebind(previous.publish, ROOT=ROOT)
run_one = rebind(previous.run_one, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY,
                 budget=budget, configuration=configuration, publish=publish)


@lru_cache(maxsize=1)
def supervisors():
    infinity = rebind(previous.infinity_supervisor.__wrapped__, ROOT=ROOT, ENTRY=ENTRY)()
    port = rebind(previous.port_supervisor.__wrapped__, ROOT=ROOT, ENTRY=ENTRY, publish=publish)()
    return infinity, port


def worker(job):
    infinity, port = supervisors()
    (infinity if read_json(job)['arm'] == previous.base.ENGINE else port)(job)


def submit_eam(self, target, matrix):
    from moe_infinity.memory.expert_policy import ExpertPhase

    engine = self.engine
    ranked = engine.expert_predictor.ranked_candidates(matrix, target)
    width = engine.archer_config.decode_expert_prefetch_top_k
    # The EAM predictor adds a small floor to every cell for replacement scoring.
    genuine = [expert for expert, score in ranked if score > 1e-8][:width]
    engine.expert_prefetcher.prefetch_experts_list(target, genuine, phase=ExpertPhase.DECODE)


def infinity_decode_dispatch():
    return _derive(previous.infinity_worker.ExpertActivationHistory.dispatch_with_eam, (
        ('if self.size and physical < self.tracer.num_layers - 1:',
         'single_token = router_mask.numel() == router_mask.shape[-1]\n'
         '    if self.size and single_token and physical < self.tracer.num_layers - 1:'),
        ('self.engine.expert_prefetcher.prefetch_experts(physical + 1, matrix)',
         'submit_eam(self, physical + 1, matrix)'),
    ), submit_eam=submit_eam)


def run_engine(args):
    engine = read_json(args.config)['engine']
    if engine == 'moe_infinity':
        run = rebind(previous.run_engine, infinity_decode_dispatch=infinity_decode_dispatch,
                     infinity_eam_prefetch=lambda implementation: implementation)
        run(args)
    elif engine == 'finemoe':
        from .native_finemoe_13g import DeepSeekMoE

        forward = _derive(DeepSeekMoE.forward, (('weights[0].to(flat.dtype)', 'weights[0].float()'),))
        with patch.object(DeepSeekMoE, 'forward', forward):
            previous.run_engine(args)
    else:
        previous.run_engine(args)


def accepted(engine, expected):
    module = SimpleNamespace(ROOT=ROOT)
    return rebind(summaries.accepted, BASE=module)(engine, expected)


def native_reference(expected):
    seal = read_json(SHARED_ROOT / 'complete.json')
    if seal['passed'] is not True or seal['requests'] != len(expected):
        raise ValueError('The native reference experiment did not complete')
    checked_outputs(SHARED_ROOT, seal['files'])
    source = SHARED_ROOT / 'full_branch' / 'readback_handoff' / 'timing' / 'demand'
    rows = []
    for block in sorted(source.glob('block-*')):
        commit = read_json(block / 'commit.json')
        checked_outputs(block, commit['files'])
        rows.extend(read_json(block / name) for name in sorted(commit['files']))
    return previous.normalize(rows, expected)


def report(expected, failures):
    reference = native_reference(expected)
    target = ROOT / 'report'
    target.mkdir(exist_ok=True)
    by_request, results = [], {}
    lines = ['# 论文独立后端复测', '',
             'NVIDIA L20，整卡采样上限 13 GB，DeepSeek-V2-Lite Base，固定 WildChat 80 题。'
             '本机 batch=1，最多 65 个新 token。解码耗时从第一次单 token 前向到生成完成，每题等权。', '',
             '| 后端 | 题数 | ms/token | tok/s | 论文图表 tok/s | 峰值 GB | 生成与原生一致 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for engine in ENGINES:
        dataset = accepted(engine, expected)
        if dataset is None:
            lines.append(f'| {LABELS[engine]} | — | — | — | {PAPER[engine]} | — | — |')
            continue
        rows, proof, final = dataset
        values = [row['decode_ms'] / row['decode_steps'] for row in rows if row['decode_steps']]
        latency = fmean(values)
        exact = sum(all(row[key] == truth[key] for key in ('generated_ids', 'stop_reason'))
                    for row, truth in zip(rows, reference, strict=True))
        peak = proof['peak_sample_bytes'] / 1e9
        results[engine] = dict(requests=len(rows), decode_steps=sum(row['decode_steps'] for row in rows),
                               decode_ms_per_token=latency, tok_per_second=1000 / latency,
                               sample_peak_bytes=proof['peak_sample_bytes'], exact_generation=exact,
                               stopping=dict(Counter(row['stop_reason'] for row in rows)),
                               settings=final['settings'])
        lines.append(f'| {LABELS[engine]} | {len(rows)} | {latency:.3f} | {1000 / latency:.2f} | '
                     f'{PAPER[engine]} | {peak:.3f} | {exact}/{len(rows)} |')
        keys = ('id', 'category', 'decode_steps', 'decode_ms', 'prefill_ms', 'request_ms', 'stop_reason')
        by_request.extend(dict(engine=engine, **{key: row[key] for key in keys},
                               exact=(row['generated_ids'], row['stop_reason']) ==
                                     (truth['generated_ids'], truth['stop_reason']))
                          for row, truth in zip(rows, reference, strict=True))
    lines += ['', 'FineMoE 保留作者 CUDA Graph、专家缓存及历史图，DeepSeek 路由系数以 FP32 传入。',
              'Fate 沿用作者 ARC 和量化专家路径，YALIS 沿用作者双缓冲和融合算子并直接执行预测路由。',
              'MoE-Infinity 保留原生派发、缓存和 EAM，按原文的下一层范围向作者原生接口批量提交。',
              'DALI 使用上传的作者 KTransformers 后端、CUDA 贪心分派和原生专家算子。',
              '论文图表使用不同模型、显卡或批量，列出作为各论文的原始参照。']
    lines.extend(f'- {LABELS[engine]} 运行中断，{error}' for engine, error in failures.items())
    (target / 'summary.md').write_text('\n'.join(lines) + '\n')
    atomic_json(target / 'metrics.json', dict(results=results, failures=failures))
    if by_request:
        summaries.csv_table(target / 'by_request.csv', by_request)
    return results


def publish_outer(phase, **fields):
    atomic_json(ROOT / 'status.json', dict(phase=phase, at=now(), **fields))


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == previous.ENTRY else arg
            for arg in previous.launch()]


def run():
    require_controller_limits()
    cohort = workload_config()
    expected = previous.load_cohort(cohort)
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(ROOT / 'cohort.json', cohort)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n')
        publish_outer('preparing')
        failures = {}
        for engine in ENGINES:
            if accepted(engine, expected) is not None:
                continue
            publish_outer('running', engine=engine, failures=failures)
            try:
                previous.priority.wait_for_disk(budget)
                if engine == 'finemoe':
                    prepare_finemoe()
                run_one(engine, cohort)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                failures[engine] = str(error)
                publish(engine, 'interrupted', error=str(error))
            report(expected, failures)
        results = report(expected, failures)
        publish_outer('complete' if len(results) == len(ENGINES) else 'partial',
                      completed=list(results), failures=failures)
        if failures:
            raise RuntimeError(f'Independent backend failures: {failures}')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'engine', 'audit', 'report', 'launch'))
    for name in ('job', 'config', 'output', 'lease', 'model', 'offload'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.job)
    elif args.action == 'engine':
        run_engine(args)
    elif args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'audit':
        cohort = workload_config()
        native_reference(previous.load_cohort(cohort))
        supervisors()
        infinity_decode_dispatch()
        print('Fixed cohort, native reference and independent worker bindings verified')
    elif args.action == 'report':
        report(previous.load_cohort(workload_config()), {})
    else:
        run()


if __name__ == '__main__':
    main()
