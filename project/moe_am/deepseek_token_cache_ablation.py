"""Four DeepSeek ablations from Token-local demand to prediction-aware weight caching."""

from argparse import ArgumentParser
from collections import Counter
import csv
import fcntl
from functools import partial
from pathlib import Path
from statistics import fmean
import subprocess
import sys
from unittest.mock import patch
from uuid import uuid4

from paper80_v2.resident import _derive

from . import deepseek_token_cache_runtime as runtime
from . import deepseek_wildchat_ablation as prior
from . import wildchat1600_queue as queue, wildchat1600_runtime as live
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind


ENTRY = 'moe_am.deepseek_token_cache_ablation'
UNIT = 'moe-token-cache-ablation-20261211-v1'
ROOT = prior.ROOT.with_name('deepseek_wildchat1600_token_cache_ablation_v1')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
ARMS = dict(demand=(False, False, False), fine=(True, True, False),
            history=(True, True, False), probability=(True, True, True))
LABELS = dict(demand='按需加载，Token 内暂存', fine='八组预取＋在线 LRU64',
              history='八组预取＋粗库 384＋在线 LRU64', probability='＋跨 Token 概率感知专家缓存')
SOURCES = (*prior.SOURCES, Path(__file__), Path(runtime.__file__), *(Path(__file__).with_name(name)
           for name in ('deepseek_token_cache_native.py', 'grouped_fine_history.py',
                        'residual_group_sweep_core.py', 'paired_residual_speed_core.py')))


budget = rebind(prior.budget, ROOT=ROOT, EXECUTION=EXECUTION)
launch = rebind(queue.launch, ENTRY=ENTRY, UNIT=UNIT)
run_stage = rebind(queue.run_stage, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget)


def workspace():
    return patch.multiple(queue, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget)


def publish(phase, **details):
    queue.progress('deepseek', details.pop('method', None), phase, **details)


stage = _derive(queue.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)


def build():
    from .deepseek_token_cache_native import build as compile_cache

    source = Path(read_json(prior.ROOT / 'deepseek/probability/config.json')['cache_extension']).parent
    queue.checked_outputs(source, read_json(source / 'build.json')['files'])
    product = EXECUTION / 'native' / uuid4().hex
    binary = compile_cache(source, product)
    atomic_json(ROOT / 'native_build.json', dict(passed=True, binary=str(binary),
                sha256=sha_file(binary), manifest_sha256=sha_file(product / 'build.json')))


def arm_config(cfg, method):
    coarse = 384 if method in ('history', 'probability') else 0
    fine = 0 if method == 'demand' else 64
    return dict(coarse_records=coarse, fine_records=fine, token_local_weights=method != 'probability',
                predictor=dict(cfg['predictor'], coarse=coarse, fine=fine))


def built_binary():
    proof = read_json(ROOT / 'native_build.json')
    binary = Path(proof['binary'])
    manifest = binary.parent / 'build.json'
    if proof['sha256'] != sha_file(binary) or proof['manifest_sha256'] != sha_file(manifest):
        raise ValueError('The private Token-cache extension changed after CPU validation')
    queue.checked_outputs(binary.parent, read_json(manifest)['files'])
    return binary, manifest


prepare = _derive(prior.prepare, ((
    "    native = Path(read_json(one.REFERENCE / 'measurement.json')['attempt']) / 'native'\n"
    "    manifest = native / 'build.json'\n"
    "    files = read_json(manifest)['files']\n"
    '    queue.checked_outputs(native, files)\n'
    "    binary, = native.glob('_cache*.so')",
    '    binary, manifest = built_binary()',
), (
    'reference_files={**cfg[\'reference_files\'], **bindings}, queue_sources=sources)',
    'reference_files={**cfg[\'reference_files\'], **bindings}, queue_sources=sources,\n'
    '                **arm_config(cfg, method))',
)), ROOT=ROOT, EXECUTION=EXECUTION, ARMS=ARMS, SOURCES=SOURCES, budget=budget, launch=launch,
   built_binary=built_binary, arm_config=arm_config)


copy_statistics = rebind(prior.Requests.copy_statistics, ARMS=ARMS)


class Requests(prior.Requests):
    save = rebind(prior.Requests.save, ROOT=ROOT)

    def copy_statistics(self, stats, steps):
        copies = copy_statistics(self, stats, steps)
        demand, prefetch = copies['decode_demand_copies'], copies['decode_prefetch_copies']
        if self.cfg['token_local_weights']:
            required = steps * 26 * 6
            if not demand <= required <= demand + prefetch:
                raise ValueError('Token-local execution reused old weights or recopied real demand')
            if self.method == 'demand' and demand != required:
                raise ValueError('Demand-only execution must copy all six experts at all 26 layers')
        return dict(copies, **{k: stats.get(k) for k in ('recall', 'exact', 'cold_recall', 'cold_exact',
                    'coarse_matches', 'fine_matches', 'history_misses')})


engine = rebind(live.engine, Requests=Requests, deep_engine=partial(runtime.run_engine, budget=budget))
formal_worker = rebind(live.worker, Requests=Requests)


def smoke_worker(job):
    import pynvml

    from .native_baselines_13g import child

    guard = partial(check_lease, job['lease_path'])
    guard()
    if job['binding'] != sha_file(ROOT / 'schedule.json'):
        raise ValueError('The smoke job differs from the scheduled arms')
    parent = EXECUTION / 'workers' / job['attempt_nonce']
    parent.mkdir(parents=True)
    peak, files = 0, {}
    pynvml.nvmlInit()
    device = pynvml.nvmlDeviceGetHandleByIndex(0)

    def sample():
        nonlocal peak
        peak = max(peak, int(pynvml.nvmlDeviceGetMemoryInfo(device).used))
        if peak > 13_000_000_000:
            raise RuntimeError(f'Token ablation smoke exceeded the 13 GB sample limit: {peak}')

    try:
        for method in ARMS:
            guard()
            cfg = read_json(ROOT / 'deepseek' / method / 'config.json')
            child_job = dict(job, method=method, binding=digest(cfg), smoke_only=True,
                             attempt_nonce=job['attempt_nonce'] + '-' + method)
            filename = parent / f'{method}.json'
            atomic_json(filename, child_job)
            run = Requests(child_job)
            run.attempt.mkdir(parents=True)
            publish('smoke', method=method, validated=len(files), total=len(ARMS))
            child([sys.executable, '-B', '-m', ENTRY, 'engine', '--job', str(filename)],
                  run.attempt / 'engine.log', live.environment(run), job['lease_path'], sample)
            observed = read_json(run.attempt / 'smoke.json')
            if len(observed) != 2:
                raise ValueError('Missing the two real smoke requests')
            relative = Path('smoke') / f'{method}.json'
            atomic_json(ROOT / relative, observed)
            files[str(relative)] = sha_file(ROOT / relative)
    finally:
        pynvml.nvmlShutdown()
        atomic_json(parent / 'sample_peak.json', dict(peak_sample_bytes=peak, error=repr(sys.exception())))
    guard()
    atomic_json(ROOT / 'smoke_complete.json', dict(passed=True, files=files, peak_sample_bytes=peak,
                **{k: job[k] for k in ('stage', 'policy', 'arm', 'round', 'binding')}))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=2*len(ARMS), at=now()))


def worker(path):
    job = read_json(path)
    if job['method'] == 'smoke':
        smoke_worker(job)
    else:
        formal_worker(path)


METRICS = ('prefill_ms', 'ttft_ms', 'decode_ms_per_token', 'tpot_ms', 'request_ms', 'drain_ms',
           'decode_demand_copies', 'decode_prefetch_copies', 'decode_total_copies', 'decode_copy_bytes',
           'recall', 'exact', 'cold_recall', 'coarse_matches', 'fine_matches', 'history_misses')


def report(rows):
    from .paper1600_report import paired_system

    with workspace():
        accepted = {method: result for method in ARMS
                    if (result := queue.accepted('deepseek', method, rows)) is not None}
    stats, details, comparisons = {}, [], []
    for method, (records, proof) in accepted.items():
        summaries = [dict(row, decode_ms_per_token=row['decode_ms']/row['decode_steps'] if row['decode_steps'] else None,
                          decode_total_copies=row['decode_demand_copies']+row['decode_prefetch_copies'])
                     for row in records]
        means = {}
        for metric in METRICS:
            values = [row[metric] for row in summaries if row[metric] is not None]
            means[metric] = fmean(values) if values else None
        stats[method] = dict(means, requests=len(records), peak_sample_bytes=proof['peak_sample_bytes'],
                             segments=dict(Counter(row['attempt'] for row in records)))
        details.extend(dict(method=method, **{field: row[field] for field in
                            ('index', 'id', 'category', 'attempt', 'decode_steps', *METRICS)})
                       for row in summaries)

    for before, after in (*zip(ARMS, list(ARMS)[1:]), ('demand', 'probability')):
        if before in accepted and after in accepted:
            comparisons.append(dict(before=before, after=after, **{
                key: paired_system(accepted[before][0], accepted[after][0], key, block_size=40)
                for key in ('decode_ms_per_token', 'request_ms', 'ttft_ms')}))
    target = ROOT / 'report'
    budget(8 << 20)
    atomic_json(target / 'metrics.json', dict(methods=stats, paired=comparisons, bootstrap_block=40,
                bootstrap_draws=2000, seed=17, at=now()))
    if details:
        tmp = target / 'by_request.tmp'
        with tmp.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(details[0]))
            writer.writeheader()
            writer.writerows(details)
        tmp.replace(target / 'by_request.csv')

    lines = ['# DeepSeek-V2-Lite · WildChat 1600 题 · 专家权重复用消融', '',
             '四组使用相同 428 个分层显存槽、13 GB 采样预算、BF16 原生 Gate 和 Prefill 操作。'
             '前三组从 Prefill 开始前及每次单 Token decode 开始前清空权重映射，保留物理槽、CUDA Graph、'
             '在途和计算完成事件。同一 Token 内复用已搬运专家。第四组允许跨 Token 和请求驻留，'
             '预取换出由专家概率指导，真实缺失采用层内 LRU。每段启动时在线细库及逻辑专家缓存为空。', '',
             '| 方法 | 题数 | Prefill ms | TTFT ms | Decode ms/Token | TPOT ms | 请求秒 | Decode 按需/题 | '
             'Decode 预取/题 | Recall@6 | 完整 Top-6 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method, s in stats.items():
        recall = '—' if s['recall'] is None else f"{s['recall']:.2f}%"
        exact = '—' if s['exact'] is None else f"{s['exact']:.2f}%"
        lines.append(f"| {LABELS[method]} | {s['requests']} | {s['prefill_ms']:.3f} | {s['ttft_ms']:.3f} | "
                     f"{s['decode_ms_per_token']:.3f} | {s['tpot_ms']:.3f} | {s['request_ms']/1000:.3f} | "
                     f"{s['decode_demand_copies']:.1f} | {s['decode_prefetch_copies']:.1f} | {recall} | {exact} |")
    if comparisons:
        lines += ['', '| 变更 | Decode 差值 ms/Token | 95% 区间 | 请求差值 ms |', '|---|---:|---:|---:|']
        for c in comparisons:
            d, r = c['decode_ms_per_token'], c['request_ms']
            lines.append(f"| {LABELS[c['before']]} → {LABELS[c['after']]} | {d['difference']:+.3f} | "
                         f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | {r['difference']:+.3f} |")
    lines += ['', 'Recall@6 与完整命中率统计物理层 1–26，排除首个 decode。首次结果、粗细库匹配数和'
              '物理搬运字节保留在逐请求数据中。区间按类别内连续 40 题配对重采样。', '']
    tmp = target / 'summary.tmp'
    tmp.write_text('\n'.join(lines), encoding='utf-8')
    tmp.replace(target / 'summary.md')


def run():
    queue.require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (seal := ROOT / 'complete.json').exists():
            queue.checked_outputs(ROOT, read_json(seal)['files'])
            return
        rows, stream = queue.cohort()
        budget(32 << 20)
        publish('building_native')
        stage('token-cache-build', ROOT / 'native_build.json', ['python3', '-B', '-m', ENTRY, 'build'])
        configs = prepare(rows, stream)
        job = dict(stage='token-cache-smoke', policy='smoke', arm='token-cache-smoke', round=0,
                   family='deepseek', method='smoke', binding=sha_file(ROOT / 'schedule.json'))
        publish('waiting_for_smoke_gpu')
        stage('token-cache-smoke', ROOT / 'smoke_complete.json', None, gpu=True, job=job)
        for method, cfg in configs.items():
            if queue.accepted('deepseek', method, rows) is None:
                folder = queue.directory('deepseek', method)
                first = len(queue.completed_rows(folder, rows, digest(cfg)))
                publish('waiting_for_formal_gpu', method=method, completed=first, total=len(rows))
                run_stage('deepseek', method, cfg)
                if queue.accepted('deepseek', method, rows) is None:
                    raise ValueError(f'Missing the production receipt for {method}')
            report(rows)
        names = ('report/summary.md', 'report/metrics.json', 'report/by_request.csv',
                 'schedule.json', 'smoke_complete.json', 'REPRODUCE.txt')
        atomic_json(ROOT / 'complete.json', dict(passed=True, requests=len(rows)*len(ARMS),
                    files={name: sha_file(ROOT / name) for name in names}, at=now()))
        publish('complete', completed=len(rows)*len(ARMS))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'engine', 'build', 'report', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'status':
        path = ROOT / 'status.json'
        print(dict(state=read_json(path) if path.is_file() else None, completed={method: sum(
            1 for _ in (ROOT / 'deepseek' / method / 'requests').glob('*.json')) for method in ARMS}))
    else:
        with workspace():
            if args.action in ('worker', 'engine'):
                (worker if args.action == 'worker' else engine)(args.job)
            elif args.action == 'report':
                report(queue.cohort()[0])
            elif args.action == 'run':
                try:
                    run()
                except Exception as error:
                    publish('interrupted', error=repr(error))
                    raise
            else:
                build()


if __name__ == '__main__':
    main()
