"""Reconcile the 80-request warm-stream ablation with its sealed timing controls."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .cache_followup_queue import checked_outputs
from .cache_followup_report import mean_known, metrics, number, paired_bootstrap, table
from .common import atomic_json, digest, read_json, sha_file
from .paper_wildchat_stats import require_full_cohort
from .speculating_experts import usable


ROOT = Path('/opt/moe/data/results/deepseek_wildchat_lru24g_wait_cost80_v1')
LABELS = {
    'demand': '按需 LRU',
    'input_only': '只交付真实输入',
    'predict_only': '完整预测和细库更新',
    'local': '完整一层 Top-6 预取',
}
NATIVE_FIELDS = (
    'id', 'category', 'decode_steps', 'generated_sha256', 'native_expert_sha256', 'stop_reason',
)
PAIRS = (
    ('input_only', 'demand', '输入采集、D2H 和接收'),
    ('predict_only', 'input_only', '完成真实状态重建、预测、ID 交付和细库更新'),
    ('local', 'predict_only', '启用预取调度及搬运后的净变化'),
    ('local', 'demand', '完整预取相对按需 LRU 的总变化'),
)
INPUT_COUNTERS = ('input_packets_d2h', 'input_d2h_bytes', 'input_d2h_submit_ns', 'input_d2h_wait_ns')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _cell(folder, owner_path, arm, round_no, binding, order):
    marker_path = folder / 'complete.json'
    marker = read_json(marker_path)
    owner = read_json(owner_path)
    attempt = Path(owner['attempt'])
    require(owner['gpu'] is True and Path(owner['proof']) == marker_path
            and owner['sha256'] == sha_file(marker_path)
            and owner['terminal_sha256'] == sha_file(attempt / 'terminal.json')
            and owner['release_sha256'] == sha_file(attempt / 'release.json')
            and usable(attempt, True), f'Unverified timing owner or release at {folder}')
    keys = ('stage', 'policy', 'arm', 'round', 'binding', 'order_sha256', 'rows')
    require(marker['passed'] is True and tuple(marker[k] for k in keys) ==
            ('timing', 'lru', arm, round_no, binding, order, 80), f'Unexpected sealed cell at {folder}')
    require('requests.csv' in marker['files'], f'Missing request table at {folder}')
    checked_outputs(folder, marker['files'])
    require(sha_file(marker['setup_path']) == marker['setup_sha256'], f'Changed setup at {folder}')
    with (folder / 'requests.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    require([int(row['index']) for row in rows] == list(range(80)), f'Incomplete request order at {folder}')
    require_full_cohort([dict(request_id=row['id'], category=row['category']) for row in rows], per_category=10)
    require(all(0 <= int(r['decode_steps']) <= 64 and all(r[k] for k in NATIVE_FIELDS) for r in rows),
            f'Missing native evidence at {folder}')
    return marker, rows


def _observation(row):
    obs = metrics(row)
    obs.pop('decode_wait_ms')
    obs['decode_steps'] = int(row['decode_steps'])
    for key in ('copy_stream_ms', 'predictions', 'device_sample_peak', 'gpu_allocated_bytes',
                'gpu_reserved_bytes', 'cpu_rss_bytes', *INPUT_COUNTERS):
        obs[key] = number(row, key)
    require(all(obs[k] is not None for k in ('decode_demand_copies', 'decode_prefetch_copies',
                                            'decode_transfer_bytes', 'predictions')),
            f'Missing physical copy or prediction count for {row["id"]}')
    obs['decode_total_copies'] = obs['decode_demand_copies'] + obs['decode_prefetch_copies']
    require(obs['decode_transfer_bytes'] == obs['decode_total_copies'] * 17_301_504,
            f'Copy bytes do not reconcile for {row["id"]}')
    for name, field in (('prediction_core_us', 'prediction_core_ns'), ('enqueue_to_id_us', 'enqueue_to_id_ns')):
        obs[name] = number(row, field) / obs['predictions'] / 1000 if obs['predictions'] else None
    return obs


def _read_groups(root, config):
    reference = Path(config['reference_root'])
    historical_config = reference / 'config.json'
    require(sha_file(historical_config) == config['reference_config_sha256'], 'Changed historical timing configuration')
    groups, summaries, receipts, signatures = {}, [], {}, {}
    demand_copies = None
    for arm in ('demand', 'local', 'input_only', 'predict_only'):
        historical = arm in ('demand', 'local')
        base = reference if historical else root
        binding = read_json(historical_config)['binding'] if historical else digest(config)
        rounds = 3 if historical else 1
        accum, walls = defaultdict(list), []
        for n in range(rounds):
            relative = Path('runs/timing/lru' if historical else 'runs/timing') / arm / f'r{n}'
            folder = base / relative
            owner_name = f'timing_lru_{arm}_r{n}' if historical else f'timing_{arm}'
            marker, rows = _cell(folder, base / 'owners' / f'{owner_name}.json', arm, n,
                                 binding, config['order_sha256'])
            marker_path = folder / 'complete.json'
            receipt_sha = sha_file(marker_path)
            if historical:
                require(config['references'][str(marker_path)] == receipt_sha,
                        f'Historical receipt differs from frozen reference at {folder}')
            receipts[str(marker_path)] = receipt_sha
            walls.append(marker['wall']['continuous_ms'])
            native = [tuple(r[k] for k in NATIVE_FIELDS) for r in rows]
            require(signatures.setdefault('native', native) == native,
                    f'Native route, generation, stop, or request order changed at {folder}')
            predictions = [r['prediction_sha256'] for r in rows]
            if arm in ('local', 'predict_only'):
                require(all(predictions) and signatures.setdefault('prediction', predictions) == predictions,
                        f'Prediction IDs or selected history changed at {folder}')
            else:
                require(not any(predictions), f'Unexpected prediction in {folder}')
            copies = [int(r['decode_demand_copies']) for r in rows]
            if arm == 'demand' and demand_copies is None:
                demand_copies = copies
            if arm != 'local':
                require(copies == demand_copies, f'Demand copy counts diverged from warm LRU at {folder}')
            for row in rows:
                obs = _observation(row)
                expect_predictions = 25 * obs['decode_steps'] if arm in ('local', 'predict_only') else 0
                require(obs['predictions'] == expect_predictions, f'Unexpected prediction count at {folder}')
                require(arm == 'local' or obs['decode_prefetch_copies'] == 0,
                        f'Unexpected expert prefetch at {folder}')
                if not historical:
                    require(obs['input_packets_d2h'] == 27 * obs['decode_steps']
                            and obs['input_d2h_bytes'] == 55 * 4096 * obs['decode_steps']
                            and obs['input_d2h_submit_ns'] is not None
                            and obs['input_d2h_wait_ns'] is not None,
                            f'Incomplete real input delivery at {folder}')
                require(obs['device_sample_peak'] <= config['sample_bytes'], f'GPU sample over budget at {folder}')
                accum[row['id']].append(obs)
        averaged = {rid: {key: mean_known([row[key] for row in reps]) for key in reps[0]}
                    for rid, reps in accum.items()}
        groups[arm] = averaged
        means = {key: mean_known([obs[key] for obs in averaged.values()])
                 for key in next(iter(averaged.values()))}
        for field in ('device_sample_peak', 'gpu_allocated_bytes', 'gpu_reserved_bytes', 'cpu_rss_bytes'):
            means.pop(field)
            means['max_' + field] = max(r[field] for rows in accum.values() for r in rows)
        summaries.append(dict(arm=arm, origin='historical' if historical else 'current', requests=80,
                              rounds=rounds, **means, continuous_wall_ms=fmean(walls)))
    return groups, summaries, receipts, signatures['native']


def run(root=ROOT):
    root = Path(root)
    config_path = root / 'config.json'
    config = read_json(config_path)
    groups, summaries, receipts, native = _read_groups(root, config)
    summary_by_arm = {row['arm']: row for row in summaries}
    require(sum(int(row[2]) for row in native) == 5093, 'Frozen cohort decode coverage changed')
    paired = []
    for candidate, baseline, _ in PAIRS:
        for metric in ('decode_ms_per_token', 'request_ms', 'prefill_ms', 'tail_drain_ms',
                       'decode_demand_copies', 'decode_prefetch_copies', 'decode_total_copies',
                       'decode_transfer_bytes', 'copy_stream_ms'):
            differences = []
            categories = []
            for rid, category, *_ in native:
                x, y = groups[candidate][rid][metric], groups[baseline][rid][metric]
                if x is not None and y is not None:
                    differences.append(x - y)
                    categories.append(category)
            mean, lo, hi = paired_bootstrap(differences, categories) if differences else (None, None, None)
            paired.append(dict(candidate=candidate, baseline=baseline, metric=metric, requests=len(differences),
                               difference=mean, lo95=lo, hi95=hi,
                               same_new_run_family=candidate == 'predict_only' and baseline == 'input_only'))
    details = [dict(arm=arm, id=rid, category=category, **groups[arm][rid])
               for arm in LABELS for rid, category, *_ in native]
    folder = root / 'report'
    folder.mkdir(exist_ok=True)
    for name, data in (('system.csv', [summary_by_arm[arm] for arm in LABELS]), ('paired.csv', paired),
                       ('by_request.csv', details)):
        table(folder / name, data)

    lines = [
        '# WildChat 80 题预测接入开销',
        '',
        '两组补测沿用同一 80 题暖缓存顺序和 24 GB 显存目标。生成、停止原因和原生路由逐题一致。'
        '两组均未提交专家预取，且逐题的按需专家复制数与按需 LRU 一致。完整预测组的候选和 ID 摘要与完整预取一致。'
        '两个对照每个 decode Token 均交付 27 个输入包，共 225,280 字节。',
        '',
        '| 组别 | 轮数 | 完整请求 ms | Decode ms/Token | 按需复制/题 | 预取复制/题 | 连续流 s |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for arm, label in LABELS.items():
        row = summary_by_arm[arm]
        lines.append(
            f"| {label} | {row['rounds']} | {row['request_ms']:.2f} | {row['decode_ms_per_token']:.3f} | "
            f"{row['decode_demand_copies']:.1f} | {row['decode_prefetch_copies']:.1f} | "
            f"{row['continuous_wall_ms'] / 1000:.2f} |"
        )
    lines.extend([
        '',
        '| 逐步加入的工作 | Decode 增量及 95% 区间 ms/Token | 请求增量及 95% 区间 ms |',
        '|---|---:|---:|',
    ])
    for candidate, baseline, label in PAIRS:
        match = {row['metric']: row for row in paired
                 if (row['candidate'], row['baseline']) == (candidate, baseline)}
        intervals = [f"{match[k]['difference']:+.3f} [{match[k]['lo95']:+.3f}, {match[k]['hi95']:+.3f}]"
                     for k in ('decode_ms_per_token', 'request_ms')]
        lines.append(f"| {label} | {' | '.join(intervals)} |")
    lines.extend([
        '',
        '按需 LRU 和完整预取引用已封存的各三轮计时，两组新对照各跑一轮。涉及旧基线的差值可能受跨轮负载波动影响。'
        '先在题内平均已有轮次，再按八类对整题配对重采样 2,000 次，随机种子为 17。区间描述此请求流中的题间变动。',
        '',
        '启用完整预取的差值同时反映调度、额外复制、等待变化和缓存演化。逐组表中的 CPU 与复制流计时允许重叠，'
        '墙钟差值用于衡量实测端到端开销。细分准入探针另外运行。',
        '',
        '[逐组指标](system.csv) · [配对区间](paired.csv) · [逐请求指标](by_request.csv)',
    ])
    (folder / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    receipt = dict(passed=True, requests=80, tokens=5093, bootstrap_draws=2000, seed=17,
                   config_sha256=sha_file(config_path), cells=receipts,
                   files={name: sha_file(folder / name)
                          for name in ('summary.md', 'system.csv', 'paired.csv', 'by_request.csv')})
    atomic_json(folder / 'complete.json', receipt)
    return receipt


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    run(parser.parse_args().root)
