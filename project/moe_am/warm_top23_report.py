"""Summarize sealed 24 GB warm-cache Top-2 and Top-3 runs."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from .cache_followup_queue import checked_outputs
from .cache_followup_report import mean_known, number, paired_bootstrap, table
from .common import atomic_json, digest, read_json, sha_file
from .speculating_experts import usable
from .warm_top23_probe import _COUNT_FIELDS as DIAGNOSTIC_COUNTS, _TIME_FIELDS as DIAGNOSTIC_TIMES
from .wildchat_wait_cost_report import NATIVE_FIELDS, _cell, _observation, require


ROOT = Path('/opt/moe/data/results/deepseek_wildchat_lru24g_top23_v1')
ARMS = ('top2', 'top3')
CAPS = {'top2': 2, 'top3': 3}
LABELS = {'top2': 'Top-2', 'top3': 'Top-3', 'demand': '历史按需 LRU', 'local': '历史 Top-6'}
EXTRA = (
    'forecast_layers', 'prefix_inspected_layers', 'prefix_all_ready_layers', 'prefix_missing_candidates',
    'prefix_correct_candidates', 'prefetch_selected', 'prefetch_wrong_for_target',
)
METRICS = (
    'decode_ms_per_token', 'request_ms', 'prefill_ms', 'tail_drain_ms',
    'decode_demand_copies', 'decode_prefetch_copies', 'decode_total_copies',
    'decode_transfer_bytes', 'copy_stream_ms', 'prediction_core_us', 'enqueue_to_id_us',
    *EXTRA,
)
DIAGNOSTIC_INDICES = (4, 15, 26, 34, 42, 58, 64, 78)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _timing(root, config):
    prior_root = Path(config['reference_root'])
    prior_path = prior_root / 'config.json'
    require(sha_file(prior_path) == config['reference_config_sha256'], 'Historical timing config changed')
    prior_binding = read_json(prior_path)['binding']
    new_timing_rounds = config.get('new_timing_rounds', 1)
    require(type(new_timing_rounds) is int and new_timing_rounds > 0, 'Invalid Top-2/3 timing round count')
    reference_native = reference_pred = None
    groups, runs, files = {}, [], {}
    for arm in (*ARMS, 'demand', 'local'):
        historical = arm not in CAPS
        base = prior_root if historical else root
        binding = prior_binding if historical else digest(config)
        rounds = 3 if historical else new_timing_rounds
        observations, stream_wall = defaultdict(list), []
        for repeat in range(rounds):
            relative = Path('runs/timing/lru' if historical else 'runs/timing') / arm / f'r{repeat}'
            folder = base / relative
            if historical:
                owner = f'timing_lru_{arm}_r{repeat}.json'
            else:
                owner = f'timing_{arm}.json' if rounds == 1 else f'timing_{arm}_r{repeat}.json'
            receipt, rows = _cell(folder, base / 'owners' / owner, arm, repeat,
                                  binding, config['order_sha256'])
            sealed = folder / 'complete.json'
            files[str(sealed)] = sha_file(sealed)
            if historical:
                require(config['references'][str(sealed)] == files[str(sealed)],
                        f'Historical timing receipt differs at {folder}')
            stream_wall.append(receipt['wall']['continuous_ms'])
            native = [tuple(row[key] for key in NATIVE_FIELDS) for row in rows]
            if reference_native is None:
                reference_native = native
            require(native == reference_native, f'Native result or input order differs at {folder}')
            predictions = [row['prediction_sha256'] for row in rows]
            if arm != 'demand':
                require(all(predictions), f'Incomplete forecast receipt at {folder}')
                if reference_pred is None:
                    reference_pred = predictions
                require(predictions == reference_pred, f'Prediction IDs or selected history differs at {folder}')
            else:
                require(not any(predictions), f'Unexpected predictions in {folder}')

            for row in rows:
                obs = _observation(row)
                obs.update({key: number(row, key) for key in EXTRA})
                exp = obs['decode_steps'] * 25 if arm != 'demand' else 0
                require(obs['predictions'] == exp, f'Prediction count mismatch for {row["id"]}')
                require(obs['device_sample_peak'] <= config['sample_bytes'],
                        f'GPU sample over budget at {folder}')
                if not historical:
                    require(0 <= number(row, 'inflight_max') <= 1,
                            f'Transfer concurrency differs at {folder}')
                    require(obs['decode_prefetch_copies'] <= exp * CAPS[arm],
                            f'Physical copy count exceeds eligible candidates at {folder}')
                    require(all(obs[key] is not None and obs[key].is_integer() for key in EXTRA),
                            f'Missing discrete admission counters for {row["id"]}')
                    require(obs['forecast_layers'] == exp
                            and obs['prefix_all_ready_layers'] <= obs['prefix_inspected_layers'] <= exp
                            and obs['prefix_missing_candidates'] <= obs['prefix_inspected_layers'] * CAPS[arm]
                            and obs['prefix_correct_candidates'] <= exp * CAPS[arm]
                            and obs['prefetch_selected'] + obs['prefetch_wrong_for_target']
                            == obs['decode_prefetch_copies'], f'Admission counters disagree for {row["id"]}')
                observations[row['id']].append(obs)

        averaged = {request_id: {key: mean_known([row[key] for row in repeats])
                                 for key in repeats[0]}
                    for request_id, repeats in observations.items()}
        groups[arm] = averaged
        means = {key: mean_known([row[key] for row in averaged.values()])
                 for key in (*METRICS, 'decode_steps')}
        peak = max(row['device_sample_peak'] for repeats in observations.values() for row in repeats)
        precision = (_ratio(means['prefetch_selected'], means['decode_prefetch_copies'])
                     if not historical else None)
        all_ready = (_ratio(means['prefix_all_ready_layers'], means['prefix_inspected_layers'])
                     if not historical else None)
        runs.append(dict(arm=arm, origin='historical' if historical else 'current',
                         requests=len(averaged), rounds=rounds, **means, device_sample_peak=peak,
                         prefetch_precision=precision, prefix_all_ready_rate=all_ready,
                         continuous_wall_ms=mean_known(stream_wall)))
    require(sum(int(row[2]) for row in reference_native) == 5093, 'Decode token coverage changed')
    return groups, runs, files, reference_native, reference_pred


def _paired_rows(groups, native):
    paired = []
    for candidate, baseline in (('top3', 'top2'), ('top2', 'local'), ('top3', 'local'),
                                ('top2', 'demand'), ('top3', 'demand')):
        for metric in METRICS:
            differences, categories = [], []
            for request_id, category, *_ in native:
                x, y = groups[candidate][request_id][metric], groups[baseline][request_id][metric]
                if x is not None and y is not None:
                    differences.append(x - y)
                    categories.append(category)
            mean, lo, hi = paired_bootstrap(differences, categories) if differences else (None, None, None)
            paired.append(dict(candidate=candidate, baseline=baseline, metric=metric,
                               requests=len(differences), difference=mean, lo95=lo, hi95=hi,
                               same_benchmark=baseline in CAPS))
    return paired


def _per_request(groups, native):
    return [dict(arm=arm, id=request_id, category=category, **groups[arm][request_id])
            for arm in groups for request_id, category, *_ in native]


def _percent(value):
    return f'{value:.2%}' if value is not None else '未测'


def _diagnostic_cell(root, config, arm, native, predictions):
    folder = root / 'runs/diagnose' / arm / 'r0'
    path = folder / 'complete.json'
    receipt = read_json(path)
    owner = read_json(root / 'owners' / f'diagnose_{arm}.json')
    attempt = Path(owner['attempt'])
    require(owner['gpu'] is True and Path(owner['proof']) == path and owner['sha256'] == sha_file(path)
            and owner['terminal_sha256'] == sha_file(attempt / 'terminal.json')
            and owner['release_sha256'] == sha_file(attempt / 'release.json')
            and usable(attempt, True), f'Unverified diagnostic owner at {folder}')
    identity = ('stage', 'policy', 'arm', 'round', 'binding', 'order_sha256', 'rows')
    require(receipt['passed'] is True and tuple(receipt[k] for k in identity) ==
            ('diagnose', 'lru', arm, 0, digest(config), config['order_sha256'], 80),
            f'Unexpected diagnostic receipt at {folder}')
    checked_outputs(folder, receipt['files'])
    require(sha_file(receipt['setup_path']) == receipt['setup_sha256'], f'Changed setup at {folder}')
    with (folder / 'requests.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    require([int(row['index']) for row in rows] == list(range(80))
            and [tuple(row[key] for key in NATIVE_FIELDS) for row in rows] == native
            and [row['prediction_sha256'] for row in rows] == predictions,
            f'Diagnostic native output or selected history differs at {folder}')
    return folder, receipt, rows


def _validate_diagnostic_totals(stats, token_count, cap, row):
    require(all(type(stats[key]) is int and stats[key] >= 0 for key in DIAGNOSTIC_COUNTS),
            f'Invalid diagnostic counts for {row["id"]}')
    require(all(number(stats, key) is not None for key in DIAGNOSTIC_TIMES),
            f'Missing diagnostic durations for {row["id"]}')
    count, inspected = stats['forecast_events'], stats['inspected_events']
    require(count == 25 * token_count and stats['eligible_experts'] == cap * count
            and inspected + stats['uninspected_events'] == count
            and stats['eligible_ready'] + stats['eligible_inflight'] + stats['eligible_missing'] == cap * inspected
            and stats['eligible_unknown'] == cap * stats['uninspected_events']
            and stats['all_eligible_ready_events'] <= stats['zero_eligible_missing_events'] <= inspected
            and stats['zero_copy_events'] <= count, f'Incomplete scheduling observations for {row["id"]}')
    require(stats['prefetch_copies'] == stats['prefetch_target_hits'] + stats['prefetch_target_misses']
            == int(row['decode_prefetch_copies']) and stats['demand_copies'] == int(row['decode_demand_copies'])
            and stats['prefetch_consumed_for_target'] <= stats['prefetch_target_hits']
            and stats['prefetch_target_hits'] == stats['prefetch_hit_done_before_native_ids']
            + stats['prefetch_hit_done_after_native_ids'] + stats['prefetch_hit_completion_uncertain'],
            f'Physical copy timing does not reconcile for {row["id"]}')


def _diagnostics(root, config, native, predictions):
    overall, by_request, group_totals = [], [], {}
    rank_rows, layer_rows, receipts = [], [], {}
    indices = tuple(config.get('diagnostic_indices', DIAGNOSTIC_INDICES))
    require(len(indices) == len(set(indices)) == 8 and all(i in range(80) for i in indices),
            'Expected eight distinct diagnostic request indices')
    require(len({native[i][1] for i in indices}) == 8, 'Diagnostic selection must cover all eight categories')
    for arm in ARMS:
        folder, receipt, rows = _diagnostic_cell(root, config, arm, native, predictions)
        proof = folder / 'complete.json'
        receipts[str(proof)] = sha_file(proof)
        expected = {f'trace_{index:03d}.json.gz' for index in indices}
        require({name for name in receipt['files'] if name.endswith('.json.gz')} == expected,
                f'Unexpected diagnostic trace set at {folder}')
        sums = Counter()
        for index in indices:
            row = rows[index]
            with gzip.open(folder / f'trace_{index:03d}.json.gz', 'rt', encoding='utf-8') as stream:
                event = json.load(stream)
            steps = int(row['decode_steps'])
            require((event['request_id'], event['decode_steps'], event['prefetch_rank_cap']) ==
                    (row['id'], steps, CAPS[arm]), f'Incorrect diagnostic identity for {row["id"]}')
            stats = event['summary']
            _validate_diagnostic_totals(stats, steps, CAPS[arm], row)
            scalars = {key: stats[key] for key in (*DIAGNOSTIC_COUNTS, *DIAGNOSTIC_TIMES)}
            sums.update(scalars)
            sums['decode_steps'] += steps
            by_request.append(dict(arm=arm, index=index, id=row['id'], category=row['category'],
                                   decode_steps=steps, **scalars))
            for rank, values in stats['rank'].items():
                require(int(rank) in range(1, CAPS[arm] + 1), 'Out-of-cap prediction rank in diagnostic')
                rank_rows.append(dict(arm=arm, index=index, id=row['id'], rank=int(rank), **values))
            for layer, values in stats.get('layer', {}).items():
                layer_rows.append(dict(arm=arm, index=index, id=row['id'], layer=int(layer), **values))
        totals = dict(sums)
        totals.update(prefetch_precision=_ratio(sums['prefetch_target_hits'], sums['prefetch_copies']),
                      hit_done_before_native_ratio=_ratio(sums['prefetch_hit_done_before_native_ids'],
                                                          sums['prefetch_copies']),
                      all_eligible_ready_rate=_ratio(sums['all_eligible_ready_events'], sums['inspected_events']),
                      exposed_wait_ms_per_token=_ratio(sums['exposed_wait_ms'], sums['decode_steps']))
        group_totals[arm] = totals
        overall.append(dict(arm=arm, requests=len(indices), **totals))

    tables = {'diagnostic.csv': overall, 'diagnostic_by_request.csv': by_request,
              'diagnostic_by_request_rank.csv': rank_rows}
    if layer_rows:
        tables['diagnostic_by_layer.csv'] = layer_rows
    lines = [
        '两组均沿完整 80 题暖缓存顺序执行，以下只汇总预先选出的八题详细探针。'
        '搬运命中表示权重属于本次目标层真实路由。提前完成以 H2D 完成时刻上界早于真实 ID 到达为依据。',
        '',
        '| 方法 | 候选全就绪 | 全就绪仍按需的层事件 | 零次预取的层事件 | 预取命中/复制 | 命中且确定提前完成/复制 | GPU 暴露等待 ms/Token |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for arm in ARMS:
        row = group_totals[arm]
        lines.append(
            f"| {LABELS[arm]} | {_percent(row['all_eligible_ready_rate'])} | "
            f"{row['all_eligible_ready_with_native_demand_events']} / {row['all_eligible_ready_events']} | "
            f"{row['zero_copy_events']} / {row['forecast_events']} | "
            f"{row['prefetch_target_hits']} / {row['prefetch_copies']} ({_percent(row['prefetch_precision'])}) | "
            f"{row['prefetch_hit_done_before_native_ids']} / {row['prefetch_copies']} "
            f"({_percent(row['hit_done_before_native_ratio'])}) | {row['exposed_wait_ms_per_token']:.3f} |"
        )
    lines += [
        '',
        'GPU 暴露等待由真实专家计算流等待标记与 H2D 结束事件计算。'
        '探针执行期间的总墙钟单独保存，正式表使用无细分探针的另一轮。',
        '',
        '[八题诊断](diagnostic.csv) · [逐题诊断](diagnostic_by_request.csv) · [逐候选名次](diagnostic_by_request_rank.csv)',
    ]
    if layer_rows:
        lines[-1] += ' · [逐层诊断](diagnostic_by_layer.csv)'
    return tables, lines, receipts


def _summary(runs, pairs, diagnostic, diagnostic_lines):
    lines = [
        '# WildChat 80 题暖缓存 Top-2 与 Top-3 预取对照',
        '',
        '24 GB 显存采样上限、895 个专家槽、物理第 1 个路由层常驻及其余各层 LRU。'
        '每组按同一顺序处理 80 题，专家和历史缓存跨请求保留。预测使用同一粗库 384 条、细库 64 条与 40:60 权重。'
        '按原始预测分数取前两名或前三名，已驻留或在途的专家跳过，空位留空。'
        '两组与历史参照的真实路由、生成、停止原因及输入顺序逐题相同，预测组仍计算并核验完整六个预测 ID。',
        '',
        '## 正式计时',
        '',
        '| 方法 | 轮数 | 完整请求 ms | Decode ms/Token | 按需复制/题 | 预取复制/题 | 总复制/题 | 预取命中率 | 连续流秒数 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in runs:
        lines.append(
            f"| {LABELS[row['arm']]} | {row['rounds']} | {row['request_ms']:.2f} |"
            f" {row['decode_ms_per_token']:.3f} | {row['decode_demand_copies']:.2f} |"
            f" {row['decode_prefetch_copies']:.2f} | {row['decode_total_copies']:.2f} |"
            f" {_percent(row['prefetch_precision'])} | {row['continuous_wall_ms'] / 1000:.2f} |"
        )
    lines += [
        '',
        '| 配对比较 | Decode 增量及 95% 区间 ms/Token | 请求增量及 95% 区间 ms |',
        '|---|---:|---:|',
    ]
    for candidate, baseline in dict.fromkeys((r['candidate'], r['baseline']) for r in pairs):
        rows = {(r['metric']): r for r in pairs if (r['candidate'], r['baseline']) == (candidate, baseline)}
        ranges = [f"{rows[key]['difference']:+.3f} [{rows[key]['lo95']:+.3f}, {rows[key]['hi95']:+.3f}]"
                  for key in ('decode_ms_per_token', 'request_ms')]
        lines.append(f"| {LABELS[candidate]} 减 {LABELS[baseline]} | {' | '.join(ranges)} |")
    lines += [
        '',
        '负差值表示用时下降。整题按类别分层配对重采样 2,000 次，随机种子 17。'
        '区间描述本批请求差异，历史参照与本轮实测之间还可能存在跨轮负载波动。',
    ]
    if diagnostic:
        lines.extend(['', '## 独立诊断', '', *diagnostic_lines])
    return '\n'.join([*lines, '', '[正式计时](system.csv) · [配对差值](paired.csv) · [逐题记录](by_request.csv)', ''])


def run(root=ROOT, *, budget=None):
    root = Path(root)
    config_path = root / 'config.json'
    config = read_json(config_path)
    groups, runs, files, native, predictions = _timing(root, config)
    pairs = _paired_rows(groups, native)
    diagnostic, diagnostic_lines, diagnostic_files = _diagnostics(root, config, native, predictions)
    folder = root / 'report'
    if budget:
        budget(4 << 20)
    folder.mkdir(exist_ok=True)
    outputs = [('system.csv', runs), ('paired.csv', pairs), ('by_request.csv', _per_request(groups, native))]
    outputs.extend(diagnostic.items())
    for name, rows in outputs:
        table(folder / name, rows)
    (folder / 'summary.md').write_text(_summary(runs, pairs, diagnostic, diagnostic_lines), encoding='utf-8')
    receipt = dict(passed=True, requests=len(native), tokens=sum(int(row[2]) for row in native),
                   bootstrap_draws=2000, seed=17, config_sha256=sha_file(config_path),
                   cells={**files, **diagnostic_files},
                   files={name: sha_file(folder / name)
                          for name in ('summary.md', *(name for name, _ in outputs))})
    atomic_json(folder / 'complete.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    run(parser.parse_args().root)
