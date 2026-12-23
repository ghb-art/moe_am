"""Aggregate paired WildChat quality and CPU replay time without resampling events."""
from statistics import fmean

import numpy as np

from .common import atomic_json
from .paired_residual_replay import FIELDS, LAYERS
from .paired_residual_speed_core import BASELINE, VARIANTS, Variant
from .paired_residual_validation import RATES, folded_rates
from .history_bank_capacity_report import table

QUALITY = ('recall_at_6', 'exact_top6', 'logical_missing_recall', 'logical_missing_precision')
TIME = ('mean_prediction_us', 'token_ms', 'commit_us', 'request_ms')


def groups(categories, valid):
    return [np.flatnonzero(valid & (categories == label)) for label in sorted(set(categories))
            if np.any(valid & (categories == label))]


def macro(data, categories):
    parts = groups(categories, np.isfinite(data))
    return fmean(data[part].mean() for part in parts) if parts else None


def paired(data, categories):
    parts = groups(categories, np.isfinite(data))
    if not parts:
        return None
    rng = np.random.default_rng(17)
    replicates = np.mean([data[rng.choice(part, size=(2000, len(part)), replace=True)].mean(axis=1)
                          for part in parts], axis=0)
    low, high = np.quantile(replicates, (.025, .975))
    return dict(delta=macro(data, categories), low=float(low), high=float(high),
                paired_requests=sum(map(len, parts)))


def references(variant):
    comparisons = dict(baseline=BASELINE)
    if variant.width < 64:
        comparisons['width'] = Variant(variant.basis, 64, variant.prune, variant.projected)
    if variant.prune:
        comparisons['pruning'] = Variant(*variant.search, projected=variant.projected)
    if variant.projected:
        comparisons['score_space'] = Variant(*variant.search, prune=variant.prune)
    if variant.basis == 'residual':
        comparisons['reuse'] = Variant('dual', variant.width, projected=variant.projected)
    # One reference can serve several comparisons, such as plain 48 vs 64.
    return dict.fromkeys(comparisons.values())


def quality(rows, counts):
    categories = np.asarray([row['category'] for row in rows])
    summary, by_layer, by_request, contrasts = [], [], [], []
    for s, scope in enumerate(('first_decode', 'main')):
        totals = counts[:, :, s].sum(axis=2)
        rates = {v: folded_rates(totals[:, j]) for j, v in enumerate(VARIANTS)}
        for j, v in enumerate(VARIANTS):
            vals = rates[v]
            sums = dict(zip(FIELDS, map(int, totals[:, j].sum(axis=0)), strict=True))
            summary.append(dict(scope=scope, arm=v.name, **sums,
                                **{metric: macro(vals[:, i], categories) for i, metric in enumerate(RATES)}))
            for i, row in enumerate(rows):
                by_request.append(dict(scope=scope, arm=v.name, request_id=row['id'], category=row['category'],
                    **dict(zip(FIELDS, map(int, totals[i, j]), strict=True)),
                    **{k: float(a) if np.isfinite(a) else None for k, a in zip(RATES, vals[i], strict=True)}))
            for li, layer in enumerate(LAYERS):
                values = counts[:, j, s, li]
                local = folded_rates(values)
                by_layer.append(dict(scope=scope, arm=v.name, layer=layer, events=int(values[:, 0].sum()),
                    **{k: macro(local[:, i], categories) for i, k in enumerate(RATES)}))
            if v == BASELINE:
                continue
            for control in references(v):
                for metric in QUALITY:
                    index = RATES.index(metric)
                    diff = paired(vals[:, index] - rates[control][:, index], categories)
                    if diff is not None:
                        contrasts.append(dict(scope=scope, arm=v.name, reference=control.name, metric=metric, **diff))
    return summary, by_layer, by_request, contrasts


def latency(samples, quantiles):
    requests = sorted({item['request_id'] for item in samples})
    arm_times = {}
    for v in VARIANTS:
        selected = [item for item in samples if item['arm'] == v.name]
        arm_times[v] = {key: np.asarray([fmean(item[key] for item in selected if item['request_id'] == rid)
                                        for rid in requests]) for key in TIME}
    paired_samples = np.array(['all'] * len(requests))
    summaries, contrasts = {}, []
    for v in VARIANTS:
        measurements = arm_times[v]
        mid, high = quantiles[v.name]
        summaries[v.name] = dict(**{key: float(val.mean()) for key, val in measurements.items()},
                                 p50_us=mid, p95_us=high,
                                 events=sum(item['decode_steps'] for item in samples if item['arm'] == v.name)*len(LAYERS))
        if v == BASELINE:
            continue
        for control in references(v):
            for metric in TIME:
                diff = paired(measurements[metric] - arm_times[control][metric], paired_samples)
                contrasts.append(dict(scope='timing', arm=v.name, reference=control.name, metric=metric, **diff))
    return summaries, contrasts


def diagnostics(pairs, pruning):
    route_rows, pruning_rows = [], []
    for v, stats in pairs.items():
        for s, scope in enumerate(('first_decode', 'main')):
            for label, values in [('all', stats[s].sum(axis=0)), *zip(LAYERS, stats[s], strict=True)]:
                n, set_diff, order_diff, anchor_only, fallback = map(int, values)
                route_rows.append(dict(arm=v.name, scope=scope, layer=label, events=n,
                    different_top6_sets=set_diff, different_ranked_top6=order_diff,
                    anchor_only=anchor_only, fallback_to_bf16=fallback))
    for v, stats in pruning.items():
        for b, bank in enumerate(('coarse', 'fine')):
            for label, values in [('all', stats[:, b].sum(axis=0)), *zip(LAYERS, stats[:, b], strict=True)]:
                dense, actual, calls = map(int, values)
                pruning_rows.append(dict(arm=v.name, bank=bank, layer=label, bank_searches=calls,
                    dense_a_rows=dense, actual_a_rows=actual, skipped_a_share=(dense-actual)/dense if dense else None))
    return route_rows, pruning_rows


def title(variant):
    labels = [f'{variant.width}维双键' if variant.basis == 'dual' else f'{variant.width}维残差单键']
    if variant.prune:
        labels.append('剪枝')
    if variant.projected:
        labels.append('复用投影' if variant.basis == 'residual' else '分数补偿')
    return '＋'.join(labels)


def render(summary):
    panels = {p['arm']: p for p in summary['quality'] if p['scope'] == 'main'}
    times = summary['timing']
    delta = {(c['scope'], c['arm'], c['reference'], c['metric']): c for c in summary['contrasts']}
    header = '| 设置 | Recall@6 | 完整Top-6 | 模拟缺失召回 | 单层均值 / P95 μs | 提交 μs/Token | 完整CPU ms/Token | Δ ms/Token，配对95%区间 |'
    sep = '|---|---:|---:|---:|---:|---:|---:|---:|'
    lines = ['# DeepSeek 成对残差预测的算法提速对照', '',
        '沿用八类 WildChat 的 80 道开发题和 200 道复核题。固定 384 条粗库、64 条 LRU 细库和 Top-6。'
        '主结果覆盖物理第 2–26 层的非首 decode，预测提前一层。第 1 层延续原有的细库维护。', '',
        '## 双键检索与组合', '', header, sep]

    def line(v):
        p, t = panels[v.name], times[v.name]
        c = delta.get(('timing', v.name, BASELINE.name, 'token_ms'))
        interval = f"{c['delta']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}]" if c else '参照'
        return (f"| {title(v)} | {p['recall_at_6']:.4%} | {p['exact_top6']:.4%} | "
                f"{p['logical_missing_recall']:.4%} | {t['mean_prediction_us']:.2f} / {t['p95_us']:.2f} | "
                f"{t['commit_us']:.1f} | {t['token_ms']:.3f} | {interval} |")

    lines.extend(line(Variant('dual', width, prune, projected))
                 for width in (64, 48, 32) for projected in (False, True) for prune in (False, True))
    lines.extend(('', '## 残差单键与共享投影', '', header, sep))
    lines.extend(line(Variant('residual', width, projected=projected))
                 for width in (64, 48, 32) for projected in (False, True))
    lines.extend(('',
        '## 计算路径与验证', '',
        '- **降维**按固定粗库各方向的方差选择专家，第 32 维子集包含于 48 维。双键的方差沿用 40:60。'
        '原始预测仍对全部 64 名专家排序。残差单键沿用原生锚点的 BF16 gamma 乘法，'
        '全宽锚点得分同时提供短键和最终专家排序，降维在这条路径中少算的是历史键点积。',
        '- **剪枝**先算所有 MoE 相似度，利用 attention 相似度的上界跳过无胜出机会的八行块。'
        '各宽度均逐事件核对历史坐标、得分、缩放和预测排序。',
        '- **分数补偿**存储历史成对增量的 64 个 FP32 投影。预测将缩放后的分数增量加到当前残差的原生锚点得分上。'
        '双键仍需单独投影锚点。残差单键复用检索时已完成的投影。'
        '各个组合分别对照相同检索得到的 BF16 增量合成，记录 Top-6 差异。',
        '- 每层缩放系数沿用上一轮冻结值，变化的检索键在 80 道开发题重新估计下四分位阈值。'
        '200 道复核题未参与阈值估计。旧 64 维双键的全部逐请求逐层计数精确复现。',
        '- 预测时间截至 CPU 上的六个排序 ID 可读，完整 Token 时间含真实残差重建和细库提交。'
        '细库提交时间包含入库时当场生成的分数增量。固定五题各三轮、按请求配对重采样 2,000 次。',
        '- 缺失指标来自真实标签驱动的分层 LRU 模拟。回放测的是 CPU 算法成本，真实 GPU decode 和搬运等待尚待验证。',
        '', '## 规模', '',
        f"- 主事件 {panels[BASELINE.name]['events']:,}，配置 {summary['evidence']['variants']} 组。"
        f"剪枝与完整检索的实测配对检查 {summary['evidence']['full_pruning_event_checks']:,} 次。",
        '- 通用历史布局分配 64 维键，截短尾部保留槽位。选择 48 或 32 维时另持有对应的紧凑双键权重，'
        '分别为 9,830,400 和 6,553,600 字节。分数补偿为 25 层的 448 条记录增加 2,867,200 字节，'
        '另缓存 204,800 字节的 FP32 gamma 供逐 Token 入库投影使用。',
        '',
        '[逐层](by_layer.csv) · [逐题](by_request.csv) · [配对区间](contrasts.csv) · [实测时延](timing.csv) · '
        '[剪枝比例](pruning.csv) · [分数空间的预测差异](route_comparisons.csv)', ''))
    return '\n'.join(lines)


def write(root, rows, counts, pairs, pruning, timing, quantiles, evidence):
    metrics, by_layer, by_request, quality_pairs = quality(rows, counts)
    times, timing_pairs = latency(timing, quantiles)
    routes, pruning_rows = diagnostics(pairs, pruning)
    result = dict(quality=metrics, timing=times, contrasts=quality_pairs+timing_pairs, evidence=evidence)
    tables = dict(by_layer=by_layer, by_request=by_request, contrasts=result['contrasts'], timing=timing,
                  route_comparisons=routes, pruning=pruning_rows)
    for name, data in tables.items():
        table(root/(name+'.csv'), data)
    atomic_json(root/'summary.json', result)
    (root/'summary.md').write_text(render(result), encoding='utf-8')
    return (*(name+'.csv' for name in tables), 'summary.json', 'summary.md')
