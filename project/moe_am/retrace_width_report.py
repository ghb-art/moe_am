"""Host-side summaries for the two-model, fixed-width WildChat sweep."""

from collections import Counter, defaultdict
import csv
from functools import lru_cache
import io
import math
from pathlib import Path
import random
from statistics import fmean

from .common import atomic_json


MODELS = {
    'deepseek': ('DeepSeek-V2-Lite', 1, 26, 6, 13),
    'qwen': ('Qwen3.6-35B-A3B', 0, 40, 8, 24),
}
SEED, DRAWS = 17, 2000
PRIMARY = 'decode_ms_per_token'
PAIRED = (PRIMARY, 'recall', 'exact', 'request_ms')
METRICS = PAIRED + ('prefill_ms', 'ttft_ms', 'tpot_ms', 'decode_demand_copies',
                    'decode_prefetch_copies', 'decode_total_copies',
                    'predictor_core_ms_per_token', 'predictor_ready_ms')


def _row(record):
    n = record['decode_steps']
    if not isinstance(n, int) or n < 0:
        raise ValueError('Invalid decode length')
    core = record.get('predictor_core_ms')
    result = {k: record[k] for k in ('prefill_ms', 'ttft_ms', 'request_ms',
                                      'decode_demand_copies', 'decode_prefetch_copies')}
    result.update(
        decode_ms_per_token=record['decode_ms'] / n if n else None,
        tpot_ms=record['tpot_ms'] if n else None,
        recall=record['recall'] if n > 1 else None,
        exact=record['exact'] if n > 1 else None,
        decode_total_copies=record['decode_demand_copies'] + record['decode_prefetch_copies'],
        predictor_core_ms_per_token=core / n if n and core is not None else None,
        predictor_ready_ms=record.get('predictor_ready_ms') if n else None)
    for key, value in result.items():
        if value is None:
            if key.startswith('predictor_') or (key in ('recall', 'exact') and n < 2) or (
                    key in (PRIMARY, 'tpot_ms') and not n):
                continue
            raise ValueError(f'Missing {key} for {record["id"]}')
        if not math.isfinite(value) or value < 0 or (key in ('recall', 'exact') and value > 100):
            raise ValueError(f'Invalid {key} for {record["id"]}')
    return result


@lru_cache(maxsize=2)
def _samples(categories):
    strata = defaultdict(list)
    for i, category in enumerate(categories):
        strata[category].append(i)
    rng = random.Random(SEED)
    return [tuple(rng.choice(group) for group in strata.values() for _ in group)
            for _ in range(DRAWS)]


@lru_cache(maxsize=256)
def _bootstrap(categories, differences):
    # Keep one draw of whole requests across all metrics and widths. Short
    # trajectories have no D1+ score and must not contribute a zero.
    valid = [d for d in differences if d is not None]
    if not valid:
        return dict(n=0, delta=None, ci95=None)
    samples = _samples(categories)
    if len(valid) == len(differences):
        means = sorted(sum(map(differences.__getitem__, draw)) / len(draw) for draw in samples)
    else:
        means = sorted(fmean(values) for draw in samples
                       if (values := [differences[i] for i in draw if differences[i] is not None]))
    return dict(n=len(valid), delta=fmean(valid),
                ci95=[means[int(.025 * len(means))], means[math.ceil(.975 * len(means)) - 1]])


def _summarize(width, start, layers, records, rows):
    ends = list(range(start + width - 1, start + layers - 1, width)) + [start + layers - 1]
    arm = dict(width=width, groups=len(ends), last_width=layers - width * (len(ends) - 1),
               ends=ends, requests=len(records), decode_steps=sum(r['decode_steps'] for r in records),
               forecast_events=sum(r['forecast_events'] for r in records),
               scored_events=sum(max(0, r['decode_steps'] - 1) for r in records) * layers,
               valid_requests={}, paired_vs={})
    for key in METRICS:
        values = [r[key] for r in rows if r[key] is not None]
        arm['valid_requests'][key] = len(values)
        arm[key] = fmean(values) if values else None
    return arm


def _model(family, widths, results, categories):
    name, start, layers, k, budget = MODELS[family]
    if len(set(widths)) != len(widths) or any(not 1 <= h <= layers for h in widths):
        raise ValueError(f'Invalid group widths for {family}')
    arms, rows = {}, {}
    lengths = None
    for h in widths:
        if (family, h) not in results:
            continue
        records = results[family, h]
        steps = [r['decode_steps'] for r in records]
        if lengths is not None and steps != lengths:
            raise ValueError(f'Unpaired decode lengths for {family} H={h}')
        lengths = steps
        rows[h] = [_row(r) for r in records]
        if any(r['forecast_events'] != r['decode_steps'] * layers for r in records):
            raise ValueError(f'Missing layer forecasts for {family} H={h}')
        arms[str(h)] = _summarize(h, start, layers, records, rows[h])
    for h, current in rows.items():
        for base in (1, 3):
            if base not in rows or base == h:
                continue
            metrics = arms[str(h)]['paired_vs'][str(base)] = {}
            for key in PAIRED:
                differences = tuple(b[key] - a[key] if a[key] is not None and b[key] is not None
                                    else None for a, b in zip(rows[base], current, strict=True))
                metrics[key] = _bootstrap(categories, differences)
    valid = [a for a in arms.values() if a[PRIMARY] is not None]
    fastest = min(valid, key=lambda a: a[PRIMARY])['width'] if valid else None
    return dict(name=name, first_layer=start, layers=layers, k=k, budget_gb=budget, arms=arms,
                pending=[h for h in widths if h not in rows], lowest_observed_decode_width=fastest)


def _csv(models):
    stream = io.StringIO(newline='')
    fields = ['family', 'k', 'width', 'groups', 'last_width', 'ends', 'requests', 'decode_steps',
              'forecast_events', 'scored_events', *METRICS]
    fields.extend('n_' + key for key in METRICS)
    fields.extend(f'{key}_vs_h{base}_{item}' for base in (1, 3) for key in PAIRED
                  for item in ('n', 'delta', 'lo95', 'hi95'))
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    for family, model in models.items():
        for arm in model['arms'].values():
            row = dict(arm, family=family, k=model['k'], ends=' '.join(map(str, arm['ends'])))
            row.update({'n_' + key: n for key, n in arm['valid_requests'].items()})
            for base, paired in arm['paired_vs'].items():
                for key, metric in paired.items():
                    prefix = f'{key}_vs_h{base}_'
                    row[prefix + 'n'], row[prefix + 'delta'] = metric['n'], metric['delta']
                    row[prefix + 'lo95'], row[prefix + 'hi95'] = metric['ci95'] or (None, None)
            writer.writerow(row)
    return stream.getvalue()


def _fmt(x):
    return '—' if x is None else f'{x:.3f}'


def _interval(metric):
    if not metric['n']:
        return '—'
    low, high = metric['ci95']
    return f"{metric['delta']:+.3f} [{low:+.3f}, {high:+.3f}]"


def _section(model):
    k, start, arms = model['k'], model['first_layer'], model['arms']
    lines = [f"## {model['name']} · {model['budget_gb']} GB", '',
             f"计入物理层 {start}–{start + model['layers'] - 1}。"
             + ('首组从当前词嵌入预测。历史修正量在第 0 层使用历史注意力输出的投影，后续层使用目标门控空间的投影差。'
                if start == 0 else '物理第 0 层为稠密层，不计入分组。'), '']
    if model['pending']:
        lines += ['待完成的每组层数为 ' + '、'.join(map(str, model['pending'])) + '。', '']
    if not arms:
        return lines
    first = next(iter(arms.values()))
    fast = model['lowest_observed_decode_width']
    if fast is not None:
        a = arms[str(fast)]
        lines += [f"已测配置中，H={fast} 的平均 Decode 最低，为 {a[PRIMARY]:.3f} ms/Token，"
                  f"Recall@{k} 为 {_fmt(a['recall'])}%。", '']
    lines += [f"共 {first['decode_steps']:,} 个解码步，{first['valid_requests'][PRIMARY]} 题可计算 Decode。"
              f"排除首步后，{first['valid_requests']['recall']} 题共 {first['scored_events']:,} 个预测事件参与准确率统计。",
              '', f'| H | 组数 | 末组层数 | Decode ms/Token ↓ | Recall@{k} % | 完整 Top-{k} % | 完整请求 ms/题 | 按需复制/题 | 预取复制/题 |',
              '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in arms.values():
        fields = (PRIMARY, 'recall', 'exact', 'request_ms', 'decode_demand_copies', 'decode_prefetch_copies')
        lines.append(f"| {a['width']} | {a['groups']} | {a['last_width']} | "
                     + ' | '.join(_fmt(a[key]) for key in fields) + ' |')
    for base in ('1', '3'):
        if base not in arms or len(arms) < 2:
            continue
        lines += ['', f'### 相对 H={base} 的配对差值及 95% 区间', '',
                  '| H | Decode ms/Token | Recall 百分点 | 完整命中率百分点 | 完整请求 ms/题 |',
                  '|---:|---:|---:|---:|---:|']
        for h, a in arms.items():
            if h != base:
                diff = a['paired_vs'][base]
                lines.append(f"| {h} | " + ' | '.join(_interval(diff[key]) for key in PAIRED) + ' |')
    return lines + ['']


def report(root, results, widths):
    """Refresh the three report artifacts from accepted arms only, including partial sweeps."""
    root = Path(root)
    planned = {(family, h) for family in widths for h in widths[family]}
    if set(results) - planned:
        raise ValueError('Unexpected model or width')
    cohort = None
    for key, records in results.items():
        order = [(r['id'], r['category']) for r in records]
        if (len({i for i, _ in order}) != 80 or sorted(Counter(c for _, c in order).values()) != [10] * 8
                or cohort is not None and order != cohort):
            raise ValueError(f'Expected same 80 ordered requests, ten per category, in {key}')
        cohort = order
    categories = tuple(c for _, c in (cohort or []))
    models = {family: _model(family, sequence, results, categories) for family, sequence in widths.items()}
    out = dict(complete=len(results) == len(planned), completed_arms=len(results), total_arms=len(planned),
               seed=SEED, draws=DRAWS, primary=PRIMARY, models=models)
    lines = ['# ReTrace 每组层数与解码耗时', '',
             f'已完成 {len(results)}/{len(planned)} 个配置。每个配置按相同顺序运行 WildChat 80 题一轮，八类各 10 题。',
             '', 'H 表示每个连续预测组的层数，末组取剩余层。每组检索一次，H=1 为逐层预测。'
             '各模型按原生 Top-K 提供候选，按物理层固定预取准入规则和缓存设置。实际提交的复制数取决于调度和驻留状态。',
             '', '主指标为完整 Decode 耗时。每题先用 Decode 总耗时除以实际步数，再对有效题等权平均。'
             '耗时与复制计入首步，准确率从第二步开始按题等权。复制仅计 Decode，完整请求包含尾部排空。无解码步的题仍计入完整请求。', '']
    for model in models.values():
        lines += _section(model)
    lines += ['## 解读范围', '',
              '配对差值为当前 H 减对照 H，耗时为负表示更快。各类别内配对重采样整题 2,000 次，种子 17。'
              '区间仅描述固定顺序下的题间差异，未覆盖跨题缓存相关性、重复测量波动或多配置择优偏差。'
              '每个模型只跑一轮，最低均值仅用于筛选，不自动更改默认配置，也不用于跨模型比较速度。',
              '', 'summary.csv 和 summary.json 另列各组末层、有效题数、Prefill、TTFT 和 TPOT。'
              '预测核心耗时按每题总量除以解码步数，ID 就绪时延使用每题组均值，两者再对题等权。未采集的字段留空。']
    root.mkdir(parents=True, exist_ok=True)
    for name, content in [('summary.csv', _csv(models)), ('report.md', '\n'.join(lines) + '\n')]:
        tmp = root / (name + '.tmp')
        tmp.write_text(content, encoding='utf-8')
        tmp.replace(root / name)
    atomic_json(root / 'summary.json', out)
    return out
