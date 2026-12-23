"""Paired DeepSeek width checks, separate from each run's own report."""

from collections import Counter
import csv
import io
from pathlib import Path
from statistics import fmean

from .retrace_width_report import DRAWS, PRIMARY, SEED, _bootstrap, _fmt, _interval, _row


_IDENTITY = ('index', 'id', 'category', 'source_input_sha256', 'model_input_sha256',
             'prompt_routes_sha256', 'native_sha256', 'generated_ids', 'stop_reason',
             'decode_steps', 'forecast_events')
_METRICS = (PRIMARY, 'recall', 'predictor_core_ms_per_token',
            'decode_prefetch_copies', 'decode_demand_copies')


def _delta(categories, old, new):
    return _bootstrap(categories, tuple(b - a if a is not None and b is not None else None
                                        for a, b in zip(old, new, strict=True)))


def compare(root, original, repeated):
    """Write comparisons for accepted arms only. A partial sweep may omit widths."""
    if repeated.keys() - original.keys():
        raise ValueError('Missing first run for repeated width')
    columns = ['width', 'paired_requests', 'decode_delta_ms_per_token', 'lo95', 'hi95',
               'forecast_sha256_differences', 'recall_requests']
    columns += [f'{key}_{run}' for key in _METRICS for run in ('original', 'repeat')]
    lines = ['# DeepSeek-V2-Lite 每组层数复测', '',
             'H 表示每组层数。只列两轮都已完成的配置。各题先按实际步数计算 Decode，再对题等权。'
             f'差值取复测减首轮，按类别对整题做 {DRAWS:,} 次配对重采样，种子 {SEED}。'
             '95% 区间只描述题间差异，无法反映运行时段的波动。', '',
             '| H | 有效题 | 首轮 Decode | 复测 Decode | 变化及 95% 区间（ms/Token） | 预测摘要不同的题数 |',
             '|---:|---:|---:|---:|---:|---:|']
    metrics, decodes, warnings = [], {}, []
    cohort = None
    for h in sorted(repeated):
        old, new = original[h], repeated[h]
        if cohort is None:
            cohort = old
            categories = tuple(r['category'] for r in cohort)
            if len({r['id'] for r in cohort}) != 80 or sorted(Counter(categories).values()) != [10] * 8:
                raise ValueError('Expected 80 distinct WildChat requests, ten per category')
        changed = []
        for i, (ref, a, b) in enumerate(zip(cohort, old, new, strict=True)):
            for field in _IDENTITY:
                if not ref[field] == a[field] == b[field]:
                    raise ValueError(f'H={h}, request {i + 1}, inconsistent {field}')
            if a['forecast_sha256'] != b['forecast_sha256']:
                changed.append(str(i + 1))
        if changed:
            warnings.append(f"**H={h} 预测摘要不同**，题序从 1 起计，涉及第 {'、'.join(changed)} 题。")
        first, second = [[_row(r) for r in run] for run in (old, new)]
        decodes[h] = [[r[PRIMARY] for r in run] for run in (first, second)]
        diff = _delta(categories, *decodes[h])
        low, high = diff['ci95'] or (None, None)
        row = dict(width=h, paired_requests=diff['n'], decode_delta_ms_per_token=diff['delta'],
                   lo95=low, hi95=high, forecast_sha256_differences=len(changed),
                   recall_requests=sum(r['recall'] is not None for r in first))
        for key in _METRICS:
            for label, run in (('original', first), ('repeat', second)):
                values = [r[key] for r in run if r[key] is not None]
                row[f'{key}_{label}'] = fmean(values) if values else None
        metrics.append(row)
        lines.append(f"| {h} | {diff['n']} | {_fmt(row[PRIMARY + '_original'])} | "
                     f"{_fmt(row[PRIMARY + '_repeat'])} | {_interval(diff)} | {len(changed)} |")
    if metrics:
        lines += ['', '两轮请求顺序、输入、生成、停止原因及原生路由已逐题核对一致。', *warnings, '',
                  '下表依次为首轮与复测。Recall@6 排除首步。CPU 预测核心墙钟可与模型执行重叠，'
                  '复制次数只计 Decode。', '',
                  '| H | Recall@6（%） | CPU 预测（ms/Token） | 预取复制/题 | 按需复制/题 |',
                  '|---:|---:|---:|---:|---:|']
    for row in metrics:
        values = [f"{_fmt(row[k + '_original'])} / {_fmt(row[k + '_repeat'])}" for k in _METRICS[1:]]
        lines.append(f"| {row['width']} | " + ' | '.join(values) + ' |')
    for h in (6, 13):
        if h in decodes and 8 in decodes:
            gaps = [_interval(_delta(categories, base, arm)) for base, arm in zip(decodes[8], decodes[h])]
            lines += ['', f'H={h} 相对 H=8 的 Decode 差值及 95% 区间，首轮 {gaps[0]}，复测 {gaps[1]} ms/Token。']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(metrics)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, content in [('comparison.csv', stream.getvalue()), ('comparison.md', '\n'.join(lines) + '\n')]:
        tmp = root / (name + '.tmp')
        tmp.write_text(content, encoding='utf-8')
        tmp.replace(root / name)
    return metrics
