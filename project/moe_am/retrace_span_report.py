"""Paired DeepSeek span-selection report. No Torch or model imports."""

from collections import defaultdict
import math
from pathlib import Path
import random
from statistics import fmean

from .common import atomic_json

BASE_ENDS = (3, 6, 9, 12, 15, 18, 22, 26)
SEED, DRAWS = 17, 2000
METRICS = {
    'decode_ms_per_token': 'Decode（ms/Token）',
    'tpot_ms': 'TPOT（ms）',
    'request_ms': '完整请求（ms/题）',
    'recall': 'Recall@6（%）',
    'exact': '完整 Top-6（%）',
    'decode_demand_copies': '按需复制（次/题）',
    'decode_prefetch_copies': '预取复制（次/题）',
}
COSTS = {
    'weight_wait_ms': '权重等待（ms/Token）',
    'wrong_during_demand_wait_ms': '误预取与按需等待重叠（ms/Token）',
    'useful_before_gate_ms': '正确预取在 Gate 前传输（ms/Token）',
    'wrong_prefetch_per_token': '误预取（次/Token）',
}


def _row(record, probe):
    n = record['decode_steps']
    if n < 0:
        raise ValueError('Negative decode length')
    row = {key: record.get(key) for key in METRICS}
    row['decode_ms_per_token'] = record['decode_ms'] / n if n else None
    if n < 2:
        row['recall'] = row['exact'] = None
    if not n:
        row['tpot_ms'] = None
    if probe:
        span = record['span']
        if span['steps'] != n:
            raise ValueError('Diagnostic length mismatch')
        data = span['totals']
        for key in COSTS:
            if key == 'wrong_prefetch_per_token':
                row[key] = data['wrong_prefetch'] / n if n else None
            else:
                row[key] = data[key[:-2] + 'us'] / (1000 * n) if n else None
    if any(v is not None and not math.isfinite(v) for v in row.values()):
        raise ValueError('Nonfinite measurement')
    return row


def _paired(left, right, keys, probe=False):
    """Aggregate differences within request, resampling whole requests within category."""
    rows = [(_row(a, probe), _row(b, probe)) for a, b in zip(left, right, strict=True)]
    strata = defaultdict(list)
    for i, r in enumerate(left):
        strata[r['category']].append(i)
    rng = random.Random(SEED)
    samples = [[rng.choice(group) for group in strata.values() for _ in group] for _ in range(DRAWS)]
    result = {}
    for k in keys:
        valid = {i: (a[k], b[k]) for i, (a, b) in enumerate(rows)
                 if a[k] is not None and b[k] is not None}
        if not valid:
            result[k] = dict(n=0)
            continue
        differences = {i: b - a for i, (a, b) in valid.items()}
        values = sorted(fmean(d) for sample in samples if (d := [differences[i] for i in sample if i in valid]))
        result[k] = dict(n=len(valid), reference=fmean(a for a, b in valid.values()),
                         comparison=fmean(b for a, b in valid.values()), delta=fmean(differences.values()),
                         ci95=[values[int(.025 * len(values))], values[math.ceil(.975 * len(values))-1]])
    return result


def _table(rows, labels, base, other):
    lines = [f'| 指标 | 配对题数 | {base} | {other} | 后者减前者 | 95% 区间 |',
             '|---|---:|---:|---:|---:|---:|']
    for key, label in labels.items():
        r = rows[key]
        if not r['n']:
            lines.append(f'| {label} | 0 | — | — | — | — |')
            continue
        lo, hi = r['ci95']
        lines.append(f"| {label} | {r['n']} | {r['reference']:.3f} | {r['comparison']:.3f} | "
                     f"{r['delta']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    return lines


def report(root, arms, fit):
    root = Path(root)
    reference = arms['formal/g8']
    if len(reference) != 80 or len({r['id'] for r in reference}) != 80:
        raise ValueError('Expected 80 distinct request IDs')
    for a in ('shadow/g1', 'shadow/g26', 'probe/g1', 'probe/g26',
              'formal/auto', 'probe/g8', 'probe/auto'):
        n = 32 if a.endswith(('/g1', '/g26')) else 80
        if len(arms[a]) != n or any(x[k] != y[k] for x, y in zip(reference, arms[a])
                                   for k in ('id', 'category', 'decode_steps')):
            raise ValueError(f'Unpaired requests or decode lengths in {a}')
    ends = tuple(fit['ends'])
    same = ends == BASE_ENDS
    out = dict(fit=fit, base_ends=BASE_ENDS, same_layout=same, seed=SEED, draws=DRAWS,
               calibration_ids=[r['id'] for r in reference[:32]], heldout_ids=[r['id'] for r in reference[32:]],
               formal={}, diagnostics={})
    lines = ['# DeepSeek-V2-Lite 按实测成本选择预测分组', '',
             f"WildChat 前 32 题校准，得到 {len(ends)} 组，组末物理层为 {'、'.join(map(str, ends))}。"
             "分组在后 48 题保持固定。优先查看这 48 题的正式 Decode。全部 80 题包含校准题，只用于描述同一请求流。",
             '', '## 正式计时', '',
             '按题配对，先用每题 Decode 总时间除以实际步数，再对题等权平均。计时和复制包括首步，复制只计 Decode。'
             '预测质量排除首步，无有效步时该题不计入对应指标。准确率差值以百分点计，耗时差值为负表示耗时下降。', '']
    if same:
        lines += ['校准选出了原八组的相同边界。两列的差值只能反映重复测量波动。', '']
    for name, start, label in [('heldout48', 32, '后 48 题'), ('all80', 0, '全部 80 题')]:
        paired = _paired(reference[start:], arms['formal/auto'][start:], METRICS)
        out['formal'][name] = paired
        lines += [f'### {label}', ''] + _table(paired, METRICS, '固定八组', '校准分组') + ['']
    shadow = _paired(arms['shadow/g1'], arms['shadow/g26'], ('decode_ms_per_token',))
    out['shadow_first32'] = shadow
    lines += ['## 前 32 题的分组成本估计', '',
              '关闭专家预取，保留预测和历史更新。比较一次检索覆盖全模型与逐层检索。', '']
    lines += _table(shadow, {'decode_ms_per_token': METRICS['decode_ms_per_token']}, '一组', '26 组')
    lines += ['', f"平均每增加一组，原始估计为 {fit['raw_overhead_ms']:+.5f} ms/Token，"
              f"选组采用 {fit['overhead_ms']:.5f} ms/Token。校准模型预计相对固定八组变化 "
              f"{fit['predicted_change_ms']:+.3f} ms/Token。该估计包含交接、检索、历史维护与并行调度的综合变化。"
              '不同位置的实际增量可能不同，最终以正式计时为准。', '',
              '## 独立搬运诊断', '',
              '正确与否按本步目标层真实 Top-6 判定。Gate 前只计正确预取已传输的时段，包含部分完成的复制。'
              '误预取与按需等待重叠是权重等待的一部分。各项不可相加或直接解释为可节省的时间。', '']
    for name, part, label, pairs in [
            ('first32', slice(0, 32), '前 32 题', [('g1', 'g26', '一组', '26 组'),
                                                 ('g8', 'auto', '固定八组', '校准分组')]),
            ('heldout48', slice(32, 80), '后 48 题', [('g8', 'auto', '固定八组', '校准分组')])]:
        diag = out['diagnostics'][name] = {}
        lines += [f'### {label}', '']
        for a, b, label_a, label_b in pairs:
            left, right = arms['probe/' + a][part], arms['probe/' + b][part]
            data = _paired(left, right, COSTS, probe=True)
            unknown = {arm: sum(r['span']['totals']['unknown_dependencies'] for r in rows)
                       for arm, rows in ((a, left), (b, right))}
            diag[b + '_vs_' + a] = dict(costs=data, unknown_dependencies=unknown)
            lines += _table(data, COSTS, label_a, label_b)
            lines += ['', f"无法归属复制的依赖共 {label_a} {unknown[a]} 笔、{label_b} {unknown[b]} 笔，未计入等待。", '']
    lines += ['按类别分层，在各类内配对重采样整题 2,000 次，种子 17。区间描述固定请求流下的题间变化。'
              '暖缓存与历史会跨题延续，区间不覆盖重排请求、跨轮机器波动或重新选组的影响。诊断探针可能改变时序，诊断数据不混入正式计时。']
    atomic_json(root / 'summary.json', out)
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out
