"""Shared receipts and paired reporting for the fixed-budget model trials."""

from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import fmean

from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, digest, read_json, sha_file


METHODS = ('demand', 'ours', 'fate', 'dali')
ORDERS = (METHODS, METHODS[::-1])
LABELS = dict(demand='按需 LRU', ours='本方法', fate='Fate 核心', dali='DALI §4.2 核心')
FIELDS = ('request_ms', 'prefill_ms', 'decode_ms_per_token', 'tail_ms', 'decode_demand_copies',
          'decode_prefetch_copies', 'recall', 'exact', 'cpu_ready_ms', 'gpu_peak_reserved_bytes')
NATIVE_FIELDS = ('id', 'decode_steps', 'generated_ids', 'stop_reason', 'native_sha256')


def verify_native(observed, reference):
    if any(observed[field] != reference[field] for field in NATIVE_FIELDS):
        raise ValueError(f"Native request identity changed for {observed['id']}")


def forecast_quality(events, native, targets, width):
    """Keep absent predictions and separate cold-start and main statistics."""
    expected = [(step, target) for step in range(len(native)) for target in targets]
    if list(events) != expected:
        raise ValueError(f'Unexpected forecast event coverage ({len(events)} / {len(expected)})')
    if not expected:
        return dict(recall=None, exact=None, cold_recall=None, cold_exact=None, layers=[])
    by_layer = {}
    for (step, layer), ids in events.items():
        if len(ids) not in (0, width) or len(set(ids)) != len(ids):
            raise ValueError(f'Invalid forecast IDs for {step}/{layer}')
        totals = by_layer.setdefault((layer, step == 0), [0, 0, 0, 0])
        hits = len(set(ids).intersection(native[step][layer]))
        totals[0] += 1
        totals[1] += hits
        totals[2] += hits == width
        totals[3] += not ids
    def rates(cold):
        rows = [row for (_, first), row in by_layer.items() if first == cold]
        if not rows:
            return None, None
        return (100 * fmean(hits / (count * width) for count, hits, _, _ in rows),
                100 * fmean(exact / count for count, _, exact, _ in rows))
    recall, exact = rates(False)
    cold_recall, cold_exact = rates(True)
    return dict(recall=recall, exact=exact, cold_recall=cold_recall, cold_exact=cold_exact,
                layers=[dict(layer=layer, first=first, events=n, hits=h, exact=e, missing=m)
                        for (layer, first), (n, h, e, m) in sorted(by_layer.items())])


def interval(samples):
    if not samples:
        return None
    # Resample entire requests within each fixed category.
    groups = defaultdict(list)
    for category, difference in samples:
        groups[category].append(difference)
    rng = Random(17)
    distribution = sorted(fmean(value for group in groups.values()
                                for value in rng.choices(group, k=len(group))) for _ in range(2000))
    return [fmean(value for _, value in samples), distribution[49], distribution[1949]]


def report(root, config):
    proof = read_json(root/'measurement.json')
    checked_outputs(root, proof['files'])
    if proof['binding'] != digest(config) or proof['passed'] is not True:
        raise ValueError('Invalid formal measurement receipt')
    ids = config['ids']
    methods, orders = config['methods'], config['orders']
    rows, samples, layers = [], defaultdict(list), []
    for round_no, order in enumerate(orders):
        for method in order:
            for i, rid in enumerate(ids):
                result = read_json(root/'timing'/str(round_no)/method/f'{i:03d}.json')
                if result['id'] != rid:
                    raise ValueError('Request order differs in the formal results')
                row = dict(id=rid, category=result['category'], method=method, round=round_no + 1,
                           decode_steps=result['decode_steps'], **{k: result.get(k) for k in FIELDS})
                rows.append(row)
                samples[method, rid].append(row)
                layers.extend(dict(id=rid, method=method, round=round_no + 1, category=result['category'],
                                   **item) for item in result.get('layers', ()))
    if len(rows) != proof['requests']:
        raise ValueError('Formal request count differs from the measurement receipt')

    def mean(values):
        numbers = [value for value in values if value is not None]
        return fmean(numbers) if numbers else None

    categories = {row['id']: row['category'] for row in rows}
    averaged = {(method, rid): {key: mean(sample[key] for sample in samples[method, rid]) for key in FIELDS}
                for method in methods for rid in ids}
    totals = [dict(method=method, **{key: mean(averaged[method, rid][key] for rid in ids) for key in FIELDS})
              for method in methods]
    effects = {}
    for control in methods:
        if control != 'ours':
            effects[control] = {field: interval([
                (categories[rid], averaged['ours', rid][field] - averaged[control, rid][field])
                for rid in ids if averaged['ours', rid][field] is not None and averaged[control, rid][field] is not None])
                for field in FIELDS}
    out = root/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'by_request.csv', rows)
    write_csv(out/'by_layer.csv', layers)
    write_csv(out/'summary.csv', totals)
    atomic_json(out/'summary.json', dict(results=totals, ours_minus=effects, request_count=len(ids),
                                        rounds=len(orders), gpu_peak_sample_bytes=proof['peak_sample_bytes']))

    def formatted(value):
        return '—' if value is None else f'{value:.3f}'

    table_fields = ('recall', 'exact', 'request_ms', 'decode_ms_per_token',
                    'decode_demand_copies', 'decode_prefetch_copies', 'cpu_ready_ms')
    lines = [f"# {config['model']} 专家预取对照", '',
             f"使用 {len(ids)} 个固定请求，每组 {len(orders)} 轮。各组输入、缓存容量和真实路由相同。显存采样峰值为 {proof['peak_sample_bytes']:,} 字节。", '',
             f"| 方法 | Recall@{config['top_k']}（%） | 完整命中率（%） | 请求 ms | Decode ms/Token | 按需复制/题 | 预取复制/题 | 入队至预测 ID ms |",
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in totals:
        cells = [LABELS[row['method']], *(formatted(row[key]) for key in table_fields)]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', '准确率主统计排除首个 decode Token。Fate、DALI 同用本机缓存和执行引擎，采用 BF16 预测核心适配。',
                  '完整请求含分词、生成、CPU 文本交付及预测和传输排空。差值区间按请求配对重采样 2,000 次。', ''])
    for control, values in effects.items():
        for key, label in (('request_ms', '请求 ms'), ('decode_ms_per_token', 'Decode ms/Token')):
            point, low, high = values[key]
            lines.append(f'- 本方法相对 {LABELS[control]} 的{label}差值为 {point:+.3f}，95% 区间 [{low:+.3f}, {high:+.3f}]。')
    lines.extend(['', *config.get('report_notes', ()), ''])
    (out/'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return {str(path.relative_to(root)): sha_file(path) for path in sorted(out.iterdir())}
