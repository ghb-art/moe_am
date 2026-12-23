"""Standalone host-side report for the DeepSeek WildChat group-width experiment."""

from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean


WIDTHS = tuple(range(1, 11))
N, LAYERS, BLOCK = 160, 26, 40
SEED, DRAWS = 17, 2000
PRIMARY = 'decode_ms_per_token'
PAIRED = (PRIMARY, 'recall', 'exact', 'predictor_core_ms_per_token', 'request_ms',
          'wrong_prefetch_per_token', 'weight_wait_ms_per_token')
METRICS = PAIRED + ('decode_demand_copies', 'decode_prefetch_copies', 'decode_total_copies',
                    'predictor_ready_ms', 'tpot_ms', 'ttft_ms', 'prefill_ms',
                    'wrong_prefetch_copies')
NATIVE = ('id', 'category', 'source_input_sha256', 'model_input_sha256', 'generated_ids',
          'stop_reason', 'native_sha256', 'prompt_routes_sha256', 'decode_steps')


def _row(r, i):
    """Convert request totals, excluding missing observations and respecting early EOS."""
    steps = r['decode_steps']
    if (type(steps) is not int or not 0 <= steps <= 64 or len(r['generated_ids']) != steps + 1
            or r.get('index', i) != i or r['forecast_events'] != steps * LAYERS
            or any(not r[key] for key in NATIVE if key not in ('category', 'decode_steps'))):
        raise ValueError(f'Invalid request identity, generation length or coverage at {i}')

    def number(key, optional=False):
        value = r.get(key)
        if value is None and optional:
            return None
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid {key} for request {i}')
        return value

    def per_token(key, optional=False):
        total = number(key, optional or not steps)
        return total / steps if steps and total is not None else None

    row = {k: number(k) for k in ('prefill_ms', 'ttft_ms', 'request_ms',
                                   'decode_demand_copies', 'decode_prefetch_copies')}
    total = row['decode_demand_copies'] + row['decode_prefetch_copies']
    if 'decode_total_copies' in r and not math.isclose(total, number('decode_total_copies')):
        raise ValueError(f'Decode copy accounting mismatch for request {i}')
    row.update(decode_ms_per_token=per_token('decode_ms'),
               tpot_ms=number('tpot_ms') if steps else None,
               recall=number('recall') if steps > 1 else None,
               exact=number('exact') if steps > 1 else None,
               predictor_core_ms_per_token=per_token('predictor_core_ms'),
               predictor_ready_ms=number('predictor_ready_ms') if steps else None,
               wrong_prefetch_copies=number('wrong_prefetch_copies', True),
               wrong_prefetch_per_token=per_token('wrong_prefetch_copies', True),
               weight_wait_ms_per_token=per_token('weight_wait_ms', True),
               decode_total_copies=total)
    if (steps and not row[PRIMARY]) or (steps > 1 and not 0 <= row['exact'] <= row['recall'] <= 100):
        raise ValueError(f'Invalid decode timing or prediction quality at {i}')
    return row


@lru_cache(maxsize=2)
def _draws(categories):
    groups = defaultdict(list)
    for i, c in enumerate(categories):
        groups[c].append(i)
    rng = Random(SEED)
    return [tuple(rng.choice(g) for g in groups.values() for _ in g) for _ in range(DRAWS)]


@lru_cache(maxsize=256)
def _interval(categories, diff):
    valid = [x for x in diff if x is not None]
    if not valid:
        return dict(n=0, delta=None, ci95=None)
    samples = _draws(categories)
    if len(valid) == len(diff):
        means = sorted(sum(map(diff.__getitem__, d)) / len(d) for d in samples)
    else:
        means = sorted(sum(v) / len(v) for d in samples
                       if (v := [diff[i] for i in d if diff[i] is not None]))
    return dict(n=len(valid), delta=fmean(valid), ci95=[
        means[int(.025 * len(means))], means[math.ceil(.975 * len(means)) - 1]])


def _stats(records, rows):
    steps = sum(r['decode_steps'] for r in records)
    stats = dict(requests=len(rows), decode_steps=steps, forecast_events=steps * LAYERS,
                 scored_events=sum(max(0, r['decode_steps'] - 1) for r in records) * LAYERS,
                 valid_requests={})
    for key in METRICS:
        values = [row[key] for row in rows if row[key] is not None]
        stats['valid_requests'][key] = len(values)
        stats[key] = fmean(values) if values else None
    stats['tokens_per_second'] = 1000 / stats[PRIMARY] if stats[PRIMARY] else None
    return stats


def _build(root, results):
    if any(type(h) is not int or h not in WIDTHS for h in results):
        raise ValueError('Expected integer H between 1 and 10')
    frozen = root / 'inputs' / 'stream.jsonl'
    cohort, file_sha = None, None
    if frozen.is_file():
        file_sha = hashlib.sha256(frozen.read_bytes()).hexdigest()
        with frozen.open(encoding='utf-8') as f:
            cohort = [(x['id'], x['category'], x['input_ids_sha256']) for x in map(json.loads, f)]
    base, rows, arms = None, {}, {}
    for h in sorted(results):
        records = results[h]
        order = [(r['id'], r['category'], r['source_input_sha256']) for r in records]
        if (len(order) != N or len({r[0] for r in order}) != N
                or sorted(Counter(r[1] for r in order).values()) != [20] * 8
                or (cohort is not None and order != cohort)):
            raise ValueError(f'Unexpected requests, hashes, order or category balance at H={h}')
        cohort = order
        if base is None:
            base = records
        for i, (a, b) in enumerate(zip(base, records, strict=True)):
            for key in NATIVE:
                if a[key] != b[key]:
                    raise ValueError(f'Unpaired {key} at H={h}, request {i}')
        rows[h] = cur = [_row(r, i) for i, r in enumerate(records)]
        ends = [*range(h, LAYERS, h), LAYERS]
        blocks = [dict(start=i + 1, end=i + BLOCK, **_stats(records[i:i+BLOCK], cur[i:i+BLOCK]))
                  for i in range(0, N, BLOCK)]
        arms[str(h)] = dict(width=h, groups=len(ends), last_width=LAYERS - h * (len(ends)-1),
                            ends=ends, blocks=blocks, paired_vs_h3={}, **_stats(records, cur))
    categories = tuple(r[1] for r in cohort or ())
    if 3 in rows:
        for h, cur in rows.items():
            if h == 3:
                continue
            for key in PAIRED:
                diff = tuple(a[key] - b[key] if a[key] is not None and b[key] is not None else None
                             for a, b in zip(cur, rows[3], strict=True))
                arms[str(h)]['paired_vs_h3'][key] = _interval(categories, diff)
    valid = [arm for arm in arms.values() if arm[PRIMARY] is not None]
    fastest = min(valid, key=lambda x: x[PRIMARY])['width'] if valid else None
    return dict(complete=len(arms) == len(WIDTHS), completed_arms=len(arms), total_arms=len(WIDTHS),
                pending=[h for h in WIDTHS if h not in results], primary=PRIMARY, arms=arms,
                lowest_observed_decode_width=fastest, seed=SEED, draws=DRAWS,
                input_sha256=file_sha, categories=dict(Counter(categories)),
                checked_between_arms=list(NATIVE), matched_requests_per_pair=N if len(arms)>1 else None)


def _csv(arms, blocks=False):
    buf = io.StringIO(newline='')
    fields = ['width', 'groups', 'last_width', 'ends']
    if blocks:
        fields += ['start', 'end']
    fields += ['requests', 'decode_steps', 'forecast_events', 'scored_events', 'tokens_per_second',
               *METRICS, *('n_' + k for k in METRICS)]
    if not blocks:
        fields += [f'{k}_vs_h3_{suffix}' for k in PAIRED for suffix in ('n','delta','lo95','hi95')]
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    for a in arms.values():
        for s in (a['blocks'] if blocks else [a]):
            r = {**a, **s, 'ends': ' '.join(map(str, a['ends']))}
            r.update({'n_' + k: v for k, v in s['valid_requests'].items()})
            for key, p in s.get('paired_vs_h3', {}).items():
                prefix = key + '_vs_h3_'
                r[prefix+'n'], r[prefix+'delta'] = p['n'], p['delta']
                r[prefix+'lo95'], r[prefix+'hi95'] = p['ci95'] or (None, None)
            writer.writerow(r)
    return buf.getvalue()


def _fmt(v):
    return '—' if v is None else f'{v:.3f}'


def _paired(p):
    if not p['n']:
        return '—'
    lo, hi = p['ci95']
    return f"{p['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _markdown(out):
    arms = out['arms']
    lines = ['# DeepSeek-V2-Lite 固定组长实验', '',
             f"已汇总 {len(arms)}/10 种组长。每种组长使用相同顺序的 WildChat 160 题，八类各 20 题。",
             'H 表示一次检索覆盖的连续 MoE 层数。从物理层 1 开始划分至 26 层，只有末组可短于 H。', '',
             '正式计时先按题对已完成的计时轮次取均值。若有等待时间和错误预取列，它们来自单独的诊断轮次，不计入正式时延。详见 runs.json。', '']
    if out['pending']:
        lines.extend(['尚未汇总的组长为 ' + '、'.join(map(str, out['pending'])) + '。', ''])
    if not arms:
        return '\n'.join(lines)
    a = next(iter(arms.values()))
    if len(arms) > 1:
        lines.extend(['已汇总组长的 160 题输入、生成序列、停止原因、解码步数以及 Prefill 和 Decode 原生路由逐题一致。', ''])
    lines += [f"每种组长共 {a['decode_steps']:,} 个解码步。解码耗时按每题 Decode 总时间除以实际解码步数，"
              f"再对 {a['valid_requests'][PRIMARY]} 道有效题等权平均。吞吐率为该均值的倒数并换算为秒。"
              f"预测质量排除首个解码步，覆盖 {a['valid_requests']['recall']} 题、{a['scored_events']:,} 个层步。", '',
              '| H | 组数 | 末组层数 | Decode ms/token ↓ | token/s ↑ | Recall@6 % | 完整 Top-6 % | 预测核心 ms/token | 完整请求 ms/题 |',
              '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in arms.values():
        keys = (PRIMARY, 'tokens_per_second', 'recall', 'exact', 'predictor_core_ms_per_token', 'request_ms')
        lines.append(f"| {a['width']} | {a['groups']} | {a['last_width']} | "
                     + ' | '.join(_fmt(a[k]) for k in keys) + ' |')
    lines += ['', '预测核心时间可与模型执行重叠。完整请求包含尾部排空。', '',
              '## 解码阶段的专家搬运', '',
              '| H | 按需复制/题 | 预取复制/题 | 总复制/题 | 误预取/token | 等权重 ms/token |',
              '|---:|---:|---:|---:|---:|---:|']
    for h, a in arms.items():
        keys = ('decode_demand_copies','decode_prefetch_copies','decode_total_copies',
                'wrong_prefetch_per_token','weight_wait_ms_per_token')
        lines.append(f'| {h} | ' + ' | '.join(_fmt(a[k]) for k in keys) + ' |')
    if '3' in arms and len(arms)>1:
        lines += ['', '## 相对 H=3 的配对差值及 95% 区间', '',
                  '差值取当前 H 减 H=3。耗时差值为负表示更快。各类别内按整题配对重采样 2,000 次，随机种子为 17。', '',
                  '| H | Decode ms/token | Recall 百分点 | 完整命中率百分点 | 预测核心 ms/token |',
                  '|---:|---:|---:|---:|---:|']
        for h, a in arms.items():
            p = a['paired_vs_h3']
            if p:
                lines.append(f'| {h} | ' + ' | '.join(_paired(p[k]) for k in PAIRED[:4]) + ' |')
    lines += ['', '## 按输入顺序每 40 题的平均 Decode 耗时（ms/token）', '',
              '| H | 第 1–40 题 | 第 41–80 题 | 第 81–120 题 | 第 121–160 题 |',
              '|---:|---:|---:|---:|---:|']
    for h, a in arms.items():
        lines.append(f'| {h} | ' + ' | '.join(_fmt(s[PRIMARY]) for s in a['blocks']) + ' |')
    lines += ['', '每 40 题的划分只用于观察同一请求流中的变化。区间反映固定输入顺序下的题间差异，'
              '未覆盖跨题缓存相关性、轮次和执行顺序引起的负载变化或多配置择优偏差。最低均值仅代表已观测结果。', '',
              '各项有效题数和额外计时指标见 summary.csv、summary.json 与 blocks.csv。横线表示暂无数据。', '']
    return '\n'.join(lines)


def report(root, results):
    """Publish validated snapshots of full arms. The controller owns round/probe merging."""
    root = Path(root)
    out = _build(root, results)
    files = {'summary.csv': _csv(out['arms']), 'blocks.csv': _csv(out['arms'], True),
             'report.md': _markdown(out),
             'summary.json': json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2) + '\n'}
    root.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        tmp = root / ('.' + name + '.tmp')
        tmp.write_text(content, encoding='utf-8')
        tmp.replace(root / name)
    return out
