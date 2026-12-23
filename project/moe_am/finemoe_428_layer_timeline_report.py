"""Reconcile each layer's model-stream time and the physical copy dependencies."""

from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from .common import atomic_json, read_json, sha_file
from .finemoe_428_trace import DENSE_NODES, MOE_NODES, NODES, TOL_US


SECTIONS = (
    ('attention', '层入口至 Attention 输出', 2, 3),
    ('dense_ffn', '第 0 层 Attention 后至 FFN 输出', 3, 10),
    ('attention_to_gate', 'Attention 输出至 Gate 入口', 3, 4),
    ('gate', '原生 Gate 入口至出口', 4, 5),
    ('gate_to_ids', 'Gate 出口至 CPU 拿到真实 ID', 5, 6),
    ('ids_to_dispatch', 'CPU 取得 ID 后至原生派发入口', 6, 7),
    ('first_copies', '派发入口至首批槽准备和复制提交', 7, 8),
    ('dispatch_no_wait', '共享及路由执行区间扣除可见权重等待', 8, 9),
    ('dispatch_to_ffn', '原生派发完成至 FFN 输出', 9, 10),
    ('ffn_to_exit', 'FFN 输出至层结束', 10, 11),
)
EXTRAS = (('weight_wait', '可见权重等待'), ('token_before_l0', 'Token 入口至第 0 层入口'),
          ('layer_gaps', '层与层之间'), ('token_after_layers', '第 26 层结束至模型返回'),
          ('token_between', '相邻 Token 之间'))


def overlap(windows, ends, start, end, before):
    total = 0.0
    for i in range(bisect_right(ends, start), len(windows)):
        lo, hi = windows[i]
        if lo >= end or hi > before + TOL_US:
            break
        total += max(0.0, min(end, hi) - max(start, lo))
    return total


def summarize_request(path, row):
    if sha_file(path) != row['trace_sha256']:
        raise ValueError(f'Timeline checksum changed at {path}')
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        trace = json.load(handle)
    steps = row['decode_steps']
    if steps != trace['steps'] or steps != len(trace['tokens']) or steps != len(trace['layers']):
        raise ValueError('Trace length differs from generated decode')
    if not steps:
        return None
    layers = [Counter() for _ in range(27)]
    nodes = [Counter() for _ in range(27)]
    totals = Counter()
    copies = trace['copies']
    counts = Counter(int(r[3]) for r in copies)
    if counts[0] != row['decode_demand_copies'] or counts[1] != row['decode_prefetch_copies']:
        raise ValueError('Copy ledger differs from the expert copy counters')
    prefetch = [(lo, hi) for _, _, _, spec, lo, hi in copies if spec]
    copy_ends = [hi for _, hi in prefetch]
    if any(hi + TOL_US < lo for _, _, _, _, lo, hi in copies) or copy_ends != sorted(copy_ends):
        raise ValueError('Copy events are out of order on the transfer stream')
    waits = defaultdict(list)
    for step, layer, expert, cid, begin, end in trace['waits']:
        waits[int(step), int(layer)].append((int(expert), int(cid), begin, end))
    previous = None
    for step, (token, packet) in enumerate(zip(trace['tokens'], trace['layers'], strict=True)):
        root, finish = token
        if previous is not None:
            totals['token_between'] += root[0] - previous
        previous = finish[0]
        prior = root[0]
        for layer, stamps in enumerate(packet):
            positions = dict(zip(MOE_NODES if layer else DENSE_NODES, stamps, strict=True))
            start, end = positions[2][0], positions[11][0]
            key = 'layer_gaps' if layer else 'token_before_l0'
            totals[key] += start - prior
            prior = end
            stats = layers[layer]
            stats['gpu_total'] += end - start
            stats['cpu_total'] += positions[11][1] - positions[2][1]
            for idx, (gpu, cpu) in positions.items():
                nodes[layer][f'{NODES[idx]}_gpu'] += gpu - root[0]
                nodes[layer][f'{NODES[idx]}_cpu'] += cpu - root[1]
            exposed = 0.0
            for expert, index, lo, hi in waits.pop((step, layer), []):
                stats['dependency_count'] += 1
                if index < 0:
                    stats['unknown_dependencies'] += 1
                    continue
                transfer = copies[index]
                if (transfer[1], transfer[2]) != (layer, expert) or transfer[5] > hi + TOL_US:
                    raise ValueError('A wait does not bind an exact destination copy')
                left = max(lo, positions[8][0])
                right = min(hi, transfer[5], positions[9][0])
                exposed += max(0.0, right - left)
                if right > left and not transfer[3]:
                    stats['prefetch_during_demand_wait'] += overlap(prefetch, copy_ends, left, right, transfer[4])
            stats['weight_wait'] += exposed
            for field, _, lo, hi in SECTIONS:
                if lo in positions and hi in positions and (field != 'dense_ffn' or layer == 0):
                    stats[field] += positions[hi][0] - positions[lo][0]
                    if field == 'dispatch_no_wait':
                        stats[field] -= exposed
                    stats[f'cpu_{field}'] += positions[hi][1] - positions[lo][1]
        totals['token_after_layers'] += finish[0] - prior
    if waits:
        raise ValueError('Unmatched model-stream wait')
    for stats in layers:
        for field, _, _, _ in SECTIONS:
            totals[field] += stats[field]
        for field in ('weight_wait', 'unknown_dependencies', 'dependency_count', 'prefetch_during_demand_wait'):
            totals[field] += stats[field]
    whole = trace['tokens'][-1][1][0] - trace['tokens'][0][0][0]
    partition = sum(totals[k] for k, *_ in (*SECTIONS, *EXTRAS))
    if abs(whole - partition) > TOL_US:
        raise ValueError('Model-stream times do not reconcile to the same Token boundaries')
    totals['gpu_token_range'] = whole
    totals['h2d_stream'] = sum(hi - lo for _, _, _, _, lo, hi in copies)
    totals['prefetch_h2d_stream'] = sum(hi - lo for lo, hi in prefetch)
    totals['decode_wall'] = row['decode_ms'] * 1000
    return totals, layers, nodes, steps


def summarize(root, arms, reader=None, note=None):
    first = next(iter(arms.values()))
    if reader is None:
        reader = first.rebind(first.base.tables.accepted, BASE=SimpleNamespace(ROOT=root))
    names = tuple(arms)
    settings, measured, layer_rows, node_rows, traces = {}, {}, [], [], {}
    for arm, experiment in arms.items():
        cfg = read_json(root / arm / 'config.json')
        expected = experiment.base.baseline.load_cohort(cfg)
        rows, proof, end = reader(arm, expected)
        if end['settings']['capacity'] != 428 or end['settings']['layer_slots'] != cfg['layer_slots']:
            raise ValueError('The diagnostic used a different expert cache capacity')
        settings[arm] = dict(uninstrumented=read_json(Path(cfg['uninstrumented_reference']))['measured'],
                             peak=proof['peak_sample_bytes'], decode_steps=sum(r['decode_steps'] for r in rows))
        folder = Path(proof['attempt']) / 'formal'
        data = [summarize_request(folder / f'{i:04d}.trace.json.gz', row) for i, row in enumerate(rows)]
        traces[arm] = [r for r in data if r is not None]
        if len(traces[arm]) != 80 or not all(row['fine_reference_verified'] for row in rows):
            raise ValueError('The paired diagnostic requires all 80 verified requests')
        keys = {*[k for k, *_ in (*SECTIONS, *EXTRAS)], 'gpu_token_range', 'h2d_stream', 'prefetch_h2d_stream',
                'decode_wall', 'unknown_dependencies', 'dependency_count', 'prefetch_during_demand_wait'}
        measured[arm] = {k: fmean(t[k] / steps for t, _, _, steps in traces[arm]) for k in sorted(keys)}
    demand, predicted = (measured[arm] for arm in names)

    def paired_values(values, scale=1000):
        a, b = values
        return dict(lru=a/scale, prefetch=b/scale, prefetch_minus_lru=(b-a)/scale)

    def means(layer, key, part):
        return [fmean(data[part][layer][key] / data[-1] for data in traces[arm]) for arm in names]

    for layer in range(27):
        phases = ('gpu_total', 'cpu_total', 'weight_wait', 'prefetch_during_demand_wait',
                  *(s[0] for s in SECTIONS))
        for field in phases:
            layer_rows.append(dict(layer=layer, phase=field, **paired_values(means(layer, field, 1))))
        for node in (MOE_NODES if layer else DENSE_NODES):
            for clock in ('gpu', 'cpu'):
                vals = means(layer, f'{NODES[node]}_{clock}', 2)
                node_rows.append(dict(layer=layer, node=NODES[node], clock=clock, **paired_values(vals)))
    sections = dict((name, paired_values((demand[name], predicted[name]))) for name in demand)
    for key in ('dependency_count', 'unknown_dependencies'):
        sections[key] = paired_values((demand[key], predicted[key]), 1)
    folder = root / 'report'
    folder.mkdir(exist_ok=True)
    first.base.tables.csv_table(folder / 'by_layer.csv', layer_rows)
    first.base.tables.csv_table(folder / 'nodes_by_layer.csv', node_rows)
    first.base.tables.csv_table(folder / 'by_stage.csv', [dict(stage=k, **v) for k, v in sections.items()])
    atomic_json(folder / 'metrics.json', dict(arms=settings, stages=sections, requests_per_arm=80))
    md = ['# 428 槽 FineMoE 逐层节点对照', '',
          '两组各重新运行同序 WildChat 80 题。生成、真实路由、缓存容量和上一次各自的正式结果逐题核对。'
          '两组使用相同探针。CPU 标记衡量调用与提交进度，GPU 标记衡量模型流经过各节点的时间。', '',
          '| 每 Token 的 GPU 模型流区间 | 按需 LRU ms | 概率预取 ms | 预取减 LRU ms |',
          '|---|---:|---:|---:|']
    for key, label, *_ in (*SECTIONS, *EXTRAS, ('gpu_token_range', 'GPU 首尾模型流'), ('decode_wall', '诊断实跑 decode 墙钟')):
        x = sections[key]
        md.append(f"| {label} | {x['lru']:.3f} | {x['prefetch']:.3f} | {x['prefetch_minus_lru']:+.3f} |")
    md += ['', '| 物理层 | 按需层耗时 ms | 预取层耗时 ms | 差值 ms | 两组累计到层尾差值 ms |',
           '|---:|---:|---:|---:|---:|']
    for layer in range(27):
        x = next(r for r in layer_rows if r['layer'] == layer and r['phase'] == 'gpu_total')
        y = next(r for r in node_rows if r['layer'] == layer and r['node'] == 'exit' and r['clock'] == 'gpu')
        md.append(f"| {layer} | {x['lru']:.3f} | {x['prefetch']:.3f} | {x['prefetch_minus_lru']:+.3f} | "
                  f"{y['prefetch_minus_lru']:+.3f} |")
    x = sections['prefetch_during_demand_wait']
    md += ['', f"预取组每 Token 有 {x['prefetch']:.3f} ms 的可见按需权重等待与排在前面的专家预取传输重叠。"
           '这个重叠区间表明共享传输流的排队位置，移除这笔预取后的时延变化还取决于后续缓存和执行。',
           '可见权重等待由模型流等待前标记至对应物理复制完成计量。扣除等待的派发区间仍包含共享分支、'
           '专家计算、事件处理和主线程提交空档。首尾模型流包括层间及 Token 间隙，复制流时间独立统计。',
           '本轮探针可能改变线程交错和就绪情况。无探针墙钟沿用此前 57.819 与 60.902 ms/Token。',
           '[逐层时间分项](by_layer.csv) · [逐层节点时间](nodes_by_layer.csv) · [合计分项](by_stage.csv)', '']
    if note:
        md.extend([note, ''])
    (folder / 'summary.md').write_text('\n'.join(md), encoding='utf-8')
    return {str(p.relative_to(root)): sha_file(p) for p in folder.iterdir()}
