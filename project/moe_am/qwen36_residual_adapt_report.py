"""Compare the Qwen adaptation with the accepted WildChat timing and accuracy results."""

import csv
from random import Random
from statistics import fmean
from types import SimpleNamespace

from . import qwen36_residual_adapt as pilot, qwen36_wildchat_report as baseline
from .common import atomic_json, read_json
from .deepseek_grouped_13g import rebind
from .grouped_budget_compare import interval


ACCURACY = pilot.ROOT.parent/'deepseek_qwen_wildchat_predictor_accuracy_v1'/'by_request.csv'
load_adapted = rebind(baseline.load, base=SimpleNamespace(ROOT=pilot.ROOT))


def timing(rows, proof):
    steps = sum(row['decode_steps'] for row in rows)
    return dict(decode_ms_token=sum(row['decode_ms'] for row in rows)/steps,
                request_ms=fmean(row['request_ms'] for row in rows),
                ttft_ms=fmean(row['ttft_ms'] for row in rows),
                cpu_id_ready_ms=fmean(row['cpu_ready_ms'] for row in rows if row['cpu_ready_ms'] is not None),
                demand_per_request=fmean(row['decode_demand_copies'] for row in rows),
                prefetch_per_request=fmean(row['decode_prefetch_copies'] for row in rows),
                peak_sample_bytes=proof['peak_sample_bytes'])


def comparison(rows, reference):
    usable = [(a, b) for a, b in zip(rows, reference, strict=True)
              if a['recall'] is not None and b['recall'] is not None]
    if len(usable) != sum(row['decode_steps'] > 1 for row in rows):
        raise ValueError('Qwen accuracy comparisons must use the same eligible requests')
    pairs = {metric: interval([(a['category'], a[metric] - b[metric]) for a, b in usable])
             for metric in ('recall', 'exact')}
    return dict(requests=len(usable), paired=pairs,
                values={metric: fmean(b[metric] for _, b in usable) for metric in ('recall', 'exact')})


def accuracy_reference(ids):
    methods = ('fate', 'dali')
    with ACCURACY.open(newline='', encoding='utf-8') as stream:
        data = {(row['method'], row['id']): {
            metric: float(row[metric]) if row[metric] else None for metric in ('recall', 'exact')
        } for row in csv.DictReader(stream) if row['model'] == 'qwen' and row['method'] in methods}
    empty = dict(recall=None, exact=None)
    return {method: [data.get((method, rid), empty) for rid in ids] for method in methods}


def layer_rows(rows, name, sources):
    layers = []
    for layer, source in sources.items():
        for first in (True, False):
            events = [item for row in rows for item in row['layers']
                      if item['layer'] == layer and item['first'] == first]
            layers.append(dict(method=name, target=layer, source=source, lead=layer-source,
                               first=first, requests=len(events),
                               events=sum(item['events'] for item in events),
                               missing=sum(item['missing'] for item in events),
                               recall=100*fmean(item['hits']/(item['events']*8) for item in events),
                               exact=100*fmean(item['exact']/item['events'] for item in events)))
    return layers


def csv_save(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def by_original_lead(old_layers, new_layers):
    new = {row['target']: row['recall'] for row in new_layers if not row['first']}
    result = []
    for lead in sorted({row['lead'] for row in old_layers}):
        same = [row for row in old_layers if row['lead'] == lead and not row['first']]
        result.append(dict(lead=lead, layers=len(same), original=fmean(row['recall'] for row in same),
                           adapted=fmean(new[row['target']] for row in same)))
    return result


def report():
    pilot.budget(2 << 20)
    ids = [row['id'] for row in baseline.base.requests()]
    original, original_setup, original_proof = baseline.load('ours', ids)
    adapted, setup, proof = load_adapted('adapted', ids)
    for a, b in zip(adapted, original, strict=True):
        for key in ('id', 'category', 'input_ids', 'generated_ids', 'stop_reason', 'decode_steps', 'native_sha256'):
            if a[key] != b[key]:
                raise ValueError(f"Qwen adaptation differs for {a['id']} in {key}")
    for key in ('engine', 'engine_policy', 'slots', 'slot_bytes', 'pinned_staging_bytes', 'prediction_history_tokens'):
        if setup[key] != original_setup[key]:
            raise ValueError(f'The Qwen runtime or expert capacity changed in {key}')
    cfg = read_json(pilot.ROOT/'adapted/config.json')
    pilot_result = read_json(pilot.ROOT/'pilot.json')
    old_stats, new_stats = timing(original, original_proof), timing(adapted, proof)
    reference = accuracy_reference(ids)
    pairs = {name: comparison(adapted, rows) for name, rows in {'original': original, **reference}.items()}
    selected = {key: fmean(row[key] for row in adapted if row[key] is not None) for key in ('recall', 'exact')}
    rng = Random(17)
    picks = [[rng.randrange(len(adapted)) for _ in ids] for _ in range(2000)]

    def difference(indices):
        return sum(adapted[i]['decode_ms'] - original[i]['decode_ms'] for i in indices)/sum(
            adapted[i]['decode_steps'] for i in indices)

    timing_diff = dict(delta=difference(range(len(adapted))), ci95=baseline.interval(picks, difference))
    layers = layer_rows(original, 'original', pilot.geometry(pilot.DESIGNS[pilot.WIDE])['SOURCES_BY_LAYER'])
    new_layers = layer_rows(adapted, 'adapted', pilot.geometry(pilot.DESIGNS[cfg['design']])['SOURCES_BY_LAYER'])
    by_lead = by_original_lead(layers, new_layers)
    dest = pilot.ROOT/'report'
    dest.mkdir(exist_ok=True)
    csv_save(dest/'by_layer.csv', layers + new_layers)
    csv_save(dest/'by_request.csv', [dict(id=a['id'], category=a['category'], decode_steps=a['decode_steps'],
                old_recall=b['recall'], new_recall=a['recall'], fate_recall=reference['fate'][i]['recall'],
                dali_recall=reference['dali'][i]['recall'], old_exact=b['exact'], new_exact=a['exact'],
                old_decode_ms=b['decode_ms'], new_decode_ms=a['decode_ms'],
                old_request_ms=b['request_ms'], new_request_ms=a['request_ms'],
                old_demand=b['decode_demand_copies'], new_demand=a['decode_demand_copies'],
                old_prefetch=b['decode_prefetch_copies'], new_prefetch=a['decode_prefetch_copies'])
        for i, (a, b) in enumerate(zip(adapted, original, strict=True))])
    atomic_json(dest/'metrics.json', dict(passed=True, generation_matches=len(ids), native_routes_match=len(ids),
        adapted_accuracy=selected, pairs=pairs, original_timing=old_stats, adapted_timing=new_stats,
        paired_timing=timing_diff, groups=cfg['groups'], scale=cfg['scale'], slots=setup['slots'],
        accuracy_by_original_lead=by_lead,
        bootstrap_seed=17, bootstrap_repetitions=2000,
        observed_decode_gain=timing_diff['ci95'][1] < 0))
    names = {'original': '原 Qwen 分组', 'fate': 'Fate', 'dali': 'DALI'}
    lines = ['# Qwen3.6 残差预测适配 · WildChat 80', '',
             f"从真实相邻层残差出发，每组最多预测 {max(map(len, cfg['groups']))} 层，"
             f"历史残差增量乘 {cfg['scale']:g}。仍用原 GSM8K 384 条代表和 LRU64 细库。"
             f"两轮均用同一 Qwen BF16 权重、{setup['slots']:,} 个专家槽和每层原有预取上限。",
             '', '## 独立选择', '',
             '| GSM8K 模式 | 残差缩放 | 组数 | Recall@8 | 完整 Top-8 |',
             '|---|---:|---:|---:|---:|']
    descriptions = {'four_layer': '原分组', 'two_layer': '两层一组', 'hybrid': '按块缩短', 'one_layer': '逐层'}
    for row in pilot_result['configurations']:
        lines.append(f"| {descriptions[row['design']]} | {row['scale']:g} | {row['groups']} | "
                     f"{row['recall']:.2f}% | {row['exact']:.2f}% |")
    gate = pilot_result['truth_gate']
    lines += ['', f"在真实目标残差上，gamma-only CPU Gate 得到 {gate['gamma_only_on_truth']:.2f}%"
              f" Recall@8，完整 RMS 路径为 {gate['full_rms_on_truth']:.2f}%。"
              '较近的真实残差与减小历史增量均改善了这五条独立请求。', '',
              '## WildChat 80 验证', '',
              '| 方法 | Recall@8 | 完整 Top-8 | 新版 Recall 差值（百分点） | 95% 配对区间 |',
              '|---|---:|---:|---:|---:|',
              f"| Qwen 适配版 | {selected['recall']:.2f}% | {selected['exact']:.2f}% | — | — |"]
    for name, values in pairs.items():
        delta, lo, hi = values['paired']['recall']
        lines.append(f"| {names[name]} | {values['values']['recall']:.2f}% | {values['values']['exact']:.2f}% | "
                     f"{delta:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines += ['', '按相同请求及物理层 2–39 等权统计，主集排除首个 decode。'
              f'两版真实生成、停止原因及原生专家全数一致（{len(ids)}/{len(ids)}）。'
              '两种 Gate 基线的准确率来自同批 BF16 真值评分。', '',
              '| 旧版提前层数 | 相同目标层数 | 原版 Recall@8 | 适配版 Recall@8 |',
              '|---|---:|---:|---:|']
    for row in by_lead:
        lines.append(f"| {row['lead']} | {row['layers']} | {row['original']:.2f}% | {row['adapted']:.2f}% |")
    lines += ['', '旧分组提前四层的目标恰好都是全 attention 层。表中固定目标层对照预测距离及缩放的联合改动。',
              '', '| Qwen 版本 | Decode ms/Token | 请求秒数 | TTFT ms | 按需复制/题 | 预取复制/题 | 采样显存 GB |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for label, item in (('原分组', old_stats), ('适配版', new_stats)):
        lines.append(f"| {label} | {item['decode_ms_token']:.3f} | {item['request_ms']/1000:.3f} | {item['ttft_ms']:.2f} | "
                     f"{item['demand_per_request']:.1f} | {item['prefetch_per_request']:.1f} | {item['peak_sample_bytes']/1e9:.3f} |")
    lo, hi = timing_diff['ci95']
    lines += ['', f"新版减原版 decode 为 {timing_diff['delta']:+.3f} ms/Token，"
              f"请求级配对区间 [{lo:+.3f}, {hi:+.3f}]。"
              '两版在独立 GPU 时段各运行一轮，区间描述固定请求的差异。'
              '预测准确率包含在 Gate 截止后才产出的 ID，复制计数来自实机。']
    target = dest/'summary.md'
    target.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return target
