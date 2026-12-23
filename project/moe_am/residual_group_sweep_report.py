"""Summarize comparable Recall@6, candidate coverage and inference timing."""

from collections import defaultdict
import csv
from statistics import fmean

from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, read_json, sha_file
from .residual_anchor_report import paired
from .residual_group_sweep_core import PLANS


METHODS = dict(zip(PLANS, ('四层 6544', '四层 6788', '两层 7/7', '单层 Top-6'), strict=True))
FIELDS = ('recall_at_6', 'exact_top6', 'candidate_coverage', 'all_native_6_offered')


def quality(root):
    events = {'main': {}, 'first': {}}
    layers = defaultdict(list)
    with (root/'replay/request_layer.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            arm, scope, target, rid = row['method'], row['phase'], int(row['target']), row['id']
            n = int(row['events'])
            values = tuple(100 * int(row[col]) / (n * den) for col, den in (
                ('hits', 6), ('exact', 1), ('offer_hits', 6), ('offer_all', 1)))
            events[scope].setdefault(arm, defaultdict(list))[rid, row['category']].append(values)
            layers[scope, arm, target].append(values)

    def means(items):
        return {key: fmean(i) for key, i in zip(FIELDS, zip(*items, strict=True), strict=True)}

    metrics, comparisons = {}, {}
    for scope, grouped in events.items():
        req = {name: {key: tuple(means(values).values()) for key, values in records.items()}
               for name, records in grouped.items()}
        metrics[scope] = {name: means(requests.values()) for name, requests in req.items()}
        comparisons[scope] = {name: {
            field: paired([(category, values[i] - req['6544'][rid, category][i])
                           for (rid, category), values in requests.items()])
            for i, field in enumerate(FIELDS)
        } for name, requests in req.items() if name != '6544'}
    layer_rows = [dict(phase=scope, method=arm, layer=l, requests=len(values), **means(values))
                  for (scope, arm, l), values in sorted(layers.items())]
    return metrics, comparisons, layer_rows


def report(root, config):
    from .residual_group_sweep import validate_cell

    manifest = read_json(root/'measurement.json')
    checked_outputs(root, manifest['files'])
    replay = read_json(root/'replay/complete.json')
    checked_outputs(root/'replay', replay['files'])
    accuracy, quality_pairs, layers = quality(root)
    full = {m: validate_cell(root/'timing0'/m, config, 'timing0', m) for m in PLANS}
    fields = ('request_ms', 'decode_ms_per_token', 'decode_demand_copies', 'decode_prefetch_copies')
    timings, pairs, rows = {}, {}, []
    for method, observed in full.items():
        folder = root/'timing0'/method
        measured = read_json(folder/'sample.json')['peak_device_bytes']
        setup = read_json(folder/'setup.json')
        group = [dict(method=method, id=r['id'], category=r['category'], steps=r['decode_steps'],
            **{k: r[k] for k in fields}, input_d2h_kib=r['input_d2h_bytes']/r['decode_steps']/1024,
            cpu_publish_ms=r['input_publish_ms']/r['decode_steps'],
            cpu_history_ms=r['history_commit_ms']/r['decode_steps'],
            generation_sha256=r['generated_sha256'], stop_reason=r['stop_reason'])
            for r in observed]
        timings[method] = dict({k: fmean(r[k] for r in group)
                                for k in (*fields, 'input_d2h_kib', 'cpu_publish_ms', 'cpu_history_ms')},
            peak_device_bytes=measured, pinned_prediction_bytes=setup['pinned_prediction_bytes'])
        rows.extend(group)
        if method == '6544':
            continue
        aligned = list(zip(observed, full['6544'], strict=True))
        exact = [(a,b) for a,b in aligned if (a['generated_ids'], a['stop_reason']) ==
                                           (b['generated_ids'], b['stop_reason'])]
        def delta(values, key):
            return paired([(a['category'], a[key] - b[key]) for a, b in values], stratified=False)
        pairs[method] = dict(exact_generation_pairs=len(exact), total_pairs=len(aligned),
            decode=delta(aligned, 'decode_ms_per_token'), request=delta(aligned, 'request_ms'),
            same_generation_decode=delta(exact, 'decode_ms_per_token'))

    out = root/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'timing_by_request.csv', rows)
    write_csv(out/'accuracy_by_layer.csv', layers)
    atomic_json(out/'metrics.json', dict(accuracy=accuracy, accuracy_paired=quality_pairs,
        timing=timings, timing_paired=pairs, real_smoke=manifest['smoke']))
    n = config['timing_requests']
    lines = ['# 真实残差提前预测的分组与送搬宽度', '',
        '准确率来自相同的 80 条 WildChat 开发轨迹，物理目标层 2–26。主集排除首 decode，按题与层等权。',
        f'真机沿用同一修复后的 MoE-Infinity、24 GB 显存采样目标和 19 个专家的排队字节上限。每组同序运行 {n} 道知识类题一轮。',
        '首组从物理层 1 的真残差开始。其余各组对组首目标提前两个物理层触发。单层方案逐目标层检索，层 2 与层 3 共用一份层 1 真实输入。',
        '四层 6544 逐事件复现上一轮提前残差结果。6788 在每事件保留同一套前六，只追加需要的第 7、8 名。',
        '候选覆盖的分母始终为原生六个专家，按所列预取宽度截取排序。真实复制和缓存就绪另有物理口径。', '',
        '| 方法 | 每Token查询次数 | Recall@6 | 完整Top-6 | 预取候选覆盖 | 候选包含全部真Top-6 |',
        '|---|---:|---:|---:|---:|---:|']
    for arm, label in METHODS.items():
        v = accuracy['main'][arm]
        values = ' | '.join(f'{v[key]:.2f}%' for key in FIELDS)
        lines.append(f'| {label} | {len(PLANS[arm].anchors)} | {values} |')
    lines += ['', '| 方法 | 完整请求 ms | Decode ms/Token | 按需 / 预取专家复制每题 | 输入D2H KiB/Token |',
        '|---|---:|---:|---:|---:|']
    for arm, label in METHODS.items():
        v = timings[arm]
        lines.append(f'| {label} | {v["request_ms"]:.2f} | {v["decode_ms_per_token"]:.3f} | '
                     f'{v["decode_demand_copies"]:.1f} / {v["decode_prefetch_copies"]:.1f} | {v["input_d2h_kib"]:.1f} |')
    lines += ['', '配对区间使用 2,000 次整题重采样。正式流允许原生引擎自然生成，另报与 6544 生成一致的配对。']
    for arm, c in pairs.items():
        delta = c['decode']
        identical = c['same_generation_decode']
        tail = f'，生成一致子集差 {identical["difference"]:+.3f}' if identical is not None else ''
        lines.append(f'- {METHODS[arm]}减 6544 的 decode 差为 {delta["difference"]:+.3f} ms/Token，'
                    f'95% 区间 [{delta["low"]:+.3f}, {delta["high"]:+.3f}]。'
                    f'生成一致 {c["exact_generation_pairs"]}/{c["total_pairs"]} 对{tail}。')
    lines += ['', '逐层数据、首步、请求级配对、显存和短测残差验证见同目录 CSV 与 metrics.json。']
    (out/'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {str(p.relative_to(root)): sha_file(p) for p in out.iterdir() if p.is_file()}
