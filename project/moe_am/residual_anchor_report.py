"""Summarize separately the CPU replay, native timing and readiness diagnostic."""

from collections import defaultdict
import csv
import random
from statistics import fmean

from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, read_json, sha_file


LABEL = dict(lru='按需 LRU', prefetch6544='原 6544', direct='直接交付真残差', early='前移一层真残差')


def paired(samples, *, stratified=True):
    """Equal request weight, with whole-request resampling within category."""
    if not samples:
        return None
    groups = defaultdict(list)
    for category, delta in samples:
        groups[category if stratified else 'all'].append(delta)
    rng = random.Random(17)
    draws = sorted(fmean(x for group in groups.values() for x in rng.choices(group, k=len(group)))
                   for _ in range(2000))
    return dict(n=len(samples), difference=fmean(x for _, x in samples), low=draws[49], high=draws[1949])


def quality(root):
    with (root/'replay/by_request_layer.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    out = {}
    fields = ('hits', 'exact', 'prefix_hits', 'missing', 'missing_hits', 'wrong_missing')
    for scope, layers in (('main', range(2, 27)), ('shifted', range(6, 27)), ('first', range(2, 27))):
        sums = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if row['phase'] != ('first' if scope == 'first' else 'main') or int(row['target']) not in layers:
                continue
            denominator = int(row['events'])
            checks = sums[row['arm']][row['id'], row['category']]
            checks.append([int(row[k]) / denominator for k in fields])
        out[scope] = results = {}
        for arm, requests in sums.items():
            results[arm] = result = {}
            for name, index, divisor in (('recall', 0, 6), ('exact', 1, 1), ('prefix', 2, 6)):
                result[name] = fmean(fmean(layer[index] / divisor for layer in cells)
                                     for cells in requests.values()) * 100
            result['missing_covered'] = 100 * (sum(c[4] for cells in requests.values() for c in cells)
                                               / sum(c[3] for cells in requests.values() for c in cells)
                                               ) if scope != 'first' else None
        out[scope]['paired_delta'] = paired([
            (category, fmean(a[0] - b[0] for a, b in zip(cells, sums['direct'][rid, category], strict=True)) * 100 / 6)
            for (rid, category), cells in sums['early'].items()
        ])
    return out


def report(root, config):
    from .residual_anchor_bench import ARMS, validate_cell

    measurement = read_json(root/'measurement.json')
    checked_outputs(root, measurement['files'])
    replay = read_json(root/'replay/complete.json')
    checked_outputs(root/'replay', replay['files'])
    outcomes = quality(root)
    formal, diagnostics, stats = [], [], {}
    rows = {}
    for arm in ARMS:
        group = []
        for round_no in range(config['timing_rounds']):
            folder = root/f'timing{round_no}'/arm
            current = validate_cell(folder, config, f'timing{round_no}', arm)
            rows[round_no, arm] = current
            device_peak = read_json(folder/'sample.json')['peak_device_bytes']
            setup = read_json(folder/'setup.json')
            for row in current:
                item = dict(arm=arm, round=round_no + 1, id=row['id'], category=row['category'],
                    generated_sha256=row['generated_sha256'], stop_reason=row['stop_reason'],
                    steps=row['decode_steps'], request_ms=row['request_ms'], prefill_ms=row['prefill_ms'],
                    decode_ms_per_token=row['decode_ms_per_token'], tail_ms=row['tail_ms'],
                    demand_copies=row['decode_demand_copies'], prefetch_copies=row['decode_prefetch_copies'],
                    decode_h2d_bytes=row['decode_h2d_bytes'],
                    input_publish_ms_per_token=row.get('input_publish_ms', 0) / row['decode_steps'],
                    input_d2h_bytes_per_token=row.get('input_d2h_bytes', 0) // row['decode_steps'],
                    anchor_cpu_us=row.get('anchor_cpu_core_mean_us'),
                    history_end_ms_per_token=row.get('history_commit_ms', 0) / row['decode_steps'],
                    device_peak_bytes=device_peak, pinned_bytes=setup['pinned_prediction_bytes'])
                group.append(item)
                formal.append(item)
        means = ('request_ms', 'prefill_ms', 'decode_ms_per_token', 'tail_ms', 'demand_copies',
                 'prefetch_copies', 'decode_h2d_bytes', 'input_publish_ms_per_token',
                 'input_d2h_bytes_per_token', 'anchor_cpu_us', 'history_end_ms_per_token')
        stats[arm] = {key: fmean(r[key] for r in group) if group[0][key] is not None else None for key in means}
        stats[arm]['device_peak_bytes'] = max(r['device_peak_bytes'] for r in group)
        stats[arm]['pinned_bytes'] = max(r['pinned_bytes'] for r in group)
        if arm != 'lru':
            for row in validate_cell(root/'smoke'/arm, config, 'smoke', arm):
                diagnostics.append(dict(arm=arm, id=row['id'], steps=row['decode_steps'],
                                  copied=row['decode_prefetch_copies'], **row['prefetch_diagnostic']))
    comparisons = {}
    for arm, ref in (('direct', 'prefetch6544'), ('early', 'direct'), ('early', 'lru')):
        aligned = defaultdict(list)
        exact = defaultdict(list)
        categories = {}
        for round_no in range(config['timing_rounds']):
            for a, b in zip(rows[round_no, arm], rows[round_no, ref], strict=True):
                categories[a['id']] = a['category']
                diff = a['decode_ms_per_token'] - b['decode_ms_per_token']
                aligned[a['id']].append(diff)
                if (a['generated_ids'], a['stop_reason']) == (b['generated_ids'], b['stop_reason']):
                    exact[a['id']].append(diff)
        def compare(values):
            return paired([(categories[rid], fmean(rounds)) for rid, rounds in values.items()], stratified=False)
        comparisons[f'{arm}_minus_{ref}'] = dict(all=compare(aligned), exact=compare(exact),
            exact_pairs=sum(map(len, exact.values())), pairs=sum(map(len, aligned.values())))

    out = root/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'timing.csv', formal)
    write_csv(out/'gate_copy_diagnostic.csv', diagnostics)
    atomic_json(out/'metrics.json', dict(replay=outcomes, timing=stats, comparisons=comparisons))
    lines = ['# 真实残差直传与提前一层匹配', '',
        '沿用 DeepSeek-V2-Lite BF16 与项目已验证的 MoE-Infinity 接入。四组使用同一全局 LRU 配额。',
        '正式计时为固定 8 道 WildChat 知识类题的同序请求流，每组一轮。独立诊断使用前两题各 8 个 decode 步。',
        '四组使用同一份修复后的原生引擎。修复处理按需派发与预取完成交接时的原子状态竞争。',
        '早一层匹配沿用 384＋64 库、6544 配额和原缩放规则，首组的预测时点与公式沿用原版。', '',
        f'80 条开发轨迹回放中，直接交付逐事件复现原版的 {replay["identical_direct_events"]:,} 个预测和每题提交后的细库。',
        '回放每请求和目标层等权。缺失覆盖采用同标签的分层 LRU 模拟，仅计有完整 decode 前缀的层步。', '',
        '| 范围 | 原版 Recall@6 | 前移 Recall@6 | 前移减原版百分点 [95%区间] | 两组完整命中率 | 两组预取前缀对模拟缺失的覆盖 |',
        '|---|---:|---:|---:|---:|---:|']
    for scope, label in (('main', '主集第2–26层'), ('shifted', '主集实际前移第6–26层'), ('first', '首 decode')):
        r = outcomes[scope]
        a, b, d = r['direct'], r['early'], r['paired_delta']
        missing = f'{a["missing_covered"]:.2f}% / {b["missing_covered"]:.2f}%' if a['missing_covered'] is not None else '—'
        lines.append(f'| {label} | {a["recall"]:.2f}% | {b["recall"]:.2f}% | '
                     f'{d["difference"]:+.2f} [{d["low"]:+.2f}, {d["high"]:+.2f}] | '
                     f'{a["exact"]:.2f}% / {b["exact"]:.2f}% | {missing} |')
    lines += ['', '| 方法 | 请求 ms | Decode ms/Token | 按需 / 预取复制每题 | 主线程发布 ms/Token | 输入 D2H KiB/Token |',
              '|---|---:|---:|---:|---:|---:|']
    for arm, s in stats.items():
        lines.append(f'| {LABEL[arm]} | {s["request_ms"]:.2f} | {s["decode_ms_per_token"]:.3f} | '
                     f'{s["demand_copies"]:.1f} / {s["prefetch_copies"]:.1f} | '
                     f'{s["input_publish_ms_per_token"]:.3f} | {s["input_d2h_bytes_per_token"] / 1024:.1f} |')
    lines += ['', 'Decode 配对差值按请求重采样 2,000 次，区间描述这一批题和执行顺序。']
    for (a, b), c in zip((('direct', 'prefetch6544'), ('early', 'direct'), ('early', 'lru')), comparisons.values(), strict=True):
        d = c['all']
        detail = (f'生成一致子集 {c["exact"]["difference"]:+.3f} ms/Token'
                  if c['exact'] else '生成一致子集为空')
        lines.append(f'- {LABEL[a]}减{LABEL[b]} {d["difference"]:+.3f} ms/Token，'
                     f'95% 区间 [{d["low"]:+.3f}, {d["high"]:+.3f}]。'
                     f'{c["exact_pairs"]}/{c["pairs"]} 对生成与停止原因一致，{detail}。')
    lines += ['', '| 方法 | 后六组 ID 平均提前 ms | Gate 前复制完成 / 实际预取 | 其中真实选中 |',
              '|---|---:|---:|---:|']
    for arm in ARMS[1:]:
        events = [r for r in diagnostics if r['arm'] == arm]
        lead = fmean(r['next_group_id_lead_ms'] for r in events if r['next_group_id_lead_ms'] is not None)
        lines.append(f'| {LABEL[arm]} | {lead:.3f} | {sum(r["completed_before_gate"] for r in events)}'
                     f' / {sum(r["copied"] for r in events)} | {sum(r["matched_completed_before_gate"] for r in events)} |')
    lines += ['', '诊断在 Gate 提交前采集完成回执，未测当时最终驻留和显式权重等待。'
              '正式计时没有这项探针。分支传输保留到 Token 末用于更新原细库，因此直接交付减少的是组首交接工作，'
              '额外残差传输仍计入总字节。原生路由逐事件校验范围为两题短测。']
    (out/'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {str(path.relative_to(root)): sha_file(path) for path in out.iterdir() if path.is_file()}
