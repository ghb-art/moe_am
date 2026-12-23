"""Reconcile real copies, route identity and paired service measurements."""

from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import fmean

from . import retrace_review_80 as study
from .common import atomic_json, digest, read_json, sha_file
from .paper1600_report import paired_system


PROFILE_FIELDS = ('reset_ms', 'setup_ms', 'ttft_ms', 'service_ttft_ms', 'prefill_ms',
                  'decode_ms', 'tpot_ms', 'request_ms', 'drain_ms', 'service_ms')


def verify_generation(ref, observed):
    keys = ('id', 'generated_ids', 'stop_reason', 'native_sha256')
    if any(ref[k] != observed[k] for k in keys):
        raise ValueError(f'BF16 generation or native routes changed for {observed["id"]}')


def union_us(intervals):
    ends = sorted((low, high) for low, high in intervals if high > low)
    total, last = 0., float('-inf')
    for low, high in ends:
        total += max(0., high - max(last, low))
        last = max(last, high)
    return total


def diagnostics(item, stats):
    trace, (offers, gates, ids) = item['trace'], item['cpu_clocks']
    steps = item['decode_steps']
    if steps != trace['steps']:
        raise ValueError('Diagnostic Token coverage changed')
    if not steps:
        return None
    layers = trace['layers']
    copies = trace['copies']
    wait_windows = []
    unknown = 0
    for step, layer, expert, index, start, end in trace['waits']:
        step, layer, index = int(step), int(layer), int(index)
        if index < 0:
            unknown += 1
            continue
        copy = copies[index]
        if (copy[1], copy[2]) != (layer, expert):
            raise ValueError('Diagnostic wait does not address its physical copy')
        nodes = layers[step][layer]
        wait_windows.append((max(nodes[8-2][0], start), min(copy[5], end, nodes[9-2][0])))
    touched = Counter()
    for step, layer, expert, speculative, _, finish in copies:
        if not speculative:
            continue
        step, layer, expert = int(step), int(layer), int(expert)
        if not 0 <= step < steps:
            raise ValueError('Prefetch unexpectedly escaped the traced decode')
        touched['physical_prefetch'] += 1
        touched['target_router_selected'] += expert in stats['native_ids'][step][layer - 1]
        # This is the copy completion event, not slot residency or useful hits.
        touched['copy_done_by_dispatch'] += finish <= layers[step][layer][7-2][0]
    gap = []
    offer_rows = []
    for (step, layer), (stamp, accepted, proposed) in sorted(offers.items()):
        gate, ready = gates.get((step, layer)), ids.get((step, layer))
        offer_rows.append([step, layer, stamp, gate, ready, accepted, list(proposed)])
        if gate is None or ready is None or gate > ready:
            touched['unknown_cpu_window'] += 1
            continue
        remaining = gate - stamp
        touched['offers'] += 1
        touched['at_or_after_cutoff'] += remaining <= 0
        if remaining > 0:
            gap.append(remaining / 1e6)
    first, last = trace['tokens'][0][0][0], trace['tokens'][-1][1][0]
    span = last - first
    transfers = union_us((max(first, row[4]), min(last, row[5])) for row in copies)
    return dict(weight_wait_ms=union_us(wait_windows) / 1e3, unknown_waits=unknown,
                transfer_busy_ms=transfers / 1e3, model_ms=span / 1e3, **touched,
                lead_ms=fmean(gap) if gap else None, cpu_boundaries=offer_rows,
                copy_events=copies, wait_events=trace['waits'])


def receipt(run, row, item, stats):
    steps = item['decode_steps']
    if (item['id'] != row['id'] or item['category'] != row['category']
            or item['input_ids_sha256'] != row['input_ids_sha256']
            or len(item['generated_ids']) != steps + 1 or not 0 <= steps < run.cfg['max_new_tokens']):
        raise ValueError('A review arm returned a mismatched prompt or generation size')
    times = {key: item[key] for key in PROFILE_FIELDS}
    for key, value in times.items():
        if not steps and key in ('decode_ms', 'tpot_ms') and value is None:
            continue
        if value is None or not isfinite(value) or value < 0:
            raise ValueError(f'Invalid {key} for {row["id"]}')
    if abs(times['service_ms'] - times['setup_ms'] - times['request_ms'] - times['drain_ms']) > .001:
        raise ValueError('Service timing partitions do not close')
    times['request_ms'] += times['drain_ms']
    result = dict(index=run.index, binding=run.job['binding'], id=row['id'], request_id=row['id'],
                  category=row['category'], source_input_sha256=row['input_ids_sha256'],
                  attempt=run.job['attempt_nonce'], generated_ids=item['generated_ids'],
                  stop_reason=item['stop_reason'], decode_steps=steps, **times)
    if stats is not None:
        native = stats['native_ids']
        demand, prefetch = stats['decode_demand_copies'], stats['decode_prefetch_copies']
        if len(native) != steps or stats['decode_copy_bytes'] != (demand + prefetch) * 17_301_504:
            raise ValueError('Physical copy accounting is incomplete')
        result.update(native_sha256=digest(native), forecast_sha256=digest(stats.get('ranked_ids', [])),
                      decode_total_copies=demand + prefetch,
                      **{k: stats.get(k) for k in ('recall', 'exact', 'pressure', 'decode_demand_copies',
                           'decode_prefetch_copies', 'decode_copy_bytes', 'prefill_demand_copies',
                           'forecast_events', 'on_time_forecasts', 'timing_counts', 'delivery')})
        if run.job['policy'] != 'calibration':
            standard = study.case_folder('r0-demand')
            order = {rid: i for i, rid in enumerate(read_json(standard/'config.json')['request_ids'])}
            ref = standard/'requests'/f"{order[row['id']]:04d}.json"
            if ref.exists():
                verify_generation(read_json(ref), result)
            full = study.case_folder('r0-probability')/'requests'/ref.name
            if (run.job['policy'] == 'timing' and full.exists() and
                    run.method not in ('demand', 'batch_demand', 'anchor', 'anchor_prob', 'adaptive')):
                if read_json(full)['forecast_sha256'] != result['forecast_sha256']:
                    raise ValueError('A replacement or transport change altered the ranked forecast')
        if run.job['policy'] == 'diagnostic':
            result['diagnostics'] = diagnostics(item, stats)
    else:
        result['routing'] = item['routing']
    return result


def accepted(label, policy):
    folder = study.case_folder(label)
    owner_path = study.ROOT / 'owners' / (label + '.json')
    if not owner_path.exists():
        return None
    owner = read_json(owner_path)
    proof_path = folder / 'measurement.json'
    proof, cfg = read_json(proof_path), read_json(folder / 'config.json')
    attempt = Path(owner['attempt'])
    rows, _ = study.cohort(policy)
    if (owner['sha256'] != sha_file(proof_path) or proof['binding'] != digest(cfg)
            or owner['terminal_sha256'] != sha_file(attempt/'terminal.json')
            or owner['release_sha256'] != sha_file(attempt/'release.json')
            or not study.QUEUE.usable(attempt, True) or not proof['passed']
            or proof['requests'] != len(rows) or proof['peak_sample_bytes'] > cfg['gpu_sample_bytes']):
        raise ValueError(f'Unverified timing receipt for {label}')
    study.QUEUE.checked_outputs(folder, proof['files'])
    result = study.QUEUE.completed_rows(folder, rows, proof['binding'])
    if len(result) != len(rows):
        raise ValueError(f'Request coverage changed for {label}')
    return result, proof


def average_rounds(rounds):
    means = []
    for entries in zip(*rounds, strict=True):
        one = entries[0]
        for row in entries[1:]:
            if (row['id'], row['decode_steps']) != (one['id'], one['decode_steps']):
                raise ValueError('Different natural generation across paired rounds')
        record = dict(request_id=one['id'], category=one['category'], decode_steps=one['decode_steps'])
        for key in ('decode_ms', 'service_ms', 'setup_ms', 'service_ttft_ms', 'request_ms',
                    'decode_demand_copies', 'decode_prefetch_copies', 'decode_total_copies',
                    'decode_copy_bytes', 'recall', 'exact'):
            available = [r[key] for r in entries if r.get(key) is not None]
            record[key] = fmean(available) if available else None
        means.append(record)
    return means


def aggregate(rows):
    averaged = average_rounds(rows)
    decoded = [r for r in averaged if r['decode_steps']]
    total_steps = sum(r['decode_steps'] for r in decoded)
    total_decode = sum(r['decode_ms'] for r in decoded)
    hit = [r['recall'] for r in averaged if r['recall'] is not None]
    copies = [r['decode_total_copies'] for r in averaged if r['decode_total_copies'] is not None]
    observed = [r['pressure'] for trial in rows for r in trial if r.get('pressure')]
    activity = [a for rec in observed for a in rec['prediction_steps']]
    return dict(requests=len(averaged), rounds=len(rows), decode_ms_per_token=fmean(
                    r['decode_ms']/r['decode_steps'] for r in decoded),
                pooled_token_per_second=1000 * total_steps / total_decode,
                service_ms=fmean(r['service_ms'] for r in averaged), legacy_ms=fmean(r['request_ms'] for r in averaged),
                service_ttft_ms=fmean(r['service_ttft_ms'] for r in averaged),
                setup_ms=fmean(r['setup_ms'] for r in averaged),
                recall=fmean(hit) if hit else None, copies=fmean(copies) if copies else None,
                active_decode_pct=100*fmean(activity) if activity else None)


PAIRS = (
    ('history', 'protected', '预测集合保护'),
    ('protected', 'probability', '概率排序'),
    ('anchor_prob', 'probability', '同换出策略下的轨迹修正'),
    ('history', 'prob_only', '无保护时的概率排序'),
    ('prob_only', 'probability', '按概率排序时加入保护'),
    ('demand', 'anchor', '无库预测预取'),
    ('demand', 'probability', '同后端整体收益'),
    ('probability', 'static5', '固定前五'),
    ('probability', 'observe', '压力观察开销'),
    ('observe', 'adaptive', '执行因果切换'),
    ('probability', 'tail7', '等传输流尾事件'),
    ('probability', 'wake', 'Gate 推进唤醒'),
    ('probability', 'packed', '打包回传'),
    ('packed', 'double_pack', '双缓冲轮换'),
    ('probability', 'batch', '预取组批量提交真实缺失'),
    ('demand', 'batch_demand', '按需组批量提交真实缺失'),
    ('batch_demand', 'batch', '批量提交下的整套预取'),
)


def report():
    groups, diagnostics_by, peak, receipts = defaultdict(dict), {}, {}, []
    for label, method, policy, round_no in study.schedule():
        read = accepted(label, policy)
        if read is None:
            continue
        rows, proof = read
        receipts.append(study.ROOT / 'owners' / (label + '.json'))
        if policy == 'diagnostic':
            diag = [r for r in rows if r['diagnostics'] is not None]
            diagnostics_by[method] = dict(
                requests=len(rows), exposed_wait_ms_per_token=fmean(
                    r['diagnostics']['weight_wait_ms']/r['decode_steps'] for r in diag),
                decode_ms_per_token=fmean(r['decode_ms']/r['decode_steps'] for r in diag),
                h2d_busy_fraction=sum(r['diagnostics']['transfer_busy_ms'] for r in diag) /
                    sum(r['diagnostics']['model_ms'] for r in diag),
                counts=dict(sum((Counter({k:v for k,v in r['diagnostics'].items()
                                           if type(v) is int}) for r in diag), Counter())))
        else:
            groups[method][round_no] = rows
            peak[method] = max(peak.get(method, 0), proof['peak_sample_bytes'])
    means = {method: dict(aggregate(list(rounds.values())), peak_sample_bytes=peak[method])
             for method, rounds in groups.items()}
    for left, right in (('history', 'protected'), ('protected', 'probability'), ('history', 'prob_only'),
                        ('anchor', 'anchor_prob'), ('probability', 'packed'), ('packed', 'double_pack')):
        for trial in groups[left].keys() & groups[right].keys():
            for a, b in zip(groups[left][trial], groups[right][trial], strict=True):
                if a['forecast_sha256'] != b['forecast_sha256']:
                    raise ValueError(f'Expected identical ranked forecasts in {left} and {right}')
    contrasts = {}
    for left, right, title in PAIRS:
        shared = sorted(groups.get(left, {}).keys() & groups.get(right, {}).keys())
        if shared:
            a = average_rounds([groups[left][r] for r in shared])
            b = average_rounds([groups[right][r] for r in shared])
            contrasts[title] = dict(left=left, right=right, rounds=shared,
                  **{key: paired_system(a, b, key, block_size=5)
                     for key in ('decode_ms_per_token', 'service_ms', 'decode_total_copies')})
    threshold = read_json(study.ROOT / 'thresholds.json')
    lines = ['# DeepSeek 80 题 ReTrace 审查复测', '',
             '13 GB 采样预算、428 槽。BF16 同后端各组保持暖驻留，并逐题核对生成和原生路由。'
             '正式计时和诊断探针独立运行。DALI 保留论文调度与 INT4 权重，单列外层服务耗时。',
             '外层服务从 CPU 输入已就绪且开始本题准备算起，止于输出 ID 和后台排空。'
             '旧范围秒数包含原有排空。吞吐按总解码步数除以总解码时间。',
             '', f"独立 16 题校准的阈值为 {threshold['low']:.2f}／{threshold['high']:.2f} "
             f"个专家每 Token，使用过去 {threshold['window']} 步并连续两次跨界。"
             f"模拟缺失与实测平均绝对差 {threshold['mean_absolute_error']:.3f} 个专家每 Token。", '',
             '| 设置 | 轮 | Decode ms/Token | 合计 Token/s | 外层 TTFT ms | 请求准备 ms | 旧范围秒 | 服务秒 | Decode 复制/题 | 预测步 % |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method, r in means.items():
        copies = f"{r['copies']:.1f}" if r['copies'] is not None else '—'
        active = f"{r['active_decode_pct']:.2f}" if r['active_decode_pct'] is not None else '—'
        lines.append(f"| {method} | {r['rounds']} | {r['decode_ms_per_token']:.3f} | "
                     f"{r['pooled_token_per_second']:.3f} | {r['service_ttft_ms']:.3f} | {r['setup_ms']:.3f} | "
                     f"{r['legacy_ms']/1000:.3f} | {r['service_ms']/1000:.3f} | {copies} | {active} |")
    lines += ['', '| 同轮配对 | 轮数 | 后组减前组 ms/Token | 95% 区间 |',
              '|---|---:|---:|---:|']
    for name, r in contrasts.items():
        diff = r['decode_ms_per_token']
        lines.append(f"| {name} | {len(r['rounds'])} | {diff['difference']:+.3f} | "
                     f"[{diff['ci_low']:+.3f}, {diff['ci_high']:+.3f}] |")
    lines += ['', '区间先对同一道题的重复轮取均值，再在类内以 5 题连续块配对重采样。'
              '独立诊断每类一题，权重等待取计算流依赖区间的并集，CPU 到达与截止使用单调时钟。'
              '跨运行段用相同前缀重放暖状态，异步进度会受调度波动影响。', '',
              '| 诊断设置 | 题数 | 明确权重等待 ms/Token | 诊断 Decode ms/Token | H2D 占比 |',
              '|---|---:|---:|---:|---:|']
    for name, row in diagnostics_by.items():
        lines.append(f"| {name} | {row['requests']} | {row['exposed_wait_ms_per_token']:.3f} | "
                     f"{row['decode_ms_per_token']:.3f} | {row['h2d_busy_fraction']:.1%} |")
    output = study.ROOT / 'report'
    output.mkdir(exist_ok=True)
    atomic_json(output / 'metrics.json', dict(methods=means, paired=contrasts,
                calibration=threshold, diagnostics=diagnostics_by))
    pending = output / 'summary.tmp'
    pending.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    pending.replace(output / 'summary.md')
    files = [*receipts, output/'summary.md', output/'metrics.json',
             study.ROOT/'thresholds.json', study.ROOT/'config.json', study.ROOT/'REPRODUCE.txt']
    return {str(p.relative_to(study.ROOT)): sha_file(p) for p in files}

