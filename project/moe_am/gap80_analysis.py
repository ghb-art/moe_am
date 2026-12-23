"""Measure contiguous transfer-stream openings using completed diagnostic traces."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

from .common import atomic_json, read_json, sha_file


class Occupancy:
    """Union of half-open occupied intervals, indexed once for the entire request."""

    def __init__(self, intervals):
        spans = []
        for start, end in sorted(intervals):
            if end <= start:
                continue
            if spans and start <= spans[-1][1]:
                spans[-1][1] = max(end, spans[-1][1])
            else:
                spans.append([start, end])
        self.spans = spans
        self.ends = [end for _, end in spans]

    def gaps(self, start, end):
        """Return longest single gap and total idle time, never summing fragments for fit."""
        cursor = start
        longest = total = 0
        for i in range(bisect_right(self.ends, start), len(self.spans)):
            lo, hi = self.spans[i]
            if lo >= end:
                break
            gap = max(0, lo - cursor)
            longest = max(longest, gap)
            total += gap
            cursor = max(cursor, hi)
            if cursor >= end:
                break
        last = max(0, end - cursor)
        return max(longest, last), total + last


def _quantile(values, fraction):
    if not values:
        return None
    position = (len(values) - 1) * fraction
    low = math.floor(position)
    return values[low] + (position - low) * (values[math.ceil(position)] - values[low])


def _timelines(payload):
    """Wide occupation => definitely idle; narrow occupation => possibly idle."""
    gpu_wide, gpu_narrow, host_wide, host_narrow = [], [], [], []
    for row in payload['copies']:
        sl, sh, el, eh = (row[k] for k in ('start_lo_ns', 'start_hi_ns', 'end_lo_ns', 'end_hi_ns'))
        if any(not isinstance(v, int) for v in (sl, sh, el, eh)) or sl > sh or el > eh or sl > eh:
            raise ValueError('Incomplete or inconsistent calibrated copy trace')
        gpu_wide.append((sl, eh))
        gpu_narrow.append((sh, el))
        # A CPU submission might be enqueued at any point between call entry and return.
        # With a FIFO and a single speculative credit, starting another transfer during
        # a gap with already queued work may merely move the original work later.
        host_wide.append((min(row['submit_ns'], sl), max(row['submitted_ns'], eh)))
        host_narrow.append((min(row['submitted_ns'], sh), el))
    for demand in payload['demands']:
        start, end = demand['ready_ns'], demand['submitted_ns']
        if not isinstance(start, int) or not isinstance(end, int) or end < start:
            raise ValueError('Invalid native demand submission interval')
        host_wide.append((start, end))
    return tuple(Occupancy(spans) for spans in (gpu_wide, gpu_narrow, host_wide, host_narrow))


def _origin(row):
    return row.get('origin_step'), row.get('origin_layer'), row['expert']


def _classify(row, prefetched, timelines, median, p90):
    """Separate the interval before the first copy from the opportunity for a second."""
    out = Counter(targets=1)
    ready, cutoff = row.get('ready_ns'), row.get('cutoff_ns')
    if not isinstance(ready, int) or not isinstance(cutoff, int):
        return 'unknown_deadline', out
    if ready >= cutoff:
        return 'late_id', out
    out['id_before_cutoff'] = 1
    if timelines is not None and median:
        rough_gpu_gap, _ = timelines[0].gaps(ready, cutoff)
        out['any_calibrated_on_time'] = 1
        out['any_gpu_gap_median'] = int(rough_gpu_gap >= median)
    ingest, missing = row.get('ingest_ns'), row.get('missing_ids')
    if ingest is None or ingest >= cutoff or missing is None:
        return 'not_inspected_in_window', out
    if ingest < ready:
        raise ValueError('Ingestion predates prediction')
    if len(missing) < 2:
        return 'fewer_than_two_missing', out
    ranked = row['ranked_ids']
    if len(set(missing)) != len(missing) or list(missing) != [e for e in ranked if e in missing]:
        raise ValueError('Missing candidates are not in scheduling order')
    out['two_observed_missing'] = 1
    key = row['step'], row['layer']
    second_id = missing[1]
    native = row.get('native_ids')
    true = native is not None and second_id in native
    if native is not None:
        out['second_truth_known'] = 1
        out['second_was_selected'] = int(true)
    second = prefetched.get((*key, second_id))
    if second is not None:
        out['second_physically_issued'] = 1
        if second['submit_ns'] < cutoff and timelines is not None:
            if second['end_hi_ns'] <= cutoff:
                out['second_observed_complete_by_gate'] = 1
            elif second['end_lo_ns'] < cutoff:
                out['second_completion_boundary_unknown'] = 1
        # This analysis looks for *additional* still-unstarted second transfers.
        # A launch race straddling the deadline still counts as a physical issue.
        return 'second_already_issued', out
    first = prefetched.get((*key, missing[0]))
    if first is None:
        return 'first_not_issued', out
    if not median or timelines is None:
        return 'clock_or_reference_unknown', out
    earliest = max(ready, ingest, first['end_lo_ns'])
    latest = max(ready, row.get('inspect_end_ns') or ingest, first['end_hi_ns'])
    out['measured_second_absent_after_first'] = 1
    gpu_wide, gpu_narrow, host_wide, host_narrow = timelines
    gs, _ = gpu_wide.gaps(latest, cutoff)
    gp, _ = gpu_narrow.gaps(earliest, cutoff)
    hs, _ = host_wide.gaps(latest, cutoff)
    hp, _ = host_narrow.gaps(earliest, cutoff)
    if not (0 <= hs <= gs <= gp and hs <= hp <= gp):
        raise ValueError('Gap bounds are not nested')
    out['max_gpu_gap_ns'] = gs
    out['max_screened_gap_ns'] = hs
    out['stream_gap_median'] = int(gs >= median)
    out['stream_gap_p90'] = int(gs >= p90)
    out['screened_gap_p90'] = int(hs >= p90)
    out['selected_second_screened_p90'] = int(hs >= p90 and true)
    if cutoff - earliest < median:
        return 'too_little_wall_time', out
    if hs >= median:
        out['selected_second_screened_median'] = int(true)
        return 'screened_opening', out
    if gp < median:
        return 'stream_busy_or_fragmented', out
    if hp < median:
        return 'queued_work', out
    if gs >= median:
        return 'idle_but_submission_or_demand_uncertain', out
    return 'clock_boundary_uncertain', out


def summarize_request(payload):
    copies = payload['copies']
    steps = payload['decode_steps']
    coords = [(r['step'], r['layer']) for r in payload['forecasts']]
    if len(coords) != 25 * steps or set(coords) != {(t, l) for t in range(steps) for l in range(2, 27)}:
        raise ValueError('Missing or duplicate decode forecast event')
    forecast_keys = set(coords)
    prefetched = {}
    durations = []
    for row in copies:
        if row['phase'] != 'decode':
            continue
        ms = row['gpu_ms']
        if not math.isfinite(ms) or ms < 0:
            raise ValueError('Invalid GPU copy cost')
        durations.append(ms * 1e6)
        if row['kind'] == 'prefetch':
            key = _origin(row)
            if key[:2] not in forecast_keys or key in prefetched:
                raise ValueError('Unidentified or duplicate physical prefetch origin')
            prefetched[key] = row
    durations.sort()
    median, p90 = (_quantile(durations, pct) for pct in (.5, .9))
    calibrated = payload['clock']['valid']
    reason = payload['clock'].get('reason') or payload['clock'].get('failure_reason')
    if calibrated and any(c[k] is None for c in copies for k in
                          ('start_lo_ns', 'start_hi_ns', 'end_lo_ns', 'end_hi_ns')):
        calibrated, reason = False, 'one_or_more_transfer_times_outside_calibrated_range'
    timelines = _timelines(payload) if calibrated else None
    layers = defaultdict(Counter)
    total = Counter()
    gap_ns = {k: [] for k in ('max_gpu_gap_ns', 'max_screened_gap_ns')}
    for row in payload['forecasts']:
        outcome, counts = _classify(row, prefetched, timelines, median, p90)
        for field, values in gap_ns.items():
            if field in counts:
                values.append(counts.pop(field))
        counts['outcome_' + outcome] += 1
        total.update(counts)
        layers[row['layer']].update(counts)
    return dict(schema='expert-h2d-idle-v1', counts=dict(total),
                by_layer={str(l): dict(v) for l, v in sorted(layers.items())},
                clock_valid=calibrated, clock_failure_reason=reason, gap_ns=gap_ns,
                copy_median_ns=median, copy_p90_ns=p90,
                decode_copies=len(durations), decode_prefetch_copies=len(prefetched))


OUTCOMES = {
    'unknown_deadline': '预测或截止时点缺失',
    'late_id': '预测 ID 在 Gate 截止时或之后才可用',
    'not_inspected_in_window': '截止前尚未检查专家驻留状态',
    'fewer_than_two_missing': '检查时不足两个缺失候选',
    'second_already_issued': '第二缺失候选已实际提交复制',
    'first_not_issued': '第一缺失候选未实际提交复制',
    'clock_or_reference_unknown': '时钟或复制时长参照不足',
    'too_little_wall_time': '第一笔最早可能完成至截止也不足典型一次复制',
    'stream_busy_or_fragmented': '剩余窗口足长，但专家 H2D 流忙碌或空档碎片化',
    'queued_work': '已有提交工作占住队列，可能的连续空档仍不足',
    'idle_but_submission_or_demand_uncertain': '流有足长空档，但提交、在途或真实需求窗口未能排除',
    'clock_boundary_uncertain': '时钟误差使空档是否足长不确定',
    'screened_opening': '第二笔未提交，扣除已知占用后仍观测到足长连续空档',
}


def _write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf8') as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _pct(num, den):
    return f'{num / den:.2%}' if den else '无有效分母'


def _time_text(values):
    return f'{statistics.median(values) / 1e6:.3f} ms' if values else '无有效样本'


def report(root):
    root = Path(root)
    cfg = read_json(root/'config.json')
    inputs = Path(cfg['inputs'])
    if sha_file(inputs) != cfg['input_sha256']:
        raise ValueError('Input source SHA differs')
    cohort = [json.loads(s) for s in inputs.read_text().splitlines()]
    paths = sorted((root/'system/repeat80').glob('*/local/block-*/requests/*/diagnostic.json'))
    if len(paths) != len(cohort) or len(paths) != 80:
        raise ValueError(f'Expected 80 diagnostic request files, found {len(paths)}')
    commits, rows, total = {}, [], Counter()
    layers = defaultdict(Counter)
    medians, p90s, req_rates = [], [], []
    all_gaps = defaultdict(list)
    for i, (p, request) in enumerate(zip(paths, cohort)):
        block = p.parents[2]
        commit = commits.get(block)
        if commit is None:
            commit = commits[block] = read_json(block/'commit.json')
        if sha_file(p) != commit['files'][str(p.relative_to(block))]:
            raise ValueError('Diagnostic file SHA differs from its sealed block')
        row = read_json(p)
        if (row['index'], row['request_id'], row['category']) != (i, request['id'], request['category']):
            raise ValueError('Diagnostic row differs from fixed cohort order')
        stats = row['analysis']
        counts = Counter(stats['counts'])
        if counts['targets'] != row['decode_steps']*25 or sum(counts['outcome_'+s] for s in OUTCOMES) != counts['targets']:
            raise ValueError('Outcome totals differ from actual decode coverage')
        total.update(counts)
        for field, values in stats['gap_ns'].items():
            all_gaps[field].extend(values)
        for layer, values in stats['by_layer'].items():
            layers[int(layer)].update(values)
        row_out = {k: row[k] for k in ('index', 'request_id', 'category', 'decode_steps')}
        row_out.update({k: stats[k] for k in ('clock_valid', 'clock_failure_reason', 'copy_median_ns',
                                               'copy_p90_ns', 'decode_copies', 'decode_prefetch_copies')})
        row_out.update(counts)
        rows.append(row_out)
        if stats['copy_median_ns'] is not None:
            medians.append(stats['copy_median_ns'])
            p90s.append(stats['copy_p90_ns'])
        if counts['targets']:
            req_rates.append(counts['outcome_screened_opening']/counts['targets'])
    n, screened, p90 = total['targets'], total['outcome_screened_opening'], total['screened_gap_p90']
    result = root/'report'
    result.mkdir(exist_ok=True)
    # Missing count keys represent zero occurrences; missing physical observations stay blank.
    keys = set(total)
    for row in rows:
        for key in keys:
            row.setdefault(key, 0)
    _write_rows(result/'by_request.csv', rows)
    _write_rows(result/'by_layer.csv', [dict(layer=l, **{k: layers[l][k] for k in sorted(keys)})
                                        for l in range(2, 27)])
    gap_percentiles = {}
    for field in ('max_gpu_gap_ns','max_screened_gap_ns'):
        ordered = sorted(all_gaps[field])
        gap_percentiles[field] = dict(n=len(ordered), p50=_quantile(ordered, .5),
                                      p95=_quantile(ordered, .95), max=max(ordered, default=None))
    atomic_json(result/'summary.json', dict(gap_percentiles_ns=gap_percentiles, requests=len(rows), counts=total,
                clock_valid_requests=sum(r['clock_valid'] for r in rows),
                request_equal_screened_rate=statistics.fmean(req_rates) if req_rates else None,
                request_median_copy_ns=statistics.median(medians) if medians else None,
                request_median_p90_copy_ns=statistics.median(p90s) if p90s else None))
    if screened:
        conclusion = (f'观测到 {screened:,} 个目标层事件满足保守的空档筛选，占所有预测的 {_pct(screened,n)}。'
                      f'其中 {total["selected_second_screened_median"]:,} 次的第二个缺失候选后来被真实 Gate 选中。')
    else:
        conclusion = '此次没有事件通过保守的整笔复制空档筛选。未确定和缺少观测的事件保留在下表。'
    lines = ['# WildChat 80 题提前一层预取的 H2D 空档诊断', '', conclusion, '',
             f'按已冻结的原顺序执行 80 题，包含 {sum(r["decode_steps"] for r in rows):,} 个真实 decode、'
             f'{n:,} 个物理层 2–26 的预测。跨 Token 专家权重复用关闭，CPU 局部预测和单在途预取沿用原配置。'
             f'仅计专家复制流，存在有效时钟校准的请求为 {sum(r["clock_valid"] for r in rows)}/80。', '',
             f'预测 ID 截止前已到的事件有 {total["id_before_cutoff"]:,} 个。仅看 GPU 流和 ID 出现后的完整窗口，'
             f'{total["any_gpu_gap_median"]:,}/{total["any_calibrated_on_time"]:,} 个已校准事件曾有足长连续空档，'
             '其中可包含真实需求正在准备、队列已持有复制、或实际上已预取的事件。', '',
             f'按当层实际得分顺序剔除就绪和在途专家后，有 {total["two_observed_missing"]:,} 个事件确认至少缺两个。'
             f'第二个候选实际启动 {total["second_physically_issued"]:,} 次，确认在截止前 GPU 复制结束 '
             f'{total["second_observed_complete_by_gate"]:,} 次。这里按第二候选统计，未按真实 Top-6 过滤。', '',
             '| 第二候选状态或窗口结果（互斥） | 事件数 | 占全部目标层事件 |',
             '|---|---:|---:|']
    lines += [f'| {label} | {total["outcome_"+key]:,} | {_pct(total["outcome_"+key], n)} |'
              for key, label in OUTCOMES.items()]
    lines += ['', '在第一笔已发起、第二缺失候选始终未发起且时钟可用的事件内，'
              '逐事件测量第一笔确定完成后至 Gate 截止的最大连续空档；无剩余窗口记 0。', '',
              '| 时间定义 | 事件数 | 最大连续空档的 P50 | P95 | 最大值 |',
              '|---|---:|---:|---:|---:|']
    for key, label in (('max_gpu_gap_ns','专家 H2D 流未观测到复制'),('max_screened_gap_ns','再扣除队列提交和原生需求准备')):
        bucket = gap_percentiles[key]
        values = [f'{bucket[stat]/1e6:.3f} ms' if bucket[stat] is not None else '未测'
                  for stat in ('p50','p95','max')]
        lines.append(f'| {label} | {bucket["n"]:,} | ' + ' | '.join(values) + ' |')
    lines += ['', '每请求以本次 decode 在同一固定大小专家上观测的单次复制事件时长作参照。'
              f'各请求 P50 的中位数为 {_time_text(medians)}，P90 的中位数为 {_time_text(p90s)}。'
              f'将足长门槛从本请求 P50 提高至 P90 后，仍有 {p90:,} 个事件通过，其中 '
              f'{total["selected_second_screened_p90"]:,} 次第二候选为真实需求。', '',
              '保守筛选要求第二个实际缺失候选未发起，预测 ID 与驻留检查均已完成，第一笔复制按时钟上界已完成。'
              '在剩余到真实 Gate 入口截止的窗口内扣掉所有层已观察到的 GPU 专家复制、CPU 已提交或正在提交的 FIFO 工作，'
              '以及从原生需求到该批按需复制提交完成的区间。仅最长一段连续空档与单笔复制的时长相比较。'
              '这只能确认在专家 H2D 流上存在时间窗口；同时持有目标槽及锁、线程及时唤起、整个 PCIe 链路空闲，以及干预后请求提速，均无直接观测。'
              '若第一笔未发起，本轮不会借用其窗口声称可再多搬第二笔。', '',
              '所有比较使用同请求 host 单调时钟及已校准的 CUDA 事件上下界。'
              '首先测量的是原策略在探针下的时序；事件区间含复制流实际指令，不能作无干扰吞吐测量。'
              '各层分开计数；同一段物理时间若落入多个窗口，不能累加成可节省的模型墙钟。', '',
              '[逐请求计数](by_request.csv) · [逐物理层计数](by_layer.csv) · [总体统计](summary.json)', '']
    (result/'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return result/'summary.md'
