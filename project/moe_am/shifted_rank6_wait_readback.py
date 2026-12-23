"""Reconcile all-layer attribution using adjacent events on the same CUDA stream."""

from bisect import bisect_right
from collections import Counter
import gzip
import json
from math import inf
from pathlib import Path
from statistics import fmean, median

from . import shifted_rank6_wait_causes as run
from .cache_followup_queue import usable
from .common import atomic_json, read_json, sha_file
from .gap80_probe import EVENT_RESOLUTION_NS, EventClock


class Gaps:
    def __init__(self, copies):
        self.intervals = [(-inf, -inf, *copies[0]['host_start_bounds_ns'], inf, inf)]
        for left, right in zip(copies, copies[1:]):
            duration = right['gpu_start_ns'] - left['gpu_end_ns']
            if duration < -EVENT_RESOLUTION_NS:
                raise ValueError('Physical copies departed from the recorded single-stream order')
            pad = EventClock.padding(duration) + EVENT_RESOLUTION_NS
            self.intervals.append((*left['host_end_bounds_ns'], *right['host_start_bounds_ns'],
                                   max(0, duration-pad), max(0, duration+pad)))
        self.intervals.append((*copies[-1]['host_end_bounds_ns'], inf, inf, inf, inf))
        self.ends = []
        for _, _, _, end, _, _ in self.intervals:
            self.ends.append(max(self.ends[-1] if self.ends else -inf, end))
        self.future_starts = [0] * len(self.intervals)
        earliest = inf
        for i in range(len(self.intervals)-1, -1, -1):
            earliest = min(earliest, self.intervals[i][0])
            self.future_starts[i] = earliest

    def bounds(self, start, stop):
        lo, hi = 0, 0
        for i in range(bisect_right(self.ends, start), len(self.intervals)):
            if self.future_starts[i] >= stop:
                break
            a, b, c, d, duration_lo, duration_hi = self.intervals[i]
            # Overlap length is bounded jointly by the CUDA gap duration,
            # the ends of the CPU window, and the calibrated endpoints.
            lo = max(lo, min(stop-start, duration_lo, stop-b, c-start))
            hi = max(hi, min(stop-start, duration_hi, stop-a, d-start))
        return lo, hi


def refine(trace):
    copies = trace['copies']
    if not copies or not trace['copy_bounds_valid']:
        return 0
    gaps, windows = Gaps(copies), {}
    changes = 0
    for row in trace['misses']:
        previous = row['idle_bounds_ns']
        if previous is None:
            continue
        key = row['step'], row['layer']
        if key not in windows:
            low, high = gaps.bounds(row['ready_ns'], row['cutoff_ns'])
            windows[key] = max(previous[0], low), min(previous[1], high)
            if windows[key][0] > windows[key][1]:
                raise ValueError('Host bounds and same-stream CUDA copy gaps disagree')
        row['idle_bounds_ns'] = windows[key]
        refined = run.probe.cause(row['predicted_rank'], row['ready_ns'], row['cutoff_ns'],
                                  row['eviction_copy_id'], row['idle_bounds_ns'])
        if refined != row['cause']:
            if row['cause'] != 'unknown':
                raise ValueError('Tighter bounds reversed a previously established cause')
            changes += 1
        row['cause'] = refined
    return changes


def report():
    proof = read_json(run.ROOT/'complete.json')
    measurement = run.DIRECTORY/'measurement.json'
    run.previous.checked_outputs(run.ROOT, proof['files'])
    receipt = read_json(measurement)
    run.previous.checked_outputs(run.DIRECTORY, receipt['files'])
    owner = read_json(run.ROOT/'owners'/f'{run.STAGE}.json')
    if not proof['passed'] or not usable(Path(owner['attempt']), True):
        raise ValueError('The diagnostic lacks accepted GPU completion and resource release')
    if owner['sha256'] != sha_file(measurement):
        raise ValueError('The GPU owner and diagnostic measurement differ')

    cfg = read_json(run.DIRECTORY/'config.json')
    traces, changed = [], 0
    for i, expected in enumerate(cfg['cases'][run.FORMAT]['ids']):
        path = run.DIRECTORY/'waits'/run.FULL/f'{i:03d}.json.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            trace = json.load(stream)
        if trace['id'] != expected:
            raise ValueError('The probe result is out of the frozen request order')
        changed += refine(trace)
        traces.append(trace)

    labels = run.LABELS
    totals, layers, detail, requests = run.partition(traces, run.probe.IDLE_NS)
    count = sum(totals[k, 'copies'] for k in labels)
    total_ns = sum(totals[k, 'wait_ns'] for k in labels)
    tokens = sum(r['steps'] for r in requests)
    base = read_json(run.ROOT/'report/metrics.json')
    if count != base['demand_copies'] or total_ns != base['demand_wait_ns']:
        raise ValueError('Readback changed the measured physical copies or model waiting time')
    results = []
    for cause, label in labels.items():
        n, ns = totals[cause, 'copies'], totals[cause, 'wait_ns']
        results.append(dict(cause=cause, label=label, copies=n, copies_pct=100*n/count,
                            wait_ns=ns, wait_pct=100*ns/total_ns,
                            wait_ms_per_token=fmean(r['waits'].get(cause, 0)/(1e6*r['steps']) for r in requests)))
    durations = [c['gpu_end_ns'] - c['gpu_start_ns'] for trace in traces for c in trace['copies']
                 if c['phase'] == 'decode']
    sensitivity = []
    for limit in run.probe.IDLE_LIMITS_NS:
        counter, _, reasons, _ = run.partition(traces, limit)
        sensitivity.append(dict(minimum_idle_ms=limit/1e6, **{f'{cause}_{field}': counter[cause, field]
            for cause in labels for field in ('copies', 'wait_ns')}, idle_details={k: dict(v) for k, v in reasons.items()}))
    folder = run.ROOT/'report_refined'
    folder.mkdir(exist_ok=True)
    run.previous.csv_table(folder/'by_cause.csv', results)
    run.previous.csv_table(folder/'by_layer.csv', [dict(layer=layer, **{
        f'{cause}_{field}': layers[layer][cause, field] for cause in labels for field in ('copies', 'wait_ns')})
        for layer in run.probe.LAYERS])
    run.previous.csv_table(folder/'idle_sensitivity.csv', [{k: v for k, v in r.items() if k != 'idle_details'} for r in sensitivity])
    subtotals = dict(requests=len(requests), decode_tokens=tokens, copies=count, wait_ns=total_ns,
                     causes=results, narrowed_copy_count=changed, decode_copy_median_ns=median(durations),
                     idle_details={k: dict(v) for k, v in detail.items()}, sensitivity=sensitivity,
                     other_dependencies=base['other_dependencies'], peak_sample_bytes=base['peak_sample_bytes'])
    atomic_json(folder/'metrics.json', subtotals)

    text = ['# DeepSeek 13 GB 的全层按需等待归因', '',
            f'同序八题，覆盖物理层 1–26、{tokens:,} 个 decode Token、{tokens*26*6:,} 次真实专家需求。'
            '使用 256 槽分层 LRU、八组残差预测和原 0.20 ms 动态规则。', '',
            '| 现象 | 按需复制 | 次数占比 | GPU 等待 ms/Token | 等待占比 |',
            '|---|---:|---:|---:|---:|']
    text.extend(f"| {r['label']} | {r['copies']:,} | {r['copies_pct']:.2f}% | "
                f"{r['wait_ms_per_token']:.3f} | {r['wait_pct']:.2f}% |" for r in results)
    total_ms = sum(r['wait_ms_per_token'] for r in results)
    text += [f'| 合计 | {count:,} | 100% | {total_ms:.3f} | 100% |', '',
             f"可确认空档定义为预测 ID 交给调度器后、目标 Gate 入口截止前的连续 0.10 ms。"
             f"同一复制流的相邻 CUDA 事件约束连续空档长度，收窄 {changed:,} 次归因。"
             '剩余边界不确定项保留。', '',
             '当步预取覆盖就绪槽位造成的真实缺失优先归入换出。'
             '表中复制包括与计算重叠、耗时完全覆盖的情况，时间列只统计模型流实际等权重的部分。'
             '提交与槽位准备留在 CPU 墙钟。', '',
             f'本轮专家复制事件中位时长为 {median(durations)/1e6:.3f} ms。'
             '不同空档要求见 `idle_sensitivity.csv`，槽位、准入和优先级仍影响能否按时发出。', '',
             '这组诊断使用额外计时探针。生成结果、原生路由、预测顺序和细库状态与冻结对照一致。']
    (folder/'summary.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    atomic_json(folder/'receipt.json', dict(source_sha256=sha_file(Path(__file__)),
        original_complete_sha256=sha_file(run.ROOT/'complete.json'), measurement_sha256=sha_file(measurement),
        files={p.name: sha_file(p) for p in folder.iterdir() if p.name != 'receipt.json'}))
    return subtotals


if __name__ == '__main__':
    print(json.dumps({k: v for k, v in report().items() if k != 'sensitivity'}, ensure_ascii=False))
