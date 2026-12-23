"""Reporting for the equal-capacity FIFO64/LRU64 CPU replay.

Consumes completed local CSVs only. The owner is responsible for the resource
budget, source receipts and recording the resulting report hash.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path
import random
import statistics
import tempfile
import os


ARMS = ('fifo64', 'lru64')
TIMING_FIELDS = ('prediction_mean_us', 'token_mean_ms',
                 'commit_mean_ms', 'request_replay_ms')


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def _number(value, *, probability=False):
    result = float(value)
    _require(math.isfinite(result) and result >= 0
             and (not probability or result <= 1), 'Invalid reported number')
    return result


def _quantile(values, fraction):
    _require(bool(values), 'No samples for quantile')
    at = fraction * (len(values) - 1)
    low, high = math.floor(at), math.ceil(at)
    return values[low] + (values[high] - values[low]) * (at - low)


def _atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _quality(rows):
    indexed = {}
    for row in rows:
        key = row['arm'], row['scope'], row['layer_span']
        _require(key not in indexed and key[0] in ARMS, 'Duplicate or unknown quality row')
        for name in ('recall_at_6', 'exact_match', 'fallback_rate'):
            _number(row[name], probability=True)
        indexed[key] = row
    for arm in ARMS:
        for span in ('layer1', 'layers2_26', 'layers1_26'):
            item = indexed[arm, 'main', span]
            _require(int(item['requests']) == 80, 'Main quality must cover 80 requests')
    return indexed


def _timing(trials, event_path):
    """Request-equal means, pooled event quantiles and paired request CIs."""
    grouped = {arm: {} for arm in ARMS}
    trial_steps = {}
    for row in trials:
        arm, request, round_no = row['arm'], row['request_id'], int(row['round'])
        _require(arm in grouped and round_no in (0, 1, 2), 'Unknown timing arm or round')
        entries = grouped[arm].setdefault(request, {})
        _require(round_no not in entries, 'Repeated timing trial')
        _require(int(row['decode_steps']) > 0, 'Timing request has no decode')
        entries[round_no] = {key: _number(row[key]) for key in TIMING_FIELDS}
        trial_steps[arm, request, round_no] = int(row['decode_steps'])
    requests = sorted(grouped[ARMS[0]])
    _require(len(requests) == 5 and set(requests) == set(grouped[ARMS[1]]),
             'Expected the same five timing requests in both arms')
    _require(len(trials) == 30 and all(set(rounds) == {0, 1, 2}
             for arm in ARMS for rounds in grouped[arm].values()),
             'Expected three rounds for each arm and request')
    for request in requests:
        _require(len({trial_steps[arm, request, round_no]
                      for arm in ARMS for round_no in range(3)}) == 1,
                 'Timing decode lengths differ')
    by_request = {arm: {request: {key: statistics.mean(grouped[arm][request][r][key]
                  for r in range(3)) for key in TIMING_FIELDS}
                  for request in requests} for arm in ARMS}
    summary = {arm: {key: statistics.mean(by_request[arm][request][key]
                for request in requests) for key in TIMING_FIELDS} for arm in ARMS}

    events = {arm: [] for arm in ARMS}
    seen = set()
    with gzip.open(event_path, 'rt', encoding='utf-8', newline='') as stream:
        for event in csv.DictReader(stream):
            arm = event['arm']
            request = event.get('request_id', event.get('rid'))
            round_no = int(event['round'])
            step = int(event.get('decode_step', event.get('step')))
            layer = int(event.get('target_layer', event.get('target')))
            identity = arm, request, round_no, step, layer
            key = arm, request, round_no
            _require(key in trial_steps and 0 <= step < trial_steps[key]
                     and 1 <= layer <= 26 and identity not in seen,
                     'Invalid or repeated timing event')
            seen.add(identity)
            events[arm].append(_number(event['prediction_us']))
    _require(len(seen) == sum(trial_steps.values()) * 26,
             'Incomplete prediction timing events')
    for arm in ARMS:
        values = sorted(events[arm])
        summary[arm].update(prediction_event_p50_us=_quantile(values, .5),
                            prediction_event_p95_us=_quantile(values, .95),
                            prediction_event_count=len(values))

    comparisons = {}
    for key in TIMING_FIELDS:
        pairs = [(by_request[ARMS[0]][request][key], by_request[ARMS[1]][request][key])
                 for request in requests]
        baseline = statistics.mean(a for a, _ in pairs)
        candidate = statistics.mean(b for _, b in pairs)
        rng = random.Random(17)
        differences, relative = [], []
        for _ in range(2000):
            sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
            a = statistics.mean(x for x, _ in sample)
            b = statistics.mean(y for _, y in sample)
            differences.append(b - a)
            if a > 0:
                relative.append((b / a - 1) * 100)
        differences.sort()
        relative.sort()
        comparisons[key] = dict(baseline=baseline, candidate=candidate,
            difference=candidate - baseline,
            ci95_low=_quantile(differences, .025), ci95_high=_quantile(differences, .975),
            relative_difference_percent=(candidate / baseline - 1) * 100 if baseline > 0 else None,
            relative_ci95_low_percent=_quantile(relative, .025) if relative else None,
            relative_ci95_high_percent=_quantile(relative, .975) if relative else None)
    return summary, dict(schema='equal-capacity-fifo64-lru64-timing-paired-v1',
        baseline='fifo64', candidate='lru64', requests=requests, rounds_per_request=3,
        draws=2000, seed=17, unit='complete request resampled after averaging its three rounds',
        relative_definition='ratio of request-equal candidate mean to baseline mean minus one',
        by_request=by_request, metrics=comparisons)


def render(root):
    """Write the completed local report and timing bootstrap; return paths."""
    root = Path(root)
    quality = _quality(_csv(root / 'quality/summary.csv'))
    pairs = _csv(root / 'quality/paired.csv')
    timing, paired_timing = _timing(_csv(root / 'timing/trials.csv'), root / 'timing/events.csv.gz')
    with (root / 'quality/complete.json').open(encoding='utf-8') as stream:
        proof = json.load(stream)
    _require(proof.get('passed') is True and proof.get('requests') == 80,
             'Completed 80-request quality proof required')
    main = {arm: quality[arm, 'main', 'layers1_26'] for arm in ARMS}
    _require(main['fifo64']['n_events'] == main['lru64']['n_events'], 'Quality event counts differ')
    quality_pairs = {(row['scope'], row['layer_span'], row['metric']): row for row in pairs}
    _require(len(quality_pairs) == len(pairs), 'Repeated quality comparison')
    selected = {name: quality_pairs['main', 'layers1_26', name]
                for name in ('recall_at_6', 'exact_match', 'fallback_rate')}
    for metric, row in selected.items():
        _require(abs(float(row['baseline']) - float(main['fifo64'][metric])) < 1e-14
                 and abs(float(row['candidate']) - float(main['lru64'][metric])) < 1e-14,
                 'Paired quality values differ from summary')
    fine = {arm: int(proof['states'][arm]['fine_preallocated_payload_bytes']) for arm in ARMS}
    coarse = {arm: int(proof['states'][arm]['borrowed_coarse_payload_bytes']) for arm in ARMS}
    _require(fine['fifo64'] == fine['lru64'] and coarse['fifo64'] == coarse['lru64']
             and all(int(proof['states'][arm]['fine_capacity']) == 64 for arm in ARMS),
             'The FIFO64/LRU64 experiment must use equal payload capacity')

    lines = ['# 相同64条细库：FIFO与LRU对照', '',
        '固定同一1000条抽样粗库、同一80条WildChat请求及八类交替顺序；物理层1–26，每层只做一次局部联合预测。主集排除首个decode。', '',
        '两组细库均为64条，初始为空，跨请求保留，只提交已完整结束的真实Token。LRU在某层检索选中细库记录时刷新访问位置；FIFO按插入次序淘汰。本轮只改变细库替换策略。', '',
        '|方案|Recall@6|完整Top-6命中率|预测均值 μs|预测P50 μs|预测P95 μs|每Token回放 ms|细库数值 MB|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        q, t = main[arm], timing[arm]
        lines.append(f"|{arm}|{float(q['recall_at_6'])*100:.4f}%|{float(q['exact_match'])*100:.4f}%|"
                     f"{t['prediction_mean_us']:.3f}|{t['prediction_event_p50_us']:.3f}|"
                     f"{t['prediction_event_p95_us']:.3f}|{t['token_mean_ms']:.4f}|{fine[arm]/1e6:.3f}|")
    lines += ['', '准确率先在请求内对层等权，再在类别内对请求等权，最后八类等权。下表为LRU64−FIFO64的请求级、类别分层2000次bootstrap，seed17；差值单位为百分点。', '',
              '|指标|差值|95%区间|', '|---|---:|---:|']
    labels = {'recall_at_6': 'Recall@6', 'exact_match': '完整Top-6命中率', 'fallback_rate': '回退率'}
    for key, row in selected.items():
        lines.append(f"|{labels[key]}|{float(row['difference'])*100:+.5f}|"
                     f"[{float(row['ci95_low'])*100:+.5f}, {float(row['ci95_high'])*100:+.5f}]|")
    lines += ['', '## 回放耗时', '',
        '固定5条请求，每组3轮；先在每请求内平均三轮，再对五请求等权。P50/P95来自全部预测事件，不是逐轮分位数的平均。每Token独立墙钟包含真实分支维护、预测及在线提交；分项不相加替代总墙钟。', '',
        '|耗时指标|LRU64−FIFO64|请求级95%区间|相对变化|', '|---|---:|---:|---:|']
    timing_labels = {'prediction_mean_us': ('单次预测', 'μs'), 'token_mean_ms': ('每Token回放', 'ms'),
                     'commit_mean_ms': ('Token提交', 'ms'), 'request_replay_ms': ('完整请求的预测器回放', 'ms')}
    for key, (label, unit) in timing_labels.items():
        v = paired_timing['metrics'][key]
        percent = '未定义' if v['relative_difference_percent'] is None else f"{v['relative_difference_percent']:+.3f}%"
        lines.append(f"|{label}|{v['difference']:+.4f} {unit}|"
                     f"[{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] {unit}|{percent}|")
    lines += ['', '耗时区间按整条请求配对重采样2000次，seed17，保留请求内三轮结果。只有五条计时请求，区间只描述当前机器和固定请求条件。', '',
        '## 分层与内存', '',
        '|物理层范围|FIFO64 Recall@6|LRU64 Recall@6|FIFO64完整命中率|LRU64完整命中率|',
        '|---|---:|---:|---:|---:|']
    for span, label in (('layer1', '第1层'), ('layers2_26', '第2–26层'), ('layers1_26', '第1–26层')):
        a, b = quality['fifo64', 'main', span], quality['lru64', 'main', span]
        lines.append(f"|{label}|{float(a['recall_at_6'])*100:.4f}%|{float(b['recall_at_6'])*100:.4f}%|"
                     f"{float(a['exact_match'])*100:.4f}%|{float(b['exact_match'])*100:.4f}%|")
    lines += ['', f"两组共享粗库数值载荷{coarse['fifo64']/1e6:.3f} MB；每组64条细库数值载荷均为{fine['fifo64']/1e6:.3f} MB。"
              '标记、Python元数据和工作区另计，完整状态见quality/complete.json；worker的RSS/PSS包含共享库和运行环境，不能直接当作单方案增量。', '',
        '## 验证与限制', '',
        'FIFO64复现原有逐请求逐层指标；计时路径另作逐事件候选、回退、BF16预测状态和CPU专家ID一致性检查。准确率使用全部80条；计时使用其中固定5条。', '',
        '当前80条验证请求已用于开发比较，不能作为全新独立确认集。本轮是CPU预测器离线回放，时间包含预测与历史维护；没有测量真实模型decode、专家H2D搬运、GPU就绪率或端到端吞吐。准确率或回放耗时改善不能直接等同于模型推理加速。', '',
        '数据文件：[质量汇总](../quality/summary.csv)、[质量配对区间](../quality/paired.csv)、[计时轮次](../timing/trials.csv)、[计时配对区间](../timing/paired.json)。', '']
    paired_path = root / 'timing/paired.json'
    report_path = root / 'report/RESULTS.zh.md'
    _atomic(paired_path, json.dumps(paired_timing, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n')
    _atomic(report_path, '\n'.join(lines))
    return dict(report_path=str(report_path), timing_paired_path=str(paired_path),
                timing=timing, quality={arm: main[arm] for arm in ARMS})
