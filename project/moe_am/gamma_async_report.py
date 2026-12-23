"""Evidence-preserving reporting for the five-arm gamma-only comparison.

All times entering ``summarize_trials`` are milliseconds from one request's
tokenization start.  ``summarize_delivery`` accepts CPU monotonic timestamps
and CUDA event *offsets* relative to a separately calibrated CUDA anchor.
No CUDA/CPU timestamp is subtracted without valid origin bounds.  Profiling
intervals must be classified kernel intervals on one verified timebase.

This is intentionally independent of the model and runner.  It does not read
old timing results or manufacture data for missing experimental stages.
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


METHODS = ('Pure', 'A-S', 'B-S', 'B-A', 'B-C')
PREDICTING = METHODS[1:]
LAYERS = tuple(range(2, 27))
REQUEST_IDS = ('gsm8k:test:642', 'gsm8k:test:504', 'gsm8k:test:4',
               'gsm8k:test:426', 'gsm8k:test:363')
ROUNDS = 3
CONTRASTS = (('rms_saving', 'A-S', 'B-S'),
             ('gpu_async_saving', 'B-S', 'B-A'),
             ('gpu_async_overhead', 'B-A', 'Pure'),
             ('cpu_minus_gpu_async', 'B-C', 'B-A'),
             ('cpu_async_overhead', 'B-C', 'Pure'))


def _number(value, name, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} is below its minimum')
    return value


def _integer(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def quantile(values, q):
    if not values or not 0 <= q <= 1:
        raise ValueError('quantile requires data and 0 <= q <= 1')
    ordered = sorted(_number(v, 'quantile value') for v in values)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def frozen_schedule(request_ids=REQUEST_IDS, *, seed=17, rounds=ROUNDS):
    """Seeded base order, rotated across request index and round."""
    ids = tuple(request_ids)
    if len(ids) != 5 or len(set(ids)) != 5 or type(rounds) is not int or rounds != 3:
        raise ValueError('Expected five distinct requests and three rounds')
    base = list(METHODS)
    random.Random(seed).shuffle(base)
    return [dict(request_id=rid, round=r, order=base[(i+r) % len(base):] + base[:(i+r) % len(base)])
            for r in range(rounds) for i, rid in enumerate(ids)]


def _trial_index(trials, request_ids=REQUEST_IDS, rounds=ROUNDS):
    """Fail closed on incomplete, duplicate, or incomparable timing trials."""
    request_ids = tuple(request_ids)
    if len(request_ids) != 5 or len(set(request_ids)) != 5 or rounds != 3:
        raise ValueError('Expected five requests and three rounds')
    expected = {(rid, rnd, method) for rid in request_ids for rnd in range(rounds) for method in METHODS}
    index = {}
    for trial in trials:
        if not isinstance(trial, dict):
            raise ValueError('Trial must be an object')
        key = (trial.get('request_id'), trial.get('round'), trial.get('method'))
        if key not in expected or key in index or trial.get('passed') is not True:
            raise ValueError(f'Unexpected, duplicate or unsuccessful trial: {key}')
        for field in ('request_complete_ms', 'text_ready_ms', 'tail_drain_ms', 'prefill_ms', 'decode_ms'):
            _number(trial.get(field), field, minimum=0)
        if trial['request_complete_ms'] <= 0 or trial['text_ready_ms'] > trial['request_complete_ms']:
            raise ValueError('Invalid complete/text-ready boundaries')
        # text-ready and complete use the same origin; 0.1ms allows serialization rounding.
        if abs(trial['text_ready_ms'] + trial['tail_drain_ms'] - trial['request_complete_ms']) > .1:
            raise ValueError('Tail drain does not cover the text-ready to completion interval')
        steps = _integer(trial.get('decode_forwards'), 'decode_forwards', minimum=1)
        if steps > 64:
            raise ValueError('Decode exceeds the frozen request limit')
        ids = trial.get('generated_token_ids')
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError('Generated token IDs must be recorded')
        if not isinstance(trial.get('stop_reason'), str) or not trial['stop_reason']:
            raise ValueError('Stop reason is required')
        signature = trial.get('native_expert_sha256')
        if (not isinstance(signature, str) or len(signature) != 64
                or any(c not in '0123456789abcdef' for c in signature)):
            raise ValueError('Native expert path SHA-256 is required')
        for field in ('prediction_submitted', 'prediction_completed', 'prediction_failed', 'prediction_pending'):
            _integer(trial.get(field), field)
        count = 0 if key[2] == 'Pure' else steps * len(LAYERS)
        if (trial['prediction_submitted'] != count or trial['prediction_completed'] != count
                or trial['prediction_failed'] or trial['prediction_pending']):
            raise ValueError('Prediction count, failure or drain invariant differs')
        index[key] = trial
    if set(index) != expected:
        raise ValueError(f'Complete matched trials required: {len(index)}/{len(expected)}')
    for rid in request_ids:
        trials_for_request = [index[(rid, rnd, method)] for rnd in range(rounds) for method in METHODS]
        truth = trials_for_request[0]
        for trial in trials_for_request[1:]:
            if any(trial[k] != truth[k] for k in ('generated_token_ids', 'stop_reason',
                                                   'native_expert_sha256', 'decode_forwards')):
                raise ValueError(f'Real generation or native route changed for {rid}')
    return index


def _paired(values, *, seed=17, draws=2000):
    if len(values) != 5 or draws != 2000:
        raise ValueError('Use five independent requests and 2,000 bootstrap draws')
    values = [_number(x, 'paired value') for x in values]
    rng = random.Random(seed)
    boot = [statistics.mean(rng.choice(values) for _ in values) for _ in range(draws)]
    return {'mean': statistics.mean(values), 'bootstrap_95': [quantile(boot, .025), quantile(boot, .975)],
            'requests': len(values), 'draws': draws, 'seed': seed}


def summarize_trials(trials, request_ids=REQUEST_IDS):
    """Request-equal summaries; repetitions are averaged inside each request."""
    index = _trial_index(trials, request_ids)
    request_ids = tuple(request_ids)
    metrics = ('request_complete_ms', 'text_ready_ms', 'tail_drain_ms', 'prefill_ms', 'decode_ms')
    per_request = {}
    for method in METHODS:
        for rid in request_ids:
            group = [index[(rid, rnd, method)] for rnd in range(ROUNDS)]
            metrics_by_request = {field: statistics.mean(t[field] for t in group) for field in metrics}
            metrics_by_request['decode_ms_per_token'] = statistics.mean(t['decode_ms']/t['decode_forwards'] for t in group)
            per_request[(method, rid)] = metrics_by_request
    arms = {}
    for method in METHODS:
        arms[method] = {}
        for field in (*metrics, 'decode_ms_per_token'):
            values = [per_request[(method, rid)][field] for rid in request_ids]
            arms[method][field] = {'mean': statistics.mean(values), 'p50': quantile(values, .5), 'p95': quantile(values, .95),
                                   'quantile_scope': 'five request means; each mean covers three rounds'}
        pure = [per_request[('Pure', rid)]['request_complete_ms'] for rid in request_ids]
        current = [per_request[(method, rid)]['request_complete_ms'] for rid in request_ids]
        arms[method]['relative_to_pure_percent'] = 100 * (statistics.mean(current)/statistics.mean(pure) - 1)
    contrasts = {}
    for name, left, right in CONTRASTS:
        deltas = [per_request[(left, rid)]['request_complete_ms'] - per_request[(right, rid)]['request_complete_ms']
                  for rid in request_ids]
        contrasts[name] = {'expression': f'{left} - {right}', 'unit': 'ms', **_paired(deltas)}
    denominator = arms['B-S']['request_complete_ms']['mean'] - arms['Pure']['request_complete_ms']['mean']
    h = None if denominator <= 0 else (arms['B-S']['request_complete_ms']['mean'] - arms['B-A']['request_complete_ms']['mean']) / denominator
    return {'scope': 'five independent requests; each averaged over three rounds; same worker only',
            'arms': arms, 'contrasts': contrasts, 'gpu_exposed_overhead_reduction_h': h,
            'h_reason': 'B-S is not slower than Pure' if h is None else None,
            'per_request': {f'{method}|{rid}': value for (method, rid), value in per_request.items()}}


def delivery_bounds(event):
    """Explicit cross-clock latency/slack intervals; never substitute a zero."""
    cpu_start = event.get('cpu_e0_submit_ns')
    cpu_ready = event.get('cpu_id_ready_ns')
    result = {'submit_to_cpu_id_ns': None, 'gpu_e0_to_cpu_id_low_ns': None,
              'gpu_e0_to_cpu_id_high_ns': None, 'slack_low_ns': None,
              'slack_high_ns': None, 'classification': 'unmeasured', 'reason': None}
    if cpu_start is not None and cpu_ready is not None:
        _integer(cpu_start, 'cpu_e0_submit_ns'); _integer(cpu_ready, 'cpu_id_ready_ns')
        if cpu_ready < cpu_start:
            raise ValueError('CPU ID cannot be available before CPU submission')
        result['submit_to_cpu_id_ns'] = cpu_ready-cpu_start
    clock = event.get('clock')
    if not isinstance(clock, dict) or clock.get('valid') is not True:
        result['reason'] = 'missing_or_invalid_clock_calibration'
        return result
    low = _integer(clock.get('origin_low_ns'), 'origin_low_ns')
    high = _integer(clock.get('origin_high_ns'), 'origin_high_ns')
    if high < low:
        raise ValueError('Clock origin bounds are reversed')
    if cpu_ready is None:
        result['reason'] = 'cpu_id_ready_not_recorded'
        return result
    e0 = event.get('gpu_e0_offset_ns')
    if e0 is not None:
        _integer(e0, 'gpu_e0_offset_ns')
        result['gpu_e0_to_cpu_id_low_ns'] = cpu_ready-(high+e0)
        result['gpu_e0_to_cpu_id_high_ns'] = cpu_ready-(low+e0)
        if result['gpu_e0_to_cpu_id_high_ns'] < 0:
            raise ValueError('ID delivery precedes GPU trigger outside clock uncertainty')
    gate = event.get('gpu_target_gate_offset_ns')
    if gate is None:
        result['reason'] = 'target_gate_marker_not_recorded'
        return result
    _integer(gate, 'gpu_target_gate_offset_ns')
    if e0 is not None and gate < e0:
        raise ValueError('Target Gate precedes E0 on the GPU timebase')
    slack_low, slack_high = low+gate-cpu_ready, high+gate-cpu_ready
    result.update(slack_low_ns=slack_low, slack_high_ns=slack_high,
                  classification='on_time' if slack_low > 0 else 'late' if slack_high < 0 else 'uncertain')
    return result


def summarize_delivery(events, trials, request_ids=REQUEST_IDS):
    """Validate complete per-target coverage and report per-layer bounds."""
    index = _trial_index(trials, request_ids)
    expected = {(rid, rnd, method, step, layer)
                for (rid, rnd, method), trial in index.items() if method in PREDICTING
                for step in range(trial['decode_forwards']) for layer in LAYERS}
    event_map = {}
    for event in events:
        key = (event.get('request_id'), event.get('round'), event.get('method'),
               event.get('decode_step'), event.get('target_layer'))
        if key not in expected or key in event_map:
            raise ValueError(f'Unexpected or duplicate delivery event: {key}')
        event_map[key] = {**event, **delivery_bounds(event)}
    if set(event_map) != expected:
        raise ValueError(f'Complete delivery coverage required: {len(event_map)}/{len(expected)}')
    groups = defaultdict(list)
    for event in event_map.values():
        groups[(event['method'], event['target_layer'])].append(event)
    layers = []
    for (method, layer), rows in sorted(groups.items()):
        counts = Counter(row['classification'] for row in rows)
        row = {'method': method, 'target_layer': layer, 'events': len(rows),
               **{name+'_count': counts[name] for name in ('on_time', 'late', 'uncertain', 'unmeasured')}}
        for name in ('on_time', 'late', 'uncertain', 'unmeasured'):
            row[name+'_fraction'] = counts[name]/len(rows)
        for metric in ('submit_to_cpu_id_ns', 'gpu_e0_to_cpu_id_low_ns', 'gpu_e0_to_cpu_id_high_ns',
                       'slack_low_ns', 'slack_high_ns'):
            values = [x[metric] for x in rows if x[metric] is not None]
            row[metric+'_count'] = len(values)
            for label, q in (('p05', .05), ('p50', .5), ('p95', .95)):
                row[metric+'_'+label] = quantile(values, q) if values else None
        layers.append(row)
    return {'events': list(event_map.values()), 'per_layer': layers,
            'scope': 'includes first decode and all rounds; counts are not independent requests'}


def interval_union(intervals):
    """Normalize arbitrary overlapping half-open [start,end) intervals."""
    normalized = []
    for item in intervals:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError('Each interval must contain start and end')
        start = _number(item[0], 'interval start'); end = _number(item[1], 'interval end')
        if end < start:
            raise ValueError('Interval end precedes start')
        if end > start:
            normalized.append((start, end))
    result = []
    for start, end in sorted(normalized):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def interval_overlap(left, right):
    """Return union durations and the intersection of those two unions."""
    a, b = interval_union(left), interval_union(right)
    i = j = 0
    intersection = 0
    while i < len(a) and j < len(b):
        intersection += max(0, min(a[i][1], b[j][1])-max(a[i][0], b[j][0]))
        if a[i][1] <= b[j][1]: i += 1
        else: j += 1
    return {'left_union_ns': sum(e-s for s, e in a), 'right_union_ns': sum(e-s for s, e in b),
            'intersection_ns': intersection}


def summarize_profile(profile):
    """Only verified kernel/activity trace intervals can establish overlap."""
    mode = profile.get('method')
    if mode not in ('B-A', 'B-C'):
        raise ValueError('Overlap profile must be GPU or CPU async method')
    result = {'method': mode, 'measured': False, 'gpu_prediction_overlap_rate': None,
              'cpu_gpu_overlap_rate': None, 'd2h_overlap_rate': None, 'reason': None}
    if profile.get('trace_verified') is not True or profile.get('same_clock_domain') is not True:
        result['reason'] = 'trace_or_cross_device_clock_not_verified'
        return result
    model = profile.get('model_gpu_kernel_intervals')
    if not isinstance(model, list) or not model:
        result['reason'] = 'model_kernel_intervals_missing'
        return result
    if mode == 'B-A':
        if profile.get('distinct_gpu_streams_verified') is not True:
            result['reason'] = 'distinct_gpu_streams_not_verified'
            return result
        prediction = profile.get('predict_gpu_kernel_intervals')
        if not isinstance(prediction, list) or not prediction:
            result['reason'] = 'prediction_kernel_intervals_missing'
            return result
        overlap = interval_overlap(model, prediction)
        if overlap['right_union_ns'] <= 0:
            result['reason'] = 'empty_prediction_kernel_union'
            return result
        result['gpu_prediction_overlap_rate'] = overlap['intersection_ns']/overlap['right_union_ns']
        result['gpu_prediction_intervals'] = overlap
    else:
        prediction = profile.get('predict_cpu_compute_intervals')
        if not isinstance(prediction, list) or not prediction:
            result['reason'] = 'cpu_prediction_compute_intervals_missing'
            return result
        overlap = interval_overlap(model, prediction)
        if overlap['right_union_ns'] <= 0:
            result['reason'] = 'empty_cpu_prediction_compute_union'
            return result
        result['cpu_gpu_overlap_rate'] = overlap['intersection_ns']/overlap['right_union_ns']
        result['cpu_prediction_intervals'] = overlap
    if isinstance(profile.get('d2h_copy_intervals'), list) and profile['d2h_copy_intervals']:
        copy = interval_overlap(model, profile['d2h_copy_intervals'])
        if copy['right_union_ns']:
            result['d2h_overlap_rate'] = copy['intersection_ns']/copy['right_union_ns']
            result['d2h_intervals'] = copy
    result['measured'] = True
    return result


def _csv(path, fields, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({name: '' if row.get(name) is None else row[name] for name in fields})


def write_report(output, *, trials=None, events=None, profiles=None):
    """Write an honest subset; absent stages produce headers and '未测'.

    Data supplied for a stage must meet its full coverage and validity contract;
    failure raises before creating the destination directory.
    """
    output = Path(output)
    if output.exists(): raise FileExistsError('Refuse to overwrite report')
    if events is not None and trials is None:
        raise ValueError('Delivery events require the corresponding complete trials')
    timing = summarize_trials(trials) if trials is not None else None
    delivery = summarize_delivery(events, trials) if events is not None else None
    overlap = [summarize_profile(item) for item in profiles] if profiles is not None else None
    output.mkdir(parents=True)
    trial_fields = ('request_id','round','method','request_complete_ms','text_ready_ms','tail_drain_ms',
                    'prefill_ms','decode_ms','decode_forwards','prediction_submitted','prediction_completed',
                    'prediction_failed','prediction_pending','peak_pending')
    _csv(output/'request_latency.csv', trial_fields, trials or [])
    event_fields = ('request_id','round','method','decode_step','target_layer','cpu_e0_submit_ns',
                    'cpu_id_ready_ns','submit_to_cpu_id_ns','gpu_e0_to_cpu_id_low_ns',
                    'gpu_e0_to_cpu_id_high_ns','slack_low_ns','slack_high_ns','classification','reason',
                    'fallback_reason','queue_wait_ns')
    _csv(output/'prediction_delivery.csv', event_fields, delivery['events'] if delivery else [])
    layer_fields = ['method','target_layer','events']
    for name in ('on_time','late','uncertain','unmeasured'):
        layer_fields.extend((name+'_count',name+'_fraction'))
    for name in ('submit_to_cpu_id_ns','gpu_e0_to_cpu_id_low_ns','gpu_e0_to_cpu_id_high_ns',
                 'slack_low_ns','slack_high_ns'):
        layer_fields.extend(name+'_'+tail for tail in ('count','p05','p50','p95'))
    _csv(output/'per_layer_slack.csv', layer_fields, delivery['per_layer'] if delivery else [])
    _csv(output/'queue_and_backpressure.csv', ('request_id','round','method','peak_pending',
         'backpressure_count','backpressure_ms','prediction_submitted','prediction_completed','prediction_pending'), trials or [])
    memories = [{**{k:t.get(k) for k in ('request_id','round','method')}, **(t.get('memory') or {})} for t in (trials or [])]
    _csv(output/'memory_comparison.csv', ('request_id','round','method','cpu_rss_bytes','cpu_pss_bytes',
         'gpu_allocated_bytes','gpu_reserved_bytes','gpu_peak_allocated_bytes','gpu_peak_reserved_bytes'), memories)
    with (output/'overlap_trace_summary.json').open('x',encoding='utf-8') as stream:
        json.dump({'status':'measured' if overlap is not None else 'unmeasured', 'profiles':overlap}, stream,
                  ensure_ascii=False, indent=2, allow_nan=False)
    with (output/'timing_summary.json').open('x',encoding='utf-8') as stream:
        json.dump({'status':'measured' if timing is not None else 'unmeasured', 'timing':timing}, stream,
                  ensure_ascii=False, indent=2, allow_nan=False)
    lines = ['# gamma-only 五组实验：系统测量', '',
             '完整请求：'+('已完成同轮五组 75 次请求。' if timing else '未测。'),
             '逐事件交付和截止：'+('已记录。' if delivery else '未测。'),
             '重叠 trace：'+('已提供；各 profile 的 measured 字段决定是否可解释。' if overlap is not None else '未测。'),
             '准确率由独立 50 请求回放结果提供；本报告不会从计时推断准确率。',
             '每个请求的三轮先平均；独立请求数为五，bootstrap 仅描述本次条件。']
    if timing:
        lines += ['', '| 组别 | 完整请求均值 ms | 相对 Pure |', '|---|---:|---:|']
        for name in METHODS:
            arm = timing['arms'][name]
            lines.append(f"| {name} | {arm['request_complete_ms']['mean']:.3f} | {arm['relative_to_pure_percent']:+.3f}% |")
    (output/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {'timing_measured': timing is not None, 'delivery_measured': delivery is not None,
            'overlap_supplied': overlap is not None}
