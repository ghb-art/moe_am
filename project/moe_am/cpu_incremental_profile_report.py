"""Independent operation-cost report after the paired real-model campaign.

CPU monotonic intervals, native duration samples, GPU event brackets and
Kineto device activities keep separate time domains. The diagnostic covers
one request/eight decode per arm and never replaces the30 formal timings.
"""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import statistics

from .common import atomic_json, digest, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_cpu_incremental_profile_v1')
TIMING_ROOT = Path('/opt/moe/data/results/deepseek_cpu_incremental_timing_v1')
ARMS = ('demand', 'incremental')
MODES = {'demand': 'demand', 'incremental': 'background'}
LABELS = {'demand': '按需LRU', 'incremental': '增量输入CPU后台预取'}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _quantile(values, fraction):
    ordered = sorted(values)
    location = (len(ordered)-1)*fraction
    lower, upper = math.floor(location), math.ceil(location)
    return ordered[lower]+(ordered[upper]-ordered[lower])*(location-lower)


def duration_summary(operation, values, *, domain, scope):
    """All input durations are nanoseconds; missing never becomes zero."""
    if any(not _number(value) for value in values):
        raise ValueError('Invalid diagnostic operation duration: '+operation)
    return {'operation': operation, 'domain': domain, 'samples': len(values),
        'positive_samples': sum(value > 0 for value in values),
        'mean_us': statistics.mean(values)/1000 if values else None,
        'p50_us': _quantile(values, .5)/1000 if values else None,
        'p95_us': _quantile(values, .95)/1000 if values else None,
        'max_us': max(values)/1000 if values else None,
        'interval_sum_ms': sum(values)/1e6 if values else None,
        'scope': scope}


def operation_summaries(rows):
    grouped = defaultdict(list)
    for row in rows:
        operation = row.get('operation')
        start, end, duration = (row.get(name) for name in ('start_ns', 'end_ns', 'duration_ns'))
        domain, phase = row.get('device_scope'), row.get('phase', 'unspecified')
        if not isinstance(operation, str) or not operation or not _number(duration):
            raise ValueError('Malformed CPU operation interval')
        if domain == 'cpu_perf_counter':
            if any(not _number(value) for value in (start, end)) or end < start or end-start != duration:
                raise ValueError('Malformed CPU operation interval')
        elif domain == 'native_duration_only':
            if start is not None or end is not None:
                raise ValueError('Native duration-only samples have no CPU absolute interval')
        else:
            raise ValueError('Unknown operation clock domain')
        if not isinstance(phase, str):
            raise ValueError('Operation phase is missing')
        grouped[operation, domain, phase].append(duration)
    return [dict(phase=phase, **duration_summary(name, grouped[name, domain, phase],
        domain='CPU perf_counter duration' if domain == 'cpu_perf_counter' else 'CPU native duration only',
        scope='Independent instrumented request; nested/overlapping samples are not additive. Native duration-only rows have no aligned absolute clock.'))
        for name, domain, phase in sorted(grouped)]


def native_summaries(calls):
    grouped = defaultdict(list)
    for row in calls:
        phase, layer, step = row.get('phase'), row.get('layer'), row.get('step')
        parts = row.get('native_profile')
        if (phase not in ('match', 'route') or type(layer) is not int or not 2 <= layer <= 26
                or type(step) is not int or not 0 <= step < 8
                or not _number(row.get('cpu_wall_ns')) or not isinstance(parts, dict)):
            raise ValueError('Malformed native diagnostic call')
        grouped[phase+'_python_native_call_wall_ns'].append(row['cpu_wall_ns'])
        for name, elapsed in parts.items():
            if not isinstance(name, str) or not name.endswith('_ns') or not _number(elapsed):
                raise ValueError('Malformed native diagnostic duration')
            grouped[name].append(elapsed)
    return [dict(phase='decode', **duration_summary(name.removesuffix('_ns'), grouped[name],
        domain='CPU native steady-clock duration',
        scope='Native timing fields retain their own boundaries; total encloses subparts. Zero-valued fields stay zero; no absent field is imputed.'))
        for name in sorted(grouped)]


def queue_summaries(events):
    groups = {'prediction_queue_wait': [], 'prediction_service_to_cpu_id': [],
              'prediction_input_available_to_cpu_id': []}
    keys = set()
    for row in events:
        key = row.get('step'), row.get('layer')
        if (type(key[0]) is not int or not 0 <= key[0] < 8
                or type(key[1]) is not int or not 2 <= key[1] <= 26 or key in keys):
            raise ValueError('Invalid diagnostic prediction event identity')
        keys.add(key)
        queued, started, ready = (row.get(name) for name in
                                  ('enqueued_ns', 'worker_started_ns', 'cpu_result_ready_ns'))
        if any(not _number(v) for v in (queued, started, ready)) or not queued <= started <= ready:
            raise ValueError('Invalid diagnostic CPU-ready timing')
        groups['prediction_queue_wait'].append(started-queued)
        groups['prediction_service_to_cpu_id'].append(ready-started)
        groups['prediction_input_available_to_cpu_id'].append(ready-queued)
    if events and len(keys) != 200:
        raise ValueError('One profile request requires200 one-layer predictions')
    return [dict(phase='decode', **duration_summary(name, values, domain='CPU perf_counter duration',
        scope='Derived from actual prediction event timestamps; includes queue/D2H/core as defined, not pure CPU math.'))
        for name, values in groups.items()]


def expert_copy_summaries(transfers):
    groups = defaultdict(list)
    for row in transfers:
        if row.get('phase') not in ('prefill', 'decode') or row.get('kind') not in ('demand', 'prefetch'):
            raise ValueError('Unknown expert transfer classification')
        elapsed = row.get('gpu_stream_ms')
        if not _number(elapsed):
            raise ValueError('Expert-copy GPU event bracket was not measured')
        if row['phase'] == 'decode':
            groups['expert_h2d_'+row['kind']+'_completion_bracket'].append(elapsed*1e6)
    return [dict(phase='decode', **duration_summary(name, values, domain='GPU CUDA event elapsed duration',
        scope='One complete expert transfer event bracket; may include stream submission gaps, not pure DMA. Excludes prefill in this table.'))
        for name, values in sorted(groups.items())]


def gpu_event_summaries(rows):
    grouped = defaultdict(list)
    for row in rows:
        name, elapsed = row.get('operation'), row.get('elapsed_ms')
        if (not isinstance(name, str) or not name or row.get('device_scope') != 'cuda_event_elapsed'
                or not _number(elapsed)):
            raise ValueError('Malformed sampled CUDA event bracket')
        grouped[name].append(elapsed*1e6)
    return [dict(phase='decode', **duration_summary(name, values,
        domain='GPU CUDA event elapsed duration',
        scope='Selected layer2/14/26 model-stream bracket. Includes stream dependencies and CPU submission gaps; neither pure compute nor exact isolated stall.'))
        for name, values in sorted(grouped.items())]


def python_gap_summaries(calls, intervals):
    """Join only the outer Python perf_counter samples for the same event."""
    if not calls:
        return []
    events = defaultdict(dict)
    for row in calls:
        key, phase = (row['step'], row['layer']), row['phase']
        if phase in events[key]:
            raise ValueError('Duplicate native phase for Python-gap audit')
        start = row.get('start_ns', row.get('cpu_started_ns'))
        end = row.get('end_ns', row.get('cpu_finished_ns'))
        if (not _number(start) or not _number(end) or end < start
                or end-start != row['cpu_wall_ns']):
            raise ValueError('Outer native call lacks bound perf_counter timestamps')
        events[key][phase] = (start, end)
    stores = {}
    for row in intervals:
        if row.get('operation') != 'cpu_id_consumer_store':
            continue
        key = row.get('step'), row.get('layer')
        if key in stores:
            raise ValueError('CPU ID consumer ran twice for the same event')
        stores[key] = row['end_ns']
    candidate, delivery = [], []
    for key, phases in events.items():
        if set(phases) != {'match', 'route'} or key not in stores:
            raise ValueError('Native/Python/CPU-ID event boundaries are incomplete')
        match, route = phases['match'], phases['route']
        if route[0] < match[1] or stores[key] < route[1]:
            raise ValueError('Native/Python/CPU-ID event boundaries are reversed')
        candidate.append(route[0]-match[1])
        delivery.append(stores[key]-route[1])
    return [dict(phase='decode', **duration_summary(name, values,
        domain='CPU perf_counter duration', scope=scope)) for name, values, scope in (
            ('python_candidate_resolution_value_lookup_gap', candidate,
             'Match return to route entry; includes Python candidate resolution and historical value indexing/wrapping, not an isolated memory-read benchmark.'),
            ('route_return_to_cpu_id_consumer_complete', delivery,
             'Native route return through Python result wrapping and CPU ID-store completion; includes diagnostic wrapper work.'))]


def _load_gzip_json(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def _load_gzip_rows(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _parent_timing():
    config = read_json(TIMING_ROOT/'run_config.json')
    summary = read_json(TIMING_ROOT/'report/summary.json')
    complete = read_json(TIMING_ROOT/'campaign_complete.json')
    if (summary.get('passed') is not True or summary.get('complete') is not True
            or summary.get('trials') != 30 or summary.get('release_groups') != 6
            or summary.get('native_generation_and_routing_equal') is not True
            or summary.get('incremental_predictions_equal_sealed_cpu_reference') is not True
            or summary.get('identity') != config.get('identity')
            or summary.get('config_sha256') != sha_file(TIMING_ROOT/'run_config.json')
            or complete.get('passed') is not True
            or complete.get('identity') != config['identity']
            or complete.get('report_summary_sha256') != sha_file(TIMING_ROOT/'report/summary.json')):
        raise ValueError('Complete30-request paired timing and final release required before profiling report')
    releases = summary.get('release_receipts')
    if not isinstance(releases, list) or len(releases) != 6:
        raise ValueError('All six formal resource-release receipts must be bound')
    for row in releases:
        if sha_file(row['path']) != row.get('sha256') or read_json(row['path']).get('passed') is not True:
            raise ValueError('Formal resource-release receipt changed')
    return {'identity': config['identity'], 'summary_sha256': sha_file(TIMING_ROOT/'report/summary.json'),
            'complete_sha256': sha_file(TIMING_ROOT/'campaign_complete.json'),
            'groups': summary['groups'], 'paired': summary['paired'],
            'scope': 'Authoritative30-request formal performance; diagnostic profile costs are separate.'}


def device_activity(trace_path):
    """Only device events in one trace share this activity time domain."""
    from .cpu_dma_trace import parse_trace
    parsed = parse_trace(trace_path)
    bad = ('malformed_events', 'unsupported_device_phases', 'invalid_device_intervals',
           'malformed_device_args', 'missing_device_or_stream', 'unknown_memcpy_direction')
    incomplete = {key: parsed['counts'].get(key, 0) for key in bad if parsed['counts'].get(key, 0)}
    valid = bool(parsed['passed'] and not incomplete)
    return {'activity': parsed, 'activity_metrics_validated': valid,
        'validated_devices': parsed['devices'] if valid else None,
        'invalid_event_counts': incomplete,
        'drop_detection_status': 'Not independently available from the Chrome export; no assertion of zero dropped events.',
        'gpu_actual_wait_ms': None,
        'gpu_actual_wait_reason': 'No reconstructed stream-dependency critical path. CPU cache-acquire wall and inflight entry counts are not GPU stall time.',
        'overlap_scope': 'CUDA H2D/kernel interval unions and intersection within this one trace/device; not a causal decomposition or full-request extrapolation.'}


def _runtime_files(path):
    meta = read_json(path/'runtime_profile.json')
    operations_path, native_path = path/'operations.jsonl.gz', path/'native_calls.json.gz'
    operations = _load_gzip_rows(operations_path)
    native = _load_gzip_json(native_path)
    gpu_path = path/'gpu_event_brackets.json.gz'
    gpu = _load_gzip_json(gpu_path)
    if (meta.get('passed') is not True or meta.get('profile_only') is not True
            or meta.get('decode_steps') != 8 or meta.get('prefill_forwards') != 1
            or not isinstance(native, list) or not isinstance(gpu, list)):
        raise ValueError('Expected a native call list')
    actual = {'operations_sha256': sha_file(operations_path),
              'native_calls_sha256': sha_file(native_path),
              'gpu_event_brackets_sha256': sha_file(gpu_path),
              'cuda_trace_sha256': sha_file(path/'cuda/trace.json'),
              'cuda_capture_sha256': sha_file(path/'cuda/capture.json'),
              'cuda_activity_sha256': sha_file(path/'cuda/activity.json')}
    if (any(meta.get(key) != value for key, value in actual.items())
            or meta.get('operation_rows') != len(operations)
            or meta.get('native_call_rows') != len(native)
            or meta.get('gpu_event_bracket_rows') != len(gpu)):
        raise ValueError('Bound runtime profiling files changed')
    return meta, operations, native, gpu, {
        'runtime_profile_sha256': sha_file(path/'runtime_profile.json'),
        **actual}


def collect(root=ROOT):
    root = Path(root)
    config = read_json(root/'run_config.json')
    from .cpu_specialized import source_path
    for name, expected in config['sources'].items():
        if sha_file(source_path(name)) != expected:
            raise ValueError('Frozen diagnostic source changed: '+name)
    parent = _parent_timing()
    groups, operations, verified, native_fingerprints = [], [], [], []
    from .gamma_async_report import REQUEST_IDS
    request_id = REQUEST_IDS[0]
    for arm in ARMS:
        mode = MODES[arm]
        base = root/arm/'timing'/mode/'0'
        group_path = base/'complete.json'
        group, seal = read_json(group_path), read_json(base/'release_complete.json')
        identity = digest({'identity': config['identity'], 'arm': arm,
                           'stage': 'timing', 'mode': mode, 'round': 0})
        if (group.get('passed') is not True or group.get('requests') != 1
                or group.get('resources_closed') is not True or group.get('identity') != identity
                or seal.get('passed') is not True or seal.get('identity') != identity
                or seal.get('report_sha256') != sha_file(group_path)):
            raise ValueError('Exactly one released diagnostic request per arm required')
        attempt = Path(seal['attempt'])
        outer, freed = read_json(attempt/'complete.json'), read_json(attempt/'release.json')
        if (outer.get('passed') is not True or outer.get('exit_code') != 0
                or freed.get('released') is not True
                or freed.get('gpu_release', {}).get('verified') is not True
                or not outer.get('container_id') or outer['container_id'] != freed.get('container_id')):
            raise ValueError('Diagnostic container exit/release not verified')
        folder = base/request_id.replace(':', '_')
        trial_path, event_path = folder/'trial.json', folder/'events.json.gz'
        trial, receipt = read_json(trial_path), read_json(folder/'complete.json')
        if (receipt.get('passed') is not True or receipt.get('identity') != identity
                or receipt.get('trial_sha256') != sha_file(trial_path)
                or receipt.get('events_sha256') != sha_file(event_path)
                or trial.get('profile_only') is not True
                or trial.get('formal_performance_measurement') is not False
                or trial.get('decode_steps') != 8 or trial.get('request_id') != request_id):
            raise ValueError('Bound independent eight-decode profile trial required')
        capture = Path(trial['operation_profile_path'])
        if not capture.resolve().is_relative_to(root.resolve()):
            raise ValueError('Operation artifacts must belong to the current profile run')
        meta, intervals, calls, gpu_brackets, hashes = _runtime_files(capture)
        if (meta.get('passed') is not True or meta.get('mode') != mode
                or trial.get('runtime_profile_sha256') != hashes['runtime_profile_sha256']):
            raise ValueError('Operation profiling metadata changed or failed')
        detail = _load_gzip_json(event_path)
        expected_predictions = 0 if arm == 'demand' else 200
        if (len(detail['prediction_events']) != expected_predictions
                or meta.get('prediction_calls') != expected_predictions):
            raise ValueError('Diagnostic prediction coverage differs')
        if arm == 'demand' and calls:
            raise ValueError('Demand-only diagnostic ran prediction math')
        if arm == 'incremental':
            from .cpu_incremental_profile_core import MATCH_KEYS, ROUTE_KEYS
            from .cpu_incremental_accuracy import cpu_reference
            reference = cpu_reference(request_id)
            for event in detail['prediction_events']:
                expected = reference[event['step'], event['layer']]
                if (event['candidate'] != expected['candidate']
                        or event['fallback_reason'] != expected['fallback_reason']
                        or event['ids'] != expected['predicted_experts']):
                    raise ValueError('Instrumented prediction differs from the sealed CPU reference')
            if (meta.get('cpu_math_device_check_passed') is not True
                    or any(key != 'cpu' for key in meta.get('cpu_math_checked_tensor_devices', {}))):
                raise ValueError('Instrumented prediction arithmetic must remain CPU-only')
            for phase in ('match', 'route'):
                selected = [row for row in calls if row.get('phase') == phase]
                if (len(selected) != 200
                        or {(r['step'], r['layer']) for r in selected}
                        != {(step, layer) for step in range(8) for layer in range(2, 27)}
                        or any(set(r['native_profile']) != set(MATCH_KEYS if phase == 'match' else ROUTE_KEYS)
                               for r in selected)):
                    raise ValueError('Native profiling must cover200 events per phase')
        cpu = operation_summaries(intervals)
        native = native_summaries(calls)
        queue = queue_summaries(detail['prediction_events'])
        # Runtime.write derives these exact two intervals from the same actor
        # records. Keep their emitted names once, not two apparent costs.
        emitted = {row['operation'] for row in cpu}
        aliases = {'prediction_queue_wait': 'actor_queue_wait',
                   'prediction_input_available_to_cpu_id': 'prediction_input_to_cpu_id_ready'}
        queue = [row for row in queue if aliases.get(row['operation']) not in emitted]
        expert = expert_copy_summaries(detail['transfers'])
        brackets = gpu_event_summaries(gpu_brackets)
        gaps = python_gap_summaries(calls, intervals)
        rows = [dict(arm=arm, **row) for row in (*cpu, *native, *queue, *expert, *brackets, *gaps)]
        operations.extend(rows)
        cuda_path = capture/'cuda'
        cuda = read_json(cuda_path/'capture.json')
        if (cuda.get('passed') is not True or cuda.get('decode_forwards_covered') != 8
                or cuda.get('prefill_gpu_drain_completed') is not True):
            raise ValueError('Eight-decode CUDA capture and prefill exclusion required')
        activity = device_activity(cuda_path/'trace.json')
        groups.append({'arm': arm, 'mode': mode, 'request_id': request_id,
            'decode_steps': 8, 'prediction_events': expected_predictions,
            'instrumented_request_ms': trial['request_ms'],
            'instrumented_decode_ms': trial['decode_ms'],
            'instrumented_tail_drain_ms': trial['tail_drain_ms'],
            'runtime': meta, 'cuda_capture': cuda, **activity,
            'scope': 'Independent intrusive profile only. These request times do not replace formal timings.'})
        verified.append({'arm': arm, 'trial_sha256': sha_file(trial_path),
            'events_sha256': sha_file(event_path), 'release_sha256': sha_file(base/'release_complete.json'),
            'trace_sha256': sha_file(cuda_path/'trace.json'), **hashes})
        native_fingerprints.append((trial['generated_token_ids'], trial['stop_reason'],
                                    trial['native_expert_sha256']))
    if groups[0]['request_id'] != groups[1]['request_id']:
        raise ValueError('Profiling must use the same fixed request')
    if native_fingerprints[0] != native_fingerprints[1]:
        raise ValueError('Instrumented model generation, native routes or stop reason changed')
    return {'identity': config['identity'], 'config_sha256': sha_file(root/'run_config.json'),
            'parent_timing': parent, 'groups': groups, 'operations': operations, 'verified': verified}


def report(root=ROOT):
    from .cpu_overlap_report import _csv
    from . import cpu_incremental_profile as campaign
    root = Path(root)
    data = collect(root)
    campaign.space(2 << 20)
    out = root/'report'; out.mkdir(parents=True, exist_ok=True)
    summary = {'passed': True, 'complete': True, 'profile_only': True,
        'identity': data['identity'], 'config_sha256': data['config_sha256'],
        'parent_timing': data['parent_timing'], 'groups': data['groups'],
        'operation_summaries': data['operations'], 'verified': data['verified'],
        'interpretation': 'CPU wall, native elapsed samples, GPU-event copy brackets and Kineto device activities are separate. Nested/overlapping intervals are not summed as request wall. No cache-acquire-to-GPU-stall substitution.',
        'at': now()}
    _csv(out/'operations.csv', data['operations'])
    _csv(out/'formal_timing_reference.csv', data['parent_timing']['groups'])
    atomic_json(out/'summary.json', summary)
    lines = ['# 增量输入后台预取：独立分项耗时诊断', '',
        '正式端到端结果来自同轮30次请求；本报告另取同一固定请求，每方法预热后只采8次真实decode。细分打点与profiler会扰动执行，其请求耗时不替代正式性能。', '',
        '| 方法 | 阶段 | 操作 | 计时域 | 样本数 | mean μs | P50 μs | P95 μs |',
        '|---|---|---|---|---:|---:|---:|---:|']
    for row in data['operations']:
        def cell(value): return 'NA' if value is None else f'{value:.3f}'
        lines.append(f"| {LABELS[row['arm']]} | {row['phase']} | {row['operation']} | {row['domain']} | {row['samples']} | {cell(row['mean_us'])} | {cell(row['p50_us'])} | {cell(row['p95_us'])} |")
    lines += ['', 'CPU操作包括实际捕获到的查询输入、D2H准备、真实z重建、预测、在线维护、缓存入口与预取提交。原生match/route子项按各自记录的边界展示；总项包住子项，不重复相加。零样本为NA，不用0代替未测。', '',
        'GPU H2D/kernel并集及重叠只用同一trace/device的真实CUDA活动。专家复制的CUDA event括号另外列出，它不等于纯DMA时间。CPU需求获取耗时和inflight次数不当作GPU实际阻塞；本轮未重建完整流依赖关键路径，GPU实际等待保留为NA。', '',
        '仅覆盖这两段8步诊断，不外推为完整请求或所有层的因果时间分解。trace有无丢活动无法独立证明时明确保留限制，不能据此宣称捕获无遗漏。', '',
        '正式结果与诊断收据SHA、原始操作区间、native细分和CUDA trace均保留；主结果见formal_timing_reference.csv。']
    lines += ['', '预测与队列行使用明确的事件坐标；异步调度／复制行没有显式packet坐标时，step表示操作当时模型的位置，不能直接当作原预测intent的Token进行关联。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    outputs = ('summary.json', 'summary.md', 'operations.csv', 'formal_timing_reference.csv')
    atomic_json(out/'publication.json', {'passed': True, 'identity': data['identity'],
        'outputs': {name: sha_file(out/name) for name in outputs}, 'at': now()})
    return summary
