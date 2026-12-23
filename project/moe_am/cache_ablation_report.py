"""Read-only, standard-library report for the expert-reuse 2x2 experiment.

This module never runs a model, replays predictions, or reads old timings.
The independent counters below are derived from this round's sealed events.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

ROOT = Path('/opt/moe/data/results/deepseek_cache_reuse_ablation_v1')
ARMS = ('lru_demand', 'lru_prefetch', 'one_shot_demand', 'one_shot_prefetch')
REQUEST_IDS = ('gsm8k:test:642', 'gsm8k:test:504', 'gsm8k:test:4',
               'gsm8k:test:426', 'gsm8k:test:363')
DECODE_STEPS, ROUNDS, TOP_K, EXPERT_BYTES = 64, 3, 6, 17_301_504
LAYERS, TARGETS = tuple(range(1, 27)), tuple(range(2, 27))
CONTRASTS = (
    ('cache_removal_without_prediction', {'one_shot_demand': 1, 'lru_demand': -1}),
    ('prefetch_without_cross_token_reuse', {'one_shot_prefetch': 1, 'one_shot_demand': -1}),
    ('prefetch_with_lru', {'lru_prefetch': 1, 'lru_demand': -1}),
    ('interaction', {'lru_prefetch': 1, 'lru_demand': -1,
                     'one_shot_prefetch': -1, 'one_shot_demand': 1}),
)


def _need(value, message):
    if not value:
        raise ValueError(message)


def _read(path):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding='utf-8'))


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1 << 20), b''):
            digest.update(data)
    return digest.hexdigest()


def _bind(path, inputs, expected=None):
    actual = _sha(path)
    _need(expected is None or actual == expected, 'Sealed evidence changed: ' + str(path))
    inputs[str(Path(path).resolve())] = actual
    return actual


def _number(value, name, *, optional=False):
    if value is None and optional:
        return None
    _need(type(value) in (int, float) and math.isfinite(value) and value >= 0,
          'Missing, negative or nonfinite metric: ' + name)
    return value


def _sampled_peak(raw):
    value = raw.get('sampled_gpu_peak_bytes', raw.get('sampled_device_peak_bytes'))
    return _number(value, 'sampled_gpu_peak_bytes', optional=True)


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def quantile(values, probability):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * probability
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def _write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                             if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})


def paired_contrast(per_request, coefficients, metric, *, replicates=2000, seed=17):
    """Average repeats before resampling whole paired requests, never tokens."""
    by_arm = {arm: {row['request_id']: row for row in per_request if row['arm'] == arm}
              for arm in coefficients}
    sets = [set(rows) for rows in by_arm.values()]
    _need(sets and sets[0] and all(ids == sets[0] for ids in sets), 'Unpaired request contrast')
    deltas = []
    for rid in sorted(sets[0]):
        values = [by_arm[arm][rid].get(metric) for arm in coefficients]
        if any(value is None for value in values):
            continue
        _need(all(type(value) in (int, float) and math.isfinite(value) for value in values),
              'Nonfinite paired metric')
        deltas.append(sum(coefficients[arm] * by_arm[arm][rid][metric] for arm in coefficients))
    if not deltas:
        return dict(delta=None, ci95_low=None, ci95_high=None, paired_requests=0,
                    bootstrap_replicates=replicates, bootstrap_seed=seed)
    rng = random.Random(seed)
    draws = [statistics.mean(deltas[rng.randrange(len(deltas))] for _ in deltas)
             for _ in range(replicates)]
    return dict(delta=statistics.mean(deltas), ci95_low=quantile(draws, .025),
                ci95_high=quantile(draws, .975), paired_requests=len(deltas),
                bootstrap_replicates=replicates, bootstrap_seed=seed,
                sampling_unit='whole paired request after averaging three rounds')


def _native_sets(detail, steps):
    values = defaultdict(set)
    for event in detail['demand_events']:
        if event['phase'] != 'decode':
            continue
        key = (event['step'], event['layer'])
        expert = event['expert']
        _need(type(expert) is int and 0 <= expert < 64 and expert not in values[key],
              'Duplicate or invalid native expert demand')
        values[key].add(expert)
    _need(set(values) == {(step, layer) for step in range(steps) for layer in LAYERS}
          and all(len(ids) == TOP_K for ids in values.values()),
          'Native decode Top6 physical-layer panel incomplete')
    return values


def _prediction_signature(detail, steps, predicting):
    events = detail['prediction_events']
    gates = detail['gate_events']
    if not predicting:
        _need(not events and not gates, 'Demand arm unexpectedly ran prediction')
        return {}, [], [], []
    grid = {(step, layer) for step in range(steps) for layer in TARGETS}
    gate_index = {}
    for event in gates:
        key = event['step'], event.get('target', event.get('layer'))
        _need(key not in gate_index, 'Duplicate target Gate observation')
        gate_index[key] = event
    _need(set(gate_index) == grid, 'Prediction Gate observations incomplete')
    result, latencies, queues, worker = {}, [], [], []
    for event in events:
        key = event.get('step', event.get('decode_step')), event.get('layer', event.get('target_layer'))
        ids = event.get('ids', event.get('predicted_ids'))
        _need(key in grid and key not in result and isinstance(ids, list)
              and len(ids) == TOP_K and len(set(ids)) == TOP_K
              and all(type(x) is int and 0 <= x < 64 for x in ids),
              'Prediction grid or Top6 differs')
        _need(set(gate_index[key].get('predicted_ids', [])) == set(ids),
              'Delivered prediction differs from prefetch plan')
        result[key] = (event['candidate'], event['fallback_reason'], tuple(sorted(ids)))
        enqueued = _number(event['enqueued_ns'], 'enqueued_ns')
        started = _number(event['worker_started_ns'], 'worker_started_ns')
        ready = _number(event['cpu_result_ready_ns'], 'cpu_result_ready_ns')
        queue = _number(event['queue_wait_ns'], 'queue_wait_ns')
        _need(enqueued <= started <= ready, 'Prediction CPU timestamp order differs')
        latencies.append((ready - enqueued) / 1000)
        queues.append(queue / 1000)
        worker.append((ready - started) / 1000)
    _need(set(result) == grid, 'Missing or duplicate single prediction')
    return result, latencies, queues, worker


def flatten_trial(raw, detail):
    """Validate geometry and derive independent counters from one measured run."""
    arm, rid, steps = raw.get('arm', raw.get('variant')), raw['request_id'], raw['decode_steps']
    _need(arm in ARMS and rid in REQUEST_IDS and steps == DECODE_STEPS,
          'Unexpected arm, input or decode count')
    _need(type(raw['round']) is int and raw['round'] in range(ROUNDS), 'Unexpected round')
    native = _native_sets(detail, steps)
    predicting = arm.endswith('prefetch')
    signature, latency, queue, worker = _prediction_signature(detail, steps, predicting)
    row = dict(request_id=rid, arm=arm, round=raw['round'], decode_steps=steps)
    for metric in ('request_ms', 'prefill_ms', 'decode_ms', 'text_ready_ms', 'tail_drain_ms'):
        row[metric] = _number(raw[metric], metric)
    row['decode_ms_per_token'] = row['decode_ms'] / steps
    row['decode_tokens_per_second'] = steps * 1000 / row['decode_ms'] if row['decode_ms'] else None
    row['actual_trial_wall_ms'] = _number(raw.get('actual_trial_wall_ms'), 'actual_trial_wall_ms', optional=True)
    row['post_timing_validation_ms'] = _number(raw.get('post_timing_validation_ms'), 'post_timing_validation_ms', optional=True)
    _need(abs(row['text_ready_ms'] + row['tail_drain_ms'] - row['request_ms']) <= .2,
          'Request endpoint does not include tail drain')
    transfers = detail['transfers']
    _need(all(event.get('completion_event_count') == 2 for event in transfers),
          'All arms must use the same two-event completion transport')
    _need(all(event['phase'] in ('prefill', 'decode') and event['kind'] in ('demand', 'prefetch')
              and type(event['layer']) is int and event['layer'] in LAYERS
              and type(event['expert']) is int and 0 <= event['expert'] < 64 for event in transfers),
          'Invalid physical expert transfer event')
    decode_copies = [event for event in transfers if event['phase'] == 'decode']
    decode_demands = [event for event in detail['demand_events'] if event['phase'] == 'decode']
    expected_accesses = steps * len(LAYERS) * TOP_K
    if arm == 'one_shot_demand':
        _need(len(decode_copies) == expected_accesses,
              'No-reuse demand must copy every actual expert once: 9984 at64decode')
    if arm == 'one_shot_prefetch':
        _need(len(decode_copies) >= expected_accesses,
              'No-reuse prefetch has fewer physical copies than actual expert demand')
    if not predicting:
        _need(not any(event['kind'] == 'prefetch' for event in transfers), 'Demand arm issued prefetch')
    states = Counter(event['state_before_acquire'] for event in decode_demands)
    _need(set(states) <= {'ready', 'inflight', 'missing'}, 'Unknown demand acquisition state')
    row.update(decode_expert_accesses=expected_accesses,
        decode_ready_accesses=states['ready'], decode_inflight_accesses=states['inflight'],
        decode_missing_accesses=states['missing'],
        decode_physical_transfers=len(decode_copies),
        decode_physical_demand_transfers=sum(event['kind'] == 'demand' for event in decode_copies),
        decode_physical_prefetch_transfers=sum(event['kind'] == 'prefetch' for event in decode_copies),
        decode_transfer_bytes=len(decode_copies) * EXPERT_BYTES,
        decode_unique_experts=len({(event['layer'], event['expert']) for event in decode_copies}),
        prefill_physical_transfers=sum(event['phase'] == 'prefill' for event in transfers),
        all_physical_transfers=len(transfers),
        decode_acquire_inclusive_ms=sum(_number(event['acquire_wall_ns'], 'acquire_wall_ns')
                                        for event in decode_demands) / 1e6,
        decode_copy_stream_event_ms=sum(_number(event['gpu_stream_ms'], 'gpu_stream_ms')
                                        for event in decode_copies),
        exact_gpu_dependency_stall_ms=None,
        cpu_ready_latency_us=_mean(latency), cpu_ready_latency_p50_us=quantile(latency, .5),
        cpu_ready_latency_p95_us=quantile(latency, .95), cpu_ready_latency_p99_us=quantile(latency, .99),
        cpu_queue_wait_us=_mean(queue), cpu_worker_through_ready_us=_mean(worker),
        prediction_events=len(signature))
    row['prefill_expert_accesses'] = sum(event['phase'] == 'prefill' for event in detail['demand_events'])
    row['prefill_physical_demand_transfers'] = sum(event['phase'] == 'prefill' and event['kind'] == 'demand'
                                                 for event in transfers)
    row['prefill_physical_prefetch_transfers'] = sum(event['phase'] == 'prefill' and event['kind'] == 'prefetch'
                                                   for event in transfers)
    row['prefill_unique_experts'] = len({(event['layer'], event['expert']) for event in transfers
                                         if event['phase'] == 'prefill'})
    # An old prefetched expert may be reused by a later token.  That is not a
    # current-event prefetch hit; the source token is explicitly distinguished.
    prior_reuse, same_ready, same_inflight, origin_unknown = 0, 0, 0, 0
    for event in decode_demands:
        origin = event.get('prefetch_origin')
        source_step = event.get('source_step', event.get('copy_source_step'))
        if source_step is None and origin is not None:
            source_step = origin[0] if isinstance(origin, (list, tuple)) and origin else None
        if source_step is not None and source_step < event['step']:
            prior_reuse += event['state_before_acquire'] in ('ready', 'inflight')
        if origin is not None:
            if source_step is None:
                origin_unknown += 1
            elif source_step == event['step']:
                same_ready += event['state_before_acquire'] == 'ready'
                same_inflight += event['state_before_acquire'] == 'inflight'
    row.update(decode_same_event_prefetch_ready_accesses=same_ready,
               decode_same_event_prefetch_inflight_accesses=same_inflight,
               decode_prefetch_origin_unknown_accesses=origin_unknown,
               decode_observed_prior_token_reuse_accesses=prior_reuse)
    proof = raw.get('cache_reuse_audit')
    if arm.startswith('one_shot'):
        _need(isinstance(proof, dict) and proof.get('no_cross_token_reuse') is True
              and proof.get('decode_boundary_calls') == steps
              and proof.get('layer_retirement_boundaries') == steps * len(LAYERS),
              'No-reuse token/layer boundary proof missing')
        policy = proof.get('policy') or {}
        _need(policy.get('decode_step') == steps - 1
              and policy.get('closed_layers') == list(LAYERS)
              and all(policy.get(name) == 0 for name in
                      ('logical_resident_count', 'pending_reservation_count',
                       'deferred_retirement_count', 'live_lease_count')),
              'No-reuse policy retains logical experts or unretired ownership')
        _need(policy.get('physical_payload_bytes') == 256 * EXPERT_BYTES,
              'No-reuse changed physical expert storage')
        invalidations = policy.get('invalidations') or {}
        _need(type(invalidations.get('ablation_prefill_invalidations')) is int
              and invalidations['ablation_prefill_invalidations'] >= 0,
              'Prefill-to-decode logical invalidation counter absent')
        _need(prior_reuse == 0, 'Observed prior-token expert reuse in no-reuse arm')
        row['no_cross_token_reuse_invariant_verified'] = 1
    else:
        row['no_cross_token_reuse_invariant_verified'] = 0
    # The protocol/epoch proof is not a separately instrumented hit counter.
    row['decode_prior_token_reuse_hits'] = None
    for metric in ('gpu_allocated_bytes', 'gpu_reserved_bytes', 'gpu_peak_allocated_bytes',
                   'gpu_peak_reserved_bytes'):
        row[metric] = _number(raw.get(metric), metric, optional=True)
    row['sampled_gpu_peak_bytes'] = _sampled_peak(raw)
    for source, target in (('VmRSS_bytes', 'cpu_RSS_bytes'), ('Pss_bytes', 'cpu_PSS_bytes'),
                           ('VmHWM_bytes', 'cpu_process_HWM_bytes')):
        row[target] = _number(raw.get('cpu_memory', {}).get(source), target, optional=True)
    layer_rows = []
    for layer in LAYERS:
        copies = [event for event in decode_copies if event['layer'] == layer]
        demands = [event for event in decode_demands if event['layer'] == layer]
        layer_rows.append(dict(request_id=rid, arm=arm, round=raw['round'], layer=layer,
            actual_accesses=len(demands), physical_copies=len(copies),
            demand_copies=sum(event['kind'] == 'demand' for event in copies),
            prefetch_copies=sum(event['kind'] == 'prefetch' for event in copies),
            unique_experts=len({event['expert'] for event in copies}),
            ready_accesses=sum(event['state_before_acquire'] == 'ready' for event in demands),
            inflight_accesses=sum(event['state_before_acquire'] == 'inflight' for event in demands)))
    return row, layer_rows, native, signature


def _cgroup_snapshot(snapshot):
    """Keep unavailable charge measurements empty and parse kernel counters."""
    snapshot = snapshot or {}
    values = {}
    for source, target in (('memory.current', 'charged_current_bytes'),
                           ('memory.peak', 'charged_peak_bytes'),
                           ('memory.max', 'limit_bytes')):
        value = snapshot.get(source)
        if value in (None, 'max') or isinstance(value, dict) and 'unmeasured' in value:
            values[target] = None
        else:
            value = int(value)
            _need(value >= 0, 'Negative cgroup charge')
            values[target] = value
    events = snapshot.get('memory.events')
    if isinstance(events, dict) and 'unmeasured' in events:
        events = None
    if isinstance(events, str):
        events = {key: int(value) for key, value in (line.split() for line in events.splitlines())}
    _need(events is None or isinstance(events, dict), 'Malformed cgroup event snapshot')
    for name in ('oom', 'oom_kill', 'max'):
        values['event_' + name] = None if events is None else events.get(name)
    return values


def memory_observations(raw):
    result = dict(request_id=raw['request_id'], arm=raw.get('arm', raw.get('variant')), round=raw['round'])
    for prefix, source in (('before', 'cgroup_before'), ('after', 'cgroup_after')):
        result.update({prefix + '_' + key: value for key, value in _cgroup_snapshot(raw.get(source)).items()})
    for metric in ('gpu_allocated_bytes', 'gpu_reserved_bytes', 'gpu_peak_allocated_bytes',
                   'gpu_peak_reserved_bytes'):
        result[metric] = _number(raw.get(metric), metric, optional=True)
    result['sampled_gpu_peak_bytes'] = _sampled_peak(raw)
    for key, value in raw.get('cpu_memory', {}).items():
        result[key] = value
    result['cgroup_peak_scope'] = 'worker cumulative charge peak; not reset per method/request'
    return result


def aggregate_trials(rows):
    expected = {(arm, rid, rnd) for arm in ARMS for rid in REQUEST_IDS for rnd in range(ROUNDS)}
    keys = [(row['arm'], row['request_id'], row['round']) for row in rows]
    _need(len(keys) == len(set(keys)) and set(keys) == expected, 'Need complete paired5x3x4 trial panel')
    metrics = tuple(key for key in rows[0] if key not in ('arm', 'request_id', 'round'))
    per_request = []
    for arm in ARMS:
        for rid in REQUEST_IDS:
            part = [row for row in rows if row['arm'] == arm and row['request_id'] == rid]
            result = dict(arm=arm, request_id=rid, measured_rounds=ROUNDS)
            for metric in metrics:
                values = [row[metric] for row in part]
                # A partly missing optional metric remains unmeasured.
                result[metric] = _mean(values) if all(v is not None for v in values) else None
            per_request.append(result)
    summary = []
    for arm in ARMS:
        part = [row for row in per_request if row['arm'] == arm]
        result = dict(arm=arm, unique_requests=len(part), measured_rounds=ROUNDS,
                      weighting='three rounds averaged within request; five requests equal')
        for metric in metrics:
            values = [row[metric] for row in part]
            result[metric] = _mean(values) if all(v is not None for v in values) else None
        summary.append(result)
    paired = []
    for name, coefficients in CONTRASTS:
        for metric in ('request_ms', 'decode_ms_per_token', 'decode_physical_transfers',
                       'decode_physical_demand_transfers', 'decode_acquire_inclusive_ms'):
            paired.append(dict(contrast=name, coefficients=coefficients, metric=metric,
                               **paired_contrast(per_request, coefficients, metric)))
    return per_request, summary, paired


def _sealed_trials(root, stage, inputs):
    base = root / 'gpu' / stage
    stage_path = base / 'complete.json'
    proof = _read(stage_path)
    _need(proof.get('passed') is True and proof.get('resources_closed') is True,
          'GPU stage is not sealed and closed: ' + stage)
    _bind(stage_path, inputs)
    result = []
    for seal_path in sorted(base.rglob('complete.json')):
        if seal_path == stage_path or not (seal_path.parent / 'trial.json').exists():
            continue
        seal = _read(seal_path)
        _need(seal.get('passed') is True, 'Trial did not pass')
        _bind(seal_path, inputs)
        trial_path, events_path = seal_path.parent / 'trial.json', seal_path.parent / 'events.json.gz'
        _bind(trial_path, inputs, seal['trial_sha256'])
        _bind(events_path, inputs, seal['events_sha256'])
        result.append((_read(trial_path), _read(events_path), str(trial_path)))
    count = proof.get('trials', proof.get('trial_count'))
    if isinstance(count, list):
        count = len(count)
    _need(count == len(result) and bool(result), 'Stage sealed trial count differs')
    return result, proof


def _references(root, inputs):
    path = root / 'inputs.json'
    manifest = _read(path)
    _bind(path, inputs)
    _need(manifest.get('passed') is True and tuple(manifest.get('request_ids', ())) == REQUEST_IDS,
          'Frozen oldfive-request manifest differs')
    requests = {row['id']: row for row in manifest['requests']}
    _need(set(requests) == set(REQUEST_IDS) and len(manifest['requests']) == len(REQUEST_IDS),
          'Prepared requests are missing or duplicated')
    references = {}
    for rid, row in requests.items():
        _need(row['n_decode'] == DECODE_STEPS and len(row['generated_token_ids']) == DECODE_STEPS + 1,
              'Prepared trajectory length differs')
        ref_path = Path(row['reference_path'])
        _bind(ref_path, inputs, row['reference_sha256'])
        with gzip.open(ref_path, 'rt', encoding='utf-8') as stream:
            events = [json.loads(line) for line in stream if line.strip()]
        grid = {(step, layer) for step in range(DECODE_STEPS) for layer in TARGETS}
        refs = {}
        for event in events:
            key = event['decode_step'], event['target_layer']
            _need(key not in refs and key in grid, 'Oldreference duplicate or unexpected event')
            ids = event.get('predicted_experts', event.get('ids'))
            _need(isinstance(ids, list) and len(ids) == TOP_K and len(set(ids)) == TOP_K,
                  'Oldreference Top6 invalid')
            refs[key] = (event['candidate'], event['fallback_reason'], tuple(sorted(ids)))
        _need(set(refs) == grid, 'Oldprediction reference is incomplete')
        references[rid] = refs
    return manifest, requests, references


def _fmt(value):
    return '未测' if value is None else f'{value:.3f}'


def _markdown(summary, paired, scope):
    text = ['本轮只消融专家权重的跨Token缓存复用，不消融KV Cache，也不改变真实模型或历史检索。', '',
        '同轮固定5条旧GSM8K请求，每方法3轮，共60次正式请求；不是新的广泛验证集。'
        '每题64次真实单Token decode。旧准确率与旧耗时没有混入本轮性能均值。', '',
        '| 方法 | 完整请求ms | prefill ms | decode ms/Token | 尾排空ms | decode按需copy | decode预取copy | decode总copy |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        text.append('| ' + row['arm'] + ' | ' + ' | '.join(_fmt(row[key]) for key in
            ('request_ms', 'prefill_ms', 'decode_ms_per_token', 'tail_drain_ms',
             'decode_physical_demand_transfers', 'decode_physical_prefetch_transfers',
             'decode_physical_transfers')) + ' |')
    text += ['', 'A=lru_demand；B=lru_prefetch；C=one_shot_demand；D=one_shot_prefetch。'
        'C/D只在decode取消跨Token专家复用：prefill原样运行，进入decode清空其逻辑映射，'
        '同Token、同目标事件的预取仍然可以提前完成并被使用。物理专家槽始终复用，不逐次释放。', '',
        '| 配对差值 | 指标 | 差值 | 请求级95%区间 |', '|---|---|---:|---|']
    for row in paired:
        if row['metric'] in ('request_ms', 'decode_ms_per_token', 'decode_physical_transfers'):
            text.append('| ' + row['contrast'] + ' | ' + row['metric'] + ' | ' + _fmt(row['delta'])
                        + ' | [' + _fmt(row['ci95_low']) + ', ' + _fmt(row['ci95_high']) + '] |')
    text += ['', '差值方向：C−A描述无预测时移除跨Token复用的影响；D−C描述无复用时预取的影响；'
        'B−A描述有LRU时预取的影响；交互项为(B−A)−(D−C)。正时延差值代表更慢。'
        '先在每题内平均三轮，再对五题等权；2000次bootstrap以整条配对请求为单位，seed17。'
        '这些区间只描述本机和这五题，不把60次运行当60条独立题目。', '',
        'C每请求decode必须恰好搬9984次专家，D至少9984次；D比此数多出的复制可能是错误或最终未使用的预取。'
        'ready/inflight是访问时的状态，不能全部叫LRU命中；same_event_prefetch与prior_token_reuse分别保存。'
        '预取来源存在不意味着本次预测在原生Gate前完成。取消跨Token复用由逐Token/层退休协议、'
        '最终空逻辑映射及物理copy不变量校验；没有额外观测全量跨Token命中计数，该字段留空，'
        '不能把协议推导的0冒充实测hit counter。', '',
        '完整请求时延包含必要尾部排空；actual_trial_wall另列外层调用和验证成本。'
        'acquire墙钟包含锁、调度及等待，copy流event区间可能含主机提交间隙；二者都不是精确硬件stall或纯DMA。'
        '本轮没有精确依赖stall测量，相关字段留空，重叠分项不得相加解释全部时延。', '',
        'CPU-ready预测时延从任务输入可用/入队至CPU实际可用ID，包含排队；无预测组留空。'
        'P50/P95/P99先在每次请求的事件内计算，再按三轮和五题等权，不能当全部事件混合分位数。'
        '内存同时保存进程RSS/PSS与cgroup current/peak/events，两种计账不能相互替代。'
        '13 GB为NVML采样目标，不是任意时刻硬隔离；未观测的内存不补0。', '',
        f"原生生成、停止原因、全decode专家集合一致：{scope['native_equality_verified']}；"
        f"预测逐事件匹配旧CPU参考：{scope['prediction_reference_verified']}。", '',
        '本轮只重测系统对照，未重跑50题准确率；没有把历史约89.75%写成本轮新质量结果。', '',
        '复现：`python3 -m moe_am.cache_ablation run`。已封存阶段按收据复用，不重跑旧实验。']
    return '\n'.join(text) + '\n'


def report(root=ROOT):
    root = Path(root).resolve()
    inputs = {}
    config_path = root / 'config.json'
    config = _read(config_path)
    _bind(config_path, inputs)
    manifest, requests, references = _references(root, inputs)
    trials, stage_proof = _sealed_trials(root, 'pilot', inputs)
    _need(len(trials) == len(ARMS) * len(REQUEST_IDS) * ROUNDS, 'Expected60 formal trials')
    rows, layers, signatures, memories, native_signatures = [], [], {}, [], {}
    memory_rows = []
    native_values = {}
    for raw, detail, path in trials:
        row, layer_rows, native, signature = flatten_trial(raw, detail)
        arm, rid = row['arm'], row['request_id']
        generation = (raw['generated_token_ids'], raw['stop_reason'], raw['native_expert_sha256'])
        _need(isinstance(generation[0], list) and len(generation[0]) == DECODE_STEPS + 1,
              'Expected65 actual generated tokens')
        _need(generation[0] == requests[rid]['generated_token_ids']
              and generation[1] == requests[rid]['stop_reason'],
              'Generation or stop differs from original saved trajectory')
        if rid in native_signatures:
            _need(native_signatures[rid] == generation and native_values[rid] == native,
                  'True generation, stop or native expert demand changed across arms/rounds')
        native_signatures[rid], native_values[rid] = generation, native
        if signature:
            if rid in signatures:
                _need(signatures[rid] == signature, 'Prediction differs across arms or rounds')
            signatures[rid] = signature
            _need(signature == references[rid], 'Prediction candidate/fallback/Top6 differs from oldCPU reference')
        rows.append(row)
        layers.extend(layer_rows)
        memories.append(dict(request_id=rid, arm=arm, round=row['round'], trial=path,
            cpu_memory=raw.get('cpu_memory'), cgroup_before=raw.get('cgroup_before'),
            cgroup_after=raw.get('cgroup_after'), cache_reuse_audit=raw.get('cache_reuse_audit'),
            gpu={key: value for key, value in raw.items() if key.startswith(('gpu_', 'sampled_'))}))
        memory_rows.append(memory_observations(raw))
    per_request, summary, paired = aggregate_trials(rows)
    for path in (root / 'prepare/complete.json', root / 'gpu/smoke/complete.json',
                 root / 'gpu/pilot/setup.json'):
        if path.exists():
            _bind(path, inputs)
    scope = dict(formal_trials=len(rows), unique_requests=len(REQUEST_IDS), measured_rounds=ROUNDS,
        decode_steps_per_request=DECODE_STEPS, native_equality_verified=True,
        prediction_reference_verified=True, stage_proof=stage_proof, config=config,
        input_manifest_path=str(root / 'inputs.json'),
        input_manifest_summary={key: value for key, value in manifest.items()
                                if key != 'requests'},
        actual_memory_records=memories, bootstrap_replicates=2000, bootstrap_seed=17,
        exact_gpu_dependency_stall_measured=False, sampler_is_instantaneous_hard_cap=False,
        no_reuse_scope='decode only; no prior-token reuse; same-event prefetch allowed; prefill unchanged',
        old_accuracy_replayed=False, coarse_or_fine_library_used=False)
    out = root / 'report'
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / 'performance_by_trial.csv', rows)
    _write_csv(out / 'performance_by_request.csv', per_request)
    _write_csv(out / 'performance_summary.csv', summary)
    _write_csv(out / 'paired_contrasts.csv', paired)
    _write_csv(out / 'copies_by_trial_layer.csv', layers)
    _write_csv(out / 'memory_observations.csv', memory_rows)
    (out / 'setup_and_scope.json').write_text(json.dumps(scope, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    (out / 'summary.md').write_text(_markdown(summary, paired, scope), encoding='utf-8')
    result = dict(passed=True, complete=True, formal_trials=len(rows), native_equality_verified=True,
        module_source_sha256=_sha(Path(__file__)), inputs=inputs,
        outputs={path.name: _sha(path) for path in out.iterdir() if path.name != 'complete.json'})
    (out / 'complete.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    return result
