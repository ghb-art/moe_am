"""Request/category-balanced accuracy and coverage report, SVG output only."""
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
import time

import numpy as np

from .common import atomic_json, check_lease, now, read_json, sha_file
from .wildchat_bank import CATEGORIES, LAYERS, _csv, _directory_bytes, memory_snapshot, read_input_jsonl

METRICS = ('recall_at6', 'exact_set', 'fallback')


def read_metrics(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        result = list(csv.DictReader(stream))
    for row in result:
        for name in ('target_layer', 'events'):
            row[name] = int(row[name])
        for name in (*METRICS, 'valid_candidates', 'nearest_joint_cosine'):
            row[name] = None if row[name] == '' else float(row[name])
    return result


def per_request(rows, scope='main', layer=None):
    grouped = defaultdict(list)
    identities = {}
    for row in rows:
        identities[row['request_id']] = row['category']
        if row['scope'] == scope and (layer is None or row['target_layer'] == layer):
            grouped[row['request_id']].append(row)
    return {rid: {'category': category,
            **{metric: statistics.mean(r[metric] for r in grouped[rid] if r[metric] is not None)
               if any(r[metric] is not None for r in grouped[rid]) else None for metric in METRICS}}
            for rid, category in identities.items()}


def category_equal(values, metric, ids=None):
    classes = defaultdict(list)
    for rid in (list(values) if ids is None else ids):
        row = values[rid]
        if row[metric] is not None:
            classes[row['category']].append(row[metric])
    if set(classes) != set(CATEGORIES):
        return None
    return statistics.mean(statistics.mean(classes[c]) for c in CATEGORIES)


def bootstrap_draws(values, *, repetitions=2000, seed=17):
    """Whole requests, stratified by the eight fixed categories.

    The same draws are reused across all stages and metrics. No Token or layer
    is resampled independently; draws retain the complete request statistics.
    """
    ids = {c: sorted(rid for rid, row in values.items() if row['category'] == c) for c in CATEGORIES}
    if any(not x for x in ids.values()):
        raise ValueError('Bootstrap needs request identities in all eight categories')
    rng = random.Random(seed)
    return [[rng.choice(ids[c]) for c in CATEGORIES for _ in ids[c]] for _ in range(repetitions)]


def intervals(values, draws, metrics=METRICS):
    output = {}
    for metric in metrics:
        samples = [category_equal(values, metric, ids) for ids in draws]
        samples = [s for s in samples if s is not None]
        output[metric] = {'mean': category_equal(values, metric),
            'ci_low': float(np.quantile(samples, .025)) if samples else None,
            'ci_high': float(np.quantile(samples, .975)) if samples else None,
            'valid_bootstrap_draws': len(samples)}
    return output


def paired_comparison(a, b, draws, metrics=METRICS):
    if set(a) != set(b):
        raise ValueError('Stage comparison must retain the same requests')
    delta = {}
    for rid in a:
        if a[rid]['category'] != b[rid]['category']:
            raise ValueError('A request cannot change category across stages')
        delta[rid] = {'category': a[rid]['category'],
            **{metric: None if a[rid][metric] is None or b[rid][metric] is None
               else b[rid][metric] - a[rid][metric] for metric in metrics}}
    return intervals(delta, draws, metrics)


def _known_sum(values):
    values = list(values)
    return None if any(value is None for value in values) else sum(values)


def collection_costs(root, stages, *, guard=lambda: None):
    """Derive costs from existing capture metadata; never run a model.

    Stage manifests are cumulative. Each request's accepted capture is counted
    once in the all-phase total, and build stage deltas exclude prior requests.
    Failed uncommitted attempts remain in guard logs, not invented here.
    """
    root = Path(root)
    phases = [('smoke', None), ('validation', None)] + [('build', n) for n in stages]
    request_rows, phase_rows, receipts = [], [], {}
    previous_build = set()
    unique_capture_times = {}
    for kind, stage in phases:
        guard()
        directory = root / 'collection' / kind
        suffix = f'_{stage:04d}' if stage is not None else ''
        manifest_path = directory / ('trace_manifest' + suffix + '.json')
        if not manifest_path.exists():
            continue
        def existing_json(path):
            if not path.is_file():
                return {}
            receipts[str(path)] = sha_file(path)
            return read_json(path)
        manifest = existing_json(manifest_path)
        setup = existing_json(directory / ('setup' + suffix + '.json'))
        memory = existing_json(directory / ('memory' + suffix + '.json'))
        worker_key = 'smoke' if kind == 'smoke' else ('collect-' + kind + (f'-{stage}' if stage else ''))
        worker = existing_json(root / 'worker_receipts' / (worker_key + '.json'))
        current = set()
        times, new_times, n_decode, payload = [], [], 0, []
        for item in manifest['traces']:
            guard()
            metadata_path = Path(item['metadata_path'])
            if item.get('metadata_sha256') is not None and sha_file(metadata_path) != item['metadata_sha256']:
                raise ValueError('Accepted collection metadata changed')
            metadata = existing_json(metadata_path)
            rid = str(item['id'])
            current.add(rid)
            elapsed = metadata.get('collection_wall_seconds')
            if elapsed is not None and (not isinstance(elapsed, (float, int)) or not math.isfinite(elapsed) or elapsed < 0):
                raise ValueError('Invalid measured collection wall time')
            is_new = kind != 'build' or rid not in previous_build
            times.append(elapsed)
            if is_new:
                new_times.append(elapsed)
            unique_capture_times[(kind, rid)] = elapsed
            n_decode += int(metadata['n_decode'])
            payload.append(metadata.get('statistics', {}).get('tensor_payload_bytes'))
            request_rows.append({'collection_kind': kind, 'stage_requests': stage,
                'request_id': rid, 'category': item['category'],
                'n_decode': metadata['n_decode'], 'stop_reason': metadata['stop_reason'],
                'new_to_cumulative_build_stage': is_new,
                'accepted_request_capture_wall_s': elapsed,
                'capture_time_scope': 'native hooked generation + CPU key construction + trace serialization/hash; not pure decode latency',
                'isolated_key_construction_s': None,
                'missing_breakdown_reason': 'Not separately instrumented; included in accepted_request_capture_wall_s',
                'tensor_payload_bytes': metadata.get('statistics', {}).get('tensor_payload_bytes'),
                'metadata_path': str(metadata_path), 'metadata_sha256': receipts[str(metadata_path)]})
        phase_rows.append({'collection_kind': kind, 'stage_requests': stage,
            'cumulative_requests': len(current), 'new_stage_request_count': len(new_times),
            'cumulative_decode': n_decode,
            'accepted_cumulative_capture_wall_s': _known_sum(times),
            'accepted_new_stage_capture_wall_s': _known_sum(new_times),
            'latest_successful_worker_wall_s': worker.get('wall_seconds'),
            'latest_worker_setup_s': setup.get('setup_seconds'),
            'isolated_model_load_s': None, 'isolated_key_construction_s': None,
            'missing_breakdown_reason': 'Model load is included in setup; key work is included in capture; isolated fields were not measured',
            'sampled_gpu_peak_bytes': memory.get('sampled_device_peak_bytes'),
            'gpu_peak_allocated_bytes': memory.get('torch_peak_allocated_bytes'),
            'gpu_peak_reserved_bytes': memory.get('torch_peak_reserved_bytes'),
            'gpu_sampling_target_bytes': memory.get('sampled_gpu_target_bytes'),
            'parameter_unique_device_bytes': setup.get('parameter_device_bytes'),
            'actual_device_map': setup.get('actual_device_map'),
            'cumulative_tensor_payload_bytes': _known_sum(payload),
            'wall_scope': 'Successful attempt and accepted requests only; failed attempts and idle waits are not included'})
        if kind == 'build':
            previous_build = current
    numeric_peaks = {}
    for field in ('sampled_gpu_peak_bytes', 'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes'):
        values = [row[field] for row in phase_rows if row[field] is not None]
        numeric_peaks[field] = max(values) if values else None
    summary = {'accepted_unique_capture_requests': len(unique_capture_times),
        'capture_identity_unit': '(collection kind, request ID); includes native smoke captures separately',
        'accepted_unique_request_capture_wall_s': _known_sum(unique_capture_times.values()),
        'successful_worker_wall_s': _known_sum(row['latest_successful_worker_wall_s'] for row in phase_rows),
        **numeric_peaks,
        'gpu_peak_scope': 'Max of actual finite-rate capture samples / PyTorch phase peaks; not instantaneous isolation',
        'missing_breakdowns': ['isolated model loading', 'isolated CPU key construction'],
        'capture_cpu_rss_peak_bytes': None,
        'capture_cpu_peak_reason': 'Native capture metadata does not contain a process RSS peak; selection/validation CPU peaks are separately recorded',
        'timing_scope': 'Accepted capture and successful workers only; no online inference speed claim'}
    return request_rows, phase_rows, summary, receipts


def validation_coverage(root, stage, metrics, *, guard=lambda: None):
    """Summarize already sealed prediction scores on the same80 requests."""
    folder = Path(root) / 'validation' / str(stage)
    identities = {row['request_id']: row['category'] for row in metrics}
    rows = []
    for rid, category in sorted(identities.items()):
        guard()
        directory = folder / 'requests' / hashlib.sha256(rid.encode()).hexdigest()[:24]
        proof = read_json(directory / 'complete.json')
        path = directory / 'events.jsonl.gz'
        if sha_file(path) != proof['outputs']['events.jsonl.gz']:
            raise ValueError('Sealed prediction events changed before coverage postprocessing')
        buckets = defaultdict(list)
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                event = json.loads(line)
                if event['request_id'] != rid or event['category'] != category:
                    raise ValueError('Prediction event identity differs from accuracy rows')
                buckets[(event['scope'], event['target_layer'])].append(event)
        for scope in ('main', 'cold'):
            for layer in LAYERS:
                events = buckets[(scope, layer)]
                scores = [float(event['score']) for event in events
                          if event['score'] is not None and math.isfinite(event['score'])]
                values = np.asarray(scores, np.float64)
                distances = np.sqrt(np.maximum(0., 2. - 2. * values))
                def quantile(array, q):
                    return float(np.quantile(array, q)) if len(array) else None
                rows.append({'stage_requests': stage, 'request_id': rid, 'category': category,
                    'scope': scope, 'target_layer': layer, 'events': len(events),
                    'valid_nearest_scores': len(scores), 'undefined_nearest_scores': len(events) - len(scores),
                    'cos_mean': float(values.mean()) if len(values) else None,
                    'cos_p05': quantile(values, .05), 'cos_median': quantile(values, .5),
                    'cos_p95': quantile(values, .95),
                    'distance_mean': float(distances.mean()) if len(distances) else None,
                    'distance_p05': quantile(distances, .05), 'distance_median': quantile(distances, .5),
                    'distance_p95': quantile(distances, .95),
                    'fallback_counts': dict(Counter(event['fallback_reason'] for event in events
                                                   if event['fallback_reason'] is not None)),
                    'score_scope': 'nearest representative joint cosine in original Gate-projected centered unit-key space; not raw a/m cosine'})
    return rows


def coverage_requests(rows, scope='main', layer=None):
    grouped = defaultdict(list)
    identities = {row['request_id']: row['category'] for row in rows}
    for row in rows:
        if row['scope'] == scope and (layer is None or row['target_layer'] == layer):
            grouped[row['request_id']].append(row)
    return {rid: {'category': category,
        **{metric: statistics.mean(row[metric] for row in grouped[rid] if row[metric] is not None)
           if any(row[metric] is not None for row in grouped[rid]) else None
           for metric in ('cos_mean', 'distance_mean')}} for rid, category in identities.items()}


def report(lease=None):
    from . import wildchat_spec as spec
    started = time.perf_counter()
    folder = spec.ROOT / 'report'
    folder.mkdir(parents=True, exist_ok=True)
    stages, metrics, coverage, selections = {}, {}, {}, {}
    source_receipts = {}
    for stage in spec.STAGES:
        check_lease(lease)
        validation = spec.ROOT / 'validation' / str(stage)
        selection = spec.ROOT / 'selection' / str(stage)
        for source in (validation / 'complete.json', selection / 'complete.json'):
            if not read_json(source).get('passed'):
                raise ValueError('All four stages must complete before the final report')
            source_receipts[str(source)] = sha_file(source)
        proof = read_json(validation / 'complete.json')
        if sha_file(validation / 'by_request_layer.csv') != proof['metrics_sha256']:
            raise ValueError('Stage accuracy metrics changed')
        metrics[stage] = read_metrics(validation / 'by_request_layer.csv')
        stages[stage] = per_request(metrics[stage])
        selections[stage] = read_json(selection / 'selection.json')
        coverage[stage] = selections[stage]['coverage_summary']['layers']
    draws = bootstrap_draws(stages[spec.STAGES[0]], repetitions=2000, seed=17)
    atomic_json(folder / 'bootstrap_request_ids.json', {
        'seed': 17, 'repetitions': 2000, 'unit': 'whole request within category',
        'category_equal': True, 'draws': draws})
    summaries, request_rows, layer_rows, category_rows = [], [], [], []
    for stage in spec.STAGES:
        check_lease(lease)
        for scope in ('main', 'cold'):
            requests = per_request(metrics[stage], scope)
            result = intervals(requests, draws)
            summaries.append({'stage_requests': stage, 'scope': scope,
                'validation_requests': len(requests),
                'requests_with_main_events': sum(r['recall_at6'] is not None for r in requests.values()),
                'events': sum(r['events'] for r in metrics[stage] if r['scope'] == scope),
                **{f'{metric}_{field}': value for metric in METRICS
                   for field, value in result[metric].items()}})
            for rid, row in sorted(requests.items()):
                request_rows.append({'stage_requests': stage, 'request_id': rid, 'scope': scope, **row})
            for category in CATEGORIES:
                members = [row for row in requests.values() if row['category'] == category]
                category_rows.append({'stage_requests': stage, 'scope': scope, 'category': category,
                    'requests_total': len(members),
                    'requests_valid': sum(r['recall_at6'] is not None for r in members),
                    **{metric: statistics.mean(r[metric] for r in members if r[metric] is not None)
                       if any(r[metric] is not None for r in members) else None for metric in METRICS}})
            for layer in LAYERS:
                values = per_request(metrics[stage], scope, layer)
                result = intervals(values, draws)
                layer_rows.append({'stage_requests': stage, 'scope': scope, 'target_layer': layer,
                    **{f'{metric}_{field}': value for metric in METRICS
                       for field, value in result[metric].items()}})
    comparisons = []
    for earlier, later in ((200, 400), (400, 800), (800, 1000), (200, 1000)):
        for scope in ('main', 'cold'):
            result = paired_comparison(per_request(metrics[earlier], scope),
                                       per_request(metrics[later], scope), draws)
            for metric, value in result.items():
                comparisons.append({'earlier_stage': earlier, 'later_stage': later,
                                    'scope': scope, 'metric': metric, **value})
    all_request_layer = [dict(row, stage_requests=stage)
                         for stage in spec.STAGES for row in metrics[stage]]
    _csv(folder / 'quality_summary.csv', summaries)
    _csv(folder / 'accuracy_by_request.csv', request_rows)
    _csv(folder / 'accuracy_by_request_layer.csv', all_request_layer)
    _csv(folder / 'accuracy_by_layer.csv', layer_rows)
    _csv(folder / 'accuracy_by_category.csv', category_rows)
    _csv(folder / 'stage_differences.csv', comparisons)
    _csv(folder / 'coverage_by_layer.csv', [dict(row, stage_requests=stage)
                                          for stage in spec.STAGES for row in coverage[stage]])
    fixed_rows, fixed_summaries, fixed_layers, fixed_categories = {}, [], [], []
    for stage in spec.STAGES:
        check_lease(lease)
        fixed_rows[stage] = validation_coverage(spec.ROOT, stage, metrics[stage],
                                               guard=lambda: check_lease(lease))
        for scope in ('main', 'cold'):
            values = coverage_requests(fixed_rows[stage], scope)
            result = intervals(values, draws, ('cos_mean', 'distance_mean'))
            fixed_summaries.append({'stage_requests': stage, 'scope': scope,
                'validation_requests': len(values),
                'requests_with_defined_coverage': sum(row['cos_mean'] is not None for row in values.values()),
                'cos_mean': result['cos_mean']['mean'],
                'cos_ci_low': result['cos_mean']['ci_low'], 'cos_ci_high': result['cos_mean']['ci_high'],
                'distance_mean': result['distance_mean']['mean'],
                'distance_ci_low': result['distance_mean']['ci_low'],
                'distance_ci_high': result['distance_mean']['ci_high'],
                'valid_bootstrap_draws': result['cos_mean']['valid_bootstrap_draws'],
                'weighting': 'target layers equal within request; requests equal within category; eight categories equal'})
            for layer in LAYERS:
                layer_values = coverage_requests(fixed_rows[stage], scope, layer)
                fixed_layers.append({'stage_requests': stage, 'scope': scope, 'target_layer': layer,
                    'cos_mean': category_equal(layer_values, 'cos_mean'),
                    'distance_mean': category_equal(layer_values, 'distance_mean'),
                    'requests_with_defined_coverage': sum(row['cos_mean'] is not None for row in layer_values.values())})
            for category in CATEGORIES:
                members = [row for row in values.values() if row['category'] == category]
                fixed_categories.append({'stage_requests': stage, 'scope': scope, 'category': category,
                    'requests_total': len(members),
                    'requests_valid': sum(row['cos_mean'] is not None for row in members),
                    **{metric: statistics.mean(row[metric] for row in members if row[metric] is not None)
                       if any(row[metric] is not None for row in members) else None
                       for metric in ('cos_mean', 'distance_mean')}})
    fixed_differences = []
    for earlier, later in ((200, 400), (400, 800), (800, 1000), (200, 1000)):
        for scope in ('main', 'cold'):
            result = paired_comparison(coverage_requests(fixed_rows[earlier], scope),
                coverage_requests(fixed_rows[later], scope), draws, ('cos_mean', 'distance_mean'))
            for metric, value in result.items():
                fixed_differences.append({'earlier_stage': earlier, 'later_stage': later,
                                         'scope': scope, 'metric': metric, **value})
    _csv(folder / 'validation_coverage_by_request_layer.csv',
         [row for stage in spec.STAGES for row in fixed_rows[stage]])
    _csv(folder / 'validation_coverage_summary.csv', fixed_summaries)
    _csv(folder / 'validation_coverage_by_layer.csv', fixed_layers)
    _csv(folder / 'validation_coverage_by_category.csv', fixed_categories)
    _csv(folder / 'validation_coverage_stage_differences.csv', fixed_differences)
    capture_requests, capture_phases, capture_summary, capture_sources = collection_costs(
        spec.ROOT, spec.STAGES, guard=lambda: check_lease(lease))
    source_receipts.update(capture_sources)
    _csv(folder / 'collection_costs_by_request.csv', capture_requests)
    _csv(folder / 'collection_costs_by_stage.csv', capture_phases)
    capture_by_stage = {row['stage_requests']: row for row in capture_phases if row['collection_kind'] == 'build'}
    costs = []
    for stage in spec.STAGES:
        selected = read_json(spec.ROOT / 'selection' / str(stage) / 'complete.json')
        evaluated = read_json(spec.ROOT / 'validation' / str(stage) / 'complete.json')
        costs.append({'stage_requests': stage, 'candidate_count': selected['candidate_count'],
            'representatives': selected['representatives'],
            'representative_request_count': selections[stage]['representative_request_count'],
            'selection_this_successful_attempt_s': selected['elapsed_s'],
            'validation_this_successful_attempt_s': evaluated['elapsed_s'],
            'candidate_key_bytes': selections[stage]['candidate_key_bytes'],
            'selection_peak_rss_bytes': selections[stage]['memory']['peak_rss_bytes'],
            'validation_peak_rss_bytes': evaluated['memory']['peak_rss_bytes'],
            'operational_bank_tensor_bytes': evaluated['bank_numeric_bytes'],
            **{field: capture_by_stage.get(stage, {}).get(field) for field in (
                'accepted_cumulative_capture_wall_s', 'accepted_new_stage_capture_wall_s',
                'latest_successful_worker_wall_s', 'latest_worker_setup_s',
                'sampled_gpu_peak_bytes', 'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes')}})
    _csv(folder / 'costs_and_storage.csv', costs)
    check_lease(lease)
    _plots(folder, summaries, layer_rows, coverage, fixed_summaries, fixed_layers)
    final_manifest = read_json(spec.ROOT / 'bank_1024' / 'manifest.json')
    final_size = _directory_bytes(spec.ROOT / 'bank_1024')
    final_selection = selections[1000]
    input_path = spec.ROOT / 'inputs' / 'build.jsonl'
    inputs = read_input_jsonl(input_path)
    sampling_path = spec.ROOT / 'inputs' / 'sampling_audit.json'
    sampling = read_json(sampling_path)
    source_receipts[str(sampling_path)] = sha_file(sampling_path)
    review_audit = sampling['semantic_review']
    quotas = {category: sum(r['category'] == category for r in inputs) for category in CATEGORIES}
    main = {r['stage_requests']: r for r in summaries if r['scope'] == 'main'}
    lines = ['# WildChat八类请求：BF16固定粗库', '',
        f'模型：DeepSeek-V2-Lite Base，revision `{spec.REVISION}`。',
        f'数据：`{spec.DATA_REPO}@{spec.DATA_REVISION}`；seed17、英文首轮完整输入、512 Token上限。',
        '建库1000条、验证80条均来自去重隔离后的有界候选池，不是全WildChat的均匀样本。',
        '固定版本86片已扫描完毕，规则初筛交流候选516组；用户批准使用该池，其余七类仍至少1000组。'
        '初筛数量与逐条语义复核后的正式输入数量分开记录。',
        f'生成前逐条语义复核记录{review_audit["reviewed_inputs"]}条；'
        f'原抽样槽位替换{len(review_audit["replacements"])}条，保留每类配额、划分和阶段序号。'
        '仅依据输入完整性和主任务判断，不使用模型输出；审阅标签不等于人工金标准。', '',
        '## 数量与存储', '',
        '| 类别 | 建库请求 | 验证请求 |', '|---|---:|---:|']
    for category in CATEGORIES:
        lines.append(f'| {spec.CATEGORY_LABELS[category]} | {quotas[category]} | 10 |')
    lines += ['', f'1000请求阶段共有{final_selection["source_counts"]["recorded_decode"]:,}次真实decode，'
        f'{final_selection["source_counts"]["eligible_candidates"]:,}条完整合法候选（历史终点u≥1）。',
        f'1024条真实Token代表来自{final_selection["representative_request_count"]}个请求。'
        f'裸载荷{final_manifest["bare_payload_bytes"]:,} B；含状态的数值张量'
        f'{final_manifest["numerical_tensor_bytes"]:,} B；最终自含目录{final_size:,} B。',
        'a/m原始BF16、两路FP32键；未量化、未降维、未平均不同历史输出。'
        '数值张量大小不等于进程RSS或显存；本轮固定库CPU回放无GPU常驻银行。', '',
        '## 固定验证结果', '',
        '| 建库请求 | Recall@6 | 完整集合命中率 | 回退率 |', '|---:|---:|---:|---:|']
    for stage in spec.STAGES:
        row = main[stage]
        def percentage(name):
            return '未测' if row[name] is None else f'{row[name] * 100:.5f}%'
        lines.append(f'| {stage} | {percentage("recall_at6_mean")} | {percentage("exact_set_mean")} | {percentage("fallback_mean")} |')
    lines += ['', '主集排除首decode；首步单列。先请求内按目标层等权，再请求与八类等权。'
        '区间使用2000次分层整请求bootstrap，同一组重采样用于所有阶段。零事件保留缺失，不补零。',
        '覆盖采用固定FP64精确lazy覆盖增益贪心，未使用k-center；所有阶段1024条，'
        '频数只描述本批八类均衡数据，不加入查询分数。',
        '验证保持当前CPU单次局部联合检索、同一历史行配对、两次BF16残差相加和gamma-only Gate；'
        '真实标签来自模型原生Gate。本轮未启用在线细库。', '',
        '## 增加候选请求是否有帮助', '']
    for comparison in comparisons:
        if comparison['scope'] == 'main' and comparison['metric'] == 'recall_at6':
            mean, low, high = (comparison[k] for k in ('mean', 'ci_low', 'ci_high'))
            if mean is None:
                lines.append(f'- {comparison["earlier_stage"]}→{comparison["later_stage"]}：缺少合法共同请求。')
            elif low is None or high is None:
                lines.append(f'- {comparison["earlier_stage"]}→{comparison["later_stage"]}：Recall差值'
                    f'{mean * 100:+.5f}个百分点；有效重采样不足，95%区间未定义。')
            else:
                direction = '区间跨零，增益证据不足' if low <= 0 <= high else ('区间支持提升' if low > 0 else '区间支持下降')
                lines.append(f'- {comparison["earlier_stage"]}→{comparison["later_stage"]}：Recall差值'
                    f'{mean * 100:+.5f}个百分点，95%区间[{low * 100:+.5f}, {high * 100:+.5f}]；{direction}。')
    near_start = statistics.mean(row['weighted_cos_mean'] for row in coverage[200])
    near_end = statistics.mean(row['weighted_cos_mean'] for row in coverage[1000])
    lines += ['', f'建库候选自覆盖的逐层加权平均联合相似度：200请求{near_start:.6f}，1000请求{near_end:.6f}。'
        '候选集合本身不同，因此此差值不能单独证明验证覆盖改善；固定验证的最近代表分数另见请求／层表。', '',
        '## 同一80请求的验证覆盖', '',
        '| 建库请求 | 最近代表联合相似度 | 平均距离 | 有定义覆盖的请求 |', '|---:|---:|---:|---:|']
    for row in fixed_summaries:
        if row['scope'] != 'main':
            continue
        def number(value):
            return '未定义' if value is None else f'{value:.6f}'
        lines.append(f'| {row["stage_requests"]} | {number(row["cos_mean"])} | '
                     f'{number(row["distance_mean"])} | {row["requests_with_defined_coverage"]}/80 |')
    lines += ['', '这是固定独立验证请求在目标Gate投影、中心化、单位化后的最近代表联合余弦，'
        '不是原始a/m向量相似度，也不同于变化候选集的自覆盖。'
        '逐请求／层文件保留实际分数的p05、中位数、p95和未定义数量；不以0代替缺失。']
    for row in fixed_differences:
        if row['earlier_stage'] == 200 and row['later_stage'] == 1000 and row['scope'] == 'main' and row['metric'] == 'cos_mean':
            if row['mean'] is None:
                lines.append('固定验证覆盖差值缺少合法共同请求，未定义。')
            elif row['ci_low'] is None or row['ci_high'] is None:
                lines.append(f'1000−200请求的固定验证联合相似度差值为{row["mean"]:+.6f}；有效重采样不足，区间未定义。')
            else:
                lines.append(f'1000−200请求的固定验证联合相似度差值为{row["mean"]:+.6f}，'
                    f'95%请求级配对区间[{row["ci_low"]:+.6f}, {row["ci_high"]:+.6f}]。')
    def measured(value):
        return '未测' if value is None else str(value)
    lines += ['', '## 成本与边界', '',
        '采集、离线选点、验证和初始化耗时分开保存；选点初始增益含全候选两两运算，'
        '仅分块而不保存N×N矩阵。恢复前失败尝试及进度收据保留，成功尝试耗时不冒充整轮总墙钟。',
        '采集成本表从现有setup、memory和逐请求元数据派生。建库阶段同时给累计与新增请求成本，'
        '全阶段合计对每份已提交轨迹仅计一次，避免嵌套200/400/800/1000重复相加。'
        '模型加载包含在setup中，CPU键构建包含在逐请求采集中；未单独测量的拆分列留空并说明原因。',
        f'已提交轨迹的唯一请求采集墙钟合计：{measured(capture_summary["accepted_unique_request_capture_wall_s"])}秒；'
        f'实际GPU采样峰值：{measured(capture_summary["sampled_gpu_peak_bytes"])} B，'
        f'PyTorch allocated/reserved峰值分别为{measured(capture_summary["gpu_peak_allocated_bytes"])}/'
        f'{measured(capture_summary["gpu_peak_reserved_bytes"])} B。这些有限频率采样不构成瞬时硬隔离证明。',
        '所有预测值来自真实代表，同一代表ID提供配对m/a。高覆盖或本批准确率不能外推到全WildChat、'
        '全部任务、其他模型，也不能解释成专家预取或真实推理加速。', '',
        '复现／恢复：`python3 -m moe_am.wildchat_coarse run`；进度：'
        '`python3 -m moe_am.wildchat_coarse status`。已封存阶段按身份和文件摘要复用。']
    (folder / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    atomic_json(folder / 'setup_and_memory.json', {'passed': True,
        'source_receipts': source_receipts, 'bootstrap_seed': 17, 'repetitions': 2000,
        'bootstrap_scope': 'whole requests stratified by category, layers retained',
        'operational_bank': final_manifest, 'bank_directory_bytes': final_size,
        'collection_cost_summary': capture_summary, 'collection_phase_costs': capture_phases,
        'report_memory': memory_snapshot(), 'report_elapsed_s': time.perf_counter() - started,
        'timing_scope': 'collection/selection/evaluation construction costs only; no online or full-system benchmark'})
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.name != 'publication.json')
    proof = {'passed': True, 'at': now(), 'sources': source_receipts,
             'outputs': {p.name: sha_file(p) for p in files}, 'elapsed_s': time.perf_counter() - started}
    atomic_json(folder / 'publication.json', proof)
    return proof


def _plots(folder, summaries, layer_rows, coverage,
           validation_coverage_summary=None, validation_coverage_layers=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager
    from . import wildchat_spec as spec
    if not spec.FONT.is_file():
        raise ValueError('Installed Chinese font required')
    plt.rcParams['svg.fonttype'] = 'path'
    fontManager.addfont(str(spec.FONT))
    font = FontProperties(fname=str(spec.FONT))
    plt.rcParams['font.family'] = font.get_name()
    rows = [r for r in summaries if r['scope'] == 'main']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, metric, title in zip(axes, ('recall_at6', 'exact_set'), ('专家召回率', '完整集合命中率')):
        x = [r['stage_requests'] for r in rows]
        y = [100 * r[metric + '_mean'] if r[metric + '_mean'] is not None else np.nan for r in rows]
        low = [100 * r[metric + '_ci_low'] if r[metric + '_ci_low'] is not None else np.nan for r in rows]
        high = [100 * r[metric + '_ci_high'] if r[metric + '_ci_high'] is not None else np.nan for r in rows]
        ax.plot(x, y, 'o-', color='#d95f02')
        ax.fill_between(x, low, high, color='#d95f02', alpha=.15)
        ax.set_xticks(list(spec.STAGES))
        ax.set_xlabel('建库请求数', fontproperties=font)
        ax.set_ylabel('百分比', fontproperties=font)
        ax.set_title(title, fontproperties=font)
        ax.grid(alpha=.2)
    fig.savefig(folder / 'stage_accuracy.svg')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    colors = ('#1b9e77', '#7570b3', '#d95f02', '#e7298a')
    for stage, color in zip(spec.STAGES, colors):
        rows = [r for r in layer_rows if r['scope'] == 'main' and r['stage_requests'] == stage]
        axes[0].plot([r['target_layer'] for r in rows],
            [100 * r['recall_at6_mean'] if r['recall_at6_mean'] is not None else np.nan for r in rows],
            label=str(stage), color=color)
        axes[1].plot([r['layer'] for r in coverage[stage]],
                     [r['weighted_cos_mean'] for r in coverage[stage]], label=str(stage), color=color)
    for ax, title, ylabel in zip(axes, ('固定验证的分层召回率', '建库候选的分层覆盖'), ('召回率（百分比）', '联合余弦相似度')):
        ax.set_xlabel('物理目标层', fontproperties=font)
        ax.set_ylabel(ylabel, fontproperties=font)
        ax.set_title(title, fontproperties=font)
        ax.set_xticks([2, 12, 25, 26])
        ax.legend(title='建库请求数', prop=font, title_fontproperties=font)
        ax.grid(alpha=.2)
    fig.savefig(folder / 'layer_accuracy_and_coverage.svg')
    plt.close(fig)
    if validation_coverage_summary is not None and validation_coverage_layers is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        rows = [row for row in validation_coverage_summary if row['scope'] == 'main']
        def numeric(value):
            return np.nan if value is None else value
        x = [row['stage_requests'] for row in rows]
        y = [numeric(row['cos_mean']) for row in rows]
        low = [numeric(row['cos_ci_low']) for row in rows]
        high = [numeric(row['cos_ci_high']) for row in rows]
        axes[0].plot(x, y, 'o-', color='#d95f02')
        axes[0].fill_between(x, low, high, alpha=.15, color='#d95f02')
        axes[0].set_xticks(list(spec.STAGES))
        axes[0].set_xlabel('建库请求数', fontproperties=font)
        axes[0].set_ylabel('最近代表联合余弦相似度', fontproperties=font)
        axes[0].set_title('固定八类验证请求的覆盖', fontproperties=font)
        for stage, color in zip(spec.STAGES, colors):
            rows = [row for row in validation_coverage_layers
                    if row['stage_requests'] == stage and row['scope'] == 'main']
            axes[1].plot([row['target_layer'] for row in rows],
                         [numeric(row['cos_mean']) for row in rows], label=str(stage), color=color)
        axes[1].set_xticks([2, 12, 25, 26])
        axes[1].set_xlabel('物理目标层', fontproperties=font)
        axes[1].set_ylabel('最近代表联合余弦相似度', fontproperties=font)
        axes[1].set_title('同一验证集的逐层覆盖', fontproperties=font)
        axes[1].legend(title='建库请求数', prop=font, title_fontproperties=font)
        for ax in axes:
            ax.grid(alpha=.2)
        fig.savefig(folder / 'fixed_validation_coverage.svg')
        plt.close(fig)
