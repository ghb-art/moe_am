"""Chinese, SVG-only report for completed fixed-coarse/fine causal streams.

No experiment, dependency import, model load, or file write happens on import.
The report keeps audit-inclusive accuracy timers separate from measured replay.
"""
from __future__ import annotations

from collections import defaultdict, OrderedDict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

from .common import atomic_json, now, read_json, sha_file

MODES = ('coarse_only', 'coarse_recent', 'coarse_sim_lru')
LABELS = {'coarse_only': '固定粗库', 'coarse_recent': '粗库＋最近记录/FIFO',
          'coarse_sim_lru': '粗库＋SIM-LRU'}
METRICS = ('recall_at6', 'exact_set', 'fallback_rate', 'fine_selected_rate',
           'coarse_selected_rate', 'mean_raw_candidates', 'mean_valid_candidates')


def _csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def _read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _number(value):
    if value is None or value == '':
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('A report metric is nonfinite')
    return result


def aggregate(rows, group_fields):
    """Layers first averaged within a request, then requests equally weighted."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if int(row['events']) > 0:
            groups[tuple(row[k] for k in group_fields)][row['request_id']].append(row)
    result = []
    for key, requests in sorted(groups.items()):
        entry = dict(zip(group_fields, key))
        entry.update(requests=len(requests), events=sum(int(x['events']) for part in requests.values() for x in part))
        for metric in METRICS:
            by_request = [statistics.mean(_number(x[metric]) for x in part)
                          for part in requests.values()]
            entry[metric] = statistics.mean(by_request)
        result.append(entry)
    return result


def progress_rows(metrics, requests):
    """Cumulative request-equal main accuracy in the actual causal stream order."""
    per_request = aggregate([r for r in metrics if r['scope'] == 'main'], ('request_id',))
    mapping = {r['request_id']: r for r in per_request}
    used = []
    result = []
    ordered = sorted(requests, key=lambda r: int(r['stream_position']))
    if [int(r['stream_position']) for r in ordered] != list(range(len(ordered))):
        raise ValueError('Stream positions are missing or repeated')
    for request in ordered:
        if request['request_id'] in mapping:
            used.append(mapping[request['request_id']])
        result.append({'request_id': request['request_id'],
            'stream_position': int(request['stream_position']),
            'completed_requests': int(request['stream_position']) + 1,
            'eligible_main_requests': len(used),
            'recall_at6': statistics.mean(r['recall_at6'] for r in used) if used else None,
            'exact_set': statistics.mean(r['exact_set'] for r in used) if used else None})
    return result


def _request_folder(stream, rid):
    return Path(stream) / 'requests' / hashlib.sha256(str(rid).encode()).hexdigest()[:24]


def read_stream(path, *, seed, mode, tau):
    path = Path(path)
    proof = read_json(path / 'complete.json')
    binding = proof.get('binding', {})
    if (proof.get('passed') is not True or proof.get('requests') != 200
            or binding.get('mode') != mode or binding.get('seed') != seed
            or binding.get('tau') != (tau if mode == 'coarse_sim_lru' else None)):
        raise RuntimeError('A required formal200 stream is missing or has the wrong policy')
    for name, expected in proof['outputs'].items():
        if sha_file(path / name) != expected:
            raise RuntimeError('Sealed stream output changed: ' + str(path / name))
    metrics = _read_csv(path / 'accuracy_by_request_layer.csv')
    requests = _read_csv(path / 'requests.csv')
    if len(requests) != 200 or len({r['request_id'] for r in requests}) != 200:
        raise RuntimeError('The formal stream is not200 distinct requests')
    if sum(int(r['events']) for r in metrics) != proof['events']:
        raise RuntimeError('Metric event count differs from the sealed stream')
    if (len(metrics) != 200 * 2 * 25
            or len({(r['request_id'], r['scope'], r['target_layer']) for r in metrics}) != len(metrics)
            or {r['request_id'] for r in metrics} != {r['request_id'] for r in requests}
            or {r['scope'] for r in metrics} != {'main', 'cold'}):
        raise RuntimeError('Formal metrics omit or duplicate a request/layer/scope entry')
    if {int(r['target_layer']) for r in metrics} != set(range(2, 27)):
        raise RuntimeError('Formal stream omits a target layer')
    return proof, metrics, requests


def checkpoint_summary(stream, proof):
    candidates = []
    for path in (Path(stream) / 'checkpoint_0.json', Path(stream) / 'checkpoint_1.json'):
        if path.exists():
            item = read_json(path)
            if item.get('binding_id') != proof['binding_id']:
                raise RuntimeError('A checkpoint has a foreign stream identity')
            candidates.append((item['generation'], path, item))
    if not candidates:
        raise RuntimeError('The stream lacks its recoverable final fine-bank state')
    _, path, item = max(candidates, key=lambda row: row[0])
    state = item['fine_state']; slots = state['slots']
    if (item['generation'] != 200 or state['stream_position'] != 200
            or len(slots) > 1024 or len(state['lru_slots']) != len(slots)
            or len({r['slot'] for r in slots}) != len(slots)):
        raise RuntimeError('Final checkpoint population or causal prefix is incomplete')
    return {'checkpoint_path': str(path), 'checkpoint_sha256': sha_file(path),
        'checkpoint_bytes': path.stat().st_size, 'stored_generations': len(candidates),
        'fine_records': len(slots),
        'retained_prediction_uses': sum(r['prediction_uses'] for r in slots),
        'retained_similarity_refreshes': sum(r['similarity_refreshes'] for r in slots),
        'retained_refreshed_but_never_selected': sum(r['similarity_refreshes'] > 0 and r['prediction_uses'] == 0 for r in slots),
        'snapshot_scope': 'Final surviving records only; global counters include evicted records.',
        'payload_policy': 'Original BF16/FP32 payload recoverable by immutable trace path/SHA/row references',
        'source_refs': len(slots)}


def _updates(stream):
    requests = sorted(_read_csv(Path(stream) / 'requests.csv'), key=lambda r: int(r['stream_position']))
    for request in requests:
        path = _request_folder(stream, request['request_id']) / 'updates.jsonl.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    yield row['timing'], row['update']


def _events(stream):
    for request in _read_csv(Path(stream) / 'requests.csv'):
        path = _request_folder(stream, request['request_id']) / 'events.jsonl.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def record_usage(stream, *, seed, mode):
    """Actual returned predictions and similarity refreshes counted separately."""
    records = {}
    def entry(source, coordinate):
        key = source, coordinate['request_id'], int(coordinate['decode_step'])
        return records.setdefault(key, {'seed': seed, 'mode': mode, 'source': source,
            'request_id': key[1], 'decode_step': key[2], 'insertions': 0,
            'similarity_hits': 0, 'MRU_refreshes': 0, 'actual_prediction_adoptions': 0,
            'evictions': 0})
    for _, update in _updates(stream):
        if update['action'] == 'insert':
            entry('fine', update['coordinate'])['insertions'] += 1
        if update.get('evicted') is not None:
            entry('fine', update['evicted'])['evictions'] += 1
        if update['action'] in ('coarse_hit', 'fine_hit'):
            part = entry(update['best_source'], update['best_coordinate'])
            part['similarity_hits'] += 1
            part['MRU_refreshes'] += update['action'] == 'fine_hit'
    for event in _events(stream):
        if event.get('candidate_source') in ('fine', 'coarse') and event.get('candidate') is not None:
            if event.get('fallback_reason') is not None:
                raise RuntimeError('A fallback event cannot be counted as adopted history')
            entry(event['candidate_source'], event['candidate'])['actual_prediction_adoptions'] += 1
    return [dict(value, refreshed_but_never_adopted=(value['MRU_refreshes'] > 0 and value['actual_prediction_adoptions'] == 0))
            for _, value in sorted(records.items())]


def admission_summary(stream, output, *, seed=17, limit=200):
    """Keep every finite admission score and a fixed reservoir of duplicate hits."""
    rng = random.Random(seed)
    sampled, duplicates, scores, rows = [], 0, [], []
    for timing, update in _updates(stream):
        score = update.get('similarity')
        if score is not None:
            if not math.isfinite(score):
                raise RuntimeError('Nonfinite recorded admission similarity')
            scores.append(float(score))
            rows.append({'request_id': update['request_id'], 'decode_step': update['decode_step'],
                'sequence': update['sequence'], 'action': update['action'], 'best_source': update['best_source'],
                'similarity': score, 'fine_records': update['size']})
        if update['action'] in ('coarse_hit', 'fine_hit'):
            duplicates += 1
            if len(sampled) < limit:
                sampled.append(update)
            else:
                chosen = rng.randrange(duplicates)
                if chosen < limit:
                    sampled[chosen] = update
    _csv(output, rows)
    return sampled, {'finite_scores': len(scores), 'duplicate_hits': duplicates,
                     'sampled_duplicates': len(sampled), 'sample_seed': seed,
                     'score_min': min(scores) if scores else None,
                     'score_mean': statistics.mean(scores) if scores else None,
                     'score_max': max(scores) if scores else None}


def duplicate_diagnostics(sampled, *, spec, output):
    """Offline validation-only keys and paired future-value differences, no policy changes."""
    import numpy as np
    import torch
    from safetensors import safe_open
    from .fine_sim_lru_replay import load_fixed_bank
    arrays, coordinates, coarse_sha = load_fixed_bank(spec.BANK)
    by_coarse = {(c['request_id'], c['decode_step']): i for i, c in enumerate(coordinates)}
    manifest = read_json(spec.OLD_ROOT / 'collection/validation/trace_manifest.json')
    sources = {r['id']: r for r in manifest['traces']}
    cache, verified, rows = OrderedDict(), set(), []

    def trace_row(rid, step):
        item = sources[rid]
        path = item['trace_path']
        if path not in verified:
            if sha_file(path) != item['trace_sha256']:
                raise RuntimeError('Validation diagnostic trace SHA changed')
            verified.add(path)
        key = rid, int(step)
        if key not in cache:
            if len(cache) >= 2:
                cache.popitem(last=False)
            with safe_open(path, framework='pt', device='cpu') as handle:
                cache[key] = {name: handle.get_slice(name)[step]
                              for name in ('a', 'ffn', 'keys_a', 'keys_m')}
        cache.move_to_end(key)
        return cache[key]

    def errors(a, b):
        a, b = a.float().numpy(), b.float().numpy()
        na, nb = float(np.linalg.norm(a.astype(np.float64))), float(np.linalg.norm(b.astype(np.float64)))
        cosine = float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb)) if na and nb else None
        l2 = float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)))
        return cosine, l2, l2 / (na + 1e-8)

    for number, update in enumerate(sampled):
        query = update['coordinate']; best = update['best_coordinate']
        t = int(query['decode_step'])
        current = trace_row(query['request_id'], t)
        source_key = (best['request_id'], int(best['decode_step']))
        if update['best_source'] == 'coarse':
            i = by_coarse[source_key]
            ka, km = arrays['keys_a'][:, i], arrays['keys_m'][:, i]
            av, mv = arrays['values_a'][i], arrays['values_m'][i]
        else:
            source = trace_row(best['request_id'], int(best['decode_step']))
            ka, km = source['keys_a'], source['keys_m']
            av, mv = source['a'], source['ffn']
        for li, layer in enumerate(range(2, 27)):
            sa = float(np.dot(current['keys_a'][li].numpy(), ka[li].numpy()))
            sm = float(np.dot(current['keys_m'][li].numpy(), km[li].numpy()))
            ac, al2, arel = errors(current['a'][layer - 1], av[layer - 1])
            mc, ml2, mrel = errors(current['ffn'][layer - 2], mv[layer - 2])
            rows.append({'sample': number, 'request_id': query['request_id'], 'decode_step': t,
                'target_layer': layer, 'source': update['best_source'], 'matched_request_id': best['request_id'],
                'matched_decode_step': best['decode_step'], 'whole_record_similarity': update['similarity'],
                'key_a_similarity': sa, 'key_m_similarity': sm, 'layer_joint_similarity': .5 * (sa + sm),
                'paired_a_cosine': ac, 'paired_a_l2': al2, 'paired_a_relative_l2': arel,
                'paired_m_cosine': mc, 'paired_m_l2': ml2, 'paired_m_relative_l2': mrel})
    _csv(output, rows)
    return {'passed': True, 'samples': len(sampled), 'layer_rows': len(rows), 'seed': 17,
            'sampled_from': 'Chosen threshold validation duplicate hits only', 'coarse_sha256': coarse_sha,
            'native_row_cache_capacity': 2, 'full_request_vectors_cached': False,
            'raw_cosine_scope': 'Unprojected paired future output diagnostic, never used to alter admission or prediction',
            'undefined_zero_value_cosines': sum(r['paired_a_cosine'] is None for r in rows) + sum(r['paired_m_cosine'] is None for r in rows),
            'output_sha256': sha_file(output)}


def _figures(folder, progress, by_layer, font_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    if not Path(font_path).is_file():
        raise RuntimeError('The required Chinese font is unavailable')
    font = FontProperties(fname=str(font_path))
    plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False, 'svg.fonttype': 'path'})
    colors = ('#3572A5', '#E08E36', '#B34247')
    paths = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    for ax, metric, title in zip(axes, ('recall_at6', 'exact_set'), ('Recall@6', 'Top-6完整集合命中率')):
        for mode, color in zip(MODES, colors):
            part = [r for r in progress if r['seed'] == 17 and r['mode'] == mode]
            ax.plot([r['completed_requests'] for r in part], [r[metric] for r in part], label=LABELS[mode], color=color)
        ax.set(xlabel='已完成请求数', ylabel=title, title='主顺序：请求等权累计结果')
        ax.grid(alpha=.2); ax.legend(prop=font)
    path = folder / 'request_progress.svg'; fig.savefig(path); plt.close(fig); paths.append(path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    for ax, metric, title in zip(axes, ('recall_at6', 'exact_set'), ('Recall@6', 'Top-6完整集合命中率')):
        for mode, color in zip(MODES, colors):
            part = sorted((r for r in by_layer if r['seed'] == 17 and r['mode'] == mode and r['scope'] == 'main'),
                          key=lambda r: int(r['target_layer']))
            ax.plot([int(r['target_layer']) for r in part], [r[metric] for r in part], label=LABELS[mode], color=color)
        ax.set(xlabel='目标物理层', ylabel=title, title='DeepSeek-V2-Lite／WildChat测试200')
        ax.grid(alpha=.2); ax.legend(prop=font)
    path = folder / 'layer_accuracy.svg'; fig.savefig(path); plt.close(fig); paths.append(path)
    return paths


def benchmark_summary(folder):
    """Require actual five-request, three-round, correctly prefixed measurements."""
    folder = Path(folder)
    proof = read_json(folder / 'complete.json')
    if (proof.get('passed') is not True or proof.get('trials') != 45
            or proof.get('requests') != 5 or proof.get('rounds') != 3
            or proof.get('prefixes_verified') != 15 or proof.get('warmup_reset_verified') is not True
            or set(proof.get('methods', [])) != set(MODES)
            or proof.get('config', {}).get('consumer') != 'CPU expert IDs ready'):
        raise RuntimeError('Actual prefix-correct5x3x3 benchmark is incomplete')
    for name, expected in proof['outputs'].items():
        if sha_file(folder / name) != expected:
            raise RuntimeError('Benchmark aggregate artifact SHA changed: ' + name)
    receipts = {}
    for path in sorted((folder / 'trials').glob('*/complete.json')):
        value = read_json(path)
        if value.get('binding_id') != proof['binding_id']:
            continue
        key = f'{value["request_id"]}/{value["round"]}/{value["mode"]}'
        if key in receipts or proof['trial_receipts'].get(key) != sha_file(path):
            raise RuntimeError('Benchmark trial identity or SHA differs')
        for name, expected in value['outputs'].items():
            if sha_file(path.parent / name) != expected:
                raise RuntimeError('Benchmark trial numeric artifact changed')
        receipts[key] = str(path)
    if len(receipts) != 45 or set(receipts) != set(proof['trial_receipts']):
        raise RuntimeError('Benchmark lacks one or more measured trial receipts')
    rows = proof['summary']
    if len(rows) != 3 or {r['mode'] for r in rows} != set(MODES):
        raise RuntimeError('Benchmark summary does not cover the three methods')
    for row in rows:
        if (row.get('requests'), row.get('rounds'), row.get('trials')) != (5, 3, 15):
            raise RuntimeError('Benchmark summary sample count differs')
        for key in ('mean_request_replay_ms', 'mean_prediction_us', 'mean_token_us', 'mean_maintenance_us',
                    'prediction_p50_us', 'prediction_p95_us', 'token_p50_us', 'token_p95_us'):
            if row.get(key) is not None and (_number(row[key]) < 0):
                raise RuntimeError('A measured duration is negative')
    return proof, rows


def report():
    from . import fine_sim_lru_spec as spec
    spec.budget()
    started = time.perf_counter()
    calibration_path = spec.ROOT / 'calibration/complete.json'
    calibration = read_json(calibration_path)
    if calibration.get('passed') is not True or calibration.get('validation_requests') != 80 or calibration.get('test_traces_read') is not False:
        raise RuntimeError('Validation-only threshold selection is not sealed')
    benchmark_path = spec.ROOT / 'benchmark/complete.json'
    benchmark, timing = benchmark_summary(benchmark_path.parent)
    output = spec.ROOT / 'report'; output.mkdir(parents=True, exist_ok=True)
    all_metrics, quality, by_request, by_layer, by_category, progress, operations, memory, usages = [], [], [], [], [], [], [], [], []
    sources = {str(calibration_path): sha_file(calibration_path), str(benchmark_path): sha_file(benchmark_path)}
    populations = []
    for seed in (17, 23):
        for mode in MODES:
            folder = spec.ROOT / 'evaluation' / ('seed' + str(seed)) / mode
            proof, metrics, requests = read_stream(folder, seed=seed, mode=mode, tau=calibration['selected_tau'])
            populations.append({r['request_id'] for r in requests})
            sources[str(folder / 'complete.json')] = sha_file(folder / 'complete.json')
            tagged = [dict(r, seed=seed, mode=mode) for r in metrics]
            all_metrics.extend(tagged)
            quality.extend(aggregate(tagged, ('seed', 'mode', 'scope')))
            by_request.extend(aggregate(tagged, ('seed', 'mode', 'scope', 'request_id', 'category')))
            by_layer.extend(aggregate(tagged, ('seed', 'mode', 'scope', 'target_layer')))
            by_category.extend(aggregate(tagged, ('seed', 'mode', 'scope', 'category')))
            progress.extend(dict(r, seed=seed, mode=mode) for r in progress_rows(metrics, requests))
            checkpoint = checkpoint_summary(folder, proof)
            counters = proof['fine_counters']
            usage = record_usage(folder, seed=seed, mode=mode)
            usages.extend(usage)
            operations.append(dict(seed=seed, mode=mode, **counters,
                final_fine_records=checkpoint['fine_records'],
                retained_refreshed_but_never_matched=checkpoint['retained_refreshed_but_never_selected'],
                actual_fine_prediction_adoptions=sum(r['actual_prediction_adoptions'] for r in usage if r['source'] == 'fine'),
                refreshed_records_never_adopted=sum(r['refreshed_but_never_adopted'] for r in usage if r['source'] == 'fine')))
            memory.append({'seed': seed, 'mode': mode, **proof['state_storage'], **proof['memory'],
                           'request_atomic_checkpoint_bytes': checkpoint['checkpoint_bytes'],
                           'checkpoint_generations_retained': checkpoint['stored_generations']})
    if any(ids != populations[0] for ids in populations[1:]):
        raise RuntimeError('Methods/orders did not use exactly the same200 requests')
    from .fine_sim_lru_data import read_rows
    if populations[0] != {r['id'] for r in read_rows(spec.ROOT / 'inputs/test.jsonl')}:
        raise RuntimeError('Formal streams differ from the independently prepared test200')
    for name, values in [('quality_summary.csv', quality), ('accuracy_by_request.csv', by_request),
                         ('accuracy_by_layer.csv', by_layer), ('accuracy_by_category.csv', by_category),
                         ('request_progress.csv', progress), ('fine_operations.csv', operations), ('memory.csv', memory)]:
        _csv(output / name, values)
    _csv(output / 'record_usage.csv', usages)
    differences = []
    lookup = {(r['seed'], r['mode'], r['scope']): r for r in quality}
    for seed in (17, 23):
        for scope in ('main', 'cold'):
            for method, control in [('coarse_recent', 'coarse_only'), ('coarse_sim_lru', 'coarse_only'), ('coarse_sim_lru', 'coarse_recent')]:
                a, b = lookup[seed, method, scope], lookup[seed, control, scope]
                differences.append({'seed': seed, 'scope': scope, 'method': method, 'control': control,
                    'recall_delta': a['recall_at6'] - b['recall_at6'], 'exact_set_delta': a['exact_set'] - b['exact_set'],
                    'interval': 'not estimated: stateful fixed streams, permutations are not independent samples'})
    _csv(output / 'method_differences.csv', differences)
    _csv(output / 'timing_summary.csv', timing)
    chosen_folder = Path(calibration['chosen']['result_path']).parent
    sampled, duplicate_summary = admission_summary(chosen_folder, output / 'validation_admission_similarities.csv')
    diagnostics = duplicate_diagnostics(sampled, spec=spec, output=output / 'validation_duplicate_diagnostics.csv')
    atomic_json(output / 'duplicate_diagnostics.json', dict(diagnostics, admission_summary=duplicate_summary))
    figures = _figures(output, progress, by_layer, spec.FONT)
    lines = ['# DeepSeek固定粗库＋SIM-LRU细库实验', '',
        '固定800条WildChat建库、1024条BF16真实Token代表；验证80条选阈值，独立测试200条。细库上限1024条，初始为空并跨请求保留。真实模型路由未改变。', '',
        f"验证选择阈值为`{calibration['selected_tau']!r}`；仅使用验证数据的P50/P75/P90候选，按未舍入Recall、插入数、阈值顺序选择。", '',
        '| 顺序seed | 方法 | 主Recall@6 | 完整命中率 | 细库被选比例 | 回退率 |', '|---:|---|---:|---:|---:|---:|']
    for r in quality:
        if r['scope'] == 'main':
            lines.append(f"| {r['seed']} | {LABELS[r['mode']]} | {100*r['recall_at6']:.4f}% | {100*r['exact_set']:.4f}% | {100*r['fine_selected_rate']:.4f}% | {100*r['fallback_rate']:.4f}% |")
    lines += ['', '主统计先在请求内对目标层等权，再对有有效事件的请求等权；首decode单列，不将缺失请求补0。seed23只用于请求顺序敏感性检查，仍为同一批200条，不能当作400个独立请求。', '',
        '## 细库是否发挥作用', '',
        '| seed | 方法 | 插入 | 淘汰 | 粗库准入拦截 | 细库相似命中 | MRU刷新 | 实际采用细库 | 末态记录 |', '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in operations:
        lines.append(f"| {r['seed']} | {LABELS[r['mode']]} | {r.get('insertions',0)} | {r.get('evictions',0)} | {r.get('coarse_admission_hits',0)} | {r.get('fine_similarity_hits',0)} | {r.get('lru_refreshes',0)} | {r['actual_fine_prediction_adoptions']} | {r['final_fine_records']} |")
    lines += ['', '最近记录组是FIFO，按完整合法Token插入；SIM-LRU只因完整记录相似命中刷新MRU，逐层预测选择细库并不刷新。粗库永不淘汰。表中实际采用数来自最终返回的逐事件候选（含首步），不是合成失败前的检索命中计数。每条记录的刷新与实际采用分别保存在record_usage.csv，包含已淘汰记录。', '',
        '## 成本、内存与限制', '',
        '准确率回放中的逐事件时间包含SHA及诊断检查，明确不作为稳态预测时延。下表来自独立5条请求、各方法3轮的45次CPU回放；15个方法/请求前缀均与正式seed17流校验一致，预热后恢复原前缀。均值先请求内平均三轮，再对5请求等权；P50/P95为实际事件分位数，不是置信区间。', '',
        '| 方法 | 单次预测均值μs | 单次P95μs | 每Token预测＋维护ms | 维护均值ms/Token | 完整请求预测器回放ms |',
        '|---|---:|---:|---:|---:|---:|']
    def formatted(value, *, scale=1.):
        return '未测' if value is None else f'{value*scale:.4f}'
    for row in timing:
        lines.append('| ' + ' | '.join([LABELS[row['mode']], formatted(row['mean_prediction_us']),
            formatted(row['prediction_p95_us']), formatted(row['mean_token_us'], scale=.001),
            formatted(row['mean_maintenance_us'], scale=.001), formatted(row['mean_request_replay_ms'])]) + ' |')
    lines += ['',
        '每Token独立墙钟包含全部目标预测及真实记录准备、维护、发布；重叠或嵌套分项不相加替代总墙钟。轨迹读取、初始化、前缀恢复、检查点和写盘费用另记；这不是完整真实decode开销，也不证明推理加速。', '',
        'memory.csv分别保留粗库借用payload、细库预分配/实际占用、评分工作区、元数据及RSS/PSS/进程峰值。未用槽仍计入容量；表中容量不是总进程内存。最终状态使用原始轨迹SHA引用和完整槽映射/LRU/序号/计数恢复，两代滚动检查点不复制整套细库payload。', '',
        f"验证诊断：从选中阈值的{duplicate_summary['duplicate_hits']}次重复判定中，seed17固定抽样{len(sampled)}次；逐层键相似度与配对未来a/m差异见validation_duplicate_diagnostics.csv。原向量余弦只用于诊断，不加入入库或预测打分。", '',
        '结果只描述本机、当前冻结数据与顺序的专家预测质量、维护成本和存储；不继承原SIM-LRU论文的全部理论保证，不宣称预取或端到端收益。', '',
        '图片仅SVG：[请求推进曲线](request_progress.svg)、[逐层准确率](layer_accuracy.svg)。完整复现命令见项目WILDCHAT_FINE_SIM_LRU.md。']
    (output / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    outputs = {p.name: sha_file(p) for p in output.iterdir() if p.is_file() and p.name != 'publication.json'}
    result = {'passed': True, 'at': now(), 'schema': 'deepseek-fine-sim-lru-report-v1',
        'test_requests': 200, 'methods': list(MODES), 'seeds': [17, 23],
        'source_receipts': sources, 'selected_tau': calibration['selected_tau'],
        'duplicate_diagnostics': diagnostics, 'outputs': outputs,
        'SVG_only': True, 'actual_replay_not_model_decode': True,
        'report_wall_s': time.perf_counter() - started, 'all_formal_streams_complete': True}
    atomic_json(output / 'publication.json', result)
    spec.budget()
    return result
