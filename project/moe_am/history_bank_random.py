"""Matched random-representative control on the saved WildChat80 development stream."""

from __future__ import annotations

import csv
import gc
import gzip
import hashlib
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, quantiles

from .common import atomic_json, digest, read_json, sha_file

SAMPLED = Path('/opt/moe/data/results/deepseek_coarse1000_sampled_v1')
SEEDS = (17, 29, 43)
METRICS = ('recall_at_6', 'exact_match', 'fallback_rate')
TARGETS = tuple(range(2, 27))
SELECTION_SHA = '8d1e57457d0f22f7fdd9490c58e37ff6bf0e948e08410094a308274342f4dd89'
SAMPLE_SHA = 'f48d9d012a0cc271fb80b494d21dc97214a11b1e95b37c6158d082abe8c50aaa'
REF_OWNER_SHA = '94f11797f2dfa9d138ec851bc3000e1a696da882da0a1cb62d3130165d4c7439'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sample_matched(pool, counts, seed):
    """Draw without replacement within category; public coordinates break input-order dependence."""
    groups = defaultdict(list)
    seen = set()
    for row in pool:
        coordinate = (row['request_id'], row['decode_step'])
        require(coordinate not in seen and coordinate[1] >= 1, 'Invalid or duplicate candidate coordinate')
        seen.add(coordinate)
        groups[row['category']].append(row)
    require(set(groups) == set(counts), 'Category inventory differs')
    result = []
    for category, count in sorted(counts.items()):
        rows = sorted(groups[category], key=lambda row: (row['request_id'], row['decode_step']))
        require(type(count) is int and 0 <= count <= len(rows), 'Unattainable category count')
        sub_seed = hashlib.sha256(f'{seed}\0{category}'.encode()).digest()
        result.extend(random.Random(sub_seed).sample(rows, count))
    return sorted(result, key=lambda row: (row['request_id'], row['decode_step']))


def source_coordinates(build, selection, sample):
    """Recover sealed source indices using the published all-valid, canonical inventory."""
    require(selection['invalid_count'] == 0 and selection['valid_count'] == selection['source_count'],
            'Noncontiguous valid indices need an explicit coordinate inventory')
    coordinates = []
    previous = None
    for row in build['traces']:
        rid = row['id']
        require(previous is None or previous < rid, 'Build manifest order is not canonical')
        previous = rid
        size = max(0, row['n_decode'] - 1)
        statistics = row['statistics']
        require(statistics['candidate_endpoints_u_ge_1'] == statistics['fully_valid_endpoints'] == size,
                'Source contains unaccounted invalid endpoints')
        for step in range(1, row['n_decode']):
            coordinates.append(dict(request_id=rid, document_group=row['document_group'], category=row['category'],
                                    decode_step=step, trace_path=row['trace_path'], trace_sha256=row['trace_sha256']))
    require(len(coordinates) == selection['source_count'], 'Source population differs')
    indices = sample['candidate_indices']
    require(indices == sorted(set(indices)) and all(0 <= i < len(coordinates) for i in indices),
            'Invalid sampled pool indices')
    eligible = set(indices)
    selected = []
    for representative in selection['representatives']:
        index = representative['source_pool_row']
        require(index in eligible, 'Chosen representative is outside the candidate pool')
        row = coordinates[index]
        require(all(row[key] == representative[key] for key in row), 'Selected source coordinate changed')
        selected.append(row)
    pool = [coordinates[i] for i in indices]
    require(Counter(row['category'] for row in pool) == sample['candidate_counts'], 'Sample pool counts differ')
    require(Counter(row['category'] for row in selected) == selection['selected_by_category'],
            'Selected category counts differ')
    return pool, selected


def checked(path, sha):
    require(path.is_file() and not path.is_symlink() and sha_file(path) == sha, f'Source changed: {path}')
    return path


def frozen():
    from coarse1000_lru256_v1.runner import request_rows
    from . import coarse1000_layer1_worker as old
    from .coarse1000_layer1_eval import validate_disjoint

    selection = read_json(checked(SAMPLED / 'selection/selection.json', SELECTION_SHA))
    sample = read_json(checked(SAMPLED / 'selection/sample.json', SAMPLE_SHA))
    require(selection['model_revision'] == old.REVISION and selection['passed']
            and sample['run_identity'] == selection['run_identity'], 'Frozen selection identity mismatch')
    refdir = SAMPLED / 'validation/full'
    owner = read_json(checked(refdir / 'owner_complete.json', REF_OWNER_SHA))
    reference = read_json(checked(refdir / 'cpu_complete.json', owner['peer_sha256']['cpu']))
    require(owner['passed'] and reference['passed'] and reference['request_count'] == 80
            and reference['banks']['candidate']['selection_sha256'] == SELECTION_SHA, 'Invalid validation receipt')
    checked(old.BUILD, selection['source_manifest_sha256'])
    checked(old.VALIDATION, reference['validation_manifest_sha256'])
    checked(old.MODEL / '.moe_am_verified.json', reference['embedding']['model_receipt_sha256'])
    build, validation = old.manifests()
    validate_disjoint(build, validation)
    order = request_rows()
    require([r['id'] for r in order] == reference['ordered_ids'], 'Changed development stream')
    pool, selected = source_coordinates(build, selection, sample['sample'])
    require(len(selected) == 1000 and len(pool) == 6385, 'Wrong study population')
    arms = {'selected': selected}
    for seed in SEEDS:
        arms[f'random_{seed}'] = sample_matched(pool, selection['selected_by_category'], seed)
    relative = 'validation/full/by_request_layer.csv.gz'
    with gzip.open(checked(SAMPLED / relative, reference['outputs'][relative]), 'rt') as stream:
        prior = {(r['request_id'], r['scope'], int(r['target_layer'])): r for r in csv.DictReader(stream)
                 if r['arm'] == 'candidate_coarse_only' and int(r['target_layer']) in TARGETS}
    require(len(prior) == len(order) * len(TARGETS) * 2, 'Incomplete archived comparison')
    return order, arms, prior


def pairs(benchmark, control, *, draws=2000, seed=17):
    """Eight classes equal; whole requests resampled together for all metrics."""
    require(benchmark.keys() == control.keys() and benchmark, 'Missing or unpaired requests')
    categories = sorted({key[0] for key in benchmark})
    keys_by_class = [sorted(key for key in benchmark if key[0] == cat) for cat in categories]
    delta = {key: tuple(x - y for x, y in zip(benchmark[key], control[key], strict=True))
             for key in benchmark}
    boot = [[] for _ in METRICS]
    rng = random.Random(seed)
    for _ in range(draws):
        totals = [0.] * len(METRICS)
        for keys in keys_by_class:
            sampled = rng.choices(keys, k=len(keys))
            for index in range(len(METRICS)):
                totals[index] += sum(delta[key][index] for key in sampled) / len(sampled)
        for index, total in enumerate(totals):
            boot[index].append(total / len(categories))
    result = {}
    for index, metric in enumerate(METRICS):
        intervals = quantiles(boot[index], n=40, method='inclusive')
        points = [mean(mean(table[key][index] for key in keys) for keys in keys_by_class)
                  for table in (benchmark, control, delta)]
        result[metric] = dict(selected=points[0], control=points[1], difference=points[2],
                              ci95=[intervals[0], intervals[-1]])
    return result


def request_means(rows, scope):
    grouped = defaultdict(list)
    for row in rows:
        if row['scope'] == scope and int(row['n_events']) > 0:
            grouped[(row['category'], row['request_id'])].append(row)
    for values in grouped.values():
        require(sorted(int(row['target_layer']) for row in values) == list(TARGETS),
                'Incomplete physical layer coverage')
    return {key: [mean(float(row[name]) for row in values) for name in METRICS]
            for key, values in grouped.items()}


def stored_rows(path):
    with gzip.open(path, 'rt', newline='') as stream:
        return list(csv.DictReader(stream))


def measure(arm, coordinates, order, gate_context, prior, guard):
    from .coarse1000_layer1_eval import _load_legacy_rows
    from .fine_sim_lru_state import FineState
    from .fine_sim_lru_replay import CausalLocalPredictor, load_trace, replay_request

    ordered, arrays = _load_legacy_rows(coordinates, guard=guard)
    state = FineState(arrays, ordered, mode='coarse_only')
    predictor = CausalLocalPredictor(state, *gate_context)
    counts = []
    for item in order:
        guard()
        trace = load_trace(item)
        result = replay_request(predictor, item, trace, guard=guard)
        for row in result['metrics']:
            scope = 'first_decode' if row['scope'] == 'cold' else 'main'
            entry = dict(request_id=item['id'], category=item['category'], scope=scope,
                         target_layer=row['target_layer'], n_events=row['events'],
                         recall_at_6=row['recall_at6'], exact_match=row['exact_set'],
                         fallback_rate=row['fallback_rate'])
            expected = prior[item['id'], scope, row['target_layer']]
            require(entry['n_events'] == int(expected['n_events']) and item['category'] == expected['category'],
                    'Events do not align on development stream')
            if arm == 'selected':
                for name in METRICS:
                    if not entry['n_events']:
                        require(expected[name] == '' and entry[name] is None, 'Missing-value convention differs')
                    else:
                        require(abs(entry[name] - float(expected[name])) < 1e-12,
                                f"Archived coarse-only metrics not reproduced: {item['id']}/{scope}/{row['target_layer']}")
            counts.append(entry)
        del result, trace
    return counts


def save_counts(path, records):
    partial = path.with_suffix('.partial')
    with gzip.open(partial, 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(records[0]))
        writer.writeheader()
        writer.writerows(records)
    os.replace(partial, path)


def run(output, guard):
    """Use from a single guarded CPU worker after the weight comparison has finished."""
    import torch
    from .coarse1000_layer1_worker import MODEL
    from .coarse_replay import context

    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized(),
            'Control requires an explicitly CPU-only worker')
    torch.set_num_threads(1)
    guard()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    order, arms, prior = frozen()
    config = dict(schema='coarse-matched-random-v1', seeds=list(SEEDS), selection_sha256=SELECTION_SHA,
                  source_pool_sha256=SAMPLE_SHA, source_records=50076, offered_records=6385,
                  frozen_weights=[0.5, 0.5], source_sha256=sha_file(Path(__file__)),
                  stratification='exact realized per-category counts', layers=list(TARGETS),
                  requests=[x['id'] for x in order], bootstrap='2000 whole requests, stratified by category, seed17')
    gate_context = context(str(MODEL))
    tables = {}
    receipts = {}
    for arm, coords in arms.items():
        guard()
        arm_path = output / arm
        arm_path.mkdir(exist_ok=True)
        manifest = [dict(request_id=r['request_id'], decode_step=r['decode_step'], category=r['category'],
                         document_group=r['document_group'], trace_sha256=r['trace_sha256']) for r in coords]
        coords_path = arm_path / 'coordinates.json'
        data = arm_path / 'by_request_layer.csv.gz'
        proof = arm_path / 'complete.json'
        binding = digest(dict(config=config, coordinates=manifest, arm=arm))
        if proof.exists():
            saved = read_json(proof)
            require(saved.get('binding') == binding and saved.get('passed'), 'Existing arm identity differs')
            checked(coords_path, saved['coordinates_sha256'])
            checked(data, saved['by_request_layer_sha256'])
        else:
            atomic_json(coords_path, manifest)
            records = measure(arm, coords, order, gate_context, prior, guard)
            guard()
            save_counts(data, records)
            atomic_json(proof, dict(passed=True, binding=binding, arm=arm, records=len(coords),
                                    requests=len(order), coordinates_sha256=sha_file(coords_path),
                                    by_request_layer_sha256=sha_file(data)))
            del records
            gc.collect()
        tables[arm] = stored_rows(data)
        receipts[arm] = sha_file(proof)

    rows = []
    for scope in ('main', 'first_decode'):
        benchmark = request_means(tables['selected'], scope)
        for arm in arms:
            if arm == 'selected':
                continue
            control = request_means(tables[arm], scope)
            result = pairs(benchmark, control)
            for name, metric in result.items():
                rows.append(dict(scope=scope, method=arm, requests=len(benchmark), metric=name, **metric))
    guard()
    require(not torch.cuda.is_initialized(), 'Unexpected CUDA initialization')
    summary = dict(passed=True, config=config, scope_note='Layer 1 not measured: dense m0 values saved only for selected coordinates.',
                   generator='historical traces only', selected_reference_check='matched archived counts and three metrics at each request/scope/layer',
                   receipts=receipts, contrasts=rows)
    text = ['# 等容量粗库选点对照', '',
            '在同一批 80 条 WildChat 开发请求上比较覆盖增益选点与分层随机选点。四个库各有 1,000 条，'
            '八类名额逐类相同，使用同一份 6,385 条可入选坐标。每组仅查询静态粗库，两路权重均为 0.5。', '',
            '| 范围 | 随机种子 | 有效请求 | 指标 | 覆盖贪心 | 随机 | 贪心减随机，百分点 [95%区间] |',
            '|---|---:|---:|---|---:|---:|---:|']
    names = {'recall_at_6': 'Recall@6', 'exact_match': '完整 Top-6', 'fallback_rate': '回退率'}
    for row in rows:
        lo, hi = row['ci95']
        scope = '主集' if row['scope'] == 'main' else '首步'
        text.append(f"| {scope} | {row['method'].split('_')[1]} | {row['requests']} | {names[row['metric']]} "
                    f"| {row['selected']:.3%} | {row['control']:.3%} | {100*row['difference']:+.3f} "
                    f"[{100*lo:+.3f}, {100*hi:+.3f}] |")
    text += ['', '比较覆盖物理层 2–26。历史建库池只在特定入选坐标保存了第 1 层所需的 dense m0 原值，'
             '所以第 1 层的随机选点对照留空。各随机种子单列，配对区间以请求为单位、八类分层、重采样 2,000 次。'
             '这些请求已参与早期开发，结果仅描述该开发集上的选点差异。']
    (output / 'RESULTS.zh.md').write_text('\n'.join(text) + '\n')
    atomic_json(output / 'complete.json', summary)
    return summary
