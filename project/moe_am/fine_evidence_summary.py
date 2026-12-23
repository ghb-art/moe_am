"""Read-only paired summaries of the sealed coarse/FIFO CPU replay evidence.

Importing this module performs no I/O and loads no scientific dependencies.
Quality uses the same200 requests in each of two orders.  The existing timing
experiment has five requests, three repeats, and seed17 causal prefixes only.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


SOURCE_ROOT = Path('/opt/moe/data/results/deepseek_wildchat_fine_sim_lru_v1')
OUTPUT_ROOT = Path('/opt/moe/data/results/deepseek_fine_evidence_v1')
MODES = ('coarse_only', 'coarse_recent')
SEEDS = (17, 23)
LAYERS = tuple(range(2, 27))
QUALITY_METRICS = ('recall_at6', 'exact_set')
TIMING_METRICS = ('cpu_ready_us', 'token_wall_us', 'maintenance_us', 'request_replay_ms')
STORAGE_FIELDS = ('borrowed_coarse_payload_bytes', 'fine_preallocated_payload_bytes',
                  'fine_occupied_payload_bytes', 'metadata_array_bytes', 'score_workspace_bytes')


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _rows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def _number(value):
    result = float(value)
    _need(math.isfinite(result), 'Nonfinite metric in sealed evidence')
    return result


def _mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def _quantile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    low = int(position); high = min(low + 1, len(values) - 1)
    return values[low] + (position - low) * (values[high] - values[low])


def _write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def _counts(values):
    values = list(values)
    return {'gain_requests': sum(x > 0 for x in values),
            'same_requests': sum(x == 0 for x in values),
            'loss_requests': sum(x < 0 for x in values)}


def _index_quality(rows):
    result = {}
    for row in rows:
        key = str(row['request_id']), int(row['target_layer']), str(row['scope'])
        _need(key not in result, 'Duplicate request/layer/scope quality row')
        _need(key[2] in ('main', 'cold'), 'Unknown quality scope')
        _need(int(row['events']) >= 0, 'Negative event count')
        result[key] = row
    return result


def pair_quality(a_rows, b_rows, *, seed, layers=LAYERS):
    """Pair cell identities first, then layers within request, then requests.

    Event counts are descriptive and never used as request weights.  Empty
    request/layer cells remain missing rather than becoming zero accuracy.
    """
    a, b = _index_quality(a_rows), _index_quality(b_rows)
    _need(set(a) == set(b), 'Methods do not cover identical quality events')
    cells, request_rows = [], []
    request_ids = {key[0] for key in a}
    expected = {(rid, layer, scope) for rid in request_ids for layer in layers for scope in ('main', 'cold')}
    _need(set(a) == expected, 'Missing physical target layer/scope entry')
    categories = {}
    for key in sorted(a):
        x, y = a[key], b[key]
        _need(x['category'] == y['category'] and int(x['events']) == int(y['events']),
              'Paired quality category/event count differs')
        _need(categories.setdefault(key[0], x['category']) == x['category'], 'Request category changed')
        if not int(x['events']):
            continue
        cell = {'request_id': key[0], 'target_layer': key[1], 'scope': key[2],
                'category': x['category'], 'events': int(x['events'])}
        for metric in QUALITY_METRICS:
            cell['a_' + metric], cell['b_' + metric] = _number(x[metric]), _number(y[metric])
            _need(0 <= cell['a_' + metric] <= 1 and 0 <= cell['b_' + metric] <= 1,
                  'Accuracy lies outside [0,1]')
        cells.append(cell)
    requests = defaultdict(list)
    for cell in cells:
        requests[cell['request_id'], cell['scope']].append(cell)
    for (rid, scope), selected in sorted(requests.items()):
        row = {'seed': seed, 'request_id': rid, 'scope': scope, 'category': categories[rid],
               'layers': len(selected), 'events': sum(c['events'] for c in selected)}
        for metric in QUALITY_METRICS:
            row['a_' + metric] = _mean(c['a_' + metric] for c in selected)
            row['b_' + metric] = _mean(c['b_' + metric] for c in selected)
            row['delta_' + metric] = row['b_' + metric] - row['a_' + metric]
        request_rows.append(row)
    paired = []
    for scope in ('main', 'cold'):
        scoped = [c for c in cells if c['scope'] == scope]
        groups = [('all', 'all', scoped)]
        groups += [('layer', str(layer), [c for c in scoped if c['target_layer'] == layer]) for layer in layers]
        groups += [('category', category, [c for c in scoped if c['category'] == category])
                   for category in sorted({c['category'] for c in scoped})]
        for view, group, selected in groups:
            by_request = defaultdict(list)
            for cell in selected:
                by_request[cell['request_id']].append(cell)
            for metric in QUALITY_METRICS:
                av = [_mean(c['a_' + metric] for c in part) for part in by_request.values()]
                bv = [_mean(c['b_' + metric] for c in part) for part in by_request.values()]
                deltas = [y - x for x, y in zip(av, bv)]
                cell_deltas = [c['b_' + metric] - c['a_' + metric] for c in selected]
                paired.append({'section': 'quality', 'seed': seed, 'scope': scope, 'view': view,
                    'group': group, 'metric': metric, 'unit': 'proportion', 'paired_requests': len(av),
                    'request_layer_cells': len(selected), 'events_per_method': sum(c['events'] for c in selected),
                    'a': _mean(av), 'b': _mean(bv), 'delta_b_minus_a': _mean(deltas),
                    'delta_pp': 100 * _mean(deltas) if deltas else None, **_counts(deltas),
                    'gain_request_layer_cells': sum(d > 0 for d in cell_deltas),
                    'same_request_layer_cells': sum(d == 0 for d in cell_deltas),
                    'loss_request_layer_cells': sum(d < 0 for d in cell_deltas),
                    'measurement_basis': 'same_request_and_physical_layer; layers_then_requests_equal',
                    'note': 'Two orders reuse the same200 requests; not independent400.'})
    return paired, request_rows


def _load_stream(source, seed, mode, provenance):
    root = source / 'evaluation' / ('seed' + str(seed)) / mode
    proof_path = root / 'complete.json'; proof = _read(proof_path)
    _need(proof.get('passed') and proof.get('requests') == 200, 'Formal200 stream is not sealed')
    _need(proof['binding'].get('seed') == seed and proof['binding'].get('mode') == mode,
          'Formal stream policy/order identity differs')
    provenance[str(proof_path)] = _sha(proof_path)
    for name in ('accuracy_by_request_layer.csv', 'requests.csv'):
        path = root / name
        _need(_sha(path) == proof['outputs'][name], 'Sealed formal CSV changed: ' + str(path))
        provenance[str(path)] = proof['outputs'][name]
    metrics = _rows(root / 'accuracy_by_request_layer.csv')
    order = _rows(root / 'requests.csv')
    _need(len(order) == 200 and len({r['request_id'] for r in order}) == 200, 'Not200 unique requests')
    _need(sum(int(r['events']) for r in metrics) == proof['events'], 'Metric event count differs from stream seal')
    return proof, metrics, order


def audit_request_statistics(receipt, tokens):
    """The saved accuracy-with-audit observations, not fresh steady timing."""
    _need(receipt.get('passed') and receipt.get('timing_mode') == 'accuracy_with_audit',
          'Formal request receipt is not an accuracy-with-audit observation')
    _need(len(tokens) == receipt['n_decode'] and all(
        r['request_id'] == receipt['request_id'] and r['timing_mode'] == 'accuracy_with_audit'
        for r in tokens), 'Audit Token population differs')
    _need([int(r['decode_step']) for r in tokens] == list(range(receipt['n_decode'])),
          'Audit Token steps are missing or reordered')
    result = {'request_id': receipt['request_id'], 'n_decode': receipt['n_decode'],
        'token_wall_us': _mean(_number(r['token_prediction_and_maintenance_us']) for r in tokens),
        'maintenance_us': _mean(_number(r['maintenance_us']) for r in tokens),
        'request_replay_ms': _number(receipt['replay_wall_ms'])}
    for field in ('rss_bytes', 'pss_bytes', 'peak_rss_bytes'):
        result['request_end_' + field] = int(receipt['memory'][field])
    return result


def _load_audit_requests(source, seed, mode, proof, order, provenance):
    stream = source / 'evaluation' / ('seed' + str(seed)) / mode
    result = []
    for request in order:
        rid = request['request_id']
        folder = stream / 'requests' / hashlib.sha256(rid.encode()).hexdigest()[:24]
        path = folder / 'request.json'; receipt = _read(path)
        _need(_sha(path) == proof['request_receipts'][rid]
              and receipt['binding_id'] == proof['binding_id'] and receipt['request_id'] == rid,
              'Saved audit request receipt changed')
        tokens_path = folder / 'timing_tokens.csv'
        _need(_sha(tokens_path) == receipt['outputs']['timing_tokens.csv'], 'Saved audit Token timings changed')
        provenance[str(path)] = proof['request_receipts'][rid]
        provenance[str(tokens_path)] = receipt['outputs']['timing_tokens.csv']
        result.append(audit_request_statistics(receipt, _rows(tokens_path)))
    return result


def pair_audit_observations(a_rows, b_rows, *, seed):
    a, b = {r['request_id']: r for r in a_rows}, {r['request_id']: r for r in b_rows}
    _need(len(a) == len(a_rows) and len(b) == len(b_rows) and set(a) == set(b),
          'Audit observations do not cover the same unique requests')
    fields = ('token_wall_us', 'maintenance_us', 'request_replay_ms',
              'request_end_rss_bytes', 'request_end_pss_bytes', 'request_end_peak_rss_bytes')
    details = []
    for rid in sorted(a):
        _need(a[rid]['n_decode'] == b[rid]['n_decode'], 'Audit observations have different true decode lengths')
        row = {'seed': seed, 'request_id': rid, 'n_decode': a[rid]['n_decode']}
        for field in fields:
            row['a_' + field], row['b_' + field] = a[rid][field], b[rid][field]
            row['delta_' + field] = (b[rid][field] - a[rid][field]
                                     if a[rid][field] is not None and b[rid][field] is not None else None)
        details.append(row)
    pairs = []
    for field in fields:
        selected = [r for r in details if r['delta_' + field] is not None]
        memory = field.endswith('_bytes')
        pairs.append({'section': 'audit_memory' if memory else 'audit_timing', 'seed': seed,
            'scope': 'all_decode_including_first', 'view': 'all', 'group': 'formal200_with_audit',
            'metric': field, 'unit': 'bytes' if memory else 'ms' if field.endswith('_ms') else 'us',
            'paired_requests': len(selected), 'actual_decode_tokens_per_method': sum(r['n_decode'] for r in details),
            'a': _mean(r['a_' + field] for r in selected), 'b': _mean(r['b_' + field] for r in selected),
            'delta_b_minus_a': _mean(r['delta_' + field] for r in selected),
            'minimum_a': min((r['a_' + field] for r in selected), default=None),
            'maximum_a': max((r['a_' + field] for r in selected), default=None),
            'minimum_b': min((r['b_' + field] for r in selected), default=None),
            'maximum_b': max((r['b_' + field] for r in selected), default=None),
            'measurement_basis': 'saved_accuracy_with_audit; Token_means_then_requests_equal',
            'note': ('Process cumulative peak snapshot, not independent method peak.' if 'peak_' in field else
                     'Saved full200 observations with SHA/logging/scoring diagnostics; not independent steady timing.')})
    return pairs, details


def trial_statistics(receipt, events, tokens):
    """Steady-state timings plus actual before/after snapshots for one trial."""
    _need(receipt.get('passed') is True and receipt['n_decode'] == len(tokens), 'Incomplete benchmark trial')
    _need(receipt['event_count'] == len(events), 'Benchmark event count differs')
    rid = receipt['request_id']
    _need(all(x['request_id'] == rid and x['timing_mode'] == 'steady_replay' for x in tokens),
          'Benchmark contains audit-inclusive or foreign Token timing')
    _need([int(x['decode_step']) for x in tokens] == list(range(receipt['n_decode'])), 'Token timing is incomplete')
    expected = {(step, layer) for step in range(receipt['n_decode']) for layer in LAYERS}
    actual = {(int(e['decode_step']), int(e['target_layer'])) for e in events}
    _need(actual == expected and len(actual) == len(events)
          and all(e['request_id'] == rid for e in events), 'Prediction timing identities differ')
    result = {'request_id': rid, 'round': int(receipt['round']), 'n_decode': receipt['n_decode'],
              'cpu_ready_us': _mean(_number(x['cpu_ready_us']) for x in events),
              'token_wall_us': _mean(_number(x['token_prediction_and_maintenance_us']) for x in tokens),
              'maintenance_us': _mean(_number(x['maintenance_us']) for x in tokens),
              'request_replay_ms': _number(receipt['replay_wall_ms']),
              'cpu_ready_p95_us': _quantile([_number(x['cpu_ready_us']) for x in events], .95),
              'token_wall_p95_us': _quantile([_number(x['token_prediction_and_maintenance_us']) for x in tokens], .95)}
    for boundary in ('before', 'after'):
        snapshot = receipt['memory_' + boundary]
        for field in ('rss_bytes', 'pss_bytes', 'peak_rss_bytes'):
            result[boundary + '_' + field] = int(snapshot[field])
    storage = receipt['state_storage']
    for field in STORAGE_FIELDS:
        result[field] = int(storage[field])
    result['known_array_storage_bytes'] = sum(result[f] for f in
        ('borrowed_coarse_payload_bytes', 'fine_preallocated_payload_bytes', 'metadata_array_bytes', 'score_workspace_bytes'))
    result['metadata_python_bytes_estimate'] = int(storage['metadata_python_bytes'])
    return result


def pair_benchmark(a_trials, b_trials, *, rounds=3):
    """Equal repeats within request, then equal requests; never45 independent trials."""
    def index(values):
        result = {(x['request_id'], int(x['round'])): x for x in values}
        _need(len(result) == len(values), 'Repeated benchmark trial identity')
        return result
    a, b = index(a_trials), index(b_trials)
    _need(set(a) == set(b) and a, 'Methods have unmatched benchmark requests/repeats')
    ids = sorted({key[0] for key in a})
    _need(set(a) == {(rid, turn) for rid in ids for turn in range(rounds)}, 'Missing benchmark repeat')
    fields = (*TIMING_METRICS, 'cpu_ready_p95_us', 'token_wall_p95_us',
        *(x + '_' + field for x in ('before', 'after') for field in ('rss_bytes', 'pss_bytes', 'peak_rss_bytes')),
        *STORAGE_FIELDS, 'known_array_storage_bytes', 'metadata_python_bytes_estimate')
    request_rows, trial_rows = [], []
    for rid in ids:
        rows = {'request_id': rid, 'rounds': rounds}
        for turn in range(rounds):
            x, y = a[rid, turn], b[rid, turn]
            _need(x['n_decode'] == y['n_decode'], 'Methods timed different actual decode lengths')
            trial = {'request_id': rid, 'round': turn, 'n_decode': x['n_decode']}
            for field in fields:
                trial['a_' + field], trial['b_' + field] = x[field], y[field]
                trial['delta_' + field] = y[field] - x[field]
            trial_rows.append(trial)
        for field in fields:
            rows['a_' + field] = _mean(a[rid, t][field] for t in range(rounds))
            rows['b_' + field] = _mean(b[rid, t][field] for t in range(rounds))
            rows['delta_' + field] = rows['b_' + field] - rows['a_' + field]
        request_rows.append(rows)
    pairs = []
    for field in fields:
        is_time = field in TIMING_METRICS or field.endswith('_p95_us')
        cumulative_peak = field.endswith('peak_rss_bytes')
        category = 'timing' if is_time else 'memory_context' if cumulative_peak else 'memory'
        pairs.append({'section': category, 'seed': 17, 'scope': 'all_decode_including_first',
            'view': 'all', 'group': 'fixed5_seed17_prefix', 'metric': field,
            'unit': 'us' if field.endswith('_us') else 'ms' if field.endswith('_ms') else 'bytes',
            'paired_requests': len(ids), 'rounds': rounds, 'paired_trials': len(a),
            'a': _mean(r['a_' + field] for r in request_rows),
            'b': _mean(r['b_' + field] for r in request_rows),
            'delta_b_minus_a': _mean(r['delta_' + field] for r in request_rows),
            'minimum_a': min(r[field] for r in a.values()), 'maximum_a': max(r[field] for r in a.values()),
            'minimum_b': min(r[field] for r in b.values()), 'maximum_b': max(r[field] for r in b.values()),
            'measurement_basis': 'shared_seed17_long_prefix_steady_benchmark; repeats_then_requests_equal',
            'note': ('Process-lifetime cumulative peak; not independent method peak or paired peak increase.' if cumulative_peak else
                     'Estimated Python metadata, not unique tensor storage.' if field == 'metadata_python_bytes_estimate' else
                     'Measured CPU predictor replay only; not true model decode. No seed23 timing measured.')})
    # An explicit missing row prevents accidentally copying the seed17 numbers.
    for field in TIMING_METRICS:
        pairs.append({'section': 'timing', 'seed': 23, 'scope': 'all_decode_including_first', 'view': 'all',
            'group': 'not_measured', 'metric': field, 'unit': 'ms' if field.endswith('_ms') else 'us',
            'paired_requests': 0, 'a': None, 'b': None, 'delta_b_minus_a': None,
            'measurement_basis': 'not_measured', 'note': 'Seed23 has no independent steady benchmark; do not reuse seed17 as a second measurement.'})
    return pairs, request_rows, trial_rows


def _load_benchmark(source, provenance):
    root = source / 'benchmark'; proof_path = root / 'complete.json'; proof = _read(proof_path)
    _need(proof.get('passed') and proof.get('requests') == 5 and proof.get('rounds') == 3
          and proof.get('trials') == 45 and proof.get('prefixes_verified') == 15,
          'The original fixed5/3round prefix benchmark is incomplete')
    ids = proof['config']['selected_requests']
    _need(len(ids) == len(set(ids)) == 5, 'Benchmark request selection differs')
    _need(proof.get('warmup_reset_verified') is True, 'Benchmark warmup state was not reset')
    provenance[str(proof_path)] = _sha(proof_path)
    for name, expected in proof['outputs'].items():
        _need(_sha(root / name) == expected, 'Sealed benchmark output changed')
        provenance[str(root / name)] = expected
    prefixes = _rows(root / 'prefixes.csv')
    prefix_map = {(r['request_id'], r['mode']): r for r in prefixes}
    _need(len(prefix_map) == 15 and all(r['same_as_actual_accuracy_prefix'] == 'True' for r in prefixes),
          'Benchmark did not retain exact causal prefixes')
    for rid in ids:
        for mode in MODES:
            prefix = prefix_map[rid, mode]
            _need(Path(prefix['reference_receipt']).resolve().is_relative_to(
                (source / 'evaluation/seed17' / mode).resolve()), 'Timing prefix is not from seed17')
    trials = {mode: [] for mode in MODES}
    seen = set()
    for path in sorted((root / 'trials').glob('*/complete.json')):
        receipt = _read(path)
        if receipt['mode'] not in MODES:
            continue
        mode, rid, turn = receipt['mode'], receipt['request_id'], int(receipt['round'])
        key = rid, turn, mode
        _need(key not in seen and rid in ids and turn in range(3), 'Unexpected benchmark trial identity')
        seen.add(key)
        expected = proof['trial_receipts'][rid + '/' + str(turn) + '/' + mode]
        _need(_sha(path) == expected and receipt['binding_id'] == proof['binding_id'], 'Benchmark trial receipt changed')
        prefix = prefix_map[rid, mode]
        _need(receipt['prefix_semantic_sha256'] == prefix['prefix_semantic_sha256']
              and receipt['completed_prefix_requests'] == int(prefix['completed_prefix_requests']),
              'Trial prefix differs from the actual seed17 accuracy prefix')
        provenance[str(path)] = expected
        for filename in ('events.csv', 'tokens.csv'):
            _need(_sha(path.parent / filename) == receipt['outputs'][filename], 'Benchmark timing CSV changed')
            provenance[str(path.parent / filename)] = receipt['outputs'][filename]
        trials[mode].append(trial_statistics(receipt, _rows(path.parent / 'events.csv'), _rows(path.parent / 'tokens.csv')))
    _need(len(seen) == 30, 'Not all30 paired coarse/FIFO timing trials exist')
    return pair_benchmark(trials[MODES[0]], trials[MODES[1]])


def overall_table(quality, costs, audit_pairs, streams):
    def value(rows, seed, metric, side, **where):
        selected = [r for r in rows if r['seed'] == seed and r['metric'] == metric
                    and all(r.get(k) == v for k, v in where.items())]
        _need(len(selected) == 1, 'Overall summary source row is ambiguous or missing')
        return selected[0][side]
    result = []
    for seed in SEEDS:
        for side, mode in zip(('a', 'b'), MODES):
            endpoint = next(r for r in streams if r['seed'] == seed and r['mode'] == mode)
            row = {'seed': seed, 'mode': mode, 'unique_quality_requests': 200,
                'quality_population': 'same200_requests_in_each_order; not400',
                'main_recall_at6': value(quality, seed, 'recall_at6', side, scope='main', view='all'),
                'main_exact_set': value(quality, seed, 'exact_set', side, scope='main', view='all'),
                'cold_recall_at6': value(quality, seed, 'recall_at6', side, scope='cold', view='all'),
                'cold_exact_set': value(quality, seed, 'exact_set', side, scope='cold', view='all'),
                'quality_source': f'evaluation/seed{seed}/{mode}/accuracy_by_request_layer.csv',
                'audit_observation_requests': 200,
                'audit_token_wall_us': value(audit_pairs, seed, 'token_wall_us', side),
                'audit_maintenance_us': value(audit_pairs, seed, 'maintenance_us', side),
                'audit_request_replay_ms': value(audit_pairs, seed, 'request_replay_ms', side),
                'audit_mean_request_end_rss_bytes': value(audit_pairs, seed, 'request_end_rss_bytes', side),
                'audit_mean_request_end_pss_bytes': value(audit_pairs, seed, 'request_end_pss_bytes', side),
                'audit_stream_end_rss_bytes': endpoint['stream_end_rss_bytes'],
                'audit_stream_end_pss_bytes': endpoint['stream_end_pss_bytes'],
                'audit_timing_scope': 'saved_accuracy_with_SHA_logging_scoring; not_steady',
                'audit_source': f'evaluation/seed{seed}/{mode}/requests/*/timing_tokens.csv and request.json',
                'steady_timing_requests': 5 if seed == 17 else 0,
                'steady_timing_rounds': 3 if seed == 17 else None,
                'steady_cpu_ready_us': value(costs, 17, 'cpu_ready_us', side) if seed == 17 else None,
                'steady_token_wall_us': value(costs, 17, 'token_wall_us', side) if seed == 17 else None,
                'steady_maintenance_us': value(costs, 17, 'maintenance_us', side) if seed == 17 else None,
                'steady_request_replay_ms': value(costs, 17, 'request_replay_ms', side) if seed == 17 else None,
                'steady_timing_scope': 'shared_seed17_long_prefix_steady_benchmark' if seed == 17 else 'not_measured',
                'steady_source': 'benchmark/trials/*/complete.json and events.csv/tokens.csv' if seed == 17 else None,
                'fine_preallocated_payload_bytes': value(costs, 17, 'fine_preallocated_payload_bytes', side),
                'storage_source': 'seed17 benchmark actual state_storage; shared policy geometry, not new seed23 memory benchmark'}
            result.append(row)
    return result


def _markdown(quality, costs, overall_rows):
    text = ['固定粗库与粗库＋最近记录/FIFO：封存结果的配对复用。', '',
        'A为固定粗库，B为粗库＋最近记录/FIFO；差值均为B−A。两种顺序使用同一批200题，不能合称400个独立请求。', '',
        '| 请求顺序 | 范围 | 配对题数 | Recall@6 A / B | 差值（百分点） | 完整命中率 A / B | 差值（百分点） |',
        '|---|---|---:|---:|---:|---:|---:|']
    def quality_row(seed, scope, metric):
        return next(r for r in quality if r['seed'] == seed and r['scope'] == scope
                    and r['view'] == 'all' and r['metric'] == metric)
    for seed in SEEDS:
        for scope in ('main', 'cold'):
            recall, exact = quality_row(seed, scope, 'recall_at6'), quality_row(seed, scope, 'exact_set')
            text.append(f"| {seed} | {'主集，排除首decode' if scope == 'main' else '首decode单列'} | {recall['paired_requests']} | "
                f"{recall['a']*100:.4f}% / {recall['b']*100:.4f}% | {recall['delta_pp']:+.4f} | "
                f"{exact['a']*100:.4f}% / {exact['b']*100:.4f}% | {exact['delta_pp']:+.4f} |")
    text += ['', '质量先按同一请求、物理目标层与主集/首步对齐，再请求内层等权、请求等权；逐层、逐类及改善/不变/下降题数见paired.csv。事件没有作为独立样本；本次未新增bootstrap或推理实验。', '',
        '两种顺序的完整200题均有带SHA/日志/评分诊断的全量观察值，可直接配对；这些不是独立稳态基准。下表RSS/PSS为每题结束快照再题等权，末态快照另见overall_summary.csv。', '',
        '| 顺序 | 方法 | 审计每Token墙钟（ms） | 审计维护（μs/Token） | 每题结束RSS/PSS均值（MiB） | 共享seed17稳态每Token（ms） |',
        '|---|---|---:|---:|---:|---:|']
    for row in overall_rows:
        steady = f"{row['steady_token_wall_us']/1000:.3f}" if row['steady_token_wall_us'] is not None else 'NA（未测）'
        text.append(f"| {row['seed']} | {'A固定粗库' if row['mode'] == MODES[0] else 'B粗库＋FIFO'} | "
            f"{row['audit_token_wall_us']/1000:.3f} | {row['audit_maintenance_us']:.3f} | "
            f"{row['audit_mean_request_end_rss_bytes']/(1<<20):.2f} / {row['audit_mean_request_end_pss_bytes']/(1<<20):.2f} | {steady} |")
    text += ['',
        '以下是共享seed17长前缀稳态基准：固定5题，每题3轮，先题内平均轮次、再5题等权。包含首decode，不能与200题主集事件数混用。seed23没有新稳态计时，表中保留NA。', '',
        '| 口径 | A | B | B−A |', '|---|---:|---:|---:|']
    names = {'cpu_ready_us': '单次预测至CPU可用ID（μs）', 'token_wall_us': '独立每Token墙钟，含维护（μs）',
             'maintenance_us': '每Token维护（μs）', 'request_replay_ms': '完整请求的预测器回放（ms）'}
    for metric, label in names.items():
        row = next(r for r in costs if r['seed'] == 17 and r['metric'] == metric)
        text.append(f"| {label} | {row['a']:.3f} | {row['b']:.3f} | {row['delta_b_minus_a']:+.3f} |")
    text += ['| seed23稳态计时 | NA | NA | 未测 |', '',
        '独立Token墙钟已经包含维护，二者不能相加再算一次。请求回放不是模型生成或端到端decode延迟；原200题准确率流的墙钟含读盘、哈希、评分及审计，另列为诊断信息。', '',
        '| 实际CPU快照/存储 | A均值 | B均值 | B−A | A范围 / B范围 |', '|---|---:|---:|---:|---|']
    names = {'before_rss_bytes': '请求前RSS', 'after_rss_bytes': '请求后RSS',
             'before_pss_bytes': '请求前PSS', 'after_pss_bytes': '请求后PSS',
             'fine_preallocated_payload_bytes': '细库预分配payload', 'known_array_storage_bytes': '已知数组storage（含公共粗库）'}
    for metric, label in names.items():
        row = next(r for r in costs if r['seed'] == 17 and r['metric'] == metric)
        text.append(f"| {label}（MiB） | {row['a']/(1<<20):.3f} | {row['b']/(1<<20):.3f} | "
            f"{row['delta_b_minus_a']/(1<<20):+.3f} | {row['minimum_a']/(1<<20):.3f}–{row['maximum_a']/(1<<20):.3f} / "
            f"{row['minimum_b']/(1<<20):.3f}–{row['maximum_b']/(1<<20):.3f} |")
    text += ['', 'RSS/PSS来自同request、同round的实际before/after快照；范围为全部15轮对应快照范围。'
        '进程累计peak_rss只作为上下文保留，不能解释成方法独立峰值或用差值证明峰值增量。'
        '数组storage不含Python对象、模型/路由参数等共同开销，不能代替进程内存。GPU内存未在这批CPU回放中实测，记为不适用。', '',
        '本轮只重用已封存证据，没有新预测器运行、真实模型计时或吞吐收益验证。']
    return '\n'.join(text) + '\n'


def summarize(source_root=SOURCE_ROOT, output_root=OUTPUT_ROOT):
    """Build small derived tables in a new directory; never write old results."""
    source, output = Path(source_root).resolve(), Path(output_root).resolve()
    _need(output != source and not output.is_relative_to(source) and not source.is_relative_to(output),
          'Output must be separate from the sealed source tree')
    final = _read(source / 'complete.json')
    _need(final.get('passed') and final.get('full_scope_complete'), 'Original science is not complete')
    provenance = {str(source / 'complete.json'): _sha(source / 'complete.json')}
    quality, request_rows, stream_rows, audit_pairs, audit_request_rows = [], [], [], [], []
    populations = []
    for seed in SEEDS:
        loaded = [_load_stream(source, seed, mode, provenance) for mode in MODES]
        a, b = loaded
        _need(a[0]['binding']['ordered_inputs'] == b[0]['binding']['ordered_inputs'], 'Method input order differs')
        populations.append({r['id']: r['trace_sha256'] for r in a[0]['binding']['ordered_inputs']})
        pairs, requests = pair_quality(a[1], b[1], seed=seed)
        _need(len({r['request_id'] for r in requests}) == 200, 'Quality is not200 paired requests')
        quality.extend(pairs); request_rows.extend(requests)
        observations = [_load_audit_requests(source, seed, mode, loaded[i][0], loaded[i][2], provenance)
                        for i, mode in enumerate(MODES)]
        audit, detail = pair_audit_observations(*observations, seed=seed)
        _need(len(detail) == 200, 'The full audit observations are not200 paired requests')
        audit_pairs.extend(audit); audit_request_rows.extend(detail)
        for mode, proof, _, _ in [(MODES[i], *loaded[i]) for i in range(2)]:
            stream_rows.append({'seed': seed, 'mode': mode, 'requests': 200,
                'wall_s_this_invocation': proof.get('wall_s_this_invocation'),
                'full_stream_wall_measured_this_invocation': proof.get('full_stream_wall_measured_this_invocation'),
                'includes_diagnostics': proof.get('accuracy_timers_include_diagnostics'),
                'input_read_s': proof.get('input_read_s'), 'checkpoint_s': proof.get('checkpoint_s'),
                'result_write_s': proof.get('result_write_s'),
                'stream_end_rss_bytes': proof['memory']['rss_bytes'],
                'stream_end_pss_bytes': proof['memory']['pss_bytes'],
                'process_cumulative_peak_rss_bytes_context_only': proof['memory']['peak_rss_bytes'],
                'scope': 'Accuracy stream with I/O/SHA/scoring/audit; not the steady replay benchmark'})
    _need(populations[0] == populations[1] and len(populations[0]) == 200, 'Orders do not reuse identical200 true trajectories')
    costs, timing_requests, timing_trials = _load_benchmark(source, provenance)
    paired = quality + audit_pairs + costs
    for row in paired:
        row['row_kind'] = row['section']
        row['population'] = ('paired200_quality_same_trajectories' if row['section'] == 'quality' else
            'paired200_accuracy_with_audit' if row['section'].startswith('audit_') else
            'paired5_requests_x3_seed17_prefix' if row['seed'] == 17 else 'not_measured')
        row['timing_scope'] = ('not_timing' if row['section'] == 'quality' else
            'accuracy_with_SHA_logging_scoring' if row['section'].startswith('audit_') else
            'shared_seed17_long_prefix_steady_benchmark' if row['seed'] == 17 else 'not_measured')
    overall = overall_table(quality, costs, audit_pairs, stream_rows)
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('paired.csv', paired), ('quality_by_request.csv', request_rows),
                           ('benchmark_by_request.csv', timing_requests), ('benchmark_trials.csv', timing_trials),
                           ('accuracy_stream_diagnostic_wall.csv', stream_rows),
                           ('audit_observations_by_request.csv', audit_request_rows), ('overall_summary.csv', overall)]:
        _write_csv(output / filename, rows)
    (output / 'summary_fragment.md').write_text(_markdown(quality, costs, overall), encoding='utf-8')
    result = {'passed': True, 'schema': 'sealed-coarse-fifo-paired-evidence-v1',
        'source_root': str(source), 'unique_quality_requests': 200, 'quality_orders': list(SEEDS),
        'quality_request_counts_must_not_be_summed': True, 'paired_timing_requests': 5,
        'timing_repeats_per_request': 3, 'timing_seed': 17, 'seed23_steady_timing': None,
        'new_experiments_run': False, 'new_bootstrap_run': False,
        'source_files': provenance, 'module_source_sha256': _sha(__file__),
        'outputs': {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file() and p.name in {
            'paired.csv', 'quality_by_request.csv', 'benchmark_by_request.csv', 'benchmark_trials.csv',
            'accuracy_stream_diagnostic_wall.csv', 'audit_observations_by_request.csv', 'overall_summary.csv',
            'summary_fragment.md'}}}
    (output / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    return result
