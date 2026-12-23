"""Read-only report for real WildChat demand/coarse/FIFO system measurements.

Formal request measurements and instrumented per-layer diagnostics are kept
separate. Importing this module does not load Torch, a model or a predictor.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import gzip
import hashlib
import io
import json
import math
import os
import random
import statistics
import uuid

from .common import digest, read_json, sha_file

ARMS = ('demand', 'coarse', 'fifo')
CATEGORIES = ('knowledge', 'math', 'code', 'writing', 'summary', 'translation', 'planning', 'chat')
PAIRS = (('coarse', 'demand'), ('fifo', 'demand'), ('fifo', 'coarse'))
REQUEST_METRICS = ('request_ms', 'decode_ms', 'decode_ms_per_token', 'prefill_ms',
    'text_ready_ms', 'tail_drain_ms', 'demand_copies', 'prefetch_copies', 'total_copies',
    'demand_bytes', 'prefetch_bytes', 'total_bytes', 'demand_gpu_stream_ms',
    'prefetch_gpu_stream_ms', 'cpu_ready_mean_us', 'cpu_ready_p50_us', 'cpu_ready_p95_us',
    'queue_mean_us', 'gpu_allocated_bytes', 'gpu_reserved_bytes', 'gpu_peak_allocated_bytes',
    'gpu_peak_reserved_bytes', 'cpu_rss_bytes', 'cpu_pss_bytes')
PAIRED_METRICS = ('request_ms', 'decode_ms_per_token', 'demand_copies', 'prefetch_copies',
                  'total_copies', 'total_bytes', 'tail_drain_ms')
PREDICTION_METRICS = ('cpu_enqueue_to_ready_ms', 'queue_wait_ms', 'cpu_worker_to_ready_ms',
                      'core_cpu_ms', 'real_z_cpu_ms', 'isolated_compute_ms')
LAYER_METRICS = ('block_device_elapsed_ms', 'cpu_submit_ms', 'cpu_to_gpu_end_ready_ms',
                 'ready_low_ms', 'ready_high_ms', 'clock_error_ms')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    if value is None or value == '':
        return None
    require(not isinstance(value, bool), 'Numeric statistic cannot be a boolean')
    result = float(value)
    require(math.isfinite(result), 'A missing/nonfinite statistic must be explicitly unavailable')
    return result


def integer(value):
    result = number(value)
    require(result is not None and result == int(result), 'Expected an integer count')
    return int(result)


def boolean(value):
    if isinstance(value, bool):
        return value
    require(value in ('True', 'False', 'true', 'false', '1', '0'), 'Expected an explicit boolean')
    return value in ('True', 'true', '1')


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def quantile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    at = (len(values)-1)*q; lo, hi = math.floor(at), math.ceil(at)
    return values[lo]+(values[hi]-values[lo])*(at-lo)


def balanced(rows, metric, categories=CATEGORIES):
    values = {c: [r[metric] for r in rows if r['category'] == c and r.get(metric) is not None]
              for c in categories}
    return mean(mean(values[c]) for c in categories) if all(values.values()) else None


def flatten_trial(trial):
    """Normalize the live writer's explicit summaries without inventing fields."""
    row = {k: trial[k] for k in ('request_id', 'category', 'arm', 'round', 'decode_steps')}
    require(row['arm'] in ARMS and type(row['round']) is int and 0 <= row['round'] < 3
            and type(row['decode_steps']) is int and 0 <= row['decode_steps'] <= 64,
            'Unexpected real request identity/round/decode length')
    for metric in REQUEST_METRICS:
        source = trial
        if metric in ('demand_copies', 'prefetch_copies', 'total_copies', 'demand_bytes',
                      'prefetch_bytes', 'total_bytes', 'demand_gpu_stream_ms', 'prefetch_gpu_stream_ms'):
            source = trial.get('copy_summary', {})
        elif metric in ('cpu_ready_mean_us', 'cpu_ready_p50_us', 'cpu_ready_p95_us', 'queue_mean_us'):
            source = trial.get('prediction_summary', {})
        row[metric] = number(source.get(metric))
    for metric in ('request_ms', 'prefill_ms', 'text_ready_ms', 'tail_drain_ms',
                   'demand_copies', 'prefetch_copies', 'total_copies', 'demand_bytes', 'prefetch_bytes', 'total_bytes'):
        require(row[metric] is not None and row[metric] >= 0, 'Missing mandatory actual measurement: '+metric)
    require(row['total_copies'] == row['demand_copies']+row['prefetch_copies']
            and row['total_bytes'] == row['demand_bytes']+row['prefetch_bytes'],
            'Physical copies/bytes do not reconcile')
    if row['decode_steps']:
        require(row['decode_ms'] is not None and row['decode_ms'] >= 0
                and row['decode_ms_per_token'] is not None and math.isclose(
            row['decode_ms_per_token'], row['decode_ms']/row['decode_steps'], rel_tol=1e-10, abs_tol=1e-10),
            'Decode ms/Token must use actual real decode forwards')
    else:
        require(row['decode_ms'] is None and row['decode_ms_per_token'] is None,
                'Zero-decode request cannot have a fabricated decode duration or ms/Token')
    if row['arm'] == 'demand':
        require(row['prefetch_copies'] == 0 and trial.get('prediction_summary', {}).get('events', 0) == 0,
                'Demand LRU must not run a predictor or speculative copies')
    return row


def formal_tables(trials, identities, *, categories=CATEGORIES, repeats=3):
    """Three rounds within request, then requests within class, then classes."""
    require(repeats == 3 and identities and set(r['category'] for r in identities.values()) == set(categories),
            'Keep all three rounds and fixed category strata')
    indexed = {}
    for original in trials:
        row = flatten_trial(original)
        rid, arm, repeat = row['request_id'], row['arm'], row['round']
        require(rid in identities and row['category'] == identities[rid]['category'], 'Foreign real request/category')
        key = rid, arm, repeat
        require(key not in indexed, 'Duplicate real request round'); indexed[key] = row
    require(set(indexed) == {(rid, arm, repeat) for rid in identities for arm in ARMS for repeat in range(repeats)},
            'Missing request, method or formal round')
    requests = []
    for rid in identities:
        for arm in ARMS:
            part = [indexed[rid, arm, r] for r in range(repeats)]
            require(len({r['decode_steps'] for r in part}) == 1, 'Real decode length changed across repeats')
            requests.append(dict(request_id=rid, category=identities[rid]['category'], arm=arm,
                rounds=repeats, decode_steps=part[0]['decode_steps'],
                **{m: mean(r[m] for r in part) for m in REQUEST_METRICS}))
    summary, by_category = [], []
    for arm in ARMS:
        own = [r for r in requests if r['arm'] == arm]
        summary.append(dict(arm=arm, category='all', requests=len(own), rounds_per_request=repeats,
            decode_requests=sum(r['decode_steps'] > 0 for r in own),
            prediction_requests=sum(r['cpu_ready_mean_us'] is not None for r in own),
            weighting='three rounds within request; requests within category; eight categories equal',
            **{m: balanced(own, m, categories) for m in REQUEST_METRICS}))
        for category in categories:
            part = [r for r in own if r['category'] == category]
            by_category.append(dict(arm=arm, category=category, requests=len(part), rounds_per_request=repeats,
                decode_requests=sum(r['decode_steps'] > 0 for r in part),
                prediction_requests=sum(r['cpu_ready_mean_us'] is not None for r in part),
                **{m: mean(r[m] for r in part) for m in REQUEST_METRICS}))
    return requests, summary, by_category


def paired_tables(requests, *, categories=CATEGORIES, repetitions=2000, seed=17):
    """Whole-request paired uncertainty; positive relative speedup is faster."""
    require(repetitions > 0 and type(repetitions) is int, 'Positive paired bootstrap repetitions required')
    index = {(r['request_id'], r['arm']): r for r in requests}
    require(len(index) == len(requests), 'Duplicate request average')
    ids = sorted({r['request_id'] for r in requests})
    require(set(index) == {(rid, arm) for rid in ids for arm in ARMS}, 'Incomplete paired methods')
    result = []
    for candidate, reference in PAIRS:
        groups = {c: [rid for rid in ids if index[rid, candidate]['category'] == c] for c in categories}
        require(all(groups.values()), 'Retain every fixed category in paired results')
        differences, relative = {}, {}
        for rid in ids:
            a, b = index[rid, candidate], index[rid, reference]
            require(a['category'] == b['category'], 'Paired request category changed')
            differences[rid] = {m: None if a[m] is None or b[m] is None else a[m]-b[m] for m in PAIRED_METRICS}
            relative[rid] = {m: None if a[m] is None or b[m] is None or b[m] <= 0 else 1-a[m]/b[m]
                             for m in PAIRED_METRICS}
        boot = {(c, m, kind): [] for c in ('all', *categories) for m in PAIRED_METRICS for kind in ('difference', 'relative')}
        rng = random.Random(seed)
        for _ in range(repetitions):
            sampled = {c: [rng.choice(groups[c]) for _ in groups[c]] for c in categories}
            for m in PAIRED_METRICS:
                for kind, table in (('difference', differences), ('relative', relative)):
                    averages = {c: mean(table[rid][m] for rid in sampled[c]) for c in categories}
                    for c, value in averages.items():
                        if value is not None: boot[c, m, kind].append(value)
                    if all(v is not None for v in averages.values()):
                        boot['all', m, kind].append(mean(averages.values()))
        for category in ('all', *categories):
            own_ids = ids if category == 'all' else groups[category]
            for metric in PAIRED_METRICS:
                row = dict(candidate=candidate, reference=reference, category=category, metric=metric,
                    requests_total=len(own_ids), repeats_per_request=3, bootstrap_repetitions=repetitions, seed=seed,
                    paired_requests=sum(differences[rid][metric] is not None for rid in own_ids))
                for kind, table in (('difference', differences), ('relative', relative)):
                    values = [dict(category=index[rid, candidate]['category'], value=table[rid][metric]) for rid in own_ids]
                    point = balanced(values, 'value', categories) if category == 'all' else mean(r['value'] for r in values)
                    draws = boot[category, metric, kind]
                    row[kind] = point; row[kind+'_low95'] = quantile(draws, .025) if point is not None else None
                    row[kind+'_high95'] = quantile(draws, .975) if point is not None else None
                    row[kind+'_valid_draws'] = len(draws)
                result.append(row)
    return result


def distribution(values):
    values = [number(v) for v in values if number(v) is not None]
    return dict(count=len(values), mean=mean(values), p50=quantile(values, .5), p95=quantile(values, .95))


def prediction_request_layers(events, *, request_id, category, arm, repeat):
    """CPU-ready queue/worker spans; worker span is not isolated arithmetic."""
    grouped = defaultdict(lambda: defaultdict(list)); seen = set()
    for event in events:
        layer = integer(event['layer']); step = integer(event['step'])
        require(2 <= layer <= 26 and (step, layer) not in seen, 'Repeated or invalid prediction event')
        seen.add((step, layer))
        q, start, ready = (integer(event[k]) for k in ('enqueued_ns', 'worker_started_ns', 'cpu_result_ready_ns'))
        require(q <= start <= ready, 'Prediction CPU wall-clock order changed')
        vals = dict(cpu_enqueue_to_ready_ms=(ready-q)/1e6, queue_wait_ms=(start-q)/1e6,
                    cpu_worker_to_ready_ms=(ready-start)/1e6, core_cpu_ms=number(event.get('core_cpu_ms')),
                    real_z_cpu_ms=number(event.get('real_z_cpu_ms')),
                    isolated_compute_ms=number(event.get('isolated_compute_ms')))
        require(all(v is None or v >= 0 for v in vals.values()), 'Prediction component duration cannot be negative')
        for metric, value in vals.items(): grouped[layer][metric].append(value)
    result = []
    for layer in range(2, 27):
        own = dict(request_id=request_id, category=category, arm=arm, round=repeat, layer=layer,
                   events=len(grouped[layer].get('cpu_enqueue_to_ready_ms', ())))
        for m in PREDICTION_METRICS:
            for stat, value in distribution(grouped[layer].get(m, ())).items(): own[m+'_'+stat] = value
        own['worker_span_scope'] = 'CPU worker start to CPU IDs; includes D2H readiness/other required waits'
        result.append(own)
    return result


def aggregate_prediction_layers(rows, *, categories=CATEGORIES):
    metrics = tuple(m+'_'+s for m in PREDICTION_METRICS for s in ('mean', 'p50', 'p95'))
    by_request = []
    groups = defaultdict(list)
    for row in rows: groups[row['request_id'], row['arm'], row['layer']].append(row)
    for (rid, arm, layer), part in groups.items():
        require(len({r['round'] for r in part}) == len(part), 'Duplicate prediction request/layer round')
        by_request.append(dict(request_id=rid, category=part[0]['category'], arm=arm, layer=layer,
            rounds=len(part), events=sum(r['events'] for r in part),
            **{m: mean(r[m] for r in part) for m in metrics}))
    result = []
    for arm in ARMS:
        for layer in (None, *range(2, 27)):
            own = [r for r in by_request if r['arm'] == arm and (layer is None or r['layer'] == layer)]
            result.append(dict(arm=arm, layer=layer, request_layer_cells=len(own), events=sum(r['events'] for r in own),
                weighting='within request/layer distribution; rounds equal; request-layer cells and categories equal',
                **{m: balanced(own, m, categories) for m in metrics},
                core_call_measured=any(r['core_cpu_ms_mean'] is not None for r in own),
                real_z_call_measured=any(r['real_z_cpu_ms_mean'] is not None for r in own),
                isolated_compute_unmeasured=not any(r['isolated_compute_ms_mean'] is not None for r in own)))
    return by_request, result


def diagnostic_request_layers(rows, *, request_id, category, arm, count):
    grouped = defaultdict(list); seen = set()
    for row in rows:
        layer, step = integer(row['layer']), integer(row['decode_step'])
        require(0 <= layer <= 26 and 0 <= step < count and (step, layer) not in seen,
                'Duplicate or invalid diagnostic block')
        seen.add((step, layer)); valid = boolean(row['clock_valid'])
        values = {m: number(row.get(m)) for m in LAYER_METRICS}
        require(values['block_device_elapsed_ms'] is not None and values['block_device_elapsed_ms'] >= 0
                and values['cpu_submit_ms'] is not None and values['cpu_submit_ms'] >= 0,
                'Actual block CUDA and CPU submission spans required')
        if valid:
            require(all(values[m] is not None for m in ('cpu_to_gpu_end_ready_ms', 'ready_low_ms', 'ready_high_ms', 'clock_error_ms'))
                    and values['ready_low_ms'] <= values['cpu_to_gpu_end_ready_ms'] <= values['ready_high_ms']
                    and values['clock_error_ms'] >= 0, 'Valid calibrated block-ready interval missing')
        else:
            require(all(values[m] is None for m in ('cpu_to_gpu_end_ready_ms', 'ready_low_ms', 'ready_high_ms', 'clock_error_ms')),
                    'Unreliable cross-clock result must remain unavailable')
        require((layer == 0) == (row['ffn_type'] == 'dense_ffn'), 'Dense0 versus MoE layer label changed')
        grouped[layer].append((row, values, valid))
    require(len(seen) == count*27, 'Full physical0..26 diagnostic coverage required')
    result = []
    for layer in range(27):
        part = grouped[layer]
        out = dict(request_id=request_id, category=category, arm=arm, layer=layer, events=len(part),
            calibrated_ready_events=sum(v for _, _, v in part), unknown_ready_events=sum(not v for _, _, v in part),
            ffn_type='dense_ffn' if layer == 0 else 'moe', diagnostic_only=True,
            completion_scope='CUDA event interval on the model stream, including any waits/host submission gaps; not pure kernel time',
            submission_scope='CPU block hook entry to return; not GPU completion')
        for m in LAYER_METRICS:
            for stat, value in distribution(v[m] for _, v, _ in part).items(): out[m+'_'+stat] = value
        result.append(out)
    return result


def aggregate_diagnostic_layers(rows, *, categories=CATEGORIES):
    result = []
    metrics = tuple(m+'_'+s for m in LAYER_METRICS for s in ('mean', 'p50', 'p95'))
    for arm in ARMS:
        for layer in range(27):
            own = [r for r in rows if r['arm'] == arm and r['layer'] == layer]
            result.append(dict(arm=arm, layer=layer, requests=len(own), events=sum(r['events'] for r in own),
                calibrated_ready_events=sum(r['calibrated_ready_events'] for r in own),
                unknown_ready_events=sum(r['unknown_ready_events'] for r in own),
                measured_categories=len({r['category'] for r in own if r['block_device_elapsed_ms_mean'] is not None}),
                calibrated_ready_categories=len({r['category'] for r in own if r['cpu_to_gpu_end_ready_ms_mean'] is not None}),
                **{m: balanced(own, m, categories) for m in metrics}, diagnostic_only=True,
                weighting='request equal within category; eight categories equal; no Token pooling'))
    return result


def copy_request_layers(copies, *, request_id, category, arm, repeat, wait_scope_installed=False):
    require(type(wait_scope_installed) is bool, 'Explicit synchronous-wait coverage flag required')
    groups = defaultdict(list); seen = set()
    for index, copy in enumerate(copies):
        phase, kind, layer = copy['phase'], copy['kind'], integer(copy['layer'])
        require(phase in ('prefill', 'decode') and kind in ('demand', 'prefetch') and 1 <= layer <= 26,
                'Actual copy phase, kind or expert layer changed')
        if copy.get('copy_id') not in (None, ''):
            require(copy['copy_id'] not in seen, 'Duplicate physical copy ID'); seen.add(copy['copy_id'])
        gpu = number(copy['gpu_stream_ms'])
        require(gpu is not None and gpu >= 0, 'Physical expert-copy CUDA interval required')
        sync = (0. if wait_scope_installed else None) if copy.get('model_sync_wall_ns') in (None, '') else number(copy['model_sync_wall_ns'])/1e6
        groups[phase, kind, layer].append(dict(gpu=gpu, host=number(copy.get('host_submit_wall_ms')),
            sync=sync,
            bytes=number(copy.get('bytes', copy.get('nbytes')))))
    result = []
    for phase in ('prefill', 'decode'):
        for kind in ('demand', 'prefetch'):
            for layer in range(1, 27):
                own = groups[phase, kind, layer]
                row = dict(request_id=request_id, category=category, arm=arm, round=repeat,
                    phase=phase, kind=kind, layer=layer, physical_copies=len(own),
                    synchronous_wait_scope_installed=wait_scope_installed,
                    physical_bytes=sum(r['bytes'] for r in own) if all(r['bytes'] is not None for r in own) else None,
                    copy_cuda_sum_ms=sum(r['gpu'] for r in own),
                    model_sync_sum_ms=sum(r['sync'] for r in own) if wait_scope_installed and all(r['sync'] is not None for r in own) else None)
                for field, name in (('gpu', 'copy_cuda_ms'), ('host', 'host_submit_ms'), ('sync', 'model_sync_ms')):
                    for stat, value in distribution(r[field] for r in own).items(): row[name+'_'+stat] = value
                result.append(row)
    return result


def aggregate_copies(rows, *, categories=CATEGORIES):
    metrics = ('physical_copies', 'physical_bytes', 'copy_cuda_sum_ms', 'model_sync_sum_ms')+tuple(
        name+'_'+s for name in ('copy_cuda_ms', 'host_submit_ms', 'model_sync_ms') for s in ('mean', 'p50', 'p95'))
    grouped = defaultdict(list)
    for row in rows: grouped[row['request_id'], row['arm'], row['phase'], row['kind'], row['layer']].append(row)
    request_rows = []
    for (rid, arm, phase, kind, layer), part in grouped.items():
        request_rows.append(dict(request_id=rid, category=part[0]['category'], arm=arm,
            phase=phase, kind=kind, layer=layer, rounds=len(part), **{m: mean(r[m] for r in part) for m in metrics}))
    result = []
    for arm in ARMS:
        for phase in ('prefill', 'decode'):
            for kind in ('demand', 'prefetch'):
                for layer in range(1, 27):
                    own = [r for r in request_rows if (r['arm'], r['phase'], r['kind'], r['layer']) == (arm, phase, kind, layer)]
                    result.append(dict(arm=arm, phase=phase, kind=kind, layer=layer, requests=len(own),
                        copy_bearing_requests=sum(r['physical_copies'] > 0 for r in own),
                        **{m: balanced(own, m, categories) for m in metrics},
                        synchronization_scope='Explicit model-owner copy.synchronize callbacks only when the common diagnostic scope is installed; not full GPU stall',
                        interpretation='Sum of copy CUDA intervals is resource time, not exposed critical-path waiting or end-to-end elapsed time'))
    return result


def _safe(root, token):
    root, token = Path(root).resolve(), Path(token)
    path = token if token.is_absolute() else root/token
    require(path.resolve().is_relative_to(root) and not path.is_symlink(), 'Report path escaped result root')
    return path


def _csv(path):
    opener = gzip.open if Path(path).suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def _csv_bytes(rows):
    rows = list(rows); stream = io.StringIO(newline='')
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def _write_once(path, payload, budget):
    path = Path(path)
    if path.exists():
        require(path.is_file() and not path.is_symlink() and path.read_bytes() == payload, 'Existing report output changed')
        return
    budget(len(payload)); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    try:
        temporary.write_bytes(payload); os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def report(experiment):
    """Read only submitted real trials, their diagnosis and new-order quality."""
    root = Path(experiment.ROOT); cfg = experiment.config(); sources = {}
    def source(path, expected=None, *, json_value=True):
        path = Path(path)
        require(path.is_file() and not path.is_symlink(), 'Missing regular report source: '+str(path))
        actual = sha_file(path)
        require(expected is None or actual == expected, 'Report source SHA differs: '+str(path))
        require(str(path) not in sources or sources[str(path)] == actual, 'Source changed during report')
        sources[str(path)] = actual
        return read_json(path) if json_value else None
    input_path = Path(cfg['inputs_path'])
    require(sha_file(input_path) == cfg['inputs_sha256'], 'Fixed WildChat input text/IDs changed')
    sources[str(input_path)] = cfg['inputs_sha256']
    with input_path.open(encoding='utf-8') as stream:
        inputs = [json.loads(line) for line in stream if line.strip()]
    require(len(inputs) == len({r['id'] for r in inputs}) == 80
            and Counter(r['category'] for r in inputs) == Counter({c: 10 for c in CATEGORIES}),
            'Keep all80 reviewed requests and eight balanced categories')
    identities = {r['id']: dict(category=r['category']) for r in inputs}
    order = cfg['request_ids']
    require(len(order) == len(set(order)) == 80 and set(order) == set(identities)
            and [identities[rid]['category'] for rid in order] == list(CATEGORIES)*10,
            'This experiment requires the newly authorized eight-category alternating stream')
    capture = source(cfg['collection_path'], cfg['collection_sha256'])
    native = {}
    for item in capture['requests']:
        meta = source(item['metadata_path'], item['metadata_sha256'])
        require(meta['id'] in identities and meta['category'] == identities[meta['id']]['category']
                and meta['passed'] is True and meta['n_decode'] == item['n_decode'], 'Native reference identity changed')
        native[meta['id']] = meta
    require(set(native) == set(identities), 'Native source lost a reviewed request')
    prepare = source(root/'prepare/complete.json')
    require(prepare['passed'] is True and prepare['identity'] == digest(prepare['binding'])
            and prepare['binding']['config_identity'] == cfg['identity']
            and prepare['binding']['ordered_request_ids'] == order,
            'New alternating-order CPU preparation is required before real-system reporting')
    for relative, wanted in prepare['outputs'].items():
        path = _safe(root/'prepare', relative)
        require(path.is_file() and sha_file(path) == wanted, 'New-order preparation artifact changed')
        sources[str(path)] = wanted
    quality = _quality(root/'prepare', prepare, identities, native)
    formal, prediction_rows, copies_rows, truth_hashes = [], [], [], {}
    timing = _phase(root, 'timing', cfg, order, source)
    for record in timing['requests']:
        trial, folder = _trial(root/'timing', record, timing['identity'], source)
        _native_trial(trial, native, truth_hashes)
        require(trial.get('transfer_wait_scope_installed') is False, 'Formal request must not include diagnostic wait probes')
        formal.append(trial)
        events = list(_csv(folder/'predictions.csv.gz'))
        require(len(events) == (0 if trial['arm'] == 'demand' else trial['decode_steps']*25),
                'All actual asynchronous prediction results must be drained and recorded')
        prediction_rows.extend(prediction_request_layers(events, request_id=trial['request_id'],
            category=trial['category'], arm=trial['arm'], repeat=trial['round']))
        copied = list(_csv(folder/'copies.csv.gz'))
        for kind in ('demand', 'prefetch'):
            own = [c for c in copied if c['phase'] == 'decode' and c['kind'] == kind]
            require(len(own) == trial['copy_summary'][kind+'_copies'], 'Formal physical copy counts do not reconcile')
        copies_rows.extend(copy_request_layers(copied, request_id=trial['request_id'], category=trial['category'],
            arm=trial['arm'], repeat=trial['round']))
    requests, summary, categories = formal_tables(formal, identities)
    paired = paired_tables(requests)
    pred_requests, pred_layers = aggregate_prediction_layers(prediction_rows)
    transfers = aggregate_copies(copies_rows)
    diagnosis = _phase(root, 'diagnose', cfg, order, source)
    diag_rows, diag_predictions, diag_copies, clocks = [], [], [], []
    expected_diagnostic = set(cfg['diagnostic_ids'])
    require(len(expected_diagnostic) == 8
            and Counter(identities[rid]['category'] for rid in expected_diagnostic) == Counter(CATEGORIES),
            'Diagnostic subset must retain one preselected request per category')
    actual_diagnostic = set()
    for record in diagnosis['requests']:
        trial, folder = _trial(root/'diagnose', record, diagnosis['identity'], source)
        _native_trial(trial, native, truth_hashes); rid, arm = trial['request_id'], trial['arm']
        require(rid in expected_diagnostic and trial['round'] == 0 and (rid, arm) not in actual_diagnostic,
                'Unexpected repeated diagnostic request'); actual_diagnostic.add((rid, arm))
        diag_rows.extend(diagnostic_request_layers(_csv(folder/'layers.csv.gz'), request_id=rid,
            category=trial['category'], arm=arm, count=trial['decode_steps']))
        prediction_profile = list(_csv(folder/'profile_predictions.csv.gz'))
        require(len(prediction_profile) == (0 if arm == 'demand' else trial['decode_steps']*25),
                'Diagnostic predictor call coverage differs from actual predictions')
        diag_predictions.extend(prediction_request_layers(prediction_profile, request_id=rid,
            category=trial['category'], arm=arm, repeat=0))
        diag_copies.extend(copy_request_layers(_csv(folder/'copies.csv.gz'), request_id=rid,
            category=trial['category'], arm=arm, repeat=0,
            wait_scope_installed=trial.get('transfer_wait_scope_installed') is True))
        clock = source(folder/'profile_clock.json')
        clocks.append(dict(request_id=rid, category=trial['category'], arm=arm,
            valid=clock.get('valid') is True, failure_reason=clock.get('failure_reason')))
    require(actual_diagnostic == {(rid, arm) for rid in expected_diagnostic for arm in ARMS},
            'Keep all24 independent diagnostic requests')
    diag_layers = aggregate_diagnostic_layers(diag_rows)
    _, diag_pred_layers = aggregate_prediction_layers(diag_predictions)
    diag_transfer_layers = aggregate_copies(diag_copies)
    execution = []
    for phase, manifest in (('timing', timing), ('diagnose', diagnosis)):
        execution.append(dict(phase=phase, requests=manifest['trials'], actual_cuda=True,
            formal_timing=manifest['formal_timing'], diagnostic_probe_enabled=manifest['diagnostic_probe_enabled'],
            continuous_wall_seconds=manifest.get('continuous_wall_seconds'),
            worker_wall_seconds=manifest.get('worker_wall_seconds'),
            recovery_or_diagnostic_prefix_cpu_replay_seconds=manifest.get('recovery_or_diagnostic_prefix_cpu_replay_seconds'),
            sampled_GPU_peak_bytes=manifest.get('memory', {}).get('max_sampled_device_used_bytes'),
            scope='Entire measured phase; includes all interleaved arms and maintenance, not a per-arm continuous-throughput estimate'))
    outputs = {'formal_by_request.csv': _csv_bytes(requests), 'formal_summary.csv': _csv_bytes(summary),
        'formal_by_category.csv': _csv_bytes(categories), 'formal_paired.csv': _csv_bytes(paired),
        'prediction_by_request_layer.csv': _csv_bytes(pred_requests), 'prediction_by_layer.csv': _csv_bytes(pred_layers),
        'copy_by_layer_kind.csv': _csv_bytes(transfers), 'diagnostic_by_request_layer.csv': _csv_bytes(diag_rows),
        'diagnostic_by_layer.csv': _csv_bytes(diag_layers),
        'diagnostic_layer_panels.csv': _csv_bytes([r for r in diag_layers if r['layer'] in (2, 12, 25)]),
        'diagnostic_prediction_by_layer.csv': _csv_bytes(diag_pred_layers),
        'diagnostic_copy_by_layer_kind.csv': _csv_bytes(diag_transfer_layers),
        'diagnostic_clocks.csv': _csv_bytes(clocks), 'execution.csv': _csv_bytes(execution),
        'accuracy_reference.csv': _csv_bytes(quality),
        'RESULTS.txt': _text(summary, paired, quality, diag_layers, clocks, diag_pred_layers).encode('utf-8')}
    out = root/'report'
    for name, payload in outputs.items(): _write_once(out/name, payload, experiment.budget)
    require(all(sha_file(path) == expected for path, expected in sources.items()), 'Report inputs changed during reading')
    result = dict(passed=True, identity=cfg['identity'], prepare_identity=prepare['identity'],
        timing_identity=timing['identity'], diagnostic_identity=diagnosis['identity'],
        formal_trials=720, diagnostic_trials=24, input_files=sources,
        outputs={name: hashlib.sha256(payload).hexdigest() for name, payload in outputs.items()},
        source_sha256=sha_file(__file__), bootstrap=dict(repetitions=2000, seed=17,
            unit='paired complete request after averaging three rounds', categories_equal=True),
        accuracy_source='This campaign new eight-category alternating-order prepare; old shuffled FIFO accuracy is not reused',
        isolated_predictor_compute_measured=False, exact_GPU_critical_path_stall_measured=False,
        diagnostic_CPU_predictor_call_measured=any(r['core_call_measured'] for r in diag_pred_layers),
        formal_and_instrumented_diagnostic_kept_separate=True)
    _write_once(out/'complete.json', (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode(), experiment.budget)
    return result


def _phase(root, phase, cfg, order, source):
    value = source(root/phase/'complete.json'); binding = value['binding']
    require(value['passed'] is True and value['identity'] == digest(binding)
            and binding['config_identity'] == cfg['identity'] and binding['ordered_request_ids'] == order
            and value['phase'] == phase and value['actual_cuda'] is True and value['resources_closed'] is True
            and value['formal_timing'] is (phase == 'timing')
            and value['diagnostic_probe_enabled'] is (phase == 'diagnose')
            and binding['lead'] == 1 and binding['top_k'] == 6 and binding['slots'] == 560
            and binding['resident_layers'] == [1, 2, 3] and binding['GPU_sample_target_bytes'] == 24000000000,
            'Real system phase identity, layout or scope differs: '+phase)
    require(value['trials'] == len(value['requests']) == (720 if phase == 'timing' else 24),
            'Real phase request inventory incomplete')
    if phase == 'timing':
        require('timing_schedule' in cfg and
            [(r['request_id'], r['arm'], r['round']) for r in value['requests']] ==
            [(r['request_id'], r['arm'], r['round']) for r in cfg['timing_schedule']],
            'Actual formal order must follow the frozen alternating eight-request arm-block schedule')
    return value


def _trial(root, record, identity, source):
    path = _safe(root, record['metadata_path']); value = source(path, record['metadata_sha256'])
    require(value['passed'] is True and value['identity'] == identity, 'Submitted request identity differs')
    folder = path.parent; trial = source(_safe(folder, value['trial_path']), value['trial_sha256'])
    for key in ('request_id', 'arm', 'round'):
        require(trial[key] == value[key] == record[key], 'Request/phase/trial identity differs: '+key)
    require(trial['category'] == value['category'] and trial['decode_steps'] == value['decode_steps'],
            'Request category or decode count changed')
    for name, expected in value['files'].items():
        p = _safe(folder, name)
        require(p.is_file() and sha_file(p) == expected, 'Submitted request event file changed: '+name)
        source(p, expected, json_value=False)
    return trial, folder


def _native_trial(trial, native, hashes):
    rid = trial['request_id']; require(rid in native, 'Unknown native request')
    expected = native[rid]
    require(trial['generated_token_ids'] == expected['generated_token_ids']
            and trial['stop_reason'] == expected['stop_reason'] and trial['decode_steps'] == expected['n_decode'],
            'Real greedy generation, natural stop or decode count changed')
    value = trial['native_expert_sha256']
    require(isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)
            and hashes.setdefault(rid, value) == value,
            'Native expert path differs between methods or repeats')


def _quality(root, prepare, identities, native):
    result = []
    for arm in ('coarse', 'fifo'):
        info = prepare['accuracy'][arm]
        rows = list(_csv(_safe(root, info['paths']['by_request.csv'])))
        require(len(rows) == 160 and {(r['request_id'], r['scope']) for r in rows}
                == {(rid, scope) for rid in identities for scope in ('main', 'first_decode')},
                'New-order accuracy must retain every request and scope')
        for row in rows:
            rid = row['request_id']; count = native[rid]['n_decode']
            require(row['arm'] == arm and row['category'] == identities[rid]['category']
                    and integer(row['n_events']) == (max(0, count-1) if row['scope'] == 'main' else int(count > 0))*25,
                    'New-order accuracy does not match real request coverage')
        for scope in ('main', 'first_decode'):
            own = [dict(category=r['category'], **{m: number(r[m]) for m in ('recall_at_6', 'exact_match', 'fallback_rate')})
                   for r in rows if r['scope'] == scope]
            aggregate = dict(arm=arm, scope=scope, requests=80,
                source='this campaign CPU prepare, newly alternating category stream',
                **{m: balanced(own, m) for m in ('recall_at_6', 'exact_match', 'fallback_rate')})
            for metric in ('recall_at_6', 'exact_match', 'fallback_rate'):
                reference = number(info[scope][metric])
                require((reference is None and aggregate[metric] is None) or
                    (reference is not None and aggregate[metric] is not None and math.isclose(reference, aggregate[metric], rel_tol=1e-10, abs_tol=1e-12)),
                    'New-order accuracy summary uses different request weighting')
            result.append(aggregate)
    return result


def _text(summary, paired, quality, diagnostic, clocks, diagnostic_predictions):
    def fmt(value, digits=3): return '未测/无有效事件' if value is None else f'{value:.{digits}f}'
    lines = ['DeepSeek-V2-Lite：WildChat八类交替请求的真实系统对照', '',
        '80条固定输入，每方法3轮；demand为按需LRU，coarse为固定1024条粗库预取，fifo在粗库上增加FIFO64。'
        '三组采用相同24 GB采样目标、560槽、前三个MoE层常驻及共同执行优化。'
        '每个cycle包含八类别各一题，方法按八题block轮换；每方法自身沿相同80题交替流推进。', '',
        '正式计时（每请求先平均三轮，再类内请求等权、八类等权）：',
        '方法 | 完整请求ms | decode ms/Token | 按需复制/请求 | 预取复制/请求 | CPU ID就绪均值μs']
    for row in summary:
        lines.append(' | '.join([row['arm'], fmt(row['request_ms']), fmt(row['decode_ms_per_token']),
            fmt(row['demand_copies']), fmt(row['prefetch_copies']), fmt(row['cpu_ready_mean_us'])]))
    lines.extend(['', '完整请求与decode的配对差值；正差表示更慢，相对速度收益为正表示更快：'])
    for row in paired:
        if row['category'] == 'all' and row['metric'] in ('request_ms', 'decode_ms_per_token'):
            lines.append(f"{row['candidate']} − {row['reference']} / {row['metric']}：{fmt(row['difference'])}，"
                f"95%区间[{fmt(row['difference_low95'])}, {fmt(row['difference_high95'])}]；"
                f"请求等权相对收益{fmt(None if row['relative'] is None else row['relative']*100)}%。")
    lines.extend(['', '预测质量来自本轮交替顺序的CPU prepare；旧随机顺序的FIFO结果不作为本轮数字：'])
    for row in quality:
        lines.append(f"{row['arm']} {row['scope']}：Recall@6 {fmt(None if row['recall_at_6'] is None else row['recall_at_6']*100)}%，"
            f"完整集合命中{fmt(None if row['exact_match'] is None else row['exact_match']*100)}%。")
    lines.extend(['', '独立逐层诊断（每类固定1题，三组共24次请求，不能代替正式计时）：',
        '方法 | 物理层 | 模型流完整block CUDA跨度ms | CPU提交跨度ms | CPU入口至GPU结束就绪ms（条件校准）'])
    for row in diagnostic:
        if row['layer'] in (2, 12, 25):
            lines.append(' | '.join([row['arm'], str(row['layer']), fmt(row['block_device_elapsed_ms_mean']),
                fmt(row['cpu_submit_ms_mean']), fmt(row['cpu_to_gpu_end_ready_ms_mean'])]))
    lines.extend(['', '完整0–26层见diagnostic_by_layer.csv；第0层为dense FFN。模型流CUDA事件跨度包含等待、'
        '主机提交空隙及分支依赖，不是纯kernel计算。CPU提交跨度不代表GPU已完成。条件CPU/GPU时钟校准失败的就绪时间留空。',
        f"有效时钟诊断请求{sum(r['valid'] for r in clocks)}/{len(clocks)}；误差界与原因见diagnostic_clocks.csv及原profile_clock.json。", '',
        '诊断中的实际CPU预测调用（CpuFineRequest.first入口至返回）与真实残差推进分开计时：',
        '方法 | 目标层 | CPU预测调用均值ms | P50 ms | P95 ms | 真实z推进均值ms | 入队至CPU ID就绪均值ms'])
    for row in diagnostic_predictions:
        if row['arm'] != 'demand' and row['layer'] in (None, 2, 12, 25):
            lines.append(' | '.join([row['arm'], '全层等权' if row['layer'] is None else str(row['layer']),
                fmt(row['core_cpu_ms_mean']), fmt(row['core_cpu_ms_p50']), fmt(row['core_cpu_ms_p95']),
                fmt(row['real_z_cpu_ms_mean']), fmt(row['cpu_enqueue_to_ready_ms_mean'])]))
    lines.extend(['CPU预测调用包括查询投影、精确匹配、BF16合成、gamma/Gate及原有检查和staging；'
        '不含队列、D2H就绪等待或sink。目标2的真实z调用是接收z1种子，后续目标才逐次BF16重建；'
        '这是另一段调用，不能与预测ready或block跨度相加替代墙钟。', '',
        '预测的入队至CPU ID就绪、排队、worker跨度分别列于prediction_by_layer.csv；worker跨度含D2H及必要等待，'
        '本轮没有隔离纯算术compute，相关栏留空。P50/P95先在请求×层内计算，再平均轮次和请求，不是全事件混池分位数。',
        '专家复制按物理层、prefill/decode和demand/prefetch分开。CUDA复制时长是资源区间；'
        '只有提交时间点时，host提交耗时未测。显式CPU同步子路径也不等于完整GPU主链停顿。'
        '这些分项可能重叠，不能相加作为总延迟，也不能凭复制次数分摊因果等待。', '',
        '本轮真实decode包含共同接口及缓存维护；不能直接把此前离线CPU回放约13ms/Token加到或减去真实decode。'
        '零decode请求保留在完整请求统计中，decode/预测相关均值只使用有相应事件的请求，分母另列。'
        '整个phase的连续墙钟、初始化与前缀恢复见execution.csv；交错运行的phase墙钟不能拆成每方法独立吞吐。'])
    return '\n'.join(lines)+'\n'
