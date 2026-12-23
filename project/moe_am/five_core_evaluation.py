"""Causal, resumable accuracy and CPU-ready replay for five prediction cores.

The evaluator owns the current token's unrevealed truth.  A predictor receives
only event-authorized tensors through its public reveal/observe interface.
This module never starts a container, controller or model service.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file

LAYERS = tuple(range(2, 27))
METHODS = ('direct', 'fate_gpu', 'fate_cpu', 'finemoe', 'moe_infinity',
           'local_first', 'direct_dual', 'local_dual')
DUAL = frozenset(('direct_dual', 'local_dual'))
SCOPES = ('main', 'cold_start', 'main_route_prefix')
METRICS = ('recall_at_6', 'exact_match', 'fallback_rate')
ROOT = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
LIMIT = 24 << 30


def _folder(request_id):
    return hashlib.sha256(str(request_id).encode()).hexdigest()[:24]


def _experts(values):
    if hasattr(values, 'tolist'):
        values = values.tolist()
    if (not isinstance(values, (list, tuple)) or len(values) != 6
            or any(type(x) is not int or not 0 <= x < 64 for x in values)
            or len(set(values)) != 6):
        raise ValueError('Prediction/truth must contain six unique native expert IDs')
    return list(values)


def score(ids, truth):
    ids, truth = _experts(ids), _experts(truth)
    overlap = len(set(ids) & set(truth))
    return overlap / 6., int(overlap == 6)


def _mean(values):
    values = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return sum(values) / len(values) if values else None


def _quantile(values, probability):
    values = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not values:
        return None
    p = (len(values) - 1) * probability
    lo, hi = math.floor(p), math.ceil(p)
    return values[lo] + (values[hi] - values[lo]) * (p - lo)


def _safe_json(value):
    """Keep compact event evidence; never serialize activation arrays."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_safe_json(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if hasattr(value, 'item') and getattr(value, 'ndim', 1) == 0:
        return _safe_json(value.item())
    raise TypeError('Non-scalar diagnostic must not enter compact event output')


def _tensor_sha(value):
    import torch
    t = value.detach().reshape(-1).contiguous().cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()


def _csv(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.partial')
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def _has_prefix(layer):
    return int(layer) >= 3


def summarize_events(events, *, methods=METHODS, layers=LAYERS):
    """Only compact request/layer sums are retained while reading JSONL."""
    buckets, ids = {}, set()
    seen = set()
    for event in events:
        rid = str(event['request_id'])
        t, layer = event['decode_step'], event['target_layer']
        method, stage = event['method'], event['stage']
        if method not in methods or layer not in layers or type(t) is not int or t < 0:
            raise ValueError('Unexpected method, layer or decode coordinate')
        if stage not in (('first', 'corrected') if method in DUAL else ('first',)):
            raise ValueError('A corrected method was invented or a stage is invalid')
        key = rid, t, layer, method, stage
        if key in seen:
            raise ValueError('Duplicate evaluation event')
        seen.add(key)
        ids.add(rid)
        recall, exact = score(event['predicted_experts'], event['native_selected_experts'])
        if event.get('recall_at_6') != recall or event.get('exact_match') != exact:
            raise ValueError('Stored event accuracy differs from expert IDs')
        scopes = ['cold_start'] if t == 0 else ['main']
        if t > 0 and _has_prefix(layer):
            scopes.append('main_route_prefix')
        for scope in scopes:
            k = rid, scope, layer, method, stage
            b = buckets.setdefault(k, {'n': 0, 'recall': 0., 'exact': 0., 'fallback': 0,
                                       'raw_sum': 0., 'valid_sum': 0., 'modes': {}})
            b['n'] += 1
            b['recall'] += recall
            b['exact'] += exact
            b['fallback'] += int(event.get('fallback_reason') is not None)
            b['raw_sum'] += event.get('raw_candidates') or 0
            b['valid_sum'] += event.get('valid_candidates') or 0
            mode = str(event.get('mode') or 'unspecified')
            b['modes'][mode] = b['modes'].get(mode, 0) + 1
    rows, modes = [], []
    for rid in sorted(ids):
        for scope in SCOPES:
            for layer in layers:
                if scope == 'main_route_prefix' and not _has_prefix(layer):
                    continue
                for method in methods:
                    for stage in (('first', 'corrected') if method in DUAL else ('first',)):
                        b = buckets.get((rid, scope, layer, method, stage), {})
                        n = b.get('n', 0)
                        row = {'dataset': 'gsm8k', 'request_id': rid, 'scope': scope,
                               'target_layer': layer, 'method': method, 'stage': stage,
                               'trigger': 'E0' if stage == 'first' else 'E3', 'n_events': n,
                               'recall_at_6': b.get('recall', 0.) / n if n else None,
                               'exact_match': b.get('exact', 0.) / n if n else None,
                               'fallback_rate': b.get('fallback', 0) / n if n else None,
                               'fallback_count': b.get('fallback', 0),
                               'mean_raw_candidates': b.get('raw_sum', 0.) / n if n else None,
                               'mean_valid_candidates': b.get('valid_sum', 0.) / n if n else None}
                        rows.append(row)
                        for mode, count in sorted(b.get('modes', {}).items()):
                            modes.append({k: row[k] for k in ('dataset', 'request_id', 'scope',
                                'target_layer', 'method', 'stage')} | {'mode': mode,
                                'n_events': count, 'mode_fraction': count / n})
    return rows, modes


def aggregate_accuracy(rows, *, methods=METHODS, layers=LAYERS, seed=17, repetitions=2000):
    """Request-equal per-layer means, then target-layer-equal overall means.

    Intervals resample complete requests together.  The leave-one-request
    historical libraries overlap; these are conditional descriptive intervals.
    Missing strata remain missing and never become zero-valued requests.
    """
    rows = list(rows)
    ids = sorted({str(r['request_id']) for r in rows})
    lookup = {(str(r['request_id']), r['scope'], int(r['target_layer']), r['method'], r['stage']): r
              for r in rows}
    if len(lookup) != len(rows):
        raise ValueError('Duplicate request/layer summaries')
    rng = random.Random(seed)
    draws = [[rng.randrange(len(ids)) for _ in ids] for _ in range(repetitions)] if ids else []
    by_layer, overall, differences = [], [], []

    def get(rid, scope, layer, method, stage, metric):
        return lookup.get((rid, scope, layer, method, stage), {}).get(metric)

    def paired_interval(values):
        selected = [values[i] for i in range(len(ids))]
        boots = [_mean(selected[i] for i in draw) for draw in draws]
        return _mean(selected), _quantile(boots, .025), _quantile(boots, .975)

    for scope in SCOPES:
        use_layers = [l for l in layers if scope != 'main_route_prefix' or _has_prefix(l)]
        for method in methods:
            for stage in (('first', 'corrected') if method in DUAL else ('first',)):
                layer_values = {metric: [] for metric in METRICS}
                n_total = 0
                for layer in use_layers:
                    sample = [lookup.get((rid, scope, layer, method, stage), {}) for rid in ids]
                    n = sum(int(r.get('n_events', 0)) for r in sample)
                    row = {'dataset': 'gsm8k', 'scope': scope, 'method': method, 'stage': stage,
                           'trigger': 'E0' if stage == 'first' else 'E3', 'target_layer': layer,
                           'n_events': n, 'n_requests': sum(r.get('n_events', 0) > 0 for r in sample)}
                    for metric in METRICS:
                        value = _mean(r.get(metric) for r in sample)
                        row[metric] = value
                        layer_values[metric].append(value)
                    by_layer.append(row)
                    n_total += n
                out = {'dataset': 'gsm8k', 'scope': scope, 'method': method, 'stage': stage,
                       'trigger': 'E0' if stage == 'first' else 'E3', 'n_events': n_total,
                       'n_requests': sum(any(lookup.get((rid, scope, l, method, stage), {}).get('n_events', 0)
                                             for l in use_layers) for rid in ids),
                       'n_target_layers': len(use_layers), 'weighting': 'request_equal_then_layer_equal'}
                out.update({m: _mean(v) for m, v in layer_values.items()})
                overall.append(out)
        for method in methods:
            for stage in (('first', 'corrected') if method in DUAL else ('first',)):
                reference = 'direct_dual' if stage == 'corrected' else 'direct'
                if reference not in methods or method == reference:
                    continue
                for metric in ('recall_at_6', 'exact_match'):
                    deltas = {}
                    for layer in use_layers:
                        values = []
                        for rid in ids:
                            a, b = get(rid, scope, layer, method, stage, metric), get(rid, scope, layer, reference, stage, metric)
                            values.append(None if a is None or b is None else a - b)
                        deltas[layer] = values
                        mean, low, high = paired_interval(values)
                        differences.append({'dataset': 'gsm8k', 'scope': scope, 'method': method,
                            'reference': reference, 'stage': stage, 'metric': metric, 'target_layer': layer,
                            'paired_difference': mean, 'ci_low': low, 'ci_high': high,
                            'n_requests': sum(x is not None for x in values), 'bootstrap_repetitions': repetitions,
                            'interval_scope': 'conditional_on_overlapping_history'})
                    # All fixed target layers are equal-weighted within each
                    # resampled request; complete request absence stays missing.
                    values = [_mean(deltas[l][i] for l in use_layers) for i in range(len(ids))]
                    mean, low, high = paired_interval(values)
                    differences.append({'dataset': 'gsm8k', 'scope': scope, 'method': method,
                        'reference': reference, 'stage': stage, 'metric': metric, 'target_layer': 'all',
                        'paired_difference': mean, 'ci_low': low, 'ci_high': high,
                        'n_requests': sum(x is not None for x in values), 'bootstrap_repetitions': repetitions,
                        'interval_scope': 'conditional_on_overlapping_history'})
    return by_layer, overall, differences


def _device_tensor(value, device):
    return value.detach().to(device)


def stage_token(record, step, device):
    """Evaluator-private raw truth staging, never passed as a predictor object."""
    keys = ('a', 'ffn', 'router_residual', 'router_logits', 'expert_ids', 'embeddings')
    return {k: _device_tensor(record[k][step], device) for k in keys}


def causal_token(runtime, record, step, method, *, values=None, layers=LAYERS,
                 on_prediction=None, on_maintenance=None, synchronize=None):
    """Execute one legal E0/E3 event sequence; no future tensor is revealed.

    All current probabilities come from GPU-origin native logits through the
    runtime observe_gate path.  The historical sidecar probabilities are not
    used as a free current-token query.  This function also serves replay.
    """
    if method not in METHODS:
        raise ValueError('Unknown five-core method')
    values = values if values is not None else {k: record[k][step] for k in
        ('a', 'ffn', 'router_residual', 'router_logits', 'expert_ids', 'embeddings')}
    observations = []

    def maintain(name, callback):
        started = time.perf_counter_ns()
        result = callback()
        elapsed = (time.perf_counter_ns() - started) / 1e6
        if on_maintenance is not None:
            on_maintenance(name, elapsed)
        return result

    local = method.startswith('local')
    maps = method in ('finemoe', 'moe_infinity')
    maintain('begin_token', lambda: runtime.begin_token(step))
    if method == 'finemoe':
        maintain('embedding_capture', lambda: runtime.observe_embedding(values['embeddings']))
    if local:
        maintain('branch_capture', lambda: runtime.reveal('m', 0, values['ffn'][0]))
    for layer in layers:
        source = layer - 1
        if local:
            maintain('branch_capture', lambda: runtime.reveal('a', source, values['a'][source]))
        z = values['router_residual'][layer - 2]
        started = time.perf_counter_ns()
        result = runtime.first(layer, z)
        elapsed = (time.perf_counter_ns() - started) / 1e6
        if on_prediction is not None:
            on_prediction(layer, 'first', result, elapsed)
        else:
            observations.append((layer, 'first', result))
        if maps:
            maintain('gate_capture', lambda: runtime.observe_gate(source,
                logits=values['router_logits'][source - 1], ids=values['expert_ids'][source - 1]))
        real_m = values['ffn'][source]
        if local:
            maintain('branch_capture', lambda: runtime.reveal('m', source, real_m))
        if method in DUAL:
            started = time.perf_counter_ns()
            result = runtime.correct(layer, z, real_m)
            elapsed = (time.perf_counter_ns() - started) / 1e6
            if on_prediction is not None:
                on_prediction(layer, 'corrected', result, elapsed)
            else:
                observations.append((layer, 'corrected', result))
    last = max(layers)
    if local:
        maintain('branch_capture', lambda: runtime.reveal('a', last, values['a'][last]))
    if maps:
        maintain('gate_capture', lambda: runtime.observe_gate(last,
            logits=values['router_logits'][last - 1], ids=values['expert_ids'][last - 1]))
    maintain('token_commit', runtime.finish_token)
    if synchronize is not None:
        maintain('completion_wait', synchronize)
    return observations


def compact_event(record, step, layer, method, stage, result):
    ids = _experts(result['ids'])
    truth = _experts(record['expert_ids'][step, layer - 1].tolist())
    recall, exact = score(ids, truth)
    reason = result.get('fallback_reason')
    if reason is not None and not isinstance(reason, str):
        raise ValueError('Fallback reason must be a string or null')
    event = {'request_id': str(record['id']), 'dataset': 'gsm8k', 'decode_step': step,
        'input_token_id': int(record['input_token_ids'][step]),
        'absolute_position': int(record['absolute_positions'][step]), 'target_layer': layer,
        'scope': 'cold_start' if step == 0 else 'main', 'has_route_prefix': _has_prefix(layer),
        'method': method, 'stage': stage, 'trigger': 'E0' if stage == 'first' else 'E3',
        'predicted_experts': ids, 'native_selected_experts': truth,
        'recall_at_6': recall, 'exact_match': exact, 'candidate': _safe_json(result.get('candidate')),
        'fallback_reason': reason, 'mode': result.get('mode') or method,
        'raw_candidates': result.get('raw_candidates'), 'valid_candidates': result.get('valid_candidates'),
        'score': _safe_json(result.get('score')), 'cpu_id_consumer': True}
    return event


def _local_mask_hash(result, coordinates):
    import numpy as np
    audit = result.get('audit')
    if not isinstance(audit, dict) or set(audit) != {'offline', 'online'}:
        raise ValueError('Local strict correctness requires both audited candidate regions')
    rows, masks = [], []
    for area in ('offline', 'online'):
        item = audit[area]
        cc, mask = item['row_coordinates'], item['valid_mask']
        if len(cc) != len(mask):
            raise ValueError('Local mask and candidate counts differ')
        rows.extend(coordinates[tuple(c)] for c in cc)
        masks.extend(map(bool, mask))
    if len(set(rows)) != len(rows):
        raise ValueError('Duplicate legal candidate identity')
    order = np.argsort(np.asarray(rows), kind='stable')
    h = hashlib.sha256()
    h.update(np.asarray(rows, dtype='<i4')[order].tobytes())
    h.update(np.packbits(np.asarray(masks, dtype=bool)[order]).tobytes())
    return h.hexdigest(), len(rows), sum(masks)


def compare_reference(result, reference, *, method, stage, record, step, layer,
                      records_by_id, gate, coordinates, prior_mask=None):
    """Fail closed on candidate/mask/BF16 residual/native Top-6 differences."""
    import torch
    from .history_evaluation import _native_ids
    old = reference['stages'][stage]['space' if method.startswith('local') else 'baseline']
    differences = []
    ids = _experts(result['ids'])
    if set(ids) != set(old['predicted_experts']):
        differences.append('top6_set')
    z = record['router_residual'][step, layer - 2].to(gate.device)
    expected = z if stage == 'first' else z + record['ffn'][step, layer - 1].to(gate.device)
    if method.startswith('local'):
        if result.get('candidate') != old.get('candidate'):
            differences.append('candidate')
        if result.get('fallback_reason') != old.get('fallback_reason'):
            differences.append('fallback_reason')
        candidate = old.get('candidate')
        if candidate is not None:
            source, u = records_by_id[candidate['request_id']], candidate['decode_step']
            a = source['a'][u, layer].to(gate.device)
            if stage == 'first':
                expected = (z + source['ffn'][u, layer - 1].to(gate.device)) + a
            else:
                expected = expected + a
        mask, raw, valid = _local_mask_hash(result, coordinates)
        if prior_mask is not None and (mask != prior_mask.get('new_valid_sha256')
                or raw != prior_mask.get('raw_count') or valid != prior_mask.get('new_valid_count')):
            differences.append('candidate_identity_or_validity_mask')
    actual_state = result.get('state')
    if actual_state is None or actual_state.dtype != expected.dtype or not torch.equal(actual_state.reshape(-1), expected.reshape(-1)):
        differences.append('bf16_composed_state')
    if set(_native_ids(gate, layer, expected, 'native', 6, 64)) != set(ids):
        differences.append('native_route_of_expected_state')
    return differences


def _checked(path, expected=None):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or (expected is not None and sha_file(path) != expected):
        raise ValueError('Missing or altered evidence: ' + str(path))
    return path


def load_context(job, method='direct', *, load_gate=True):
    """Load only SHA-bound existing traces and small supplementary tensors."""
    from safetensors.torch import load_file
    from safetensors import safe_open
    from .history_capture_v2 import GateBank, runtime_precision, verify_official_assets, load_rows
    root = Path(job.get('output_dir', ROOT)).resolve()
    source_manifest = _checked(root / 'source_manifest.json')
    manifest = read_json(source_manifest)
    side_path = _checked(root / 'sidecars.complete.json')
    side = read_json(side_path)
    smoke_path = _checked(job.get('native_smoke_receipt', root / 'smoke/complete.json'))
    smoke = read_json(smoke_path)
    required = ('passed', 'probabilities_equal', 'embedding_equal', 'tokens_equal',
                'native_routes_equal', 'hook_boundaries_equal')
    if (manifest.get('passed') is not True or manifest.get('request_count') != 50
            or side.get('passed') is not True or side.get('requests') != 50
            or side.get('source_manifest_sha256') != sha_file(source_manifest)
            or any(smoke.get(k) is not True for k in required)
            or smoke.get('source_manifest_sha256') != sha_file(source_manifest)
            or smoke.get('sidecars_sha256') != sha_file(side_path)):
        raise ValueError('All native probability/embedding/hook smoke contracts must pass first')
    source = Path(manifest['source_dir'])
    collect = read_json(_checked(source / 'collect/complete.json', manifest['collect_sha256']))
    calibrated = read_json(_checked(source / 'route_replay_audit.json', manifest['calibration_sha256']))
    _checked(source / 'requests.jsonl', manifest['requests_sha256'])
    source_job = dict(job, model_path=manifest['model_path'],
                      revision=manifest['model_revision'], model_key='deepseek')
    if (collect.get('passed') is not True or calibrated.get('passed') is not True
            or calibrated.get('route_mode') != 'native'
            or calibrated.get('global_mode_applies_to_all_datasets_and_methods') is not True
            or calibrated.get('collection_complete_sha256') != manifest['collect_sha256']
            or calibrated.get('precision') != runtime_precision()
            or verify_official_assets(source_job) != calibrated.get('official_asset_verification')):
        raise ValueError('Original native model/calibration identity differs')
    rows = {str(r['id']): r for r in load_rows(source / 'requests.jsonl') if r['dataset'] == 'gsm8k'}
    records = []
    for item in sorted(manifest['traces'], key=lambda x: str(x['id'])):
        rid = str(item['id']); stem = _folder(rid)
        trace = _checked(item['trace_path'], item['trace_sha256'])
        metadata_path = _checked(item['metadata_path'], item['metadata_sha256'])
        meta = read_json(metadata_path)
        if rid not in rows or meta.get('id') != rid or meta.get('passed') is not True:
            raise ValueError('Registered current trace metadata differs')
        record = dict(rows[rid], n_decode=item['n_decode'], prompt_length=meta['prompt_length'],
                      trace_sha256=item['trace_sha256'], trace_file=str(trace))
        receipt_path = _checked(root / 'sidecars' / (stem + '.json'), side['receipts'][stem])
        receipt = read_json(receipt_path)
        data_path = _checked(root / 'sidecars' / (stem + '.safetensors'), receipt['sha256'])
        if (receipt.get('passed') is not True or receipt.get('request_id') != rid
                or receipt.get('trace_sha256') != item['trace_sha256']):
            raise ValueError('Sidecar source identity differs: ' + rid)
        record['sidecar_file'] = str(data_path)
        import torch
        # Load only this method's necessary immutable history representation.
        # Other methods stream one current request's a/m truth at a time.
        if method.startswith('local'):
            with safe_open(str(trace), framework='pt', device='cpu') as fp:
                record.update({name: fp.get_tensor(name) for name in ('a', 'ffn')})
        elif method == 'moe_infinity':
            with safe_open(str(trace), framework='pt', device='cpu') as fp:
                record['expert_ids'] = fp.get_tensor('expert_ids')
        if method == 'finemoe':
            extra = load_file(str(data_path), device='cpu')
            n = item['n_decode']
            if (set(extra) != {'probabilities', 'embeddings'}
                    or extra['probabilities'].dtype != torch.float32
                    or tuple(extra['probabilities'].shape) != (n, 26, 64)
                    or extra['embeddings'].dtype != torch.bfloat16
                    or tuple(extra['embeddings'].shape) != (n, 2048)):
                raise ValueError('Supplementary tensor dimensions/dtypes differ')
            record.update(extra)
        records.append(record)
    if len(records) != 50 or len(rows) != 50:
        raise ValueError('Exactly fifty registered GSM8K requests are required')
    invalid = {(r['id'], r['decode_step'], r['layer']): r.get('reason')
               for r in calibrated.get('invalid_router_states', []) if r['dataset'] == 'gsm8k'}
    gate = GateBank.from_checkpoint(manifest['model_path'], device='cuda:0') if load_gate else None
    binding = {'requests_sha256': manifest['requests_sha256'], 'collection_complete_sha256': manifest['collect_sha256'],
               'calibration_sha256': manifest['calibration_sha256'], 'mode': 'native',
               'traces': {r['id']: r['trace_sha256'] for r in records}}
    config_path = _checked(root / 'run_config.json')
    config = read_json(config_path)
    # Parent controller freezes this complete source inventory before execution.
    sources = config.get('sources', config.get('source_sha256', {}))
    if sources:
        for name, wanted in sources.items():
            if Path(name).name != name:
                raise ValueError('Unsafe source inventory name')
            _checked(Path(__file__).parent / name, wanted)
    return root, records, gate, invalid, {'source': binding,
        'source_manifest_sha256': sha_file(source_manifest), 'sidecars_sha256': sha_file(side_path),
        'native_smoke_sha256': sha_file(smoke_path), 'run_config_sha256': sha_file(config_path),
        'evaluator_sha256': sha_file(__file__), 'sources': sources}


def load_request_record(descriptor):
    """Load one current request without retaining unused histories in a method."""
    from safetensors.torch import load_file
    from safetensors import safe_open
    record = dict(descriptor)
    with safe_open(record['trace_file'], framework='pt', device='cpu') as fp:
        for key in fp.keys():
            if key not in record:
                record[key] = fp.get_tensor(key)
    if 'embeddings' not in record:
        extra = load_file(record['sidecar_file'], device='cpu')
        record['embeddings'] = extra['embeddings']
    return record


def release_history_inputs(records, method):
    """The owned map/count representation replaces its temporary load inputs."""
    names = ('probabilities', 'embeddings') if method == 'finemoe' else (
        ('expert_ids',) if method == 'moe_infinity' else ())
    for record in records:
        for name in names:
            record.pop(name, None)


def _budget(root, additional=0):
    from .history_v2_budget import v2_budget
    v2_budget(additional, limit_bytes=LIMIT)
    local = sum(p.stat().st_size for p in Path(root).rglob('*') if p.is_file())
    if local + additional > 4 << 30:
        raise RuntimeError('Five-core local 4 GiB output budget reached')


def run_accuracy(job):
    import torch
    from .five_core_methods import FiveCoreHistory
    from .history_full_accuracy import _legacy_events, _folder as old_folder
    from .five_core_prepare import REFERENCE
    root, descriptors, gate, invalid, binding = load_context(job, load_gate=False)
    if invalid:
        raise ValueError('Unexpected invalid calibrated true state; diagnose rather than dropping')
    methods = tuple(job.get('methods', METHODS))
    if set(methods) - set(METHODS) or len(set(methods)) != len(methods):
        raise ValueError('Invalid requested methods')
    lease = job['lease_path']
    base = root / 'evaluation'; base.mkdir(parents=True, exist_ok=True)
    identity = digest({'schema': 'five-core-accuracy-v1', 'binding': binding, 'methods': methods,
                       'layers': LAYERS, 'ids': [r['id'] for r in descriptors]})
    complete = base / 'complete.json'
    if complete.exists():
        done = read_json(complete)
        if done.get('identity') != identity or done.get('passed') is not True:
            raise ValueError('Accuracy complete identity differs')
        for rel, wanted in done['request_receipts'].items():
            marker = _checked(base / rel, wanted); item = read_json(marker)
            _checked(marker.parent / 'events.jsonl.gz', item['events_sha256'])
        return done
    if (base / 'mismatch.json').exists():
        raise RuntimeError('Existing mismatch requires explicit diagnosis')
    coordinates = {(str(r['id']), u): i for i, (r, u) in enumerate(
        (r, u) for r in descriptors for u in range(1, r['n_decode']))}
    receipts, total, setup = {}, 0, []
    for method in methods:
        check_lease(lease); _budget(root, 8 << 20)
        _, records, gate, _, current_binding = load_context(job, method)
        if current_binding != binding:
            raise ValueError('Frozen source changed between method runs')
        by_id = {str(r['id']): r for r in records}
        started = time.perf_counter()
        history = FiveCoreHistory(records, gate, method, layers=LAYERS, capacity=64, lease_path=lease)
        release_history_inputs(records, method)
        setup.append({'method': method, 'history_build_seconds': time.perf_counter() - started,
                      'history_memory': history.memory_manifest()})
        for index, descriptor in enumerate(records):
            check_lease(lease); rid = str(descriptor['id'])
            folder = base / method / 'requests' / _folder(rid)
            marker, events = folder / 'complete.json', folder / 'events.jsonl.gz'
            expected_count = descriptor['n_decode'] * len(LAYERS) * (2 if method in DUAL else 1)
            if marker.exists():
                receipt = read_json(marker)
                if (receipt.get('identity') != identity or receipt.get('passed') is not True
                        or receipt.get('request_id') != rid or receipt.get('method') != method
                        or receipt.get('rows') != expected_count):
                    raise ValueError('Request accuracy receipt identity differs')
                _checked(events, receipt['events_sha256'])
            else:
                _budget(root, 8 << 20); folder.mkdir(parents=True, exist_ok=True)
                record = load_request_record(descriptor)
                runtime = history.for_request({'id': rid, 'document_group': record['document_group']},
                                               audit=method.startswith('local'))
                reference = iter(_legacy_events(Path(job['source_dir']), index, record))
                prior_mask_path = REFERENCE / 'equivalence/requests' / old_folder(index, rid) / 'events.jsonl.gz'
                prior_masks = gzip.open(prior_mask_path, 'rt', encoding='utf-8') if method.startswith('local') else None
                tmp = folder / '.events.jsonl.gz.partial'
                count, reference_count = 0, 0
                with contextlib.ExitStack() as stack, torch.inference_mode():
                    stream = stack.enter_context(gzip.open(tmp, 'wt', encoding='utf-8'))
                    if prior_masks is not None:
                        stack.callback(prior_masks.close)
                    for step in range(len(record['a'])):
                        check_lease(lease)
                        refs, masks = {}, {}
                        for layer in LAYERS:
                            old = next(reference, None)
                            if (old is None or old['request_id'] != rid or old['decode_step'] != step
                                    or old['target_layer'] != layer or old.get('evaluable') is not True):
                                raise ValueError('Legacy event coordinates differ')
                            refs[layer] = old
                            if prior_masks is not None:
                                m = json.loads(next(prior_masks))
                                if m['decode_step'] != step or m['target_layer'] != layer:
                                    raise ValueError('Prior mask audit coordinates differ')
                                masks[layer] = m['candidate_audit']
                        values = stage_token(record, step, gate.device)
                        def on_prediction(layer, stage, result, elapsed):
                            nonlocal count, reference_count
                            if method in ('direct', 'direct_dual', 'local_first', 'local_dual'):
                                differences = compare_reference(result, refs[layer], method=method, stage=stage,
                                    record=record, step=step, layer=layer, records_by_id=by_id,
                                    gate=gate, coordinates=coordinates, prior_mask=masks.get(layer, {}).get(stage))
                                if differences:
                                    atomic_json(base / 'mismatch.json', {'passed': False, 'identity': identity,
                                        'request_id': rid, 'decode_step': step, 'target_layer': layer,
                                        'method': method, 'stage': stage, 'differences': differences, 'time': now()})
                                    raise ValueError('Frozen Local/Direct event mismatch; see evaluation/mismatch.json')
                                reference_count += 1
                            event = compact_event(record, step, layer, method, stage, result)
                            if result.get('state') is not None:
                                event['predicted_state_sha256'] = _tensor_sha(result['state'])
                            stream.write(json.dumps(event, allow_nan=False, separators=(',', ':')) + '\n')
                            count += 1
                        causal_token(runtime, record, step, method, values=values, on_prediction=on_prediction)
                        del values
                    if next(reference, None) is not None:
                        raise ValueError('Extra legacy events after final decode')
                    if prior_masks is not None and prior_masks.readline():
                        raise ValueError('Extra prior mask audit events')
                if count != expected_count:
                    raise ValueError('Incomplete evaluation request')
                check_lease(lease); _budget(root, 1 << 20); tmp.replace(events)
                receipt = {'passed': True, 'identity': identity, 'request_id': rid, 'method': method,
                    'rows': count, 'decode_steps': len(record['a']), 'trace_sha256': record['trace_sha256'],
                    'events_sha256': sha_file(events), 'reference_events_checked': reference_count,
                    'completed_at': now()}
                atomic_json(marker, receipt)
                del runtime, record; gc.collect()
            receipts[str(marker.relative_to(base))] = sha_file(marker)
            total += receipt['rows']
        del history, by_id, records, gate; gc.collect()
    result = {'passed': True, 'identity': identity, 'binding': binding, 'methods': list(methods),
        'request_ids': [str(r['id']) for r in descriptors], 'requests_per_method': len(descriptors),
        'layers': list(LAYERS), 'rows': total, 'request_receipts': receipts,
        'history_build': setup, 'main_excludes_first_decode': True,
        'current_probability_capture': 'GPU logits -> native FP32 softmax during legal observe_gate',
        'completed_at': now()}
    check_lease(lease); atomic_json(complete, result)
    return result


def summarize(root=ROOT, *, seed=17, repetitions=2000, lease_path=None):
    root = Path(root).resolve(); base = root / 'evaluation'
    check_lease(lease_path)
    complete = _checked(base / 'complete.json'); done = read_json(complete)
    if done.get('passed') is not True or done.get('requests_per_method') != 50:
        raise ValueError('Complete fifty-request accuracy is required')
    def stream_events():
        total = 0
        for name, wanted in done['request_receipts'].items():
            check_lease(lease_path)
            marker = _checked(base / name, wanted); receipt = read_json(marker)
            if receipt.get('identity') != done['identity'] or receipt.get('passed') is not True:
                raise ValueError('Accuracy request identity differs')
            count = 0
            with gzip.open(_checked(marker.parent / 'events.jsonl.gz', receipt['events_sha256']), 'rt', encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    if row['request_id'] != receipt['request_id'] or row['method'] != receipt['method']:
                        raise ValueError('Event receipt membership differs')
                    count += 1; total += 1
                    yield row
            if count != receipt['rows']:
                raise ValueError('Request event count differs')
        if total != done['rows']:
            raise ValueError('Total accuracy rows differ')
    rows, modes = summarize_events(stream_events(), methods=tuple(done['methods']))
    layers, overall, differences = aggregate_accuracy(rows, methods=tuple(done['methods']),
        seed=seed, repetitions=repetitions)
    output = {'accuracy_by_request.csv': rows, 'accuracy_by_layer.csv': layers,
              'accuracy_summary.csv': overall, 'accuracy_comparisons.csv': differences,
              'coverage_modes.csv': modes}
    _budget(root, 16 << 20)
    for name, values in output.items():
        check_lease(lease_path); _csv(root / name, values)
    receipt = {'passed': True, 'evaluation_sha256': sha_file(complete),
        'summary_source_sha256': sha_file(__file__), 'requests': 50, 'seed': seed,
        'bootstrap_repetitions': repetitions, 'outputs': {name: sha_file(root / name) for name in output},
        'completed_at': now()}
    atomic_json(root / 'accuracy.complete.json', receipt)
    return receipt


def run_replay(job):
    """Fixed 5x3 causal replay; diagnostics never enter official hot-path rows."""
    import torch
    from .five_core_methods import FiveCoreHistory
    from .five_core_prepare import TIMING_IDS
    root, descriptors, gate, invalid, binding = load_context(job, load_gate=False)
    if invalid:
        raise ValueError('Invalid calibrated state')
    correctness = read_json(_checked(root / 'accuracy.complete.json'))
    if correctness.get('passed') is not True:
        raise ValueError('Accuracy/correctness must finish before replay timing')
    methods = tuple(job.get('methods', METHODS))
    if not methods or set(methods) - set(METHODS):
        raise ValueError('Unknown replay method')
    rounds = int(job.get('rounds', 3)); warmup = 8
    if rounds != 3:
        raise ValueError('The registered replay uses exactly three rounds')
    base = root / 'timing/replay'; base.mkdir(parents=True, exist_ok=True)
    identity = digest({'schema': 'five-core-replay-v1', 'binding': binding, 'methods': methods,
                       'requests': TIMING_IDS, 'rounds': rounds, 'warmup_tokens': warmup,
                       'accuracy_sha256': sha_file(root / 'accuracy.complete.json')})
    complete = base / 'complete.json'
    if complete.exists():
        done = read_json(complete)
        if done.get('identity') != identity or done.get('passed') is not True:
            raise ValueError('Replay identity differs')
        for rel, wanted in done['trial_receipts'].items():
            marker = _checked(base / rel, wanted); receipt = read_json(marker)
            for name, sha in receipt['outputs'].items():
                _checked(marker.parent / name, sha)
        return done
    receipts, setup = {}, []
    # A method's representation is loaded alone.  The cyclic order rotates
    # execution position across rounds without retaining several indexes.
    for round_index in range(rounds):
        order = methods[round_index % len(methods):] + methods[:round_index % len(methods)]
        for method in order:
            check_lease(job['lease_path']); _budget(root, 8 << 20)
            _, records, gate, _, current_binding = load_context(job, method)
            if current_binding != binding:
                raise ValueError('Frozen source changed between replay methods')
            by_id = {str(r['id']): r for r in records}
            started = time.perf_counter()
            history = FiveCoreHistory(records, gate, method, layers=LAYERS, capacity=64,
                                      lease_path=job['lease_path'])
            release_history_inputs(records, method)
            setup.append({'method': method, 'round': round_index,
                          'history_build_seconds': time.perf_counter() - started,
                          'history_memory': history.memory_manifest()})
            warm_record = load_request_record(by_id[TIMING_IDS[0]])
            runtime = history.for_request({'id': warm_record['id'], 'document_group': warm_record['document_group']})
            started = time.perf_counter()
            with torch.inference_mode():
                for step in range(min(warmup, len(warm_record['a']))):
                    values = stage_token(warm_record, step, gate.device)
                    causal_token(runtime, warm_record, step, method, values=values,
                        on_prediction=lambda *_: None, synchronize=torch.cuda.synchronize)
                torch.cuda.synchronize()
            setup[-1]['warmup_seconds'] = time.perf_counter() - started
            del runtime, values, warm_record
            for rid in TIMING_IDS:
                check_lease(job['lease_path'])
                folder = base / 'trials' / f'{round_index}_{method}_{_folder(rid)}'
                marker = folder / 'complete.json'
                if marker.exists():
                    receipt = read_json(marker)
                    if receipt.get('identity') != identity or receipt.get('passed') is not True:
                        raise ValueError('Replay trial identity differs')
                    for name, wanted in receipt['outputs'].items():
                        _checked(folder / name, wanted)
                else:
                    record = load_request_record(by_id[rid])
                    folder.mkdir(parents=True, exist_ok=True)
                    runtime = history.for_request({'id': rid, 'document_group': record['document_group']})
                    event_rows, token_rows = [], []
                    source_injection_ns = 0
                    request_started = time.perf_counter_ns()
                    with torch.inference_mode():
                        for step in range(len(record['a'])):
                            check_lease(job['lease_path'])
                            inject_start = time.perf_counter_ns()
                            values = stage_token(record, step, gate.device)
                            torch.cuda.synchronize()
                            inject_ns = time.perf_counter_ns() - inject_start
                            source_injection_ns += inject_ns
                            maintenance, pending = {}, []
                            def on_prediction(layer, stage, result, elapsed):
                                # A few scalar references are kept until the
                                # token boundary, outside its timed region.
                                pending.append((layer, stage, elapsed,
                                    result.get('raw_candidates'), result.get('valid_candidates'),
                                    result.get('fallback_reason'), result.get('mode')))
                            def on_maintenance(name, elapsed):
                                maintenance[name] = maintenance.get(name, 0.) + elapsed
                            token_started = time.perf_counter_ns()
                            causal_token(runtime, record, step, method, values=values,
                                on_prediction=on_prediction, on_maintenance=on_maintenance,
                                synchronize=torch.cuda.synchronize)
                            token_wall = (time.perf_counter_ns() - token_started) / 1e6
                            for layer, stage, elapsed, raw, valid, reason, mode in pending:
                                event_rows.append({'request_id': rid, 'method': method, 'round': round_index,
                                    'trigger': 'E0' if stage == 'first' else 'E3', 'stage': stage,
                                    'decode_step': step, 'target_layer': layer, 'predict_call_wall_ms': elapsed,
                                    'raw_candidates': raw, 'valid_candidates': valid, 'fallback_reason': reason,
                                    'mode': mode, 'consumer': 'cpu', 'timing_endpoint': 'CPU can read six expert IDs',
                                    'input_origin': 'evaluator_private_current_token_GPU_staging', 'profiled': False})
                            calls = sum(x[2] for x in pending)
                            token_rows.append({'request_id': rid, 'method': method, 'round': round_index,
                                'decode_step': step, 'token_predictor_wall_ms': token_wall,
                                'predict_call_wall_sum_ms': calls,
                                'predict_call_count': len(pending), 'source_injection_ms': inject_ns / 1e6,
                                'evaluator_private_staging_bytes': sum(x.numel() * x.element_size() for x in values.values()),
                                'sum_maintenance_ms': sum(maintenance.values()),
                                'loop_boundary_residual_ms': token_wall - calls - sum(maintenance.values()),
                                'includes_first_decode': True,
                                **{k + '_ms': v for k, v in maintenance.items()}})
                            del values
                    request_wall = (time.perf_counter_ns() - request_started) / 1e6
                    _budget(root, 8 << 20)
                    _csv(folder / 'events.csv', event_rows); _csv(folder / 'tokens.csv', token_rows)
                    receipt = {'passed': True, 'identity': identity, 'request_id': rid, 'method': method,
                        'round': round_index, 'events': len(event_rows), 'decode_tokens': len(token_rows),
                        'request_predictor_wall_ms': request_wall,
                        'request_wall_includes_evaluator_injection_and_token_log_collection': True,
                        'source_injection_ms': source_injection_ns / 1e6,
                        'active_token_predictor_wall_sum_ms': sum(x['token_predictor_wall_ms'] for x in token_rows),
                        'consumer': 'cpu', 'timing_scope': 'offline causal predictor replay; not model decode overhead',
                        'outputs': {name: sha_file(folder / name) for name in ('events.csv', 'tokens.csv')},
                        'completed_at': now()}
                    check_lease(job['lease_path']); atomic_json(marker, receipt)
                    del runtime, event_rows, token_rows, record; gc.collect()
                receipts[str(marker.relative_to(base))] = sha_file(marker)
            del history, records, gate, by_id; gc.collect()
    result = {'passed': True, 'identity': identity, 'binding': binding, 'methods': list(methods),
        'timing_request_ids': list(TIMING_IDS), 'rounds': rounds, 'warmup_tokens': warmup,
        'trial_receipts': receipts, 'history_build_and_warmup': setup,
        'consumer': 'cpu', 'execution': 'serial', 'profiled': False,
        'wall_clock': 'time.perf_counter_ns; each prediction returns CPU-readable IDs',
        'completed_at': now()}
    check_lease(job['lease_path']); atomic_json(complete, result)
    return result


def run(job):
    mode = job.get('mode', 'accuracy')
    if mode == 'accuracy':
        result = run_accuracy(job)
        summarize(job.get('output_dir', ROOT), lease_path=job['lease_path'])
        return result
    if mode == 'replay':
        return run_replay(job)
    raise ValueError('Evaluation worker mode must be accuracy or replay')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('accuracy', 'summarize', 'replay'))
    parser.add_argument('--job', required=True)
    args = parser.parse_args(); job = read_json(args.job)
    if args.command == 'accuracy':
        value = run_accuracy(job)
    elif args.command == 'replay':
        value = run_replay(job)
    else:
        value = summarize(job.get('output_dir', ROOT), lease_path=job['lease_path'])
    print(json.dumps({'command': args.command, 'passed': value.get('passed')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
