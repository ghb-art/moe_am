"""Auditable equivalence and GSM8K accuracy for optimized local retrieval.

The old four-key filter and the new stage-specific filter differ on edge
cases.  Only actual verified event equivalence is asserted here.  GPU work
must be launched by the existing guarded experiment controller.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget
from . import history_full_accuracy as prior

LAYERS = tuple(range(2, 27))
STAGES = ('first', 'corrected')
METHODS = ('baseline', 'old_local', 'optimized')
LIMIT = 24 << 30


def _write_csv(path, rows):
    path = Path(path)
    tmp = path.with_name('.' + path.name + '.partial')
    rows = list(rows)
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def _compare_stage(actual, reference):
    """Compare actual ordered IDs and coordinate without masking failures."""
    actual_candidate = actual.get('candidate')
    differences = []
    if actual_candidate != reference.get('candidate'):
        differences.append('candidate')
    if actual.get('fallback_reason') != reference.get('fallback_reason'):
        differences.append('fallback_reason')
    ids = [int(x) for x in actual.get('ids', [])]
    expected = [int(x) for x in reference.get('predicted_experts', [])]
    if len(ids) != 6 or len(set(ids)) != 6 or set(ids) != set(expected):
        differences.append('top6_set')
    return differences, ids != expected


def _mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(values) / len(values) if values else None


def summarize(events, request_id):
    """Request/layer means; no-event strata remain missing rather than zero."""
    buckets = {}
    for event in events:
        if not event['evaluable']:
            continue
        scope, layer = event['scope'], int(event['target_layer'])
        for stage in STAGES:
            truth = set(event['native_selected_experts'])
            for method in METHODS:
                prediction = event['stages'][stage][method]
                key = (scope, stage, layer, method)
                b = buckets.setdefault(key, {'n': 0, 'recall': 0., 'exact': 0., 'fallback': 0,
                                                  'raw': 0., 'valid': 0.})
                ids = set(prediction['predicted_experts'])
                b['n'] += 1
                b['recall'] += len(ids & truth) / 6
                b['exact'] += int(ids == truth)
                b['fallback'] += int(prediction.get('fallback_reason') is not None)
                b['raw'] += prediction.get('raw_candidates', 0)
                b['valid'] += prediction.get('valid_candidates', 0)
    rows = []
    for scope in ('main', 'cold_start'):
        for stage in STAGES:
            for layer in LAYERS:
                for method in METHODS:
                    b = buckets.get((scope, stage, layer, method), {})
                    n = b.get('n', 0)
                    rows.append({'dataset': 'gsm8k', 'request_id': str(request_id), 'scope': scope,
                        'stage': stage, 'layer': layer, 'method': method, 'n_events': n,
                        'recall_at_6': b['recall'] / n if n else None,
                        'exact_match': b['exact'] / n if n else None,
                        'fallback_rate': b['fallback'] / n if n and method != 'baseline' else None,
                        'fallback_count': b.get('fallback', 0),
                        'mean_raw_candidates': b['raw'] / n if n and method != 'baseline' else None,
                        'mean_valid_candidates': b['valid'] / n if n and method != 'baseline' else None})
    return rows


def bootstrap(rows, request_ids, seed=17, repetitions=2000):
    """Paired request bootstrap with equal request, then equal layer weights."""
    import numpy as np
    ids = sorted(map(str, request_ids))
    ix = {rid: i for i, rid in enumerate(ids)}
    lx = {layer: i for i, layer in enumerate(LAYERS)}
    metrics = ('recall_at_6', 'exact_match', 'fallback_rate', 'mean_raw_candidates', 'mean_valid_candidates')
    matrices = {(s, t, m, k): np.full((len(ids), len(LAYERS)), np.nan)
                for s in ('main', 'cold_start') for t in STAGES for m in METHODS for k in metrics}
    counts = {}
    for r in rows:
        s, t, m, layer = r['scope'], r['stage'], r['method'], int(r['layer'])
        i, j = ix[str(r['request_id'])], lx[layer]
        for metric in metrics:
            v = r.get(metric)
            if v is not None and v != '':
                matrices[(s, t, m, metric)][i, j] = float(v)
        key = (s, t, m, layer)
        counts[key] = counts.get(key, 0) + int(r['n_events'])
    draws = np.random.default_rng(seed).integers(0, len(ids), (repetitions, len(ids)))
    def avg(arr, axis):
        valid = np.isfinite(arr)
        n = valid.sum(axis=axis)
        sums = np.where(valid, arr, 0).sum(axis=axis)
        return np.divide(sums, n, out=np.full_like(sums, np.nan, dtype=np.float64), where=n > 0)
    def value(x):
        return float(x) if np.isfinite(x) else None
    def interval(x):
        x = x[np.isfinite(x)]
        return tuple(map(float, np.quantile(x, [.025, .975]))) if len(x) else (None, None)
    layer_rows, overall, comparisons = [], [], []
    for scope in ('main', 'cold_start'):
        for stage in STAGES:
            for method in METHODS:
                means = {k: avg(matrices[(scope, stage, method, k)], axis=0) for k in metrics}
                for layer in LAYERS:
                    j = lx[layer]
                    row = {'dataset': 'gsm8k', 'scope': scope, 'stage': stage, 'layer': layer,
                           'method': method, 'n_events': counts.get((scope, stage, method, layer), 0)}
                    row.update({k: value(means[k][j]) for k in metrics})
                    layer_rows.append(row)
                row = {'dataset': 'gsm8k', 'scope': scope, 'stage': stage, 'method': method}
                row.update({k: value(avg(means[k], axis=0)) for k in metrics})
                overall.append(row)
            for left, right in [('optimized', 'baseline'), ('old_local', 'baseline'), ('optimized', 'old_local')]:
                for metric in ('recall_at_6', 'exact_match'):
                    delta = matrices[(scope, stage, left, metric)] - matrices[(scope, stage, right, metric)]
                    boot_by_layer = avg(delta[draws], axis=1)
                    means = avg(delta, axis=0)
                    for layer in LAYERS:
                        j = lx[layer]; low, high = interval(boot_by_layer[:, j])
                        comparisons.append({'dataset': 'gsm8k', 'scope': scope, 'stage': stage, 'layer': layer,
                            'metric': metric, 'comparison': left + '_minus_' + right,
                            'mean': value(means[j]), 'ci_low': low, 'ci_high': high})
                    low, high = interval(avg(boot_by_layer, axis=1))
                    comparisons.append({'dataset': 'gsm8k', 'scope': scope, 'stage': stage, 'layer': 'all',
                        'metric': metric, 'comparison': left + '_minus_' + right,
                        'mean': value(avg(means, axis=0)), 'ci_low': low, 'ci_high': high})
    return layer_rows, overall, comparisons


def _event_audit(opt, old_bank, request, step, layer, stage, coordinate_index):
    """Reconstruct the prior four-key masks/scores for the same identities."""
    import numpy as np
    old_keys, valid, _ = old_bank.keys(layer)
    parts = opt['audit']
    coords, masks, attn, moe = [], [], [], []
    for area in ('offline', 'online'):
        part = parts[area]
        coords.extend(part['row_coordinates'])
        masks.extend(part['valid_mask'].tolist())
        attn.append(part['attention_scores'])
        moe.append(part['moe_scores'])
    rows = np.asarray([coordinate_index[tuple(c)] for c in coords], dtype=np.int32)
    if len(rows) != opt['raw_candidates'] or len(set(rows.tolist())) != len(rows):
        raise ValueError('Duplicate or missing candidate identities in optimized snapshot')
    # Both views must contain exactly the same identities, including the
    # authorized online prefix and all group-excluded offline records.
    expected = np.asarray([i for i, c in enumerate(old_bank.candidates)
        if prior.old.eligible_candidate(c['id'], c['group'], c['step'], str(request['id']),
                                       request['document_group'], step)], dtype=np.int32)
    order = np.argsort(rows, kind='stable')
    if not np.array_equal(rows[order], expected):
        raise ValueError('Raw candidate identity pool differs')
    names = ('time_m', 'time_a', 'space_a', 'space_m' if stage == 'first' else 'correct_m')
    oldmask = np.ones(len(rows), dtype=bool)
    for key in names:
        oldmask &= valid[key][rows]
    newmask = np.asarray(masks, dtype=bool)
    def fingerprint(mask):
        h = hashlib.sha256()
        h.update(rows[order].astype('<i4', copy=False).tobytes())
        h.update(np.packbits(mask[order]).tobytes())
        return h.hexdigest()
    old_hash, new_hash = fingerprint(oldmask), fingerprint(newmask)
    query = old_bank.query(str(request['id']), step, layer, stage)
    query_keys = ('space_a', 'space_m' if stage == 'first' else 'correct_m')
    differences = {}
    for name, pieces in zip(query_keys, (attn, moe)):
        if query[name][1] and all(x is not None for x in pieces):
            actual = np.concatenate(pieces)
            expected_scores = old_keys[name][rows] @ query[name][0]
            delta = np.abs(actual - expected_scores)
            differences[name] = float(np.max(delta)) if len(delta) else 0.
    return {'raw_count': len(rows), 'old_valid_count': int(oldmask.sum()),
            'new_valid_count': int(newmask.sum()), 'old_valid_sha256': old_hash,
            'new_valid_sha256': new_hash, 'mask_difference_count': int((oldmask != newmask).sum()),
            'score_abs_max': differences}


def _check_values(result, ref, records_by_id, request, step, layer, stage, gate):
    """Check value identities and native-order BF16 state exactly."""
    import torch
    z = request['router_residual'][step, layer-2].to(gate.device)
    base = z if stage == 'first' else z + request['ffn'][step, layer-1].to(gate.device)
    candidate = ref.get('candidate')
    expected_m = expected_a = None
    if candidate is not None:
        source = records_by_id[str(candidate['request_id'])]; u = int(candidate['decode_step'])
        expected_a = source['a'][u, layer]
        if stage == 'first':
            expected_m = source['ffn'][u, layer-1]
            base = (z + expected_m.to(gate.device)) + expected_a.to(gate.device)
        else:
            base = base + expected_a.to(gate.device)
    def same(a, b):
        return a is None and b is None or (a is not None and b is not None and torch.equal(a.cpu(), b.cpu()))
    differences = []
    if not same(result['selected_m'], expected_m): differences.append('selected_m')
    if not same(result['selected_a'], expected_a): differences.append('selected_a')
    if result['state'].dtype != torch.bfloat16 or not torch.equal(result['state'], base):
        differences.append('bf16_residual')
    return differences


def equivalence(job):
    """Replay every event causally, stop on any real-data semantic mismatch."""
    import torch
    from .local_cross_layer_index import SharedLocalIndex
    from . import local_cross_layer_index as implementation
    output = Path(job['output_dir']).resolve()
    smoke = job.get('mode') == 'equivalence_smoke'
    base = output / ('equivalence_smoke' if smoke else 'equivalence')
    lease = job['lease_path']; limit = job.get('result_limit_bytes', LIMIT)
    check_lease(lease)
    source, records, gate, invalid, binding = prior._source(job)
    identity = digest({'stage': 'local-three-key-equivalence-smoke-v1' if smoke else 'local-three-key-equivalence-v1', 'binding': binding,
                       'index_sha256': sha_file(implementation.__file__),
                       'audit_sha256': sha_file(__file__)})
    if not smoke:
        smoke_path = output / 'equivalence_smoke' / 'complete.json'
        smoke_result = read_json(smoke_path)
        expected_smoke = digest({'stage': 'local-three-key-equivalence-smoke-v1', 'binding': binding,
                                 'index_sha256': sha_file(implementation.__file__),
                                 'audit_sha256': sha_file(__file__)})
        if (not smoke_result.get('passed') or smoke_result.get('identity') != expected_smoke
                or smoke_result.get('requests') != 1 or not smoke_result.get('shallow_middle_deep_and_early_late')):
            raise ValueError('A valid independent equivalence smoke is required')
        for name, expected in smoke_result['request_receipts'].items():
            folder = output / 'equivalence_smoke' / 'requests' / name
            if sha_file(folder / 'complete.json') != expected:
                raise ValueError('Smoke request receipt changed')
            receipt = read_json(folder / 'complete.json')
            if sha_file(folder / 'events.jsonl.gz') != receipt['events_sha256']:
                raise ValueError('Smoke request event file changed')
    base.mkdir(parents=True, exist_ok=True)
    complete = base / 'complete.json'
    if (base / 'mismatch.json').exists():
        raise RuntimeError('Existing mismatch requires diagnosis; no automatic continuation')
    if complete.is_file():
        result = read_json(complete)
        if not result.get('passed') or result.get('identity') != identity:
            raise ValueError('Equivalence identity changed')
        for name, sha in result['request_receipts'].items():
            if sha_file(base / 'requests' / name / 'complete.json') != sha:
                raise ValueError('Equivalence receipt changed')
        return result
    v2_budget(32 << 20, limit_bytes=limit)
    build_start = time.monotonic()
    with torch.inference_mode():
        bank = SharedLocalIndex(records, gate, lease_path=lease)
        reference_bank = prior.old.FeatureBank(records, gate, LAYERS, 64, lease)
    build_seconds = time.monotonic() - build_start
    records_by_id = {str(x['id']): x for x in records}
    coordinate_index = {(c['id'], c['step']): i for i, c in enumerate(reference_bank.candidates)}
    inventory, total = {}, 0
    run_records = records[:1] if smoke else records
    if smoke and int(run_records[0]['a'].shape[0]) < 2:
        raise ValueError('Smoke request must include early and late decode tokens')
    for index, request in enumerate(run_records):
        check_lease(lease)
        rid = str(request['id']); name = prior._folder(index, rid)
        folder = base / 'requests' / name
        receipt_path, event_path = folder / 'complete.json', folder / 'events.jsonl.gz'
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            if (receipt.get('identity') != identity or receipt.get('request_id') != rid
                    or not receipt.get('passed') or sha_file(event_path) != receipt.get('events_sha256')):
                raise ValueError('Equivalence request receipt changed')
        else:
            # Reserve a conservative per-request allowance before creating a
            # partial file, so interrupted writes also obey the global cap.
            v2_budget(16 << 20, limit_bytes=limit)
            folder.mkdir(parents=True, exist_ok=True)
            runtime = bank.for_request(request, capacity=64, audit=True)
            old_events = iter(prior._legacy_events(source, index, request))
            count = 0; max_score_error = {}; order_differences = 0; candidate_rows = 0
            tmp = folder / '.events.jsonl.gz.partial'
            with gzip.open(tmp, 'wt', encoding='utf-8') as stream, torch.inference_mode():
                for step in range(request['a'].shape[0]):
                    check_lease(lease); runtime.begin_token(step)
                    runtime.reveal('ffn', 0, request['ffn'][step, 0])
                    for layer in LAYERS:
                        check_lease(lease)
                        reference = next(old_events, None)
                        if reference is None or reference['decode_step'] != step or reference['target_layer'] != layer:
                            raise ValueError('Prior event identity or order differs')
                        if not reference['evaluable']:
                            raise ValueError('Unexpected invalid old event; diagnose rather than omitting')
                        runtime.reveal('a', layer-1, request['a'][step, layer-1])
                        z = request['router_residual'][step, layer-2]
                        first = runtime.first(layer, z)
                        runtime.reveal('ffn', layer-1, request['ffn'][step, layer-1])
                        corrected = runtime.correct(layer, z, request['ffn'][step, layer-1])
                        stages = {}; audits = {}
                        for stage, result in (('first', first), ('corrected', corrected)):
                            ref = reference['stages'][stage]['space']
                            differences, order_diff = _compare_stage(result, ref)
                            differences += _check_values(result, ref, records_by_id, request, step, layer, stage, gate)
                            order_differences += int(order_diff)
                            try:
                                audit = _event_audit(result, reference_bank, request, step, layer, stage, coordinate_index)
                            except (KeyError, ValueError) as error:
                                atomic_json(base / 'mismatch.json', {'passed': False, 'identity': identity,
                                    'request_id': rid, 'decode_step': step, 'target_layer': layer, 'stage': stage,
                                    'differences': ['candidate_pool_audit'], 'error': str(error),
                                    'recorded_at': now()})
                                raise
                            audits[stage] = audit; candidate_rows += audit['raw_count']
                            if audit['mask_difference_count']:
                                differences.append('valid_candidate_identity_mask')
                            for key, value in audit['score_abs_max'].items():
                                max_score_error[key] = max(max_score_error.get(key, 0), value)
                            base_state = z.to(gate.device)
                            if stage == 'corrected': base_state = base_state + request['ffn'][step, layer-1].to(gate.device)
                            baseline_ids = prior.old._native_ids(gate, layer, base_state, 'native', 6, 64)
                            if set(baseline_ids) != set(reference['stages'][stage]['baseline']['predicted_experts']):
                                differences.append('baseline_top6_set')
                            if differences:
                                atomic_json(base / 'mismatch.json', {'passed': False, 'identity': identity,
                                    'request_id': rid, 'decode_step': step, 'target_layer': layer, 'stage': stage,
                                    'differences': differences, 'reference': ref,
                                    'actual': {'candidate': result['candidate'], 'ids': result['ids'],
                                               'fallback_reason': result['fallback_reason'], 'score': result['score']},
                                    'candidate_audit': audit, 'recorded_at': now()})
                                raise ValueError('Equivalence mismatch; see mismatch.json')
                            stages[stage] = {
                                'baseline': {'predicted_experts': baseline_ids, 'fallback_reason': None},
                                'old_local': {'predicted_experts': ref['predicted_experts'],
                                    'fallback_reason': ref['fallback_reason'], 'raw_candidates': audit['raw_count'],
                                    'valid_candidates': audit['old_valid_count']},
                                'optimized': {'predicted_experts': result['ids'],
                                    'fallback_reason': result['fallback_reason'], 'candidate': result['candidate'],
                                    'score': result['score'], 'raw_candidates': result['raw_candidates'],
                                    'valid_candidates': result['valid_candidates']}}
                        event = {'request_id': rid, 'decode_step': step, 'target_layer': layer,
                                 'scope': reference['scope'], 'evaluable': True,
                                 'native_selected_experts': reference['native_selected_experts'],
                                 'candidate_audit': audits, 'stages': stages}
                        stream.write(json.dumps(event, separators=(',', ':'), allow_nan=False) + '\n'); count += 1
                    runtime.reveal('a', 26, request['a'][step, 26]); runtime.finish_token()
                if next(old_events, None) is not None: raise ValueError('Extra previous events')
            check_lease(lease); v2_budget(tmp.stat().st_size + (1 << 20), limit_bytes=limit)
            tmp.replace(event_path)
            receipt = {'passed': True, 'identity': identity, 'request_id': rid, 'events': count,
                       'events_sha256': sha_file(event_path), 'candidate_rows_audited': candidate_rows,
                       'max_score_abs_error': max_score_error, 'top6_order_differences': order_differences,
                       'completed_at': now()}
            atomic_json(receipt_path, receipt)
        inventory[name] = sha_file(receipt_path); total += receipt['events']
        print(json.dumps({'phase': 'equivalence', 'request_id': rid, 'events': receipt['events']}), flush=True)
    if len(inventory) != (1 if smoke else 50): raise ValueError('Unexpected completed request count')
    result = {'passed': True, 'identity': identity, 'binding': binding, 'requests': len(inventory),
              'events': total, 'request_receipts': inventory, 'index_build_seconds': build_seconds,
              'mode': 'smoke' if smoke else 'full',
              'shallow_middle_deep_and_early_late': bool(smoke),
              'stages': list(STAGES), 'layers': list(LAYERS),
              'semantics': 'New masks are stage-specific and filter nonfinite values before ranking; old masks require four keys and validate selected values afterward. Equality applies only to checked events.',
              'completed_at': now()}
    check_lease(lease); atomic_json(complete, result)
    return result


def accuracy(job):
    """Aggregate only complete, identity-checked equivalence request files."""
    output = Path(job['output_dir']).resolve(); source = Path(job['source_dir']).resolve()
    lease = job['lease_path']; limit = job.get('result_limit_bytes', LIMIT)
    check_lease(lease)
    equi_path = output / 'equivalence' / 'complete.json'
    equi = read_json(equi_path)
    if not equi.get('passed') or equi.get('requests') != 50:
        raise ValueError('All 50 requests must pass strict equivalence before accuracy')
    binding = equi['binding']
    for key, path in [('requests_sha256', source/'requests.jsonl'),
                      ('collection_complete_sha256', source/'collect/complete.json'),
                      ('calibration_sha256', source/'route_replay_audit.json'),
                      ('evaluation_complete_sha256', source/'evaluation/gsm8k/complete.json')]:
        if sha_file(path) != binding[key]: raise ValueError('Source receipt changed: ' + key)
    from . import local_cross_layer_index as implementation
    expected_identity = digest({'stage': 'local-three-key-equivalence-v1', 'binding': binding,
                                'index_sha256': sha_file(implementation.__file__),
                                'audit_sha256': sha_file(__file__)})
    if equi['identity'] != expected_identity:
        raise ValueError('Accuracy cannot reuse a different implementation identity')
    seed = int(job.get('seed', 17)); repetitions = 2000
    identity = digest({'stage': 'local-accuracy-v1', 'equivalence_sha256': sha_file(equi_path),
                       'seed': seed, 'repetitions': repetitions})
    base = output / 'accuracy'; base.mkdir(parents=True, exist_ok=True)
    complete = base / 'complete.json'
    if complete.is_file():
        result = read_json(complete)
        if result.get('identity') != identity or not result.get('passed'):
            raise ValueError('Accuracy identity changed')
        for name, expected in result['outputs'].items():
            if sha_file(base / name) != expected: raise ValueError('Accuracy output changed')
        return result
    rows, request_ids, event_count = [], [], 0
    for name, expected in sorted(equi['request_receipts'].items()):
        check_lease(lease)
        folder = output / 'equivalence' / 'requests' / name
        if sha_file(folder / 'complete.json') != expected: raise ValueError('Request receipt changed')
        receipt = read_json(folder / 'complete.json'); event_path = folder / 'events.jsonl.gz'
        if (not receipt.get('passed') or receipt.get('identity') != equi['identity']
                or sha_file(event_path) != receipt['events_sha256']):
            raise ValueError('Request event file changed')
        with gzip.open(event_path, 'rt', encoding='utf-8') as stream:
            events = [json.loads(line) for line in stream]
        if len(events) != receipt['events'] or any(e['request_id'] != receipt['request_id'] for e in events):
            raise ValueError('Request event count or identity mismatch')
        rows.extend(summarize(events, receipt['request_id']))
        request_ids.append(receipt['request_id']); event_count += len(events)
    if len(set(request_ids)) != 50 or event_count != equi['events']:
        raise ValueError('Accuracy input event inventory mismatch')
    layers, overall, paired = bootstrap(rows, request_ids, seed=seed, repetitions=repetitions)
    v2_budget(8 << 20, limit_bytes=limit)
    files = {'accuracy_by_request.csv': rows, 'accuracy_by_layer.csv': layers,
             'accuracy_overall.csv': overall, 'paired_comparisons.csv': paired}
    for name, contents in files.items():
        check_lease(lease); _write_csv(base/name, contents)
    result = {'passed': True, 'identity': identity, 'equivalence_sha256': sha_file(equi_path),
              'requests': len(request_ids), 'events': event_count, 'bootstrap_repetitions': repetitions,
              'seed': seed, 'outputs': {name: sha_file(base/name) for name in files},
              'completed_at': now()}
    check_lease(lease); atomic_json(complete, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True, help='Guarded workflow JSON job')
    args = parser.parse_args(argv)
    job = read_json(args.job)
    mode = job.get('mode')
    if mode not in ('equivalence_smoke', 'equivalence', 'accuracy'):
        raise ValueError('job.mode must be equivalence_smoke, equivalence, or accuracy')
    result = equivalence(job) if mode in ('equivalence_smoke', 'equivalence') else accuracy(job)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False))


if __name__ == '__main__':
    main()
