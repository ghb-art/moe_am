"""Independent CPU audit of the frequency-conditioned WildChat selection.

Consumes the immutable selection and the original trace pool, recomputes every
candidate's group support using FP64, and audits every admitted historical pair.
Does not import the selector or execute prediction, GPU work, or a model forward.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from .common import check_lease, now, read_json, sha_file
from . import coarse_frequency_pipeline as limits

REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
BUILD = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/collection/build/trace_manifest_0800.json')
VALIDATION = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/collection/validation/trace_manifest.json')
ROOT = Path('/opt/moe/data/results/deepseek_coarse_frequency_v1')


def _coord(row):
    return (str(row['request_id']), int(row['decode_step']))


def _features64(keys, indices):
    """Independent normalized concatenation; the dot is the 50-key mean."""
    indices = np.asarray(indices, dtype=np.int64)
    out = np.empty((len(indices), 3200), np.float64)
    factor = math.sqrt(50.0)
    for branch, name in enumerate(('a', 'm')):
        for layer in range(25):
            x = np.asarray(keys[name][layer, indices, :], dtype=np.float64)
            norm = np.sqrt(np.sum(x * x, axis=1, dtype=np.float64))
            if not np.isfinite(norm).all() or (norm <= 0).any():
                raise ValueError('Invalid source key in independent audit')
            out[:, (branch * 25 + layer) * 64:(branch * 25 + layer + 1) * 64] = x / (norm[:, None] * factor)
    return out


def _scalar_score(keys, i, j):
    """Boundary comparison with a separate sequential FP64 calculation."""
    total = 0.0
    for name in ('a', 'm'):
        for layer in range(25):
            x = np.asarray(keys[name][layer, i], dtype=np.float64)
            y = np.asarray(keys[name][layer, j], dtype=np.float64)
            total += float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
    return total / 50.0


def audit(selection, keys, rows, *, manifest_sha256, validation_groups=(), guard=lambda: None, block=128):
    if type(block) is not int or block < 1:
        raise ValueError('Invalid block')
    if (selection.get('passed') is not True or selection.get('model_revision') != REVISION
            or selection.get('source_manifest_sha256') != manifest_sha256):
        raise ValueError('Selection identity mismatch')
    n = len(rows)
    if not n or any(np.asarray(keys[b]).shape != (25, n, 64) or
                    np.asarray(keys[b]).dtype != np.float32 for b in ('a', 'm')):
        raise ValueError('Source key shape mismatch')
    coords = [_coord(r) for r in rows]
    if len(set(coords)) != n:
        raise ValueError('Duplicate source coordinate')
    if set(map(str, validation_groups)) & {str(r['document_group']) for r in rows}:
        raise ValueError('Validation group in construction source')
    all_audit = selection['candidate_audit']
    if len(all_audit) != n or selection['candidate_count'] != n:
        raise ValueError('Candidate count mismatch')
    source_fields = ('request_id', 'decode_step', 'category', 'document_group')
    for row, record in zip(rows, all_audit):
        if any(row[x] != record[x] for x in source_fields):
            raise ValueError('Candidate source order or metadata mismatch')
    groups = {}
    for i in sorted(range(n), key=lambda j: coords[j]):
        group = str(rows[i]['document_group'])
        cat = str(rows[i]['category'])
        if group in groups and groups[group][0] != cat:
            raise ValueError('Document group spans categories')
        groups.setdefault(group, (cat, i))
    by_cat = defaultdict(list)
    for group, (cat, i) in sorted(groups.items()):
        by_cat[cat].append((group, i))
    anchor_ref = [{'document_group': group, 'row': i, 'coordinate': list(coords[i]),
                   'category': cat} for group, (cat, i) in sorted(groups.items())]
    if selection.get('anchors') != anchor_ref:
        raise ValueError('Anchor metadata differs')
    affinity = float(selection['frequency_affinity'])
    if not math.isfinite(affinity) or not -1 <= affinity <= 1:
        raise ValueError('Invalid affinity')
    freq = np.full(n, np.nan, np.float64)
    checked_support = boundary_support = 0
    for cat in sorted(by_cat):
        anchors = by_cat[cat]
        anchor_ids = [i for _, i in anchors]
        anchor_features = _features64(keys, anchor_ids)
        lookup = {group: idx for idx, (group, _) in enumerate(anchors)}
        candidates = [i for i, row in enumerate(rows) if row['category'] == cat]
        for start in range(0, len(candidates), block):
            guard()
            batch = candidates[start:start + block]
            scores = _features64(keys, batch) @ anchor_features.T
            for ix, i in enumerate(batch):
                scores[ix, lookup[str(rows[i]['document_group'])]] = -np.inf
                close = np.flatnonzero(np.abs(scores[ix] - affinity) < 1e-10)
                for j in close:
                    scores[ix, j] = _scalar_score(keys, i, anchor_ids[j])
                boundary_support += len(close)
                support = int(np.count_nonzero(scores[ix] >= affinity))
                denominator = len(anchors) - 1
                record = all_audit[i]
                if record['support'] != support or record['denominator'] != denominator:
                    raise ValueError('Frequency support mismatch at ' + repr(coords[i]))
                if denominator:
                    freq[i] = support / denominator
                    tau = max(float(np.nextafter(np.float64(.2), np.float64(1.))), .2 + .7 * freq[i])
                    if (not math.isclose(record['frequency'], freq[i], rel_tol=0., abs_tol=1e-15)
                            or not math.isclose(record['similarity_threshold'], tau, rel_tol=0., abs_tol=1e-15)
                            or not .2 < record['similarity_threshold'] <= .9):
                        raise ValueError('Threshold or frequency mismatch at ' + repr(coords[i]))
                elif record['frequency'] is not None or record['similarity_threshold'] is not None:
                    raise ValueError('Unknown support must remain unknown')
                checked_support += 1
    categories = sorted(by_cat)
    buckets = {cat: sorted((i for i, r in enumerate(rows) if r['category'] == cat and np.isfinite(freq[i])),
                            key=lambda i: (-freq[i], coords[i])) for cat in categories}
    order = []
    for rank in range(max(map(len, buckets.values()), default=0)):
        order.extend(buckets[cat][rank] for cat in categories if rank < len(buckets[cat]))
    processed = int(selection['processed_count'])
    if not 0 <= processed <= len(order):
        raise ValueError('Processed count exceeds eligible pool')
    selected = [i for i in order[:processed] if all_audit[i]['status'] == 'selected']
    rejected = [i for i in order[:processed] if all_audit[i]['status'] == 'rejected']
    if len(selected) + len(rejected) != processed:
        raise ValueError('Processed state mismatch')
    for i in order[processed:]:
        if all_audit[i]['status'] != 'not_processed_capacity':
            raise ValueError('Unprocessed state mismatch')
    for i in np.flatnonzero(~np.isfinite(freq)):
        if all_audit[int(i)]['status'] != 'frequency_unknown':
            raise ValueError('Unknown frequency state mismatch')
    capacity = int(selection['capacity'])
    if (not 1 <= capacity <= 2500 or len(selected) > capacity
            or selection['selected_count'] != len(selected)
            or selection['rejected_count'] != len(rejected)
            or selection['excluded_frequency_unknown'] != int(np.isnan(freq).sum())):
        raise ValueError('Capacity or counts mismatch')
    expected_truncated = processed < len(order) and len(selected) == capacity
    if selection['capacity_truncated'] != expected_truncated or (processed < len(order) and not expected_truncated):
        raise ValueError('Capacity stop reason mismatch')
    category_candidates = dict(Counter(str(row['category']) for row in rows))
    category_selected = dict(Counter(str(rows[i]['category']) for i in selected))
    category_rejected = dict(Counter(str(rows[i]['category']) for i in rejected))
    category_unknown = dict(Counter(str(rows[int(i)]['category']) for i in np.flatnonzero(~np.isfinite(freq))))
    if (selection['candidate_by_category'] != category_candidates or
            selection['selected_by_category'] != category_selected or
            selection['rejected_by_category'] != category_rejected or
            selection['unknown_by_category'] != category_unknown):
        raise ValueError('Per-category count mismatch')
    representatives = selection['representatives']
    if len(representatives) != len(selected):
        raise ValueError('Representative count mismatch')
    for rank, (i, rec) in enumerate(zip(selected, representatives)):
        if (rec['selection_rank'] != rank or rec['source_pool_row'] != i or
                any(rec.get(f) != rows[i].get(f) for f in
                    (*source_fields, 'trace_path', 'trace_sha256', 'source_metadata_path')) or
                rec['frequency_support'] != all_audit[i]['support'] or
                rec['frequency_denominator'] != all_audit[i]['denominator'] or
                rec['frequency'] != all_audit[i]['frequency'] or
                rec['similarity_threshold'] != all_audit[i]['similarity_threshold']):
            raise ValueError('Representative provenance mismatch at rank ' + str(rank))
    selected_features = _features64(keys, selected)
    max_violation = 0.0
    max_abs_nearest_error = 0.0
    boundary_pairs = pair_count = 0
    for rank in range(len(selected)):
        guard()
        rec, i = representatives[rank], selected[rank]
        if not rank:
            if rec['nearest_when_selected'] is not None:
                raise ValueError('First record has spurious nearest')
            continue
        scores = selected_features[:rank] @ selected_features[rank]
        tau = float(rec['similarity_threshold'])
        for j in np.flatnonzero(np.abs(scores - tau) < 1e-10):
            scores[j] = _scalar_score(keys, i, selected[int(j)])
            boundary_pairs += 1
        nearest = float(np.max(scores))
        pair_count += rank
        violation = nearest - tau
        max_violation = max(max_violation, violation)
        if violation > 1e-12:
            raise ValueError('Admission threshold violated at rank ' + str(rank))
        error = abs(nearest - float(rec['nearest_when_selected']))
        max_abs_nearest_error = max(max_abs_nearest_error, error)
        if error > 1e-10:
            raise ValueError('Admission nearest score differs at rank ' + str(rank))
    return {'passed': True, 'schema': 'independent-frequency-bank-audit-v1',
            'model_revision': REVISION, 'source_manifest_sha256': manifest_sha256,
            'frequency_candidates_checked': checked_support, 'frequency_boundary_pairs': boundary_support,
            'selected_count': len(selected), 'admission_pairs_checked': pair_count,
            'admission_boundary_pairs': boundary_pairs, 'max_threshold_violation': max_violation,
            'max_absolute_nearest_difference': max_abs_nearest_error,
            'candidate_by_category': category_candidates, 'selected_by_category': category_selected,
            'rejected_by_category': category_rejected, 'unknown_by_category': category_unknown,
            'capacity': capacity, 'independent_fp64': True,
            'rejected_pair_decisions_checked': False,
            'frequency_is_production_probability': False, 'model_forward': False, 'prediction_accuracy': False}


def run(selection_path, output_path, lease):
    selection_path, output_path = Path(selection_path).resolve(), Path(output_path).resolve()
    if selection_path != ROOT / 'selection.json' or output_path != ROOT / 'independent' / 'selection_audit.json':
        raise ValueError('Invalid input/output path')
    if output_path.exists():
        raise FileExistsError('Independent audit already exists')
    guard = lambda: check_lease(lease)
    guard()
    limits.budget(2 << 20)
    selection_hash, build_hash, validation_hash = sha_file(selection_path), sha_file(BUILD), sha_file(VALIDATION)
    selection, build, validation = read_json(selection_path), read_json(BUILD), read_json(VALIDATION)
    if (build.get('kind') != 'build' or build.get('model_revision') != REVISION or not build.get('passed')
            or build.get('request_count') != 800 or len(build['traces']) != 800
            or validation.get('kind') != 'validation' or validation.get('model_revision') != REVISION
            or not validation.get('passed') or validation.get('request_count') != 80
            or len(validation['traces']) != 80):
        raise ValueError('Sealed source manifests invalid')
    build_ids = {str(x['id']) for x in build['traces']}
    valid_ids = {str(x['id']) for x in validation['traces']}
    if len(build_ids) != 800 or len(valid_ids) != 80 or build_ids & valid_ids:
        raise ValueError('Source request identities overlap')
    from .wildchat_bank import pool, memory_snapshot
    started = time.monotonic()
    keys, rows, source_counts = pool(build['traces'], guard=guard)
    result = audit(selection, keys, rows, manifest_sha256=build_hash,
                   validation_groups=[r['document_group'] for r in validation['traces']], guard=guard)
    if (sha_file(selection_path) != selection_hash or sha_file(BUILD) != build_hash
            or sha_file(VALIDATION) != validation_hash):
        raise ValueError('Sources changed during audit')
    result.update(selection_sha256=selection_hash, validation_manifest_sha256=validation_hash,
                  source_counts=source_counts, elapsed_seconds=time.monotonic()-started,
                  memory=memory_snapshot(), audit_source_sha256=sha_file(Path(__file__)), at=now())
    guard()
    limits.budget(2 << 20)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=output_path.parent,
                                     prefix='.audit-', delete=False) as stream:
        name = Path(stream.name)
        try:
            json.dump(result, stream, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        except Exception:
            name.unlink(missing_ok=True)
            raise
    try:
        guard()
        os.link(name, output_path)
    finally:
        name.unlink(missing_ok=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--lease', required=True)
    args = p.parse_args()
    print(json.dumps(run(args.selection, args.output, args.lease)))


if __name__ == '__main__':
    main()
