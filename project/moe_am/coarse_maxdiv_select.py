"""CPU farthest-first selection of real joint attention/MoE history records.

The objective is to lower the largest similarity between distinct selected
records.  This is a deterministic greedy heuristic, not a global optimum or a
coverage/accuracy guarantee.  Existing sources and banks are read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from .common import check_lease, digest, now, read_json, sha_file
from .coarse_diverse_select import _audit_nearest, coordinate, exact_scores, key_norms
from .wildchat_bank import CATEGORIES, memory_snapshot, pool

SOURCE = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
CHECKPOINT_SCHEMA = 'wildchat-maxdiv-checkpoint-v1'
SCHEMA = 'wildchat-maxdiv-selection-v1'
CAPACITY = 2000
THRESHOLD = .9
SCREEN_MARGIN = .0002


def _feature_matrix(keys, norms, guard):
    """Build a contiguous normalized embedding whose dot is joint cosine."""
    n = keys['a'].shape[1]
    result = np.empty((n, 25 * 64 * 2), dtype=np.float32)
    scale = np.float64(1.0 / np.sqrt(50.0))
    for b, name in enumerate(('a', 'm')):
        for layer in range(25):
            guard()
            for start in range(0, n, 4096):
                stop = min(start + 4096, n)
                # Divide in FP64 before casting; temporary storage is bounded.
                values = np.asarray(keys[name][layer, start:stop], dtype=np.float64)
                values *= (scale / norms[b, layer, start:stop])[:, None]
                result[start:stop, (b * 25 + layer) * 64:(b * 25 + layer + 1) * 64] = values
    return result


def _array_digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def _write_checkpoint(path, *, binding, selected, best, rejected, first, seen, guard):
    guard()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = np.asarray(selected, dtype=np.int64)
    rejected = np.asarray(rejected, dtype=np.int64)
    meta = {'schema': CHECKPOINT_SCHEMA, 'binding': binding, 'first': int(first),
            'seen': int(seen), 'selected_sha256': _array_digest(selected),
            'best_sha256': _array_digest(best), 'rejected_sha256': _array_digest(rejected)}
    handle = tempfile.NamedTemporaryFile(prefix='.maxdiv-', suffix='.npz', dir=path.parent, delete=False)
    name = Path(handle.name)
    try:
        with handle:
            np.savez(handle, selected=selected, best=best, rejected=rejected,
                     metadata=np.asarray(json.dumps(meta, sort_keys=True)))
            handle.flush()
            os.fsync(handle.fileno())
        guard()
        os.replace(name, path)
    finally:
        if name.exists():
            name.unlink()


def _read_checkpoint(path, *, binding, count, capacity):
    with np.load(path, allow_pickle=False) as saved:
        selected = np.array(saved['selected'], copy=True)
        best = np.array(saved['best'], copy=True)
        rejected = np.array(saved['rejected'], copy=True)
        meta = json.loads(str(saved['metadata'].item()))
    if (meta.get('schema') != CHECKPOINT_SCHEMA or meta.get('binding') != binding
            or selected.dtype != np.int64 or best.dtype != np.float32
            or rejected.dtype != np.int64 or best.shape != (count,)
            or selected.ndim != 1 or rejected.ndim != 1
            or len(selected) > capacity or len(set(map(int, selected))) != len(selected)
            or len(set(map(int, rejected))) != len(rejected)
            or set(map(int, selected)) & set(map(int, rejected))
            or any(i < 0 or i >= count for i in (*selected, *rejected))
            or np.isnan(best).any()
            or not np.isposinf(best[selected]).all()
            or not np.isposinf(best[rejected]).all()):
        raise ValueError('Checkpoint state or immutable run identity differs')
    for name, value in (('selected', selected), ('best', best), ('rejected', rejected)):
        if _array_digest(value) != meta[name + '_sha256']:
            raise ValueError('Checkpoint checksum differs: ' + name)
    return selected.tolist(), best, rejected.tolist(), int(meta['first']), int(meta['seen'])


def _all_pair_mean(keys, norms, selected, guard):
    """FP64 all-unordered-pair mean, using the sum-of-vectors identity."""
    n = len(selected)
    if n < 2:
        return None
    indices = np.asarray(selected, dtype=np.int64)
    total = 0.0
    for branch, name in enumerate(('a', 'm')):
        for layer in range(25):
            guard()
            x = np.asarray(keys[name][layer, indices], dtype=np.float64)
            x /= norms[branch, layer, indices, None]
            summed = x.sum(axis=0, dtype=np.float64)
            total += float(np.dot(summed, summed) - np.einsum('ij,ij->', x, x, optimize=False))
    return total / (n * (n - 1) * 50.0)


def select(keys, rows, *, capacity=CAPACITY, threshold=THRESHOLD,
           guard=lambda: None, checkpoint_path=None, binding=None,
           checkpoint_every=25, stop_after=None, seed_strategy='centroid', prepared=None):
    """Select farthest-first; check selected neighbors exactly in FP64.

    ``stop_after`` is only for explicit resumability contract tests.  Rejected
    threshold candidates are not used to silently claim global infeasibility.
    """
    n = len(rows)
    if (not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1
            or not np.isfinite(threshold) or not -1 < threshold <= 1
            or not isinstance(checkpoint_every, int) or checkpoint_every < 1):
        raise ValueError('Invalid selection capacity, threshold or checkpoint interval')
    if n < 1 or any(np.asarray(keys[x]).dtype != np.float32
                    or np.asarray(keys[x]).shape != (25, n, 64) for x in ('a', 'm')):
        raise ValueError('Expected complete FP32 dual keys of shape [25,N,64]')
    coordinates = [coordinate(row) for row in rows]
    if (len(set(coordinates)) != n or any(row.get('category') not in CATEGORIES
                                          or not row.get('document_group') for row in rows)):
        raise ValueError('Candidate coordinates and category/group metadata must be valid')
    if checkpoint_path is not None and not binding:
        raise ValueError('Resumable selection requires an immutable binding')
    if seed_strategy not in ('centroid', 'canonical', 'opposite_centroid'):
        raise ValueError('Unknown deterministic initial point')
    if prepared is None:
        norms = key_norms(keys, guard)
        features = _feature_matrix(keys, norms, guard)
    else:
        norms, features = prepared
        if norms.shape != (2, 25, n) or features.shape != (n, 3200):
            raise ValueError('Prepared key geometry differs')
    # Canonical coordinates define the only tie-breaking order.
    order = np.asarray(sorted(range(n), key=lambda i: coordinates[i]), np.int64)
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        selected, best, rejected, first, seen = _read_checkpoint(
            checkpoint_path, binding=binding, count=n, capacity=capacity)
    else:
        guard()
        if seed_strategy == 'canonical':
            first = int(order[0])
        else:
            centre = features.mean(axis=0, dtype=np.float64).astype(np.float32)
            centre_score = features @ centre
            position = (np.argmax(centre_score[order]) if seed_strategy == 'centroid'
                        else np.argmin(centre_score[order]))
            first = int(order[int(position)])
        best = np.full(n, -np.inf, np.float32)
        selected, rejected, seen = [], [], 0
    started = time.monotonic()
    while len(selected) < min(capacity, n):
        guard()
        if not selected:
            candidate = first
        else:
            position = int(np.argmin(best[order]))
            candidate = int(order[position])
            nearest = float(best[candidate])
            if np.isposinf(nearest):
                break
            if nearest >= threshold - SCREEN_MARGIN:
                actual = exact_scores(keys, norms, candidate, selected)
                if actual.size and float(actual.max()) >= threshold:
                    rejected.append(candidate)
                    best[candidate] = np.inf
                    if checkpoint_path is not None and len(rejected) % checkpoint_every == 0:
                        _write_checkpoint(checkpoint_path, binding=binding, selected=selected,
                                          best=best, rejected=rejected, first=first, seen=seen, guard=guard)
                    continue
        selected.append(candidate)
        seen += 1
        scores = features @ features[candidate]
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite selection scores')
        np.maximum(best, scores, out=best)
        best[np.asarray(selected, dtype=np.int64)] = np.inf
        if rejected:
            best[np.asarray(rejected, dtype=np.int64)] = np.inf
        if checkpoint_path is not None and (len(selected) % checkpoint_every == 0
                                            or len(selected) == capacity
                                            or (stop_after and len(selected) >= stop_after)):
            _write_checkpoint(checkpoint_path, binding=binding, selected=selected,
                              best=best, rejected=rejected, first=first, seen=seen, guard=guard)
            print(json.dumps({'phase': 'farthest_first', 'selected': len(selected),
                              'target': capacity, 'seconds_this_attempt': time.monotonic()-started}),
                  flush=True)
        if stop_after is not None and len(selected) >= stop_after:
            return {'interrupted_for_test': True, 'selected_indices': selected}
    if checkpoint_path is not None:
        _write_checkpoint(checkpoint_path, binding=binding, selected=selected,
                          best=best, rejected=rejected, first=first, seen=seen, guard=guard)
    nearest = _audit_nearest(keys, norms, selected, coordinates, threshold, guard)
    all_pair_mean = _all_pair_mean(keys, norms, selected, guard)
    reps = []
    for rank, index in enumerate(selected):
        row = dict(rows[index])
        row.update(selection_rank=rank, source_pool_row=index, nearest=nearest[rank])
        reps.append(row)
    sims = [item['mean_cosine_fp64'] for item in nearest if item is not None]
    categories = Counter(row['category'] for row in reps)
    return {'schema': SCHEMA, 'passed': True, 'capacity_requested': capacity,
            'selected_count': len(reps), 'candidate_count': n,
            'capacity_reached': len(reps) == capacity, 'threshold_strict': threshold,
            'score': 'FP64 mean of 25 attention and 25 MoE normalized-key cosines',
            'method': 'deterministic farthest-first with FP32 selection and FP64 full-pair audit',
            'seed_strategy': seed_strategy,
            'global_optimum_proven': False,
            'candidate_exhaustion_note': ('A shorter output is the result of this greedy construction; '
                                          'it does not prove that no larger feasible set exists.'),
            'selected_by_category': dict(categories),
            'selected_request_count': len({row['request_id'] for row in reps}),
            'nearest_mean': float(np.mean(sims)) if sims else None,
            'nearest_p95': float(np.quantile(sims, .95)) if sims else None,
            'nearest_p99': float(np.quantile(sims, .99)) if sims else None,
            'nearest_max': max(sims) if sims else None,
            'all_pair_mean': all_pair_mean,
            'rejected_count': len(rejected), 'representatives': reps}


def run(output, checkpoint, *, lease, source=SOURCE, capacity=CAPACITY, threshold=THRESHOLD):
    output, checkpoint, source = Path(output).resolve(), Path(checkpoint).resolve(), Path(source).resolve()
    if output == source or source in output.parents or checkpoint == source or source in checkpoint.parents:
        raise ValueError('Outputs cannot be placed inside source')
    if output.exists():
        raise FileExistsError(str(output))
    if capacity != 2000 or threshold != .9:
        raise ValueError('Production scope is strictly 2000 and <0.9')
    guard = lambda: check_lease(lease)
    guard()
    manifest_path = source/'collection/build/trace_manifest_0800.json'
    old_coords_path = source/'bank_1024/coordinates.json'
    old_manifest_path = source/'bank_1024/manifest.json'
    manifest = read_json(manifest_path)
    old_manifest = read_json(old_manifest_path)
    if (not manifest.get('passed') or manifest.get('model_revision') != REVISION
            or manifest.get('request_count') != 800 or len(manifest['traces']) != 800
            or not old_manifest.get('passed') or old_manifest.get('model_revision') != REVISION
            or old_manifest.get('records') != 1024
            or sha_file(old_coords_path) != old_manifest['files']['coordinates.json']['sha256']):
        raise ValueError('Source pool or old-bank identity differs')
    identity = {'code_sha256': sha_file(__file__), 'pool_sha256': sha_file(manifest_path),
                'old_coords_sha256': sha_file(old_coords_path), 'revision': REVISION,
                'capacity': capacity, 'threshold': threshold, 'schema': SCHEMA,
                'numpy_version': np.__version__, 'blas_threads': os.environ.get('OPENBLAS_NUM_THREADS')}
    binding = digest(identity)
    started = time.monotonic()
    keys, rows, source_counts = pool(manifest['traces'], guard=guard)
    old_rows = read_json(old_coords_path)
    old_by_coordinate = {coordinate(row): i for i, row in enumerate(old_rows)}
    norms = key_norms(keys, guard)
    features = _feature_matrix(keys, norms, guard)
    prepared = norms, features
    results = []

    def publish(path, value):
        guard()
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='.maxdiv-output-',
                                             dir=path.parent, delete=False)
        temp = Path(handle.name)
        try:
            with handle:
                json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
                handle.write('\n')
                handle.flush()
                os.fsync(handle.fileno())
            guard()
            os.link(temp, path)  # Exclusive publication; never overwrite other results.
        finally:
            if temp.exists():
                temp.unlink()

    for strategy in ('centroid', 'canonical', 'opposite_centroid'):
        guard()
        trial_path = output.parent / ('trial_' + strategy + '.json')
        trial_binding = digest({'binding': binding, 'strategy': strategy})
        trial_checkpoint = checkpoint.with_name(checkpoint.stem + '_' + strategy + checkpoint.suffix)
        if trial_path.exists():
            trial = read_json(trial_path)
            if (not trial.get('passed') or trial.get('binding') != binding
                    or trial.get('seed_strategy') != strategy
                    or trial.get('trial_binding') != trial_binding):
                raise ValueError('Completed trial identity differs')
        else:
            trial_started = time.monotonic()
            trial = select(keys, rows, capacity=capacity, threshold=threshold, guard=guard,
                           checkpoint_path=trial_checkpoint, binding=trial_binding,
                           seed_strategy=strategy, prepared=prepared)
            for row in trial['representatives']:
                row['old_bank_row'] = old_by_coordinate.get(coordinate(row))
            trial.update(at=now(), model_revision=REVISION, source_manifest=str(manifest_path),
                         source_manifest_sha256=sha_file(manifest_path),
                         source_bank_manifest_sha256=sha_file(old_manifest_path),
                         source_coordinates_sha256=sha_file(old_coords_path), code_sha256=sha_file(__file__),
                         source_counts=source_counts, binding=binding, trial_binding=trial_binding,
                         identity=identity, source_key_bytes=int(keys['a'].nbytes + keys['m'].nbytes),
                         trial_elapsed_seconds=time.monotonic()-trial_started, memory=memory_snapshot(),
                         cpu_only=True, original_bank_modified=False)
            publish(trial_path, trial)
        results.append(trial)
        print(json.dumps({'phase': 'trial_complete', 'seed': strategy,
                          'selected': trial['selected_count'], 'nearest_mean': trial['nearest_mean'],
                          'nearest_max': trial['nearest_max']}), flush=True)

    def rank(trial):
        return (-trial['selected_count'],
                float('inf') if trial['nearest_max'] is None else trial['nearest_max'],
                float('inf') if trial['nearest_mean'] is None else trial['nearest_mean'],
                trial['seed_strategy'])
    winner = min(results, key=rank)
    result = dict(winner)
    result.update(selected_trial=winner['seed_strategy'],
                  trials=[{'seed_strategy': trial['seed_strategy'],
                           'selected_count': trial['selected_count'],
                           'nearest_mean': trial['nearest_mean'], 'nearest_p95': trial['nearest_p95'],
                           'nearest_p99': trial['nearest_p99'], 'nearest_max': trial['nearest_max'],
                           'all_pair_mean': trial['all_pair_mean'],
                           'trial_file': str(output.parent / ('trial_' + trial['seed_strategy'] + '.json')),
                           'trial_sha256': sha_file(output.parent / ('trial_' + trial['seed_strategy'] + '.json'))}
                          for trial in results],
                  selection_policy='maximize selected count, minimize maximum nearest similarity, then mean',
                  elapsed_seconds=time.monotonic()-started, memory=memory_snapshot())
    publish(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--lease', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.output, args.checkpoint, lease=args.lease)
    print(json.dumps({k: result[k] for k in ('passed', 'selected_count', 'nearest_mean', 'nearest_max')}))


if __name__ == '__main__':
    main()
