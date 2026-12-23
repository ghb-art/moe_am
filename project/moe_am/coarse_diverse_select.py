"""Select a diverse WildChat coarse-bank index without changing the old bank.

No model or CUDA is used.  Source values remain in their original trace files;
this module writes only a small JSON index, never another copy of the bank.
The caller is responsible for running it with the existing resource limits.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import heapq
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from .common import check_lease, now, read_json, sha_file
from .wildchat_bank import CATEGORIES, LAYERS, memory_snapshot, pool

SOURCE = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
CAPACITY = 2000
THRESHOLD = .9
# FP32 is only a screen. Every rejection has a FP64 witness and the complete
# selected set is independently checked in FP64 before any result is written.
SCREEN_MARGIN = 2e-4


def coordinate(row):
    return (str(row['request_id']), int(row['decode_step']))


def _check_inputs(keys, rows, old_rows, limit, threshold):
    a, m = keys['a'], keys['m']
    n = len(rows)
    if (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
            or not math.isfinite(threshold) or not -1.0 < threshold <= 1.0):
        raise ValueError('Invalid capacity or strict cosine threshold')
    if any(x.dtype != np.float32 or x.shape != (25, n, 64) for x in (a, m)):
        raise ValueError('Expected two FP32 key arrays of shape [25,N,64]')
    coords = [coordinate(r) for r in rows]
    if len(set(coords)) != n:
        raise ValueError('Candidate coordinates must be unique')
    if any(r['category'] not in CATEGORIES for r in rows):
        raise ValueError('Unexpected source category')
    if not old_rows or len({coordinate(r) for r in old_rows}) != len(old_rows):
        raise ValueError('Expected unique original bank records')
    ranks = [r['selection_rank'] for r in old_rows]
    if sorted(ranks) != list(range(len(old_rows))):
        raise ValueError('Original selection ranks are not a permutation')
    if not set(map(coordinate, old_rows)).issubset(set(coords)):
        raise ValueError('Original bank is not contained in this trace pool')
    by_coord = {coordinate(r): r for r in rows}
    for old in old_rows:
        candidate = by_coord[coordinate(old)]
        for name in ('category', 'document_group', 'trace_sha256', 'trace_path'):
            if old.get(name) != candidate.get(name):
                raise ValueError(f'Original bank {name} differs from candidate source')
    return a, m, coords


def key_norms(keys, guard=lambda: None):
    """Compute FP64 norms without copying the full FP32 candidate pool."""
    n = keys['a'].shape[1]
    norms = np.empty((2, 25, n), dtype=np.float64)
    for branch, name in enumerate(('a', 'm')):
        for layer in range(25):
            guard()
            for start in range(0, n, 4096):
                stop = min(start + 4096, n)
                x = np.asarray(keys[name][layer, start:stop], dtype=np.float64)
                val = np.sqrt(np.einsum('ij,ij->i', x, x, optimize=False))
                if (not np.isfinite(val).all() or (val <= 0).any()
                        or (np.abs(val - 1) > 1e-4).any()):
                    raise ValueError('Stored key is nonfinite, zero or not L2-normalized')
                norms[branch, layer, start:stop] = val
    return norms


def exact_scores(keys, norms, candidate, selected):
    """FP64 mean of the 50 actual per-layer, per-branch cosines."""
    selected = np.asarray(selected, dtype=np.int64)
    score = np.zeros(len(selected), dtype=np.float64)
    for branch, name in enumerate(('a', 'm')):
        for layer in range(25):
            q = np.asarray(keys[name][layer, candidate], dtype=np.float64)
            x = np.asarray(keys[name][layer, selected], dtype=np.float64)
            score += (np.einsum('ij,j->i', x, q, optimize=False)
                      / (norms[branch, layer, selected] * norms[branch, layer, candidate]))
    score *= 1.0 / 50.0
    if not np.isfinite(score).all():
        raise ValueError('Nonfinite pairwise cosine')
    return score


def _balanced_candidates(rows, excluded, seed_counts):
    """Yield coordinates with category and then request least-selected first.

    This generator receives whether the previously yielded candidate was
    accepted through ``send``. Ties use category, request ID and decode step.
    It dynamically accounts for representatives retained from the old bank.
    """
    queues = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        if i not in excluded:
            queues[row['category']][row['request_id']].append(i)
    heaps = {}
    category_count, request_count = map(Counter, seed_counts)
    for category in sorted(queues):
        heap = []
        for rid, indices in queues[category].items():
            indices.sort(key=lambda i: coordinate(rows[i]))
            queue = deque(indices)
            heap.append((request_count[(category, rid)], rid, queue))
        heapq.heapify(heap)
        heaps[category] = heap
    while heaps:
        category = min(heaps, key=lambda c: (category_count[c], c))
        count, rid, queue = heapq.heappop(heaps[category])
        index = queue.popleft()
        accepted = yield index
        if accepted:
            count += 1
            category_count[category] += 1
        if queue:
            heapq.heappush(heaps[category], (count, rid, queue))
        if not heaps[category]:
            del heaps[category]


def _audit_nearest(keys, norms, selected, coords, threshold, guard, block=128):
    """Complete FP64 pairwise check with small tiles and canonical tie order."""
    n = len(selected)
    if n < 2:
        return [None] * n
    canonical = sorted(range(n), key=lambda i: coords[selected[i]])
    ordered = np.asarray([selected[i] for i in canonical], dtype=np.int64)
    # 2 x 25 x N x 64 doubles. This is bounded by ~51.2 MB at N=2000.
    materialized = []
    for branch, name in enumerate(('a', 'm')):
        x = np.empty((25, n, 64), dtype=np.float64)
        for layer in range(25):
            guard()
            x[layer] = (np.asarray(keys[name][layer, ordered], dtype=np.float64)
                        / norms[branch, layer, ordered, None])
        materialized.append(x)
    nearest = [None] * n
    for start in range(0, n, block):
        guard()
        stop = min(n, start + block)
        scores = np.zeros((stop-start, n), dtype=np.float64)
        for x in materialized:
            for layer in range(25):
                scores += x[layer, start:stop] @ x[layer].T
        scores *= 1.0 / 50.0
        scores[np.arange(stop-start), np.arange(start, stop)] = -np.inf
        argmax = np.argmax(scores, axis=1)  # canonical order resolves exact ties
        for j, peer in enumerate(argmax):
            sim = float(scores[j, peer])
            if not math.isfinite(sim) or sim >= threshold:
                raise RuntimeError('Final FP64 check found a pair at or above threshold')
            target_rank = canonical[start+j]
            peer_rank = canonical[int(peer)]
            nearest[target_rank] = {'selection_rank': peer_rank,
                'request_id': coords[selected[peer_rank]][0],
                'decode_step': coords[selected[peer_rank]][1], 'mean_cosine_fp64': sim}
    return nearest


def select(keys, rows, old_rows, *, limit=CAPACITY, threshold=THRESHOLD,
           guard=lambda: None):
    """Return auditable selections; no values, files, model, or GPU are touched."""
    a, m, coords = _check_inputs(keys, rows, old_rows, limit, threshold)
    norms = key_norms(keys, guard)
    by_coord = {c: i for i, c in enumerate(coords)}
    old_by_index = {by_coord[coordinate(r)]: (i, r['selection_rank'])
                    for i, r in enumerate(old_rows)}
    old_order = sorted(old_by_index, key=lambda i: old_by_index[i][1])
    # Reused only within this call; these are the selected FP32 screen keys,
    # not another materialization of the full original candidate pool.
    screen = [np.empty((min(limit, len(rows)), 25*64), np.float32) for _ in range(2)]
    selected = []
    removed_old = []
    category_counts, request_counts = Counter(), Counter()
    attempts = Counter()

    def consider(index, source):
        guard()
        count = len(selected)
        vectors = []
        for branch, data in enumerate((a, m)):
            vectors.append(np.asarray(data[:, index, :] / norms[branch, :, index, None],
                                      dtype=np.float32).reshape(-1))
        if count:
            quick = (screen[0][:count] @ vectors[0] + screen[1][:count] @ vectors[1]) / np.float32(50)
            if not np.isfinite(quick).all():
                raise ValueError('Nonfinite FP32 screening score')
            # Only exact witnesses can reject a row. All near-boundary rows
            # are checked; a missed FP32 conflict is caught by the full audit.
            maybe = np.flatnonzero(quick >= threshold-SCREEN_MARGIN)
            if len(maybe):
                exact = exact_scores(keys, norms, index, [selected[i] for i in maybe])
                conflicts = np.flatnonzero(exact >= threshold)
                if len(conflicts):
                    # Highest exact score, then canonical coordinate.
                    pos = min(conflicts, key=lambda j: (-exact[j], coords[selected[int(maybe[j])]]))
                    peer = selected[int(maybe[pos])]
                    attempts[source + '_rejected'] += 1
                    return False, {'request_id': coords[peer][0], 'decode_step': coords[peer][1],
                                   'mean_cosine_fp64': float(exact[pos])}
        for branch in range(2):
            screen[branch][count] = vectors[branch]
        selected.append(index)
        row = rows[index]
        category_counts[row['category']] += 1
        request_counts[(row['category'], row['request_id'])] += 1
        attempts[source + '_accepted'] += 1
        return True, None

    for index in old_order:
        if len(selected) >= limit:
            break
        ok, witness = consider(index, 'old')
        if not ok:
            removed_old.append({'coordinate': list(coords[index]),
                'old_bank_row': old_by_index[index][0], 'old_selection_rank': old_by_index[index][1],
                'conflict_witness': witness})
    stream = _balanced_candidates(rows, set(old_order), (category_counts, request_counts))
    try:
        index = next(stream)
        while len(selected) < limit:
            ok, _ = consider(index, 'new')
            index = stream.send(ok)
    except StopIteration:
        pass
    nearest = _audit_nearest(keys, norms, selected, coords, threshold, guard)
    result = []
    for rank, index in enumerate(selected):
        row = dict(rows[index])
        original = old_by_index.get(index)
        row.update(selection_rank=rank, source_pool_row=index,
                   old_bank_row=None if original is None else original[0],
                   old_selection_rank=None if original is None else original[1],
                   nearest=nearest[rank])
        result.append(row)
    similarities = [x['mean_cosine_fp64'] for x in nearest if x is not None]
    return {'schema': 'wildchat-diverse-coordinates-v1', 'passed': True,
            'threshold_strict': threshold, 'capacity_requested': limit,
            'selected_count': len(result), 'candidate_count': len(rows),
            'capacity_reached': len(result) == limit,
            'ordering': 'old selection_rank; then least-selected category, least-selected request, canonical coordinate',
            'score': 'FP64 mean over 25 layers and two per-layer normalized key cosines',
            'screen_margin': SCREEN_MARGIN, 'counts': dict(attempts),
            'selected_by_category': dict(category_counts),
            'selected_request_count': len({r['request_id'] for r in result}),
            'nearest_max': max(similarities) if similarities else None,
            'removed_original_conflicts': removed_old, 'representatives': result}


def run(output, *, source=SOURCE, lease=None, limit=CAPACITY, threshold=THRESHOLD):
    """Build a small coordinate index from the sealed 800-request collection."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError('Output must not be placed inside the original result')
    if output.exists():
        raise FileExistsError(str(output))
    guard = lambda: check_lease(lease)
    guard()
    manifest_path = source / 'collection/build/trace_manifest_0800.json'
    coords_path = source / 'bank_1024/coordinates.json'
    bank_manifest_path = source / 'bank_1024/manifest.json'
    manifest = read_json(manifest_path)
    bank_manifest = read_json(bank_manifest_path)
    if (not manifest.get('passed') or manifest.get('model_revision') != REVISION
            or manifest.get('request_count') != 800 or len(manifest['traces']) != 800
            or not bank_manifest.get('passed') or bank_manifest.get('model_revision') != REVISION
            or bank_manifest.get('records') != 1024):
        raise ValueError('Unrecognized source manifest, model revision or old bank')
    expected_sha = bank_manifest['files']['coordinates.json']['sha256']
    if sha_file(coords_path) != expected_sha:
        raise ValueError('Original bank coordinate SHA mismatch')
    old = read_json(coords_path)
    started = time.perf_counter()
    keys, rows, source_counts = pool(manifest['traces'], guard=guard)
    result = select(keys, rows, old, limit=limit, threshold=threshold, guard=guard)
    result.update(at=now(), model_revision=REVISION, source_manifest=str(manifest_path),
                  source_manifest_sha256=sha_file(manifest_path),
                  source_bank_manifest_sha256=sha_file(bank_manifest_path),
                  source_coordinates_sha256=expected_sha,
                  code_sha256=sha_file(__file__), source_counts=source_counts,
                  source_key_bytes=int(keys['a'].nbytes + keys['m'].nbytes),
                  elapsed_seconds=time.perf_counter()-started, memory=memory_snapshot(),
                  cpu_only=True, old_bank_modified=False)
    guard()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting an existing experiment output.
    fd, temporary = tempfile.mkstemp(prefix='.' + output.name + '.', suffix='.partial',
                                     dir=output.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(result, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        # Atomic publication without replacing an existing result, even if
        # another worker creates the output after the preliminary check.
        os.link(temporary, output)
    finally:
        os.unlink(temporary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--lease', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=CAPACITY)
    parser.add_argument('--threshold', type=float, default=THRESHOLD)
    args = parser.parse_args()
    result = run(args.output, source=args.source, lease=args.lease,
                 limit=args.limit, threshold=args.threshold)
    print(json.dumps({'passed': result['passed'], 'selected_count': result['selected_count'],
                      'capacity_reached': result['capacity_reached'],
                      'nearest_max': result['nearest_max']}))


if __name__ == '__main__':
    main()
