"""Continue the sealed 2000-token farthest-first bank until joint cosine 0.5.

The candidate pool and the original selected coordinates remain read-only;
only a compact checkpoint and a results JSON are written.  The FP32 path and
canonical coordinate tie-break are identical to the existing selector.  Near
the boundary, actual per-layer, per-branch normalized cosines are checked in
FP64.  This is a single greedy continuation, not a global packing optimum.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from .common import check_lease, digest, now, read_json, sha_file
from .coarse_diverse_select import coordinate, exact_scores, key_norms
from .coarse_maxdiv_select import _array_digest, _feature_matrix, _read_checkpoint
from .wildchat_bank import memory_snapshot, pool

ROOT = Path('/opt/moe/data/results/deepseek_coarse_threshold_05_v1')
PRIOR = Path('/opt/moe/data/results/deepseek_coarse_maxdiv_2000_v1')
SOURCE = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
THRESHOLD = 0.5
# A conservative FP32 dot-product error screen for 3200 unit-norm entries.
# Gamma(3200) at unit roundoff 2**-24 is < 0.000191, plus input rounding.
SCREEN_MARGIN = 0.0003
SCHEMA = 'wildchat-continued-greedy-05-v1'


def _save(path, *, binding, added, added_scores, rejected, best, guard):
    guard()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    added = np.asarray(added, dtype=np.int64)
    added_scores = np.asarray(added_scores, dtype=np.float32)
    rejected = np.asarray(rejected, dtype=np.int64)
    meta = {'schema': SCHEMA, 'binding': binding, 'added_sha256': _array_digest(added),
            'added_scores_sha256': _array_digest(added_scores),
            'rejected_sha256': _array_digest(rejected), 'best_sha256': _array_digest(best)}
    with tempfile.NamedTemporaryFile(prefix='.threshold-', suffix='.npz', dir=path.parent,
                                     delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.savez(stream, added=added, added_scores=added_scores, rejected=rejected, best=best,
                     metadata=np.asarray(json.dumps(meta, sort_keys=True)))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        guard()
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _load(path, *, binding, count, initial):
    with np.load(path, allow_pickle=False) as raw:
        added = np.array(raw['added'], copy=True)
        added_scores = np.array(raw['added_scores'], copy=True)
        rejected = np.array(raw['rejected'], copy=True)
        best = np.array(raw['best'], copy=True)
        meta = json.loads(str(raw['metadata'].item()))
    if (meta.get('schema') != SCHEMA or meta.get('binding') != binding
            or added.dtype != np.int64 or rejected.dtype != np.int64 or added_scores.dtype != np.float32
            or best.dtype != np.float32 or best.shape != (count,)
            or added.ndim != 1 or rejected.ndim != 1 or added_scores.shape != added.shape
            or np.isnan(best).any() or not np.isfinite(added_scores).all()
            or len(set(map(int, added))) != len(added)
            or len(set(map(int, rejected))) != len(rejected)):
        raise ValueError('Invalid continuation checkpoint')
    a, r, p = set(map(int, added)), set(map(int, rejected)), set(map(int, initial))
    if a & r or a & p or r & p or any(i < 0 or i >= count for i in a | r):
        raise ValueError('Continuation contains duplicate or out-of-range coordinates')
    if not np.isposinf(best[np.asarray([*initial, *added], dtype=np.int64)]).all():
        raise ValueError('Selected coordinates must be masked out')
    for name, value in (('added', added), ('added_scores', added_scores), ('rejected', rejected), ('best', best)):
        if _array_digest(value) != meta[name+'_sha256']:
            raise ValueError('Continuation checkpoint checksum mismatch: ' + name)
    return added.tolist(), added_scores.tolist(), rejected.tolist(), best


def continue_greedy(keys, rows, initial, initial_best, *, initial_max, threshold=THRESHOLD,
                    guard=lambda: None, checkpoint=None, binding=None,
                    checkpoint_every=25, stop_after=None, prepared=None):
    """Append until no continuation can pass the strict FP64 threshold.

    A candidate with FP32 max below threshold-margin passes the conservative
    rounding bound. Border candidates are compared to the entire selected set
    with FP64; rejected candidates remain rejected since adding points cannot
    decrease their maximum similarity. No full similarity matrix is retained.
    """
    n = len(rows)
    if any(np.asarray(keys[x]).dtype != np.float32 or
           np.asarray(keys[x]).shape != (25, n, 64) for x in ('a', 'm')):
        raise ValueError('Expected FP32 a/m keys [25,N,64]')
    coords = [coordinate(r) for r in rows]
    if len(set(coords)) != n or not np.isfinite(threshold) or not -1 < threshold <= 1:
        raise ValueError('Unique candidate coordinates and finite threshold required')
    initial = [int(i) for i in initial]
    if not initial or len(set(initial)) != len(initial) or any(i < 0 or i >= n for i in initial):
        raise ValueError('Invalid initial indices')
    if not np.isfinite(initial_max) or initial_max >= threshold:
        raise ValueError('Verified initial maximum must be below the threshold')
    initial_best = np.asarray(initial_best)
    if (initial_best.dtype != np.float32 or initial_best.shape != (n,)
            or np.isnan(initial_best).any() or not np.isposinf(initial_best[initial]).all()):
        raise ValueError('Invalid initial scores or selected mask')
    if checkpoint is not None and not binding:
        raise ValueError('Checkpoint requires an immutable binding')
    if prepared is None:
        norms = key_norms(keys, guard)
        features = _feature_matrix(keys, norms, guard)
    else:
        norms, features = prepared
        if norms.shape != (2, 25, n) or features.shape != (n, 3200):
            raise ValueError('Prepared feature geometry differs')
    if checkpoint is not None and Path(checkpoint).exists():
        added, added_scores, rejected, best = _load(checkpoint, binding=binding, count=n, initial=initial)
    else:
        added, added_scores, rejected, best = [], [], [], initial_best.copy()
    rejected_mask = np.zeros(n, dtype=np.bool_)
    rejected_mask[rejected] = True
    order = np.asarray(sorted(range(n), key=lambda i: coords[i]), dtype=np.int64)
    first_blocked = None
    candidates_examined = 0
    begin = time.monotonic()
    while True:
        guard()
        ordered_scores = best[order].copy()
        ordered_scores[rejected_mask[order]] = np.inf
        position = int(np.argmin(ordered_scores))
        if not np.isfinite(ordered_scores[position]):
            reason = 'all_candidates_exhausted'
            break
        idx = int(order[position])
        approximate = float(best[idx])
        if approximate >= threshold + SCREEN_MARGIN:
            reason = 'remaining_candidates_above_conservative_fp32_bound'
            break
        current = [*initial, *added]
        candidates_examined += 1
        if approximate >= threshold-SCREEN_MARGIN:
            exact = float(exact_scores(keys, norms, idx, current).max())
            if exact >= threshold:
                rejected.append(idx)
                rejected_mask[idx] = True
                if first_blocked is None:
                    first_blocked = {'request_id': coords[idx][0], 'decode_step': coords[idx][1],
                                     'max_similarity_fp64': exact,
                                     'after_added': len(added)}
                if checkpoint is not None and len(rejected) % checkpoint_every == 0:
                    _save(checkpoint, binding=binding, added=added, added_scores=added_scores,
                          rejected=rejected, best=best, guard=guard)
                continue
        added.append(idx)
        added_scores.append(approximate)
        scores = features @ features[idx]
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite candidate similarity')
        np.maximum(best, scores, out=best)
        best[np.asarray([*initial, *added], dtype=np.int64)] = np.inf
        if checkpoint is not None and (len(added) % checkpoint_every == 0
                                       or stop_after is not None and len(added) >= stop_after):
            _save(checkpoint, binding=binding, added=added, added_scores=added_scores,
                  rejected=rejected, best=best, guard=guard)
            print(json.dumps({'phase':'continue_farthest_first','added':len(added),
                              'current_candidates_rejected':len(rejected),
                              'seconds_this_attempt':time.monotonic()-begin}), flush=True)
        if stop_after is not None and len(added) >= stop_after:
            return {'interrupted_for_test':True, 'added_indices':added}
    if checkpoint is not None:
        _save(checkpoint, binding=binding, added=added, added_scores=added_scores,
              rejected=rejected, best=best, guard=guard)
    # A discarded candidate cannot improve a maximum: each FP32 screening
    # score differs from its true max by at most SCREEN_MARGIN. Once a true
    # maximum lower bound is known, only candidates whose screen+bound reaches
    # it can possibly contain the largest newly introduced pair. Check those
    # against the complete prefix in FP64, traversing the largest screen first.
    final_max = float(initial_max)
    final_max_witness = None
    candidate_order = sorted(range(len(added)), key=lambda i: -added_scores[i])
    checks = 0
    for pos in candidate_order:
        if float(added_scores[pos]) + SCREEN_MARGIN < final_max:
            break
        guard()
        current = [*initial, *added[:pos]]
        scores = exact_scores(keys, norms, added[pos], current)
        nearest_index = int(np.argmax(scores))
        value = float(scores[nearest_index])
        if value >= threshold:
            raise RuntimeError('An accepted record violates the strict FP64 threshold')
        checks += 1
        if value > final_max:
            final_max = value
            peer = current[nearest_index]
            final_max_witness = {'request_id':coords[added[pos]][0], 'decode_step':coords[added[pos]][1],
                'closest_selected':{'request_id':coords[peer][0], 'decode_step':coords[peer][1]}}
        if checks % 25 == 0:
            print(json.dumps({'phase':'final_max_fp64', 'checked':checks,
                              'possible_candidates':len(candidate_order), 'current_max':final_max}), flush=True)
    remaining_order = order[np.isfinite(best[order])]
    next_row = None
    if len(remaining_order):
        # Removed candidates still have continuously updated scores and are
        # reconsidered for the next actual FP32-ranked crossing candidate.
        idx = int(remaining_order[int(np.argmin(best[remaining_order]))])
        current = [*initial, *added]
        exact = exact_scores(keys, norms, idx, current)
        argmax = int(np.argmax(exact))
        if float(exact[argmax]) < threshold:
            raise RuntimeError('The next candidate is still below threshold')
        peer = current[argmax]
        next_row = {'request_id':coords[idx][0], 'decode_step':coords[idx][1],
                    'joint_similarity_fp64':float(exact[argmax]),
                    'closest_selected':{'request_id':coords[peer][0], 'decode_step':coords[peer][1]},
                    'similarity_fp32_screen':float(best[idx])}
    return {'passed':True, 'threshold':threshold, 'comparison':'strictly less',
            'initial_count':len(initial), 'added_below_threshold':len(added),
            'total_below_threshold':len(initial)+len(added),
            'initial_max_fp64':float(initial_max), 'final_max_fp64':final_max,
            'final_max_witness':final_max_witness, 'final_max_fp64_candidates_checked':checks,
            'added_including_next_crossing':len(added)+1 if next_row is not None else None,
            'next_crossing':next_row, 'first_encountered_crossing_this_attempt':first_blocked,
            'exact_rejected_candidates':len(rejected), 'reason_stopped':reason,
            'screen_margin':SCREEN_MARGIN, 'screen_margin_interpretation':
                'FP32 FMA/reduction error bound gamma_3200 plus FP32 normalized-feature rounding',
            'selection_scope':'same fixed initial 2000 and remaining real candidate pool; greedy continuation, not global optimum',
            'added_coordinates':[{'request_id':coords[i][0], 'decode_step':coords[i][1]} for i in added]}


def run(output, checkpoint, *, lease):
    output, checkpoint = Path(output).resolve(), Path(checkpoint).resolve()
    if not output.is_relative_to(ROOT.resolve()) or not checkpoint.is_relative_to(ROOT.resolve()):
        raise ValueError('All output paths must remain in the new experiment directory')
    if output.exists():
        raise FileExistsError(output)
    guard = lambda: check_lease(lease)
    guard()
    selected_path, audit_path = PRIOR/'selection.json', PRIOR/'bank_audit.json'
    prior = read_json(selected_path)
    audit = read_json(audit_path)
    src_manifest = SOURCE/'collection/build/trace_manifest_0800.json'
    source = read_json(src_manifest)
    old_checkpoint = PRIOR/('checkpoint_' + prior['selected_trial'] + '.npz')
    if (not prior.get('passed') or prior.get('selected_count') != 2000
            or not audit.get('passed') or audit.get('records') != 2000
            or audit.get('selection_sha256') != sha_file(selected_path)
            or prior.get('source_manifest_sha256') != sha_file(src_manifest)
            or prior.get('model_revision') != REVISION or source.get('model_revision') != REVISION
            or audit['similarity']['nearest_max'] >= THRESHOLD):
        raise ValueError('Original selected bank or source identity does not match')
    old_selector = Path(__file__).with_name('coarse_maxdiv_select.py')
    if prior['code_sha256'] != sha_file(old_selector):
        raise ValueError('Original selection implementation has changed')
    selected, old_best, rejected, _, _ = _read_checkpoint(old_checkpoint,
        binding=prior['trial_binding'], count=prior['candidate_count'], capacity=2000)
    if rejected or selected != [int(r['source_pool_row']) for r in prior['representatives']]:
        raise ValueError('Original checkpoint differs from sealed 2000 row order')
    identity = {'source_sha256':sha_file(src_manifest), 'selection_sha256':sha_file(selected_path),
                'old_checkpoint_sha256':sha_file(old_checkpoint), 'old_audit_sha256':sha_file(audit_path),
                'code_sha256':sha_file(__file__), 'prior_selector_sha256':sha_file(old_selector),
                'numpy_version':np.__version__, 'blas_threads':os.environ.get('OPENBLAS_NUM_THREADS'),
                'threshold':THRESHOLD, 'schema':SCHEMA}
    binding = digest(identity)
    begin = time.monotonic()
    keys, rows, counts = pool(source['traces'], guard=guard)
    if len(rows) != prior['candidate_count']:
        raise ValueError('Candidate count changed')
    for row, index in zip(prior['representatives'], selected):
        if (coordinate(row) != coordinate(rows[index]) or any(row.get(k) != rows[index].get(k)
                for k in ('category', 'document_group', 'trace_path', 'trace_sha256'))):
            raise ValueError('Source coordinates or metadata changed')
    norms = key_norms(keys, guard)
    features = _feature_matrix(keys, norms, guard)
    sample = np.flatnonzero(np.isfinite(old_best))
    sample = sample[np.linspace(0, len(sample)-1, min(32,len(sample)), dtype=np.int64)]
    error = []
    for candidate in sample:
        guard()
        exact = exact_scores(keys, norms, int(candidate), selected).max()
        error.append(abs(float(old_best[candidate]) - float(exact)))
    if error and max(error) >= SCREEN_MARGIN:
        raise ValueError('Original score checkpoint differs from reloaded true keys')
    result = continue_greedy(keys, rows, selected, old_best, initial_max=audit['similarity']['nearest_max'], guard=guard,
                             checkpoint=checkpoint, binding=binding, prepared=(norms, features))
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU-only calculation unexpectedly initialized CUDA')
    result.update(at=now(), source_counts=counts, source_identity=identity, binding=binding,
                  original_nearest_max=audit['similarity']['nearest_max'],
                  original_sample_scores= len(error), original_max_sample_abs_error=max(error) if error else None,
                  memory=memory_snapshot(), elapsed_seconds=time.monotonic()-begin,
                  cuda_initialized=False)
    guard()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='.threshold-result-',
                                     dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(result, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        guard()
        os.link(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--lease', required=True, type=Path)
    args = parser.parse_args()
    result = run(args.output, args.checkpoint, lease=args.lease)
    print(json.dumps({k:result[k] for k in ('passed','added_below_threshold',
          'total_below_threshold','added_including_next_crossing','next_crossing')}), flush=True)


if __name__ == '__main__':
    main()
