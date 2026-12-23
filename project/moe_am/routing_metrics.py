"""Conditional multilabel routing statistics; no learned model or inference."""
from __future__ import annotations

import hashlib
import json
import math


def stable_seed(seed, *identity):
    blob = json.dumps([int(seed), *identity], ensure_ascii=False, separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(blob).digest()[:8], 'big')


def validate_topk(ids, num_experts, top_k=None):
    import numpy as np
    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.dtype.kind not in 'iu':
        raise ValueError('Routing IDs must be an integer [decode,top_k] matrix')
    if ids.shape[1] < 1 or (top_k is not None and ids.shape[1] != top_k):
        raise ValueError('Native Top-K shape differs from registry')
    if num_experts < ids.shape[1] or (ids.size and (ids.min() < 0 or ids.max() >= num_experts)):
        raise ValueError('Native expert ID is outside this physical layer')
    if len(ids) and (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError('Native Top-K contains a duplicate expert')
    return ids.astype(np.int64, copy=False)


def incidence(ids, num_experts):
    import numpy as np
    ids = validate_topk(ids, num_experts)
    result = np.zeros((len(ids), num_experts), dtype=np.int64)
    if len(ids):
        result[np.arange(len(ids))[:, None], ids] = 1
    return result


def request_record(request_id, source_ids, target_ids, n_source, n_target, *,
                   seed=42, identity=(), permutations=None):
    """Keep whole target Top-K records together in each token permutation."""
    import numpy as np
    from .metrics import shuffle_permutations
    source = incidence(source_ids, n_source)
    target = incidence(target_ids, n_target)
    if len(source) != len(target):
        raise ValueError('Same-token source and target lengths differ')
    if permutations is None:
        permutations, audit = shuffle_permutations(np.arange(len(source)), np.arange(len(source)),
            'cross_layer', seed, list(identity), repeats=5)
    else:
        permutations = [np.asarray(p, dtype=np.int64) for p in permutations]
        if permutations and len(permutations) != 5:
            raise ValueError('Exactly five whole-record controls are required')
        for p in permutations:
            if p.shape != (len(source),) or not np.array_equal(np.sort(p), np.arange(len(source))) or (p == np.arange(len(source))).any():
                raise ValueError('Control must be a derangement preserving target endpoints')
        audit = dict(available=bool(permutations), reason=None if permutations else 'unavailable',
                     unique_permutations=len({tuple(p) for p in permutations}))
    counts = source.T @ target
    source_n = source.sum(0)
    rate = target.mean(0) if len(target) else np.full(n_target, np.nan)
    record = dict(id=str(request_id), counts=counts, source_counts=source_n,
                  target_rate=rate, n_decode=len(source), target_top_k=target_ids.shape[1],
                  shuffle_counts=np.stack([source.T @ target[p] for p in permutations]) if permutations else None)
    return record, dict(audit, permutations=[p.tolist() for p in permutations])


def aggregate_requests(records, selected_ids, *, comparable=False):
    """Average conditional probabilities over source-present requests only."""
    import numpy as np
    selected = set(map(str, selected_ids))
    chosen = [r for r in records if r['id'] in selected and (not comparable or r['shuffle_counts'] is not None)]
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('A request appears twice in one physical layer pair')
    if not records:
        raise ValueError('Layer pair needs a declared request panel')
    shape = records[0]['counts'].shape
    sums = np.zeros(shape, np.float64)
    heat = np.zeros(shape, np.float64)
    pooled = np.zeros(shape, np.int64)
    source_tokens = np.zeros(shape[0], np.int64)
    source_docs = np.zeros(shape[0], np.int64)
    shuffles = np.zeros((5, *shape), np.float64)
    for r in chosen:
        if r['counts'].shape != shape:
            raise ValueError('Expert domain changed across requests')
        n = r['source_counts']
        active = n > 0
        p = np.divide(r['counts'], n[:, None], out=np.zeros(shape, np.float64), where=active[:, None])
        sums += p
        heat += np.where(active[:, None], r['target_rate'][None, :], 0.)
        pooled += r['counts']
        source_tokens += n
        source_docs += active
        if comparable:
            shuffles += np.divide(r['shuffle_counts'], n[None, :, None],
                                  out=np.zeros((5, *shape), np.float64), where=active[None, :, None])
    present = source_docs > 0
    p = np.divide(sums, source_docs[:, None], out=np.full(shape, np.nan), where=present[:, None])
    q = np.divide(heat, source_docs[:, None], out=np.full(shape, np.nan), where=present[:, None])
    pool = np.divide(pooled, source_tokens[:, None], out=np.full(shape, np.nan), where=(source_tokens > 0)[:, None])
    control = np.divide(shuffles, source_docs[None, :, None], out=np.full((5, *shape), np.nan),
                        where=present[None, :, None]) if comparable else np.full((5, *shape), np.nan)
    if present.any():
        k = records[0]['target_top_k']
        if not np.allclose(p[present].sum(1), k, atol=1e-12, rtol=1e-12):
            raise ValueError('Conditional multilabel probability rows must sum to target K')
    return dict(probability=p, matched_heat=q, delta_heat=p-q,
                token_pooled_probability=pool, pooled_joint_counts=pooled,
                source_tokens=source_tokens, source_requests=source_docs,
                shuffle_probability=control,
                delta_shuffle=p-control.mean(0) if comparable else np.full(shape, np.nan),
                request_count=len(chosen), requested_request_count=len(selected),
                target_top_k=records[0]['target_top_k'])


def coverage_mask(summary, *, min_requests, min_tokens):
    return (summary['source_requests'] >= min_requests) & (summary['source_tokens'] >= min_tokens)


def select_candidates(discovery, *, min_requests=8, min_tokens=32, per_direction=3):
    import numpy as np
    covered = coverage_mask(discovery, min_requests=min_requests, min_tokens=min_tokens)
    output = []
    for i in np.flatnonzero(covered):
        p, delta, controls = discovery['probability'][i], discovery['delta_heat'][i], discovery['shuffle_probability'][:, i]
        for direction in (1, -1):
            selected = [j for j in range(len(p)) if np.isfinite(delta[j]) and direction * delta[j] > 0
                        and np.all(direction * (p[j] - controls[:, j]) > 0)]
            selected.sort(key=lambda j: (-direction * float(delta[j]), j))
            for j in selected[:per_direction]:
                output.append(dict(source_expert=int(i), target_expert=int(j), direction=direction,
                    discovery_probability=float(p[j]), discovery_matched_heat=float(discovery['matched_heat'][i,j]),
                    discovery_delta_heat=float(delta[j]), discovery_delta_shuffle=float(discovery['delta_shuffle'][i,j]),
                    discovery_source_requests=int(discovery['source_requests'][i]),
                    discovery_source_tokens=int(discovery['source_tokens'][i]),
                    discovery_shuffle_min=float(controls[:,j].min()), discovery_shuffle_max=float(controls[:,j].max())))
    return output


def exact_binomial_greater(successes, trials):
    if type(successes) is not int or type(trials) is not int or not 0 <= successes <= trials:
        raise ValueError('Invalid document-level binomial counts')
    return sum(math.comb(trials, k) for k in range(successes, trials + 1)) / (2 ** trials)


def by_adjust(p_values):
    """BY across the complete preselected panel, including untested p=1."""
    m = len(p_values)
    if not m:
        return []
    values = [1. if p is None else float(p) for p in p_values]
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError('Invalid p-value')
    order = sorted(range(m), key=lambda i:(values[i], i))
    harmonic = math.fsum(1./i for i in range(1, m + 1))
    result = [1.] * m
    running = 1.
    for index in range(m - 1, -1, -1):
        item = order[index]
        running = min(running, values[item] * m * harmonic / (index + 1))
        result[item] = min(1., running)
    return result


def bootstrap_mean_interval(values, *, seed, repetitions=2000):
    import numpy as np
    values = np.asarray(values, np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Bootstrap requires finite source-present document effects')
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(repetitions, len(values)))
    means = values[draws].mean(1)
    lo, hi = np.quantile(means, [.025, .975], method='linear')
    return float(lo), float(hi)


def confirm_candidates(candidates, confirmation, records, confirmation_ids, *, seed=42,
                       identity=(), min_requests=8, min_tokens=32, bootstrap_repetitions=2000):
    import numpy as np
    selected = set(map(str, confirmation_ids))
    chosen = [r for r in records if r['id'] in selected and r['shuffle_counts'] is not None]
    covered = coverage_mask(confirmation, min_requests=min_requests, min_tokens=min_tokens)
    result = []
    for candidate in candidates:
        row = dict(candidate)
        i, j, direction = row['source_expert'], row['target_expert'], row['direction']
        p = confirmation['probability'][i,j]
        q = confirmation['matched_heat'][i,j]
        controls = confirmation['shuffle_probability'][:,i,j]
        values = [float(r['counts'][i,j] / r['source_counts'][i] - r['target_rate'][j])
                  for r in chosen if r['source_counts'][i] > 0]
        finite = np.isfinite(p) and np.isfinite(q) and np.isfinite(controls).all()
        eligible = bool(covered[i] and finite)
        support = sum(direction * value > 0 for value in values)
        row.update(confirmation_probability=float(p) if finite else None,
            confirmation_matched_heat=float(q) if finite else None,
            confirmation_delta_heat=float(p-q) if finite else None,
            confirmation_delta_shuffle=float(p-controls.mean()) if finite else None,
            confirmation_shuffle_min=float(controls.min()) if finite else None,
            confirmation_shuffle_max=float(controls.max()) if finite else None,
            confirmation_source_requests=int(confirmation['source_requests'][i]),
            confirmation_source_tokens=int(confirmation['source_tokens'][i]),
            confirmation_supporting_requests=support, confirmation_tested_requests=len(values),
            coverage_passed=eligible, mean_direction_passed=bool(finite and direction*(p-q)>0),
            all_five_controls_direction_passed=bool(finite and np.all(direction*(p-controls)>0)),
            sign_test_p=exact_binomial_greater(support, len(values)) if eligible else None,
            bootstrap_ci_low=None, bootstrap_ci_high=None)
        if eligible:
            lo, hi = bootstrap_mean_interval(values,
                seed=stable_seed(seed, *identity, i, j, direction, 'confirmation-bootstrap'),
                repetitions=bootstrap_repetitions)
            row.update(bootstrap_ci_low=lo, bootstrap_ci_high=hi)
        result.append(row)
    return result


def apply_panel_by(candidates, alpha=.05):
    # Predeclared confirmation gates only increase the underlying direction
    # p-value. Apply BY once to the entire preselected family afterwards,
    # rather than claiming its guarantee for a data-filtered rejection subset.
    inputs=[r['sign_test_p'] if r['coverage_passed'] and r['mean_direction_passed']
            and r['all_five_controls_direction_passed'] and r['sign_test_p'] is not None
            else 1. for r in candidates]
    adjusted = by_adjust(inputs)
    for row, effective_p, q in zip(candidates, inputs, adjusted):
        row['by_input_p'] = effective_p
        row['by_q_value'] = q if row['sign_test_p'] is not None else None
        confirmed = bool(row['coverage_passed'] and row['mean_direction_passed']
                         and row['all_five_controls_direction_passed'] and q <= alpha)
        row['confirmed'] = confirmed
        row['status'] = ('confirmed_conditional_tendency' if confirmed else
                         'insufficient_coverage' if not row['coverage_passed'] else
                         'direction_not_reproduced' if not (row['mean_direction_passed'] and row['all_five_controls_direction_passed']) else
                         'not_confirmed_after_BY')
    return candidates
