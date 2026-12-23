"""Only adjacent attention/MoE pairs and their two prescribed FP32 metrics."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import numpy as np

from .common import EPSILON

METRIC_NAMES = ('cosine', 'normalized_l2')
QUANTILES = (('p05', .05), ('p25', .25), ('median', .5), ('p75', .75), ('p95', .95))


@dataclass(frozen=True, order=True)
class Group:
    branch: str
    relation: str
    src_layer: int
    dst_layer: int
    src_type: str
    dst_type: str

    def as_dict(self):
        return dict(zip(self.__dataclass_fields__, self.__dict__.values()))


def pair_metrics(u, v):
    """Compute each pair in FP32; invalid rows are common to both metrics."""
    u, v = np.asarray(u, dtype=np.float32), np.asarray(v, dtype=np.float32)
    if u.ndim != 2 or u.shape != v.shape:
        raise ValueError('Pair tensors must have identical [pairs, hidden] shapes')
    finite = np.isfinite(u).all(1) & np.isfinite(v).all(1)
    with np.errstate(invalid='ignore', divide='ignore', over='ignore', under='ignore'):
        su = np.sum(u * u, axis=1, dtype=np.float32)
        sv = np.sum(v * v, axis=1, dtype=np.float32)
        nu, nv = np.sqrt(su), np.sqrt(sv)
        cosine = np.sum(u * v, axis=1, dtype=np.float32) / (nu * nv)
        distance = np.sqrt(np.sum((u - v) ** 2, axis=1, dtype=np.float32))
        denominator = np.sqrt(su * np.float32(.5) + sv * np.float32(.5)) + np.float32(EPSILON)
        normalized_l2 = distance / denominator
    norm_finite = np.isfinite(nu) & np.isfinite(nv) & np.isfinite(denominator)
    nonzero = (nu > 0) & (nv > 0)
    metric_finite = np.isfinite(cosine) & np.isfinite(normalized_l2)
    valid = finite & norm_finite & nonzero & metric_finite
    result = np.stack((cosine, normalized_l2), axis=1).astype(np.float32, copy=False)
    result[~valid] = np.nan
    counts = dict(raw_pairs=len(u), valid_pairs=int(valid.sum()), invalid_pairs=int((~valid).sum()),
        nonfinite_vector_pairs=int((~finite).sum()),
        zero_norm_source_pairs=int((finite & (nu == 0)).sum()),
        zero_norm_target_pairs=int((finite & (nv == 0)).sum()),
        nonfinite_norm_pairs=int((finite & ~norm_finite).sum()),
        nonfinite_metric_pairs=int((finite & norm_finite & nonzero & ~metric_finite).sum()))
    return result, valid, counts


def adjacent_pairs(vectors, steps, layers):
    """Yield groups before invalid filtering; never bridge missing steps/layers."""
    steps = np.asarray(steps, dtype=np.int64)
    if steps.ndim != 1 or len(np.unique(steps)) != len(steps) or (np.diff(steps) <= 0).any():
        raise ValueError('Decode steps must be unique and strictly increasing')
    layer_map = {int(row['layer']): row for row in layers}
    if len(layer_map) != len(layers):
        raise ValueError('Duplicate physical layer registry entry')
    time_indices = np.flatnonzero(np.diff(steps) == 1)
    for family, branch in [('a', 'attention'), ('m', 'moe')]:
        values = vectors.get(family, {})
        for layer in sorted(values):
            x = np.asarray(values[layer])
            if x.ndim != 2 or x.shape[0] != len(steps) or layer not in layer_map:
                raise ValueError('Vector series does not match its physical layer or decode steps')
            record = layer_map[layer]
            kind = record['attention_type'] if family == 'a' else record['ffn_type']
            if family == 'm' and record['ffn_type'] != 'moe':
                raise ValueError('Dense FFN must not appear as a MoE series')
            if layer + 1 in values:
                other = np.asarray(values[layer + 1])
                if other.shape != x.shape or layer + 1 not in layer_map:
                    raise ValueError('Adjacent physical layer vector shape differs')
                other_record = layer_map[layer + 1]
                other_kind = other_record['attention_type'] if family == 'a' else other_record['ffn_type']
                if family == 'm' and other_kind != 'moe':
                    raise ValueError('Dense FFN must not appear as a MoE target')
                yield Group(branch, 'cross_layer', layer, layer + 1, kind, other_kind), x, other, steps, steps
            yield Group(branch, 'cross_token', layer, layer, kind, kind), x[time_indices], x[time_indices + 1], steps[time_indices], steps[time_indices + 1]


def legal_graph(source_steps, target_steps, relation):
    source_steps, target_steps = np.asarray(source_steps), np.asarray(target_steps)
    if source_steps.ndim != 1 or source_steps.shape != target_steps.shape:
        raise ValueError('Original endpoint identity shapes differ')
    n = len(source_steps)
    allowed = ~np.eye(n, dtype=bool)  # Never keep an original correspondence.
    if relation == 'cross_token':
        allowed &= source_steps[:, None] != target_steps[None, :]
    elif relation != 'cross_layer':
        raise ValueError('Only adjacent cross_layer/cross_token relations are supported')
    return allowed


def has_perfect_matching(allowed):
    allowed = np.asarray(allowed, dtype=bool)
    if allowed.ndim != 2 or allowed.shape[0] != allowed.shape[1]:
        raise ValueError('Matching graph must be square')
    if len(allowed) == 0:
        return False
    matched = [-1] * len(allowed); row_match = [-1] * len(allowed)
    for source in range(len(allowed)):
        # Iterative alternating-path search avoids recursion limits when a user
        # configures a longer decode sequence than the64-step default.
        queue = [source]; seen_rows = {source}; parent = {}; endpoint = -1
        for row in queue:
            for col in np.flatnonzero(allowed[row]):
                col = int(col)
                if col in parent:
                    continue
                parent[col] = row
                if matched[col] < 0:
                    endpoint = col
                    break
                if matched[col] not in seen_rows:
                    seen_rows.add(matched[col]); queue.append(matched[col])
            if endpoint >= 0:
                break
        if endpoint < 0:
            return False
        while endpoint >= 0:
            row = parent[endpoint]; previous = row_match[row]
            row_match[row] = endpoint; matched[endpoint] = row
            endpoint = previous
    return True


def derived_seed(seed, *parts):
    encoded = json.dumps([int(seed), *parts], ensure_ascii=False, separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], 'big')


def shuffle_permutations(source_steps, target_steps, relation, seed, identity, repeats=5, max_attempts=10000):
    if repeats != 5:
        raise ValueError('This protocol requires exactly five shuffles')
    allowed = legal_graph(source_steps, target_steps, relation)
    if not has_perfect_matching(allowed):
        return [], dict(available=False, reason='no_valid_original_pairs' if len(allowed) == 0 else 'no_legal_perfect_matching', unique_permutations=0)
    permutations, seeds, trials = [], [], []
    for repeat in range(repeats):
        item_seed = derived_seed(seed, *identity, repeat)
        rng = np.random.default_rng(item_seed)
        for attempt in range(1, max_attempts + 1):
            p = rng.permutation(len(allowed))
            if allowed[np.arange(len(allowed)), p].all():
                permutations.append(p)
                seeds.append(item_seed)
                trials.append(attempt)
                break
        else:
            raise RuntimeError('Feasible shuffle exceeded 10000 rejection attempts; no replacement null is used')
    return permutations, dict(available=True, reason=None, unique_permutations=len({tuple(p) for p in permutations}),
        seeds=seeds, rejection_trials=trials, sampling_method='uniform_permutation_rejection', forbidden_correct_correspondence=True,
        forbidden_same_decode_step_self=relation == 'cross_token')


def summarize_blocks(blocks, aggregation='request_equal'):
    """Blocks are one [pairs,2] array per request; no control repetition pooling."""
    if aggregation not in ('request_equal', 'pair_pooled'):
        raise ValueError('Unknown aggregation')
    selected = [np.asarray(x, dtype=np.float32) for x in blocks if len(x)]
    if any(x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all() for x in selected):
        raise ValueError('Summaries require finite common-valid [pairs,2] arrays')
    result = dict(count=sum(len(x) for x in selected), n_requests=len(selected), n_requests_total=len(blocks),
        quantile_method='inverse_weighted_empirical_cdf')
    if not selected:
        return result | {f'{metric}_{stat}': None for metric in METRIC_NAMES for stat in ['mean', *(x[0] for x in QUANTILES)]}
    values = np.concatenate(selected)
    weights = np.concatenate([np.full(len(x), 1. / len(x) if aggregation == 'request_equal' else 1., dtype=np.float64) for x in selected])
    weights /= weights.sum()
    for column, metric in enumerate(METRIC_NAMES):
        x = values[:, column].astype(np.float64)
        result[metric + '_mean'] = float(np.dot(weights, x))
        order = np.argsort(x, kind='stable'); cumulative = np.cumsum(weights[order]); cumulative[-1] = 1.
        for name, q in QUANTILES:
            result[metric + '_' + name] = float(x[order[np.searchsorted(cumulative, q, side='left')]])
    return result
