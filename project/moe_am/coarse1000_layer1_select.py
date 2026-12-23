"""Exact request-balanced, layerwise coverage-gain coarse selection.

Inputs are existing normalized FP32 gate keys, with the layer-1 supplement
already inserted.  This module does not load a model or write experiment data.
``binding`` must bind the caller's source, layer axes, validity and code hashes.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter

import numpy as np

from .coarse_selection import _key_views
from .wildchat_bank import CATEGORIES, EightClassSelection

SCHEMA = 'coarse1000-layer1-exact-coverage-v1'


class CoverageEngine(EightClassSelection):
    """Original FP64 objective with request/group exclusion on every query."""

    def __init__(self, keys, coords, categories, groups, *, layers, guard=None,
                 query_block=256, candidate_block=64):
        n = len(coords)
        self._groups_array = np.asarray([str(group) for group in groups], dtype=object)
        self._requests_array = np.asarray([str(c[0]) for c in coords], dtype=object)
        super().__init__(keys, np.ones((len(layers), n), dtype=bool), coords,
                         self._requests_array.tolist(), categories,
                         document_groups=self._groups_array.tolist(), layers=layers, guard=guard,
                         query_block=query_block, candidate_block=candidate_block)
        # Equality of stable integer labels is exactly equality of the source
        # strings, including when a group spans requests or categories. This
        # retains O(N) metadata and avoids object comparisons in every tile.
        _, self._request_codes = np.unique(self._requests_array, return_inverse=True)
        _, self._group_codes = np.unique(self._groups_array, return_inverse=True)

    def _eligible_matrix(self, queries, candidates):
        return ((self._request_codes[queries, None] != self._request_codes[candidates][None, :]) &
                (self._group_codes[queries, None] != self._group_codes[candidates][None, :]))

    def gains(self, candidates):
        candidates = np.asarray(candidates, dtype=np.int64)
        result = np.zeros(len(candidates), np.float64)
        self.candidate_evaluations += len(candidates)
        for layer in range(self.l):
            self.guard()
            for start in range(0, self.n, self.qblock):
                q = np.arange(start, min(start+self.qblock, self.n))
                for cs in range(0, len(candidates), self.cblock):
                    self.guard()
                    c = candidates[cs:cs+self.cblock]
                    score = self._similarity(layer, q, c)
                    score += 1.; score *= .5
                    score -= self.best[layer, q, None]
                    np.maximum(score, 0., out=score)
                    score *= self._eligible_matrix(q, c)
                    score *= self.weights[layer, q, None]
                    np.add.accumulate(score, axis=0, out=score)
                    result[cs:cs+len(c)] += score[-1]
        return result

    def apply(self, candidate):
        c = np.asarray([candidate], dtype=np.int64)
        for layer in range(self.l):
            self.guard()
            for start in range(0, self.n, self.qblock):
                q = np.arange(start, min(start+self.qblock, self.n))
                valid = self._eligible_matrix(q, c)[:, 0]
                if not valid.any():
                    continue
                used = q[valid]
                score = self._similarity(layer, used, c)[:, 0]
                score += 1.; score *= .5
                self.best[layer, used] = np.maximum(self.best[layer, used], score)


def valid_rows(keys, value_valid=None, *, guard=lambda: None, block=2048):
    """Return a row mask; zero raw values are legal when value_valid is true.

    Caller derives value_valid by testing the required BF16 values for finite
    values; unlike key zero-norm, an all-zero value remains valid.
    """
    a, m = _key_views(keys)
    n = a.shape[1]
    if value_valid is None:
        raise ValueError('Explicit per-row finite-value mask is required')
    value_valid = np.asarray(value_valid)
    if value_valid.dtype != np.bool_ or value_valid.shape != (n,):
        raise ValueError('value_valid must be bool[row]')
    mask = value_valid.copy()
    for layer in range(a.shape[0]):
        for start in range(0, n, block):
            guard()
            stop = min(start+block, n)
            for branch in (a, m):
                x = np.asarray(branch[layer, start:stop], dtype=np.float64)
                norm = np.sqrt(np.einsum('ij,ij->i', x, x, optimize=False))
                mask[start:stop] &= np.isfinite(x).all(axis=1) & np.isfinite(norm) & (norm > 0) & (np.abs(norm-1.) <= 1e-4)
    return mask


def coverage_diagnostics(keys, coords, categories, groups, selected_indices, *,
                         value_valid=None, layers=tuple(range(1, 27)), reference=0.15,
                         guard=None, query_block=256, candidate_block=64):
    """Measure same-class, non-same-group coverage without an NxN matrix.

    Whole-trajectory coverage uses a *single* representative averaged across
    layers. Each layer independently picks its own best representative. Source
    coordinates must be in canonical order. If value_valid is supplied, use
    the same key/value row filter as select and interpret selected_indices in
    the original source row space. Missing comparisons never become zeros.
    """
    if not math.isfinite(reference) or not -1 <= reference <= 1:
        raise ValueError('Invalid reference cosine')
    guard = guard or (lambda: None)
    a, m = _key_views(keys)
    n_source = a.shape[1]
    if any(len(x) != n_source for x in (coords, categories, groups)):
        raise ValueError('Every row needs coordinate, category and group')
    originals = np.arange(n_source, dtype=np.int64)
    if value_valid is not None:
        originals = np.flatnonzero(valid_rows(keys, value_valid, guard=guard))
        if len(originals) != n_source:
            keys = {'a': a[:, originals, :], 'm': m[:, originals, :]}
            coords = [coords[i] for i in originals]
            categories = [categories[i] for i in originals]
            groups = [groups[i] for i in originals]
    original_to_local = {int(source): local for local, source in enumerate(originals)}
    try:
        selected_indices = [original_to_local[int(i)] for i in selected_indices]
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError('Selected index is not a valid source row') from error
    engine = CoverageEngine(keys, coords, categories, groups, layers=layers,
                            guard=guard, query_block=query_block,
                            candidate_block=candidate_block)
    chosen = np.asarray(sorted(map(int, selected_indices)), np.int64)
    if (not len(chosen) or len(set(chosen.tolist())) != len(chosen)
            or (chosen < 0).any() or (chosen >= engine.n).any()):
        raise ValueError('Expected unique in-range selected row indices')
    categories = np.asarray(categories, dtype=object)
    joint_best = np.full(engine.n, -np.inf, np.float64)
    joint_owner = np.full(engine.n, -1, np.int64)
    layer_best = np.full((engine.l, engine.n), -np.inf, np.float64)
    layer_owner = np.full((engine.l, engine.n), -1, np.int64)
    # Stored FP32 keys are already normalized within tolerance, but not
    # necessarily to exact unit length in FP64. Re-normalize *only* this
    # descriptive cosine diagnostic to match the prior full-pair audit.
    norms = np.empty((2, engine.l, engine.n), np.float64)
    for branch, keys_branch in enumerate((engine.a, engine.m)):
        for li in range(engine.l):
            for start in range(0, engine.n, engine.qblock):
                guard()
                stop = min(start + engine.qblock, engine.n)
                x = np.asarray(keys_branch[li, start:stop], dtype=np.float64)
                norms[branch, li, start:stop] = np.sqrt(np.einsum('ij,ij->i', x, x, optimize=False))

    def true_cosine(layer, queries, candidates):
        score = np.zeros((len(queries), len(candidates)), np.float64)
        for branch, keys_branch in enumerate((engine.a, engine.m)):
            x = np.asarray(keys_branch[layer, queries], np.float64)
            y = np.asarray(keys_branch[layer, candidates], np.float64)
            part = np.einsum('ie,je->ij', x, y, dtype=np.float64, optimize=False)
            part /= norms[branch, layer, queries, None]
            part /= norms[branch, layer, candidates][None, :]
            score += part
        return score * .5

    for start in range(0, engine.n, engine.qblock):
        q = np.arange(start, min(start+engine.qblock, engine.n))
        for cs in range(0, len(chosen), engine.cblock):
            guard()
            c = chosen[cs:cs+engine.cblock]
            allowed = engine._eligible_matrix(q, c) & (categories[q, None] == categories[c][None, :])
            total = np.zeros((len(q), len(c)), np.float64)
            for layer in range(engine.l):
                score = true_cosine(layer, q, c)
                total += score
                score[~allowed] = -np.inf
                arg = np.argmax(score, axis=1)
                values = score[np.arange(len(q)), arg]
                owners = c[arg]
                prior = layer_best[layer, q]
                old = layer_owner[layer, q]
                use = np.isfinite(values) & ((values > prior) | ((values == prior) & ((old < 0) | (owners < old))))
                layer_best[layer, q[use]] = values[use]
                layer_owner[layer, q[use]] = owners[use]
            total /= engine.l
            total[~allowed] = -np.inf
            arg = np.argmax(total, axis=1)
            values = total[np.arange(len(q)), arg]
            owners = c[arg]
            prior, old = joint_best[q], joint_owner[q]
            use = np.isfinite(values) & ((values > prior) | ((values == prior) & ((old < 0) | (owners < old))))
            joint_best[q[use]], joint_owner[q[use]] = values[use], owners[use]

    request_weights = engine.weights.sum(axis=0)

    def summarize(values, weights, mask):
        indices = np.flatnonzero(mask)
        valid = indices[np.isfinite(values[indices])]
        hit = indices[np.isfinite(values[indices]) & (values[indices] >= reference)]
        weight = float(weights[indices].sum(dtype=np.float64))
        valid_weight = float(weights[valid].sum(dtype=np.float64))
        quantiles = np.quantile(values[valid], [.05, .25, .5, .75, .95]) if len(valid) else [None]*5
        return {'total':int(len(indices)), 'valid':int(len(valid)), 'missing':int(len(indices)-len(valid)),
                'at_or_above_reference':int(len(hit)),
                'fraction_at_or_above':float(len(hit)/len(indices)) if len(indices) else None,
                'weighted_fraction_at_or_above':float(weights[hit].sum()/weight) if weight else None,
                'mean':float(values[valid].mean(dtype=np.float64)) if len(valid) else None,
                'weighted_mean':float(np.sum(values[valid]*weights[valid], dtype=np.float64)/valid_weight) if valid_weight else None,
                'p05':None if not len(valid) else float(quantiles[0]),
                'p25':None if not len(valid) else float(quantiles[1]),
                'median':None if not len(valid) else float(quantiles[2]),
                'p75':None if not len(valid) else float(quantiles[3]),
                'p95':None if not len(valid) else float(quantiles[4])}

    whole = np.ones(engine.n, bool)
    by_category = {cat:summarize(joint_best, request_weights, categories == cat)
                   for cat in sorted(CATEGORIES)}
    per_layer = [{'layer':int(layer), **summarize(layer_best[li], engine.weights[li], whole)}
                 for li, layer in enumerate(layers)]
    low = [{'source_row':int(originals[i]), 'request_id':coords[i][0], 'decode_step':int(coords[i][1]),
            'category':str(categories[i]), 'document_group':str(groups[i]),
            'similarity':float(joint_best[i]) if np.isfinite(joint_best[i]) else None,
            'representative_source_row':int(originals[joint_owner[i]]) if joint_owner[i] >= 0 else None}
           for i in range(engine.n) if not np.isfinite(joint_best[i]) or joint_best[i] < reference]

    def usage(owners):
        valid = np.flatnonzero(owners >= 0)
        counts = np.bincount(owners[valid], minlength=engine.n)
        masses = np.bincount(owners[valid], weights=request_weights[valid], minlength=engine.n)
        requests, group_sets = {}, {}
        for i in valid:
            owner = int(owners[i])
            requests.setdefault(owner, set()).add(coords[i][0])
            group_sets.setdefault(owner, set()).add(groups[i])
        result = []
        for candidate in chosen:
            owner = int(candidate)
            result.append({'source_row':int(originals[owner]), 'assigned_queries':int(counts[owner]),
                           'unique_requests':len(requests.get(owner, ())),
                           'unique_groups':len(group_sets.get(owner, ())),
                           'weighted_coverage_mass':float(masses[owner])})
        return result

    representative_layer = []
    for li, layer in enumerate(layers):
        for record in usage(layer_owner[li]):
            representative_layer.append({'layer':int(layer), **record})
    return {'reference':float(reference), 'scope':'same-category, excluding same request and document group',
            'source_count':n_source, 'valid_count':engine.n, 'invalid_count':n_source-engine.n,
            'global_representative':'same representative across all layers',
            'layer_representative':'independent best representative for each layer',
            'overall':summarize(joint_best, request_weights, whole),
            'by_category':by_category, 'by_layer':per_layer,
            'low_coverage':low, 'representative_usage':usage(joint_owner),
            'representative_layer_usage':representative_layer}


def select(keys, coords, categories, groups, *, value_valid, binding,
           layers=tuple(range(1, 27)), capacity=1000, quota=25, guard=None,
           query_block=256, candidate_block=64, resume_state=None,
           checkpoint=None, checkpoint_interval=512, method='lazy'):
    """Choose <=1000 indices in the *original* row order.

    First choose ``quota`` from each class in class-sorted round-robin order;
    thereafter choose globally until the capacity or non-positive gain. Exact
    stale heap bounds are refreshed without an all-pairs cache. A checkpoint
    callback receives a JSON-serializable state; it owns atomic persistence.
    """
    if not isinstance(binding, str) or not binding:
        raise ValueError('A caller-provided immutable source binding is required')
    if type(capacity) is not int or not 1 <= capacity <= 1000:
        raise ValueError('capacity must be 1..1000')
    if type(quota) is not int or quota < 0 or quota*len(CATEGORIES) > capacity:
        raise ValueError('Invalid per-class quota')
    if method not in ('lazy', 'full'):
        raise ValueError('Only exact lazy or exhaustive greedy are supported')
    if type(checkpoint_interval) is not int or checkpoint_interval < 1:
        raise ValueError('Invalid checkpoint interval')
    guard = guard or (lambda: None)
    a, m = _key_views(keys)
    n = a.shape[1]
    if len(layers) != a.shape[0] or len(set(layers)) != len(layers):
        raise ValueError('Layer axis must be explicit and unique')
    if len(coords) != n or len(categories) != n or len(groups) != n:
        raise ValueError('Every row needs coordinate, category and group')
    mask = valid_rows(keys, value_valid, guard=guard)
    original_rows = np.flatnonzero(mask)
    local_coords = [tuple(coords[i]) for i in original_rows]
    local_categories = [str(categories[i]) for i in original_rows]
    local_groups = [str(groups[i]) for i in original_rows]
    counts = Counter(local_categories)
    if set(counts) != set(CATEGORIES) or any(counts[c] < quota for c in CATEGORIES):
        raise ValueError('Insufficient valid candidates for eight-class quota')
    if len(original_rows) == n:
        filtered = {'a': a, 'm': m}
    else:
        filtered = {'a': a[:, original_rows, :], 'm': m[:, original_rows, :]}
    engine = CoverageEngine(filtered, local_coords, local_categories, local_groups,
                            layers=layers, guard=guard, query_block=query_block,
                            candidate_block=candidate_block)
    size = len(original_rows)
    classes = sorted(CATEGORIES)
    config = {'schema': SCHEMA, 'binding': binding, 'source_count': n,
              'valid_count': size, 'capacity': capacity, 'quota': quota,
              'layers': list(layers), 'method': method}
    phase, next_initial = 'initial', 0
    gains = np.empty(size, np.float64)
    chosen, steps, heaps = [], [], {c: [] for c in classes}
    if resume_state is not None:
        if any(resume_state.get(k) != v for k, v in config.items()):
            raise ValueError('Checkpoint binding or geometry differs')
        phase = resume_state['phase']
        chosen = list(map(int, resume_state.get('chosen', [])))
        steps = list(resume_state.get('steps', []))
        if len(chosen) != len(steps) or len(set(chosen)) != len(chosen) or any(i < 0 or i >= size for i in chosen):
            raise ValueError('Invalid chosen checkpoint rows')
        if phase == 'initial':
            next_initial = int(resume_state['next_initial'])
            prefix = np.asarray(resume_state['initial_gains'], np.float64)
            if next_initial != len(prefix) or not 0 <= next_initial <= size or not np.isfinite(prefix).all() or chosen:
                raise ValueError('Invalid initial gains checkpoint')
            gains[:next_initial] = prefix
        elif phase == 'greedy':
            heaps = {c: [tuple(x) for x in resume_state['heaps'][c]] for c in classes}
            for heap in heaps.values(): heapq.heapify(heap)
            present = [int(x[1]) for heap in heaps.values() for x in heap]
            if len(set(present)) != len(present) or set(present) != set(range(size))-set(chosen):
                raise ValueError('Checkpoint heap does not match remaining rows')
            for i in chosen: engine.apply(i)
        else:
            raise ValueError('Unknown checkpoint phase')

    def save(state):
        if checkpoint is not None:
            guard()
            checkpoint({**config, **state})

    if phase == 'initial':
        for start in range(next_initial, size, candidate_block):
            guard()
            end = min(start+candidate_block, size)
            gains[start:end] = engine.gains(np.arange(start, end))
            if end == size or end//checkpoint_interval != start//checkpoint_interval:
                save({'phase':'initial', 'next_initial':end, 'initial_gains':gains[:end].tolist(),
                      'chosen':[], 'steps':[]})
        for i, gain in enumerate(gains):
            if not math.isfinite(float(gain)) or gain < 0: raise ValueError('Invalid initial gain')
            heaps[local_categories[i]].append((-float(gain), i, 0))
        for heap in heaps.values(): heapq.heapify(heap)
        save({'phase':'greedy', 'chosen':[], 'steps':[], 'heaps':heaps})

    def best(category, iteration):
        heap = heaps[category]
        while heap:
            upper, row, version = heapq.heappop(heap)
            if version == iteration:
                heapq.heappush(heap, (upper, row, version))
                return -upper, row
            try:
                gain = float(engine.gains([row])[0])
                if gain > -upper:
                    raise ArithmeticError('Exact lazy marginal bound increased')
            except BaseException:
                heapq.heappush(heap, (upper, row, version))
                raise
            heapq.heappush(heap, (-gain, row, iteration))
        return None

    while len(chosen) < min(capacity, size):
        guard()
        iteration = len(chosen)
        if iteration < quota*len(classes):
            allowed = [classes[iteration % len(classes)]]
        else:
            allowed = classes
        candidates = []
        for category in allowed:
            if method == 'lazy':
                pair = best(category, iteration)
            else:
                available = sorted(int(x[1]) for x in heaps[category])
                values = engine.gains(available) if available else []
                pair = max(((float(g), -i) for i, g in zip(available, values)), default=None)
                if pair is not None: pair = pair[0], -pair[1]
            if pair is not None:
                candidates.append((pair[0], pair[1], category))
        if not candidates: break
        gain, row, category = max(candidates, key=lambda x: (x[0], -x[1]))
        if iteration >= quota*len(classes) and gain <= 0:
            break
        if method == 'lazy':
            popped = heapq.heappop(heaps[category])
            if popped[1] != row: raise RuntimeError('Heap top changed unexpectedly')
        else:
            heap = heaps[category]
            heap[:] = [x for x in heap if x[1] != row]
            heapq.heapify(heap)
        engine.apply(row)
        chosen.append(row)
        steps.append({'selection_rank':iteration, 'source_row':int(original_rows[row]),
                      'coordinate':list(local_coords[row]), 'category':category, 'gain':gain})
        if checkpoint is not None and (len(chosen)%16 == 0 or len(chosen)==capacity):
            save({'phase':'greedy', 'chosen':chosen.copy(), 'steps':steps.copy(), 'heaps':heaps})
    if checkpoint is not None:
        save({'phase':'greedy', 'chosen':chosen.copy(), 'steps':steps.copy(), 'heaps':heaps})
    by_category = dict(Counter(local_categories[i] for i in chosen))
    return {'schema':SCHEMA, 'binding':binding, 'selected_indices':[int(original_rows[i]) for i in chosen],
            'steps':steps, 'selected_count':len(chosen), 'source_count':n,
            'valid_count':size, 'invalid_count':n-size, 'selected_by_category':by_category,
            'capacity':capacity, 'quota':quota, 'layers':list(layers),
            'method':method, 'candidate_gain_evaluations':engine.candidate_evaluations,
            'weighting':'eight categories, requests, within-request tokens, layers equally weighted',
            'coverage_excludes':'same request and same document group',
            'quota_order':classes, 'zero_gain_stop_after_quota':True}
