"""Draft lazy selector with exact single-row arithmetic in shared tiles.

This independent implementation is not used by the running experiment.
It accepts the original checkpoint state for testing, but a production owner
would still need a separately bound source/receipt and released old worker.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter

import numpy as np

from .exact_blocked import original_row_gains_with_shared_queries, refresh_heap_best
from moe_am.coarse1000_layer1_select import CoverageEngine, SCHEMA, valid_rows
from moe_am.coarse_selection import _key_views
from moe_am.wildchat_bank import CATEGORIES


def select_blocked(keys, coords, categories, groups, *, value_valid, binding,
                   layers=tuple(range(1, 27)), capacity=1000, quota=25,
                   guard=None, query_block=256, candidate_block=64,
                   resume_state=None, checkpoint=None, checkpoint_interval=512):
    """Same candidate rules and checkpoint geometry as the original lazy path."""
    if not isinstance(binding, str) or not binding:
        raise ValueError('A caller-provided immutable source binding is required')
    if type(capacity) is not int or not 1 <= capacity <= 1000:
        raise ValueError('capacity must be 1..1000')
    if type(quota) is not int or quota < 0 or quota * len(CATEGORIES) > capacity:
        raise ValueError('Invalid per-class quota')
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
    filtered = {'a':a, 'm':m} if len(original_rows) == n else {
        'a':a[:, original_rows, :], 'm':m[:, original_rows, :]}
    engine = CoverageEngine(filtered, local_coords, local_categories, local_groups,
                            layers=layers, guard=guard, query_block=query_block,
                            candidate_block=candidate_block)
    size, classes = len(original_rows), sorted(CATEGORIES)
    config = {'schema':SCHEMA, 'binding':binding, 'source_count':n,
              'valid_count':size, 'capacity':capacity, 'quota':quota,
              'layers':list(layers), 'method':'lazy'}
    phase, next_initial = 'initial', 0
    gains = np.empty(size, np.float64)
    chosen, steps, heaps = [], [], {name:[] for name in classes}
    if resume_state is not None:
        if any(resume_state.get(k) != v for k, v in config.items()):
            raise ValueError('Checkpoint binding or geometry differs')
        phase = resume_state['phase']
        chosen = list(map(int, resume_state.get('chosen', [])))
        steps = list(resume_state.get('steps', []))
        if (len(chosen) != len(steps) or len(set(chosen)) != len(chosen)
                or any(i < 0 or i >= size for i in chosen)):
            raise ValueError('Invalid chosen checkpoint rows')
        if phase == 'initial':
            next_initial = int(resume_state['next_initial'])
            prefix = np.asarray(resume_state['initial_gains'], np.float64)
            if (next_initial != len(prefix) or not 0 <= next_initial <= size
                    or not np.isfinite(prefix).all() or chosen):
                raise ValueError('Invalid initial gains checkpoint')
            gains[:next_initial] = prefix
        elif phase == 'greedy':
            heaps = {name:[tuple(x) for x in resume_state['heaps'][name]] for name in classes}
            for heap in heaps.values(): heapq.heapify(heap)
            present = [int(x[1]) for heap in heaps.values() for x in heap]
            if len(set(present)) != len(present) or set(present) != set(range(size)) - set(chosen):
                raise ValueError('Checkpoint heap does not match remaining rows')
            for row in chosen: engine.apply(row)
        else:
            raise ValueError('Unknown checkpoint phase')

    def save(value):
        if checkpoint is not None:
            guard(); checkpoint({**config, **value})

    if phase == 'initial':
        for start in range(next_initial, size, candidate_block):
            guard(); end = min(start + candidate_block, size)
            gains[start:end] = engine.gains(np.arange(start, end))
            if end == size or end // checkpoint_interval != start // checkpoint_interval:
                save({'phase':'initial', 'next_initial':end, 'initial_gains':gains[:end].tolist(),
                      'chosen':[], 'steps':[]})
        for row, gain in enumerate(gains):
            if not math.isfinite(float(gain)) or gain < 0: raise ValueError('Invalid initial gain')
            heaps[local_categories[row]].append((-float(gain), row, 0))
        for heap in heaps.values(): heapq.heapify(heap)
        save({'phase':'greedy', 'chosen':[], 'steps':[], 'heaps':heaps})

    while len(chosen) < min(capacity, size):
        guard(); iteration = len(chosen)
        allowed = [classes[iteration % len(classes)]] if iteration < quota * len(classes) else classes
        candidates = []
        for category in allowed:
            pair = refresh_heap_best(heaps[category], iteration,
                lambda rows: original_row_gains_with_shared_queries(engine, rows), candidate_block)
            if pair is not None: candidates.append((pair[0], pair[1], category))
        if not candidates: break
        gain, row, category = max(candidates, key=lambda x:(x[0], -x[1]))
        if iteration >= quota * len(classes) and gain <= 0: break
        if heapq.heappop(heaps[category])[1] != row: raise RuntimeError('Heap top changed unexpectedly')
        engine.apply(row); chosen.append(row)
        steps.append({'selection_rank':iteration, 'source_row':int(original_rows[row]),
                      'coordinate':list(local_coords[row]), 'category':category, 'gain':gain})
        if checkpoint is not None and (len(chosen) % 16 == 0 or len(chosen) == capacity):
            save({'phase':'greedy', 'chosen':chosen.copy(), 'steps':steps.copy(), 'heaps':heaps})
    if checkpoint is not None:
        save({'phase':'greedy', 'chosen':chosen.copy(), 'steps':steps.copy(), 'heaps':heaps})
    return {'schema':SCHEMA, 'binding':binding,
            'selected_indices':[int(original_rows[i]) for i in chosen], 'steps':steps,
            'selected_count':len(chosen), 'source_count':n, 'valid_count':size,
            'invalid_count':n-size, 'selected_by_category':dict(Counter(local_categories[i] for i in chosen)),
            'capacity':capacity, 'quota':quota, 'layers':list(layers), 'method':'lazy',
            'candidate_gain_evaluations':engine.candidate_evaluations,
            'weighting':'eight categories, requests, within-request tokens, layers equally weighted',
            'coverage_excludes':'same request and same document group', 'quota_order':classes,
            'zero_gain_stop_after_quota':True}
