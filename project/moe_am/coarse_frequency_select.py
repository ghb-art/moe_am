"""Frequency-conditioned coarse selection over existing WildChat key traces.

The ``frequency`` here is an empirical *proxy*, not a production request
probability: a deterministic single token represents each different document
group in the same category.  No validation data or new model run is used.
The full paired a/m values remain in their original trace files.
"""
from __future__ import annotations

import math
import hashlib
from collections import Counter, defaultdict

import numpy as np

from .coarse_diverse_select import coordinate, exact_scores, key_norms
from .coarse_maxdiv_select import _feature_matrix

REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
SCHEMA = 'wildchat-frequency-conditioned-selection-v1'
SCREEN_MARGIN = 0.001


def _validate(keys, rows, guard):
    n = len(rows)
    if not n or set(keys) != {'a', 'm'} or any(
        np.asarray(keys[k]).dtype != np.float32 or
        np.asarray(keys[k]).shape != (25, n, 64) for k in ('a', 'm')
    ):
        raise ValueError('Expected nonempty FP32 a/m keys [25,N,64]')
    coords = [coordinate(r) for r in rows]
    if len(set(coords)) != n:
        raise ValueError('Duplicate coordinates')
    groups = {}
    for row in rows:
        if (not row.get('request_id') or not row.get('category') or
            not row.get('document_group') or not row.get('trace_path') or
            not row.get('trace_sha256') or not 1 <= int(row['decode_step']) <= 63):
            raise ValueError('Invalid original source coordinate or metadata')
        group, category = str(row['document_group']), str(row['category'])
        if group in groups and groups[group] != category:
            raise ValueError('A document group cannot span categories')
        groups[group] = category
    norms = key_norms(keys, guard)
    return coords, norms


def compute_frequency(keys, rows, *, affinity=0.4, block=1024, guard=lambda: None,
                      validation_groups=()):
    """Compute support/(eligible groups) using one canonical anchor per group.

    The candidate's own group is excluded.  For each remaining same-category
    group the lexicographically first (request_id, decode_step) is the anchor,
    so a group contributes at most once.  With no other group frequency is
    unobserved (NaN); it is not silently treated as probability zero.
    """
    if not math.isfinite(affinity) or not -1 <= affinity <= 1 or type(block) is not int or block < 1:
        raise ValueError('Invalid affinity or block')
    coords, norms = _validate(keys, rows, guard)
    excluded = set(map(str, validation_groups))
    if excluded.intersection(str(r['document_group']) for r in rows):
        raise ValueError('Validation group appears in construction pool')
    anchors = {}
    for i in sorted(range(len(rows)), key=lambda j: coords[j]):
        group = str(rows[i]['document_group'])
        anchors.setdefault(group, i)
    by_category = defaultdict(list)
    for group, i in anchors.items():
        by_category[str(rows[i]['category'])].append((group, i))
    for values in by_category.values():
        values.sort()
    features = _feature_matrix(keys, norms, guard)
    support = np.zeros(len(rows), dtype=np.int32)
    denominator = np.zeros(len(rows), dtype=np.int32)
    for category in sorted(by_category):
        anchor_rows = by_category[category]
        group_names = [g for g, _ in anchor_rows]
        indices = np.asarray([i for _, i in anchor_rows], dtype=np.int64)
        positions = {g: j for j, g in enumerate(group_names)}
        candidates = [i for i, row in enumerate(rows) if str(row['category']) == category]
        for start in range(0, len(candidates), block):
            guard()
            batch = np.asarray(candidates[start:start + block], dtype=np.int64)
            scores = features[batch] @ features[indices].T
            for j, i in enumerate(batch):
                own = positions[str(rows[int(i)]['document_group'])]
                scores[j, own] = -np.inf
                matches = scores[j] >= affinity
                close = np.flatnonzero(np.abs(scores[j] - affinity) <= SCREEN_MARGIN)
                if len(close):
                    # Do not cast FP64 boundary decisions back into scores' FP32.
                    matches[close] = exact_scores(keys, norms, int(i), indices[close]) >= affinity
                support[i] = int(np.count_nonzero(matches))
                denominator[i] = len(indices) - 1
    frequency = np.full(len(rows), np.nan, np.float64)
    np.divide(support, denominator, out=frequency, where=denominator > 0)
    return {'support': support, 'denominator': denominator, 'frequency': frequency,
            'anchors': [{'document_group': g, 'row': int(i), 'coordinate': coords[i],
                         'category': str(rows[i]['category'])} for g, i in sorted(anchors.items())],
            'affinity': float(affinity), 'norms': norms, 'features': features,
            'formula': 'same-category other-document-group anchor support / eligible groups',
            'frequency_is_production_probability': False}


def thresholds(frequency):
    frequency = np.asarray(frequency, dtype=np.float64)
    if not np.isfinite(frequency).all() or ((frequency < 0) | (frequency > 1)).any():
        raise ValueError('Frequency must be observed and in [0,1]')
    result = 0.2 + 0.7 * frequency
    # A zero support means the lower allowed threshold is strictly above 0.2.
    return np.maximum(result, np.nextafter(np.float64(0.2), np.float64(1.0)))


def select(keys, rows, *, source_manifest_sha256, capacity=2500, affinity=0.4,
           block=1024, guard=lambda: None, validation_groups=(),
           resume_state=None, checkpoint=None, checkpoint_every=100):
    """Choose up to capacity using candidate-specific threshold on admission.

    Categories take turns; within each category higher empirical support is
    considered first, followed by canonical source coordinates. A candidate
    is accepted iff every previously accepted row
    has cosine <= its own threshold.  Earlier rows are not retroactively tested
    against their thresholds: this directional rule is order-dependent.
    Every rejection has an FP64 witness; each admission checks all earlier rows
    in FP64.  It is a heuristic, not a proof of the maximum feasible bank size.
    """
    if type(capacity) is not int or not 1 <= capacity <= 2500:
        raise ValueError('Capacity must be an integer from 1 to 2500')
    if (not isinstance(source_manifest_sha256, str) or len(source_manifest_sha256) != 64
            or any(c not in '0123456789abcdef' for c in source_manifest_sha256)):
        raise ValueError('Expected source manifest SHA256')
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError('checkpoint_every must be a positive integer')
    stats = compute_frequency(keys, rows, affinity=affinity, block=block, guard=guard,
                              validation_groups=validation_groups)
    freq = stats['frequency']
    unknown = np.flatnonzero(~np.isfinite(freq))
    # Exclude unobserved frequency instead of inventing a zero-frequency value.
    known = np.flatnonzero(np.isfinite(freq))
    limit = np.full(len(rows), np.nan, np.float64)
    limit[known] = thresholds(freq[known])
    categories = sorted({str(row['category']) for row in rows})
    buckets = {category: sorted((int(i) for i in known if rows[int(i)]['category'] == category),
                                key=lambda i: (-float(freq[i]), coordinate(rows[i])))
               for category in categories}
    # Fixed round robin considers every available category once per round.
    order = []
    for offset in range(max((len(values) for values in buckets.values()), default=0)):
        for category in categories:
            if offset < len(buckets[category]):
                order.append(buckets[category][offset])
    freq_sha = hashlib.sha256(np.ascontiguousarray(freq).view(np.uint8)).hexdigest()
    binding = {'source_manifest_sha256': source_manifest_sha256, 'frequency_sha256': freq_sha,
               'capacity': capacity, 'affinity': float(affinity), 'candidate_count': len(rows)}
    selected, selected_records, rejected_count, position = [], [], 0, 0
    if resume_state is not None:
        if resume_state.get('binding') != binding:
            raise ValueError('Checkpoint identity differs')
        position = int(resume_state['position'])
        selected = list(map(int, resume_state['selected']))
        selected_records = list(resume_state['selected_records'])
        rejected_count = int(resume_state['rejected_count'])
        if (not 0 <= position <= len(order) or len(selected) != len(selected_records)
                or len(selected) > capacity or len(set(selected)) != len(selected)
                or not set(selected).issubset(set(order[:position])) or rejected_count < 0
                or len(selected) + rejected_count != position):
            raise ValueError('Invalid checkpoint state')
        for rank, (i, record) in enumerate(zip(selected, selected_records)):
            if (record.get('selection_rank') != rank or record.get('source_pool_row') != i
                    or coordinate(record) != coordinate(rows[i])):
                raise ValueError('Checkpoint representative identity differs')
    features, norms = stats.pop('features'), stats.pop('norms')
    selected_features = np.empty((capacity, features.shape[1]), dtype=np.float32)
    if selected:
        selected_features[:len(selected)] = features[np.asarray(selected, np.int64)]
    for pos in range(position, len(order)):
        i = order[pos]
        guard()
        if len(selected) == capacity:
            break
        nearest = None
        reject = False
        if selected:
            approximations = selected_features[:len(selected)] @ features[i]
            witness = int(np.argmax(approximations))
            if float(approximations[witness]) > limit[i]:
                value = float(exact_scores(keys, norms, i, [selected[witness]])[0])
                if value > limit[i]:
                    reject = True
            if not reject:
                exact = exact_scores(keys, norms, i, selected)
                nearest = float(exact.max())
                reject = nearest > limit[i]
        if reject:
            rejected_count += 1
        else:
            selected.append(i)
            selected_features[len(selected) - 1] = features[i]
            selected_records.append(dict(rows[i], selection_rank=len(selected) - 1,
                                         source_pool_row=i, frequency=float(freq[i]),
                                         frequency_support=int(stats['support'][i]),
                                         frequency_denominator=int(stats['denominator'][i]),
                                         similarity_threshold=float(limit[i]),
                                         nearest_when_selected=nearest))
        position = pos + 1
        if checkpoint is not None and (position % checkpoint_every == 0 or len(selected) == capacity):
            checkpoint({'binding': binding, 'position': position, 'selected': selected.copy(),
                        'selected_records': selected_records.copy(), 'rejected_count': rejected_count})
    selected_set = set(selected)
    processed = set(order[:position])
    def distribution(x):
        x = np.asarray(x, dtype=np.float64)
        return None if not len(x) else {
            'min': float(np.min(x)), 'p25': float(np.quantile(x, .25)),
            'median': float(np.median(x)), 'p75': float(np.quantile(x, .75)),
            'max': float(np.max(x))}
    candidate_audit = []
    for i, row in enumerate(rows):
        status = ('frequency_unknown' if not np.isfinite(freq[i]) else
                  'selected' if i in selected_set else
                  'rejected' if i in processed else 'not_processed_capacity')
        candidate_audit.append({'request_id': row['request_id'], 'decode_step': int(row['decode_step']),
                                'category': row['category'], 'document_group': row['document_group'],
                                'frequency': None if not np.isfinite(freq[i]) else float(freq[i]),
                                'support': int(stats['support'][i]),
                                'denominator': int(stats['denominator'][i]),
                                'similarity_threshold': None if not np.isfinite(limit[i]) else float(limit[i]),
                                'status': status})
    result = {'schema': SCHEMA, 'passed': True, 'model_revision': REVISION,
              'source_manifest_sha256': source_manifest_sha256,
              'capacity': capacity, 'selected_count': len(selected),
              'candidate_count': len(rows), 'excluded_frequency_unknown': len(unknown),
              'rejected_count': rejected_count,
              'processed_count': position,
              'capacity_reached': len(selected) == capacity,
              'selection_rule': 'category round robin; within category descending empirical frequency then canonical coordinate; candidate threshold only',
              'order_dependent': True, 'global_optimum_proven': False,
              'threshold_formula': 'max(nextafter(0.2,1), 0.2 + 0.7 * frequency)',
              'frequency_formula': stats['formula'], 'frequency_is_production_probability': False,
              'frequency_affinity': float(affinity),
              'frequency_affinity_note': '0.4 is a configurable, unvalidated proxy default, not a learned or externally calibrated bandwidth',
              'anchor_rule': 'first canonical token per same-category document group; exclude own group',
              'anchors': stats['anchors'],
              'frequency_distribution': distribution(freq[known]),
              'threshold_distribution': distribution(limit[known]),
              'fewer_than_capacity_reason': ('frequency_unknown_and_or_greedy_rejections' if len(selected) < capacity else None),
              'similarity': 'FP64 mean of 25 attention and 25 MoE normalized-key cosines',
              'candidate_by_category': dict(Counter(str(row['category']) for row in rows)),
              'selected_by_category': dict(Counter(str(rows[i]['category']) for i in selected)),
              'rejected_by_category': dict(Counter(str(rows[i]['category']) for i in order[:position] if i not in selected_set)),
              'unknown_by_category': dict(Counter(str(rows[int(i)]['category']) for i in unknown)),
              'capacity_truncated': position < len(order) and len(selected) == capacity,
              'categories_without_selected': [c for c in categories if not any(rows[i]['category'] == c for i in selected)],
              'representatives': selected_records, 'candidate_audit': candidate_audit}
    return result
