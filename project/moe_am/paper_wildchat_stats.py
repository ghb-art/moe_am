"""Request- and layer-equal statistics for the frozen WildChat evaluation.

Inputs are request summaries, not individual Token events.  Empty layers are
missing, never imputed as zero.  Bootstrap units are consecutive requests in
each category, preserving a portion of the fixed stream's dependence.
"""
from __future__ import annotations

import math
import random
import statistics

CATEGORIES = ('knowledge', 'math', 'code', 'writing', 'summary',
              'translation', 'planning', 'chat')
LAYERS = tuple(range(1, 27))
METRICS = ('recall', 'exact', 'fallback')


def require_full_cohort(rows, *, per_category=200):
    """Do not publish a partial stream as the frozen 1,600-request result."""
    from collections import Counter
    counts = Counter(r.get('category') for r in rows)
    ids = [r.get('request_id') for r in rows]
    if (type(per_category) is not int or per_category <= 0 or
            counts != Counter({c: per_category for c in CATEGORIES}) or
            any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids)):
        raise ValueError('Incomplete, duplicate or invalid category cohort')
    category_sequence = [r['category'] for r in rows]
    expected = [c for c in CATEGORIES for _ in range(per_category)]
    if category_sequence != expected:
        raise ValueError('Request stream differs from frozen category order')
    return True


def _value(row, layer, metric, scope):
    entry = row.get('layers', {}).get(str(layer), {}).get(scope, {})
    n = entry.get('n', 0)
    if type(n) is not int or n < 0:
        raise ValueError('Invalid event count')
    if n == 0:
        return None
    x = entry.get(metric)
    if not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1:
        raise ValueError(f'Invalid {scope} {metric} for layer {layer}')
    return float(x)


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def summarize(rows, *, scope='main'):
    """Return per-category, per-layer and class-equal aggregate statistics."""
    if scope not in ('main', 'first_decode'):
        raise ValueError('Invalid decode scope')
    ids = [row['request_id'] for row in rows]
    if len(set(ids)) != len(ids) or any(r['category'] not in CATEGORIES for r in rows):
        raise ValueError('Duplicate ID or invalid category')
    by_layer, by_category = [], []
    for category in CATEGORIES:
        group = [r for r in rows if r['category'] == category]
        for layer in LAYERS:
            line = dict(category=category, layer=layer, requests=len(group))
            for metric in METRICS:
                values = [_value(r, layer, metric, scope) for r in group]
                line[metric] = _mean(values)
                line[metric + '_valid_requests'] = sum(v is not None for v in values)
            by_layer.append(line)
        line = dict(category=category, requests=len(group))
        for metric in METRICS:
            # Within each request average the 26 physical layers, then give
            # each request one vote, even if its decode is short.
            request_means = [_mean([_value(r, layer, metric, scope) for layer in LAYERS])
                             for r in group]
            line[metric] = _mean(request_means)
            line[metric + '_valid_requests'] = sum(v is not None for v in request_means)
        by_category.append(line)
    global_layers = []
    for layer in LAYERS:
        parts = [r for r in by_layer if r['layer'] == layer]
        line = dict(layer=layer)
        for metric in METRICS:
            line[metric] = _mean([r[metric] for r in parts])
            line[metric + '_valid_categories'] = sum(r[metric] is not None for r in parts)
        global_layers.append(line)
    overall = {metric: _mean([r[metric] for r in by_category]) for metric in METRICS}
    overall.update(scope=scope, requests=len(rows), categories_with_requests=sum(bool(r['requests']) for r in by_category))
    return dict(overall=overall, by_category=by_category, by_layer=by_layer,
                global_layers=global_layers)


def _percentile(values, p):
    values = sorted(values)
    x = (len(values) - 1) * p
    lo, hi = int(x), min(int(x) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


def paired_block_bootstrap(left, right, *, draws=2000, seed=17, block_size=40, scope='main'):
    """Paired B-minus-A, resampling consecutive blocks independently by class.

    Call with input in the frozen stream order. The result is descriptive for
    that stream; it does not model the different cache evolution of a new one.
    """
    if len(left) != len(right) or draws <= 0 or block_size <= 0:
        raise ValueError('Invalid paired input or bootstrap parameters')
    if [(r['request_id'], r['category']) for r in left] != [(r['request_id'], r['category']) for r in right]:
        raise ValueError('Paired request identity or order differs')
    # Compute per-request paired differences once; recomputing 26 layers for
    # all 2,000 resamples would dominate the reporting phase.
    pairs = []
    for a, b in zip(left, right):
        item = {'category': a['category']}
        for metric in METRICS:
            differences = []
            for layer in LAYERS:
                x, y = _value(a, layer, metric, scope), _value(b, layer, metric, scope)
                if x is not None and y is not None:
                    differences.append(y - x)
            item[metric] = _mean(differences)
        pairs.append(item)
    blocks = {}
    for category in CATEGORIES:
        group = [p for p in pairs if p['category'] == category]
        if not group:
            raise ValueError('Each category must be present')
        blocks[category] = [group[i:i + block_size] for i in range(0, len(group), block_size)]
    def estimate(sample, metric):
        by_cat = []
        for category in CATEGORIES:
            by_cat.append(_mean([row[metric] for row in sample[category]]))
        return _mean(by_cat) if all(x is not None for x in by_cat) else None
    observed = {c: [p for block in blocks[c] for p in block] for c in CATEGORIES}
    rng = random.Random(seed)
    samples = {m: [] for m in METRICS}
    for _ in range(draws):
        sample = {c: [p for _ in blocks[c] for p in rng.choice(blocks[c])] for c in CATEGORIES}
        for metric in METRICS:
            v = estimate(sample, metric)
            if v is not None:
                samples[metric].append(v)
    return {m: dict(difference=estimate(observed, m),
                    ci95=([_percentile(samples[m], .025), _percentile(samples[m], .975)] if samples[m] else None),
                    valid_draws=len(samples[m]), draws=draws, seed=seed, block_size=block_size)
            for m in METRICS}
