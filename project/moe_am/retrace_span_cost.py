"""Calibrate a time objective on a prefix. No future labels enter the live scheduler."""
from collections import Counter
from math import isfinite

N = 26
CAL = 32
OLD = (3, 6, 9, 12, 15, 18, 22, 26)
CONTROLS = {'g1': (N,), 'g8': OLD, 'g26': tuple(range(1, N + 1))}


def interval_costs(waits, overhead):
    """waits[first][target] in ms. Both axes are zero based."""
    if not isfinite(overhead) or overhead < 0:
        raise ValueError('Invalid exposed overhead')
    edges = {}
    for first, row in enumerate(waits):
        if len(row) != len(waits):
            raise ValueError('Expected a square time matrix')
        total = overhead
        for last in range(first, len(row)):
            if not isfinite(row[last]) or row[last] < 0:
                raise ValueError('Invalid wait estimate')
            total += row[last]
            edges[first, last + 1] = float(total)
    return edges


def optimize(waits, overhead):
    """Shortest path on the ordered layers. Return all group counts for audit."""
    n = len(waits)
    if not n:
        raise ValueError('Empty decoder')
    edges = interval_costs(waits, overhead)
    frontier = {0: (0., ())}
    candidates = []
    for count in range(1, n + 1):
        frontier = {j: min((cost + edges[i, j], ends + (j,))
                           for i, (cost, ends) in frontier.items() if i < j)
                    for j in range(count, n + 1)}
        cost, ends = frontier[n]
        candidates.append(dict(groups=count, ends=list(ends), cost_ms=cost))
    return min(candidates, key=lambda x: (x['cost_ms'], x['groups'])), candidates, edges


def starts(ends):
    return [i for i, j in zip((0,) + tuple(ends[:-1]), ends, strict=True) for _ in range(i, j)]


def estimate(misses, actual, offsets, overhead):
    """Fit wait ~= request-layer intercept + b * misses + effect[offset].

    Center paired observations within (request, physical layer). Offset 0 is
    reference. Residualizing against offset means isolates incremental misses.
    Only missed-expert price is constrained nonnegative. A longer lead can hurt.
    """
    import numpy as np
    def centered(x):
        return x - x.mean(axis=0, keepdims=True)
    if actual.shape != misses.shape or offsets.shape != actual.shape[::2]:
        raise ValueError('Unpaired layer observations')
    # Include every offset 1..25 in the design. No extrapolation of a slope.
    z = centered(np.eye(N)[offsets][:, :, 1:])
    x, y = centered(misses), centered(actual)
    coeff, _, rank, _ = np.linalg.lstsq(z.reshape(-1, N-1),
        np.column_stack((x.mean(axis=1).ravel(), y.mean(axis=1).ravel())), rcond=None)
    if rank != N - 1:
        raise ValueError('Controls do not identify all lead offsets')
    u = x - (z @ coeff[:, 0])[:, None, :]
    v = y - (z @ coeff[:, 1])[:, None, :]
    xx = float((u*u).sum())
    if xx <= 0:
        raise ValueError('No miss-count variation after controlling for distance')
    raw = float((u*v).sum()) / xx
    price = max(0., raw)
    shift = np.r_[0., coeff[:, 1] - price * coeff[:, 0]]
    fit = price * misses + shift[offsets][:, None, :]
    intercept = (actual - fit).mean(axis=0)
    rmse = float(np.mean((actual - fit - intercept)**2)**.5)
    return dict(raw_miss_ms=raw, miss_ms=price, offset_ms=shift.tolist(),
                intercept_ms=intercept.mean(axis=0).tolist(), paired_rmse_ms=rmse,
                raw_overhead_ms=float(overhead), overhead_ms=max(0., float(overhead)))


def fit(arms, calibration, ids):
    """Use only prefix rows, even when an 80-request diagnostic is available."""
    import numpy as np
    if len(ids) != CAL or len(set(ids)) != CAL:
        raise ValueError('Expected 32 unique calibration prompts')
    def rows(key):
        data = arms[key][:CAL]
        if [r['id'] for r in data] != ids or any(r['decode_steps'] != 64 for r in data):
            raise ValueError('Changed calibration prompts or trajectory lengths')
        return data
    a, b = rows('shadow/g1'), rows('shadow/g26')
    for x, y in zip(a, b, strict=True):
        if (x['decode_prefetch_copies'] or y['decode_prefetch_copies']
                or x['decode_demand_copies'] != y['decode_demand_copies']
                or x['prefill_demand_copies'] != y['prefill_demand_copies']):
            raise ValueError('Shadow arms must use the same demand-only physical copies')
    overheads = np.array([(y['decode_ms'] - x['decode_ms']) / (64 * (N-1))
                          for x, y in zip(a, b, strict=True)])
    with np.load(calibration, allow_pickle=False) as f:
        hits = f['hits']
        if hits.shape != (CAL * 63, N, N) or not np.all((hits >= 0) & (hits <= 6)):
            raise ValueError('Expected an audited all-start hit table')
        misses = 6. - hits.reshape(CAL, 63, N, N).mean(axis=1)
    def observed(r):
        data = r['span']
        if data['steps'] != 64 or data['totals']['unknown_dependencies']:
            raise ValueError('Cannot price unidentified copy dependencies')
        return [layer['weight_wait_us'] / 64000. for layer in data['layers'][1:]]
    actual = np.array([[observed(r) for r in rows('probe/' + name)] for name in CONTROLS])
    # Measured hits include first decode, aligned with the actual measured waits.
    real_misses = np.array([[[6. - layer['hits']/64 for layer in r['span']['layers'][1:]]
                     for r in rows('probe/' + name)] for name in CONTROLS])
    offsets = np.arange(N) - np.array([starts(ends) for ends in CONTROLS.values()])

    def solve(indices):
        model = estimate(real_misses[:, indices], actual[:, indices], offsets, overheads[indices].mean())
        # Counterfactual hits are known for D1+ only. A common history was held
        # fixed for those probes. Each live layout has its own independent LRU.
        mean = misses[indices].mean(axis=0)
        wait = [[max(0., model['intercept_ms'][j] + model['miss_ms'] * mean[i, j]
                     + model['offset_ms'][j-i]) if i <= j else None for j in range(N)] for i in range(N)]
        best, frontier, edges = optimize(wait, model['overhead_ms'])
        base = sum(edges[i, j] for i, j in zip((0, *OLD[:-1]), OLD, strict=True))
        return dict(**model, **best, by_count=frontier, reference_cost_ms=base,
                    predicted_change_ms=best['cost_ms'] - base, predicted_wait_ms=wait,
                    intervals=[dict(first=i+1, last=j, cost_ms=v) for (i,j),v in edges.items()])
    indices = np.arange(CAL)
    fitted = solve(indices)
    omit = [solve(np.delete(indices, i))['ends'] for i in indices]
    fitted.update(calibration_ids=ids, paired_overhead_ms=overheads.tolist(),
        leave_one_out_counts=dict(Counter(map(len, omit))),
        leave_one_out_identical=omit.count(fitted['ends']),
        observed_wait_ms={k: float(v.sum(axis=-1).mean()) for k,v in zip(CONTROLS, actual, strict=True)},
        cost_scope='exposed incremental handoff + retrieval + history and weight wait, not absolute decode',
        first_step='All steps in measured costs. D1+ in frozen counterfactual hit table.')
    return fitted
