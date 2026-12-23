"""Choose fixed per-layer prefetch prefixes from demand-path observations."""

from collections import Counter
from math import ceil
from statistics import fmean
from unittest.mock import patch

from paper80_v2.resident import _derive

from .residual_prefetch_balance_runtime import diagnosis, measure_forecast, native_states


LAYERS = tuple(range(2, 27))
RANKS = tuple(range(1, 7))


def forecast_snapshot(cache, step, layer, actual):
    event = cache.coordinator.events.get((step, layer))
    ranked = event['ranked_prediction_ids'] if event is not None else ()
    states = native_states(cache, layer, dict.fromkeys((*actual, *ranked)))
    return dict(step=step, layer=layer, states={e: states[e] for e in actual},
                forecast_states={e: states[e] for e in ranked})


# Add the snapshot at the existing diagnostic checkpoint, after the timing
# probe installs its model markers. A wrapper installed before the probe
# would hide the original layer source from the probe's frozen edit sites.
shadow_diagnosis = _derive(diagnosis.__wrapped__, (
    ('                native_ready.append(dict(step=timeline.step, layer=layer,\n'
     '                                         states=native_states(view.cache, layer, cpu_ids)))',
     '                native_ready.append(forecast_snapshot(view.cache, timeline.step, layer, cpu_ids))'),
), forecast_snapshot=forecast_snapshot)


def measure_shadow(*args, **kwargs):
    with patch.dict(measure_forecast.__globals__, diagnosis=shadow_diagnosis):
        return measure_forecast(*args, method='prediction_only', probes=True, **kwargs)


def profile(result):
    """Estimate which rank could cover exposed demand wait, without a speculative copy."""
    copies = [r for r in result['transfers'] if r['phase'] == 'decode']
    if any(r['kind'] != 'demand' for r in copies):
        raise ValueError('The rank calibration must use demand-only expert weights')
    times = sorted(round(r['gpu_stream_ms']*1e6) for r in copies if r['gpu_stream_ms'] > 0)
    copy_ns = times[ceil(.75*len(times))-1] if times else 0
    diagnosis = result['_diagnosis']
    targets = {(r['step'], r['layer']): r for r in diagnosis['native']}
    stats = {(l, rank): Counter() for l in LAYERS for rank in RANKS}
    for event in result['gate_events']:
        key = event['step'], event['target']
        target = targets[key]
        ready = target['forecast_states']
        ranked = event['ranked_prediction_ids']
        native = target['states']
        missing = sum(state == 'missing' for state in native.values())
        exposed = min(copy_ns, target['explicit_wait_ns']//missing) if missing else 0
        lead = event['native_gate_cpu_ns']-event['cpu_ready_ns']
        missing_prefix = 0
        for rank in RANKS:
            s = stats[key[1], rank]
            s['events'] += 1
            if len(ranked) < rank:
                s['no_forecast'] += 1
                continue
            expert = ranked[rank-1]
            actual = expert in native
            s['true_ids'] += actual
            if lead <= 0 or expert not in ready:
                s['late_or_unobserved'] += 1
                continue
            state = ready[expert]
            s[f'state_{state}'] += 1
            if state != 'missing':
                continue
            missing_prefix += 1
            s['true_missing'] += actual
            if not copy_ns or lead < missing_prefix*copy_ns:
                continue
            s['window_fits'] += 1
            s['window_fits_true_miss'] += actual
            s['saved_wait_proxy_ns'] += exposed if actual else 0
            s['unused_copy_proxy_ns'] += 0 if actual else copy_ns
    fields = ('events', 'no_forecast', 'true_ids', 'late_or_unobserved', 'state_ready', 'state_inflight',
              'state_missing', 'true_missing', 'window_fits', 'window_fits_true_miss',
              'saved_wait_proxy_ns', 'unused_copy_proxy_ns')
    return dict(copy_p75_ns=copy_ns, ranks=[dict(layer=l, rank=r, **{key: s[key] for key in fields})
                for (l, r), s in stats.items()])


def choose_prefixes(values, total):
    """Maximize the summed prefix utility at a fixed total candidate count."""
    frontier = {0: (0., ())}
    for scores in values:
        prefix = [0.]
        for value in scores:
            prefix.append(prefix[-1]+value)
        next_frontier = {}
        for used, (value, caps) in frontier.items():
            for cap, added in enumerate(prefix[:total-used+1]):
                n = used+cap
                option = (value+added, (*caps, cap))
                if n not in next_frontier or option > next_frontier[n]:
                    next_frontier[n] = option
        frontier = next_frontier
    return list(frontier[total][1])


def allocations(rows, reference):
    rank_maps = [{(r['layer'], r['rank']): r for r in row['ranks']} for row in rows]
    keys = tuple((layer, rank) for layer in LAYERS for rank in RANKS)
    if not rank_maps or any(tuple(r) != keys for r in rank_maps):
        raise ValueError('Incomplete per-rank calibration data')
    fields = ('true_ids', 'late_or_unobserved', 'state_ready', 'state_inflight', 'state_missing',
              'true_missing', 'window_fits', 'window_fits_true_miss', 'saved_wait_proxy_ns', 'unused_copy_proxy_ns')
    ranks = []
    for layer, rank in keys:
        window = [r[layer, rank] for r in rank_maps]
        metrics = {f: fmean(r[f]/r['events'] for r in window) for f in fields}
        ranks.append(dict(layer=layer, rank=rank, events=sum(r['events'] for r in window), **metrics,
                          priority=metrics['saved_wait_proxy_ns']-metrics['unused_copy_proxy_ns']))
    values = [[r['priority'] for r in ranks if r['layer'] == layer] for layer in LAYERS]
    caps = {'fixed': list(reference), 'uniform2': [2]*len(LAYERS)}
    caps.update({f'layer{total}': choose_prefixes(values, total) for total in (25, 50, 75)})
    return dict(caps=caps, calibration=ranks)
