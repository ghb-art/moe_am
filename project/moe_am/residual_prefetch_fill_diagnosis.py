"""Rank reserve candidates and distinguish physical idle time from usable copy windows."""

from collections import Counter
from contextlib import contextmanager
from math import ceil
from statistics import fmean
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import gap80_analysis, gap80_probe, gap80_stream_occupancy, prefetch_ready_probe
from . import residual_layer_topk_profile as prior


MAX_EXTRA = 22
SIX = [6]*len(prior.LAYERS)
RANKS = tuple(range(1, 9))
wide_snapshot = _derive(prior.forecast_snapshot, (("event['ranked_prediction_ids']", "event['prefetch_ids']"),))
wide_shadow = _derive(prior.diagnosis.__wrapped__, (
    ('                native_ready.append(dict(step=timeline.step, layer=layer,\n'
     '                                         states=native_states(view.cache, layer, cpu_ids)))',
     '                native_ready.append(wide_snapshot(view.cache, timeline.step, layer, cpu_ids))'),
), wide_snapshot=wide_snapshot)
profile = _derive(prior.profile, (("event['ranked_prediction_ids']", "event['prefetch_ids']"),), RANKS=RANKS)


def measure_shadow(*args, **kwargs):
    with patch.dict(prior.measure_forecast.__globals__, diagnosis=wide_shadow):
        return prior.measure_forecast(*args, method='prediction_only', probes=True, **kwargs)


def allocate(rows):
    maps = [{(x['layer'], x['rank']): x for x in row['ranks']} for row in rows]
    ranks, values = [], []
    for layer in prior.LAYERS:
        scores = []
        for rank in RANKS:
            samples = [m[layer, rank] for m in maps]
            counts = ('true_ids','state_ready','state_missing','window_fits','window_fits_true_miss',
                      'saved_wait_proxy_ns','unused_copy_proxy_ns')
            metrics = {k: fmean(x[k]/x['events'] for x in samples) for k in counts}
            ranks.append(dict(layer=layer, rank=rank, **metrics))
            if rank > 6 and layer != 2:
                scores.append(metrics['saved_wait_proxy_ns'])
        values.append(scores)
    chosen = prior.choose_prefixes(values, MAX_EXTRA)
    for i, scores in enumerate(values):
        while chosen[i] and scores[chosen[i]-1] <= 0:
            chosen[i] -= 1
    return dict(widths=[6+n for n in chosen], ranks=ranks)


class Probe(gap80_probe.RequestProbe):
    resolve = _derive(gap80_probe.RequestProbe.resolve, (
        ("    predictions = {(p['step'], p['layer']): p for p in result['prediction_events']}", ''),
        ("    _check(set(predictions) == expected == {(g['step'], g['target']) for g in result['gate_events']}\n"
         "           and len(result['prediction_events']) == len(result['gate_events']) == len(expected),",
         "    _check(expected == {(g['step'], g['target']) for g in result['gate_events']}\n"
         "           and len(result['gate_events']) == len(expected),"),
        ("        ranked = list(event['schedule_ids'])", "        ranked = list(event['prefetch_ids'])"),
        ('        p = predictions[key]\n', ''),
        ("        _check(len(ranked) == len(set(ranked)) == 6 and set(ranked) == set(p['ids']),",
         "        _check(len(ranked) == len(set(ranked)) and len(ranked) in (0, 6, 7, 8),"),
        ("                              worker_ready_ns=p.get('cpu_result_ready_ns'), enqueue_ns=p.get('enqueued_ns'),\n"
         "                              worker_start_ns=p.get('worker_started_ns'), ingest_ns=event['owner_ingest_ns'],",
         "                              ingest_ns=event['owner_ingest_ns'],"),
    ))


@contextmanager
def capture(ctx, prefetch, *, rid):
    with Probe(ctx, rid).installed() as timing, prefetch_ready_probe.installed(ctx) as ready:
        yield timing, ready


def diagnostics(measurements, result):
    probe, ready = measurements
    trace = probe.resolve(result)
    observed = ready.finish(result['decode_steps'])
    copy_ms = sorted(round(row['gpu_ms'] * 1e6) for row in trace['copies']
                     if row['phase'] == 'decode' and row['gpu_ms'] > 0)
    p75 = copy_ms[ceil(.75*len(copy_ms))-1] if copy_ms else 0
    occupancy = gap80_stream_occupancy.intervals(trace['copies'], p75, p75)
    bounds_valid = trace['clock']['valid'] and all(
        type(row[k]) is int for row in trace['copies']
        for k in ('start_lo_ns', 'start_hi_ns', 'end_lo_ns', 'end_hi_ns'))
    safe_idle = gap80_analysis._timelines(trace)[2] if bounds_valid else None
    actual = {(x['step'], x['layer'], x['expert']): x for x in observed['events']}
    layers = {layer: Counter() for layer in prior.LAYERS}
    for event in trace['forecasts']:
        layer = event['layer']
        stats = layers[layer]
        stats['events'] += 1
        if event['ready_ns'] >= event['cutoff_ns']:
            stats['id_late'] += 1
        observed_missing = event['missing_ids'] or []
        unstarted = any(event['actions'].get(e) not in ('started', 'merged_inflight', 'merged_ready')
                        for e in observed_missing)
        if safe_idle is not None and p75 and event['ready_ns'] < event['cutoff_ns']:
            end = event['cutoff_ns']
            first = event['ready_ns']
            longest, _ = safe_idle.gaps(first, end)
            stats['window_can_fit'] += longest >= p75
            inspected = event['inspect_end_ns']
            if inspected is not None and inspected < end:
                start = max(first, inspected)
                gap, _ = safe_idle.gaps(start, end)
                stats['potential_gap_unstarted_miss'] += gap >= p75 and unstarted
                stats['gap_no_observed_missing'] += gap >= p75 and not observed_missing
        native = set(event['native_ids'])
        for rank, expert in enumerate(event['ranked_ids'], 1):
            key = event['step'], layer, expert
            if key not in actual:
                continue
            copy = actual.pop(key)
            stats['copies'] += 1
            stats['ready'] += copy['ready']
            stats['ready_and_selected'] += copy['ready'] and expert in native
            if rank > 6:
                stats['reserve_copies'] += 1
                stats['reserve_ready'] += copy['ready']
                stats['reserve_ready_and_selected'] += copy['ready'] and expert in native
    if actual or observed['total'] != sum(s['copies'] for s in layers.values()):
        raise ValueError('Diagnostic copies did not reconcile with forecast rank')
    return dict(layers=[dict(layer=l, **s) for l, s in layers.items()], occupancy=occupancy,
                copy_p75_ns=p75, clock_valid=bool(bounds_valid), clock_reason=trace['clock']['reason'])


def measure_gaps(rid, *args, **kwargs):
    with patch.dict(prior.measure_forecast.__globals__, diagnosis=lambda ctx, prefetch: capture(ctx, prefetch, rid=rid),
                    finish_diagnosis=lambda measured, result: measured):
        result = prior.measure_forecast(*args, probes=True, **kwargs)
    result['_diagnosis'] = diagnostics(result['_diagnosis'], result)
    return result
