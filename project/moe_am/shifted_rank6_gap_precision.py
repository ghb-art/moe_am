"""Count correct and incorrect short-window candidates in the frozen wait trace."""

from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json

from . import shifted_rank6_wait_causes as archived
from .common import atomic_json, read_json, sha_file
from .shifted_rank6_wait_readback import refine


def inspect():
    receipt = read_json(archived.DIRECTORY/'measurement.json')
    archived.previous.checked_outputs(archived.DIRECTORY, receipt['files'])
    cfg = read_json(archived.DIRECTORY/'config.json')
    slots = [None] * cfg['cases'][archived.FORMAT]['expert_slots']
    resident = set()
    totals, layers = defaultdict(Counter), defaultdict(Counter)
    requests = []
    for index, rid in enumerate(cfg['cases'][archived.FORMAT]['ids']):
        path = archived.DIRECTORY/'waits'/archived.FULL/f'{index:03d}.json.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            trace = json.load(stream)
        if trace['id'] != rid or not trace['copy_bounds_valid']:
            raise ValueError('A frozen request has the wrong identity or an unusable copy clock')
        refine(trace)
        # The frozen diagnostic starts cold and retains the physical slots
        # across these eight requests. Read each copy in submission order.
        copies = trace['copies']
        started = {(c['origin_step'], c['layer'], c['expert']) for c in copies if c['kind'] == 'prefetch'}
        truth = {(d['step'], d['layer']): set(d['ids']) for d in trace['native_demands']}
        misses = {(m['step'], m['layer'], m['expert']): m for m in trace['misses']}
        from .shifted_rank6_wait_readback import Gaps

        gaps = Gaps(copies)
        cursor, counts = 0, defaultdict(Counter)

        def restore_until(now):
            nonlocal cursor
            while cursor < len(copies) and copies[cursor]['submitted_ns'] <= now:
                c = copies[cursor]
                slot, key = c['slot'], (c['layer'], c['expert'])
                if slots[slot] is not None:
                    resident.remove(slots[slot])
                if key in resident:
                    raise ValueError('The physical cache replay loaded a duplicate resident key')
                resident.add(key)
                slots[slot] = key
                cursor += 1

        for event in sorted(trace['forecast_events'], key=lambda e: e['ready_ns']):
            step, layer = event['step'], event['layer']
            coord = step, layer
            ready, cutoff = event['ready_ns'], event['cutoff_ns']
            restore_until(ready)
            if ready >= cutoff:
                continue
            if cursor < len(copies):
                c = copies[cursor]
                if c['submit_ns'] <= ready and c['layer'] == layer:
                    raise ValueError('The forecast overlaps an uncommitted change to its own layer')
            lo, hi = gaps.bounds(ready, cutoff)
            band = 'short' if hi < archived.probe.IDLE_NS else 'idle' if lo >= archived.probe.IDLE_NS else 'uncertain'
            for rank, expert in enumerate(event['ids'], start=1):
                key = layer, expert
                if key in resident or (step, *key) in started:
                    continue
                hit = expert in truth[coord]
                match = misses.get((step, *key))
                if hit != (match is not None):
                    raise ValueError('A forecast-time miss did not reconcile with true physical demand')
                if match is not None and band in ('short', 'idle'):
                    expected = 'busy' if band == 'short' else 'idle_unsent'
                    if match['cause'] != expected:
                        raise ValueError('The candidate and the sealed wait partition disagree')
                pools = ['all']
                if rank == 6:
                    pools.append('rank6')
                    if expert not in event['offered']:
                        pools.append('group_tail_rank6')
                    elif layer in archived.previous.cost.score.LAYERS:
                        pools.append('scored_rank6')
                for pool in pools:
                    values = dict(candidates=1, selected=int(hit))
                    counts[band, pool].update(values)
                    totals[band, pool].update(values)
                    layers[layer, band, pool].update(values)
        restore_until(float('inf'))
        requests.extend(dict(id=rid, window=band, pool=pool, **v) for (band, pool), v in sorted(counts.items()))
    expected = {row['cause']: row['copies'] for row in read_json(archived.ROOT/'report_refined/metrics.json')['causes']}
    if totals['short', 'all']['selected'] != expected['busy'] or totals['idle', 'all']['selected'] != expected['idle_unsent']:
        raise ValueError('The denominator audit did not recover every confirmed short-window and idle demand')
    return (
        [dict(window=band, pool=pool, **v, precision=100*v['selected']/v['candidates']) for (band, pool), v in sorted(totals.items())],
        requests,
        [dict(layer=layer, window=band, pool=pool, **v) for (layer, band, pool), v in sorted(layers.items())],
    )


def run(output):
    totals, requests, layers = inspect()
    output.mkdir(parents=True, exist_ok=True)
    archived.previous.csv_table(output/'by_request.csv', requests)
    archived.previous.csv_table(output/'by_layer.csv', layers)
    archived.previous.csv_table(output/'summary.csv', totals)
    atomic_json(output/'metrics.json', dict(counts=totals, source_sha256=sha_file(Path(__file__)),
        trace_measurement_sha256=sha_file(archived.DIRECTORY/'measurement.json'),
        threshold_ns=archived.probe.IDLE_NS))
    return totals
