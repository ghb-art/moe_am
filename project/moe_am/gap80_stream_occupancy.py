"""Characterize gaps between expert H2D copies on the single CUDA stream's clock."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from .common import atomic_json, read_json, sha_file
from .gap80_analysis import _quantile


def intervals(copies, typical_ns, slow_ns):
    decode = sorted((row['gpu_start_ns'], row['gpu_end_ns'], row['step'])
                    for row in copies if row['phase'] == 'decode')
    if not decode:
        return dict(copies=0, span_ns=0, idle_ns=0, idle_p50_ns=0, idle_p90_ns=0,
                    gaps=0, gaps_p50=0, gaps_p90=0, longest_idle_ns=None,
                    between_decode_steps_p50_count=0, between_decode_steps_p50_ns=0)
    cursor = decode[0][0]
    idle = []
    previous_step = decode[0][2]
    between_steps = []
    for start, end, step in decode:
        if end < start - 4000:
            raise ValueError('Inverted GPU copy boundaries')
        if start > cursor:
            idle.append(start - cursor)
            if previous_step != step and start - cursor >= typical_ns:
                between_steps.append(start - cursor)
        cursor = max(cursor, end)
        previous_step = step
    p50 = [n for n in idle if n >= typical_ns]
    p90 = [n for n in idle if n >= slow_ns]
    return dict(copies=len(decode), span_ns=cursor-decode[0][0], idle_ns=sum(idle),
                idle_p50_ns=sum(p50), idle_p90_ns=sum(p90), gaps=len(idle),
                gaps_p50=len(p50), gaps_p90=len(p90), longest_idle_ns=max(idle, default=0),
                between_decode_steps_p50_count=len(between_steps),
                between_decode_steps_p50_ns=sum(between_steps))


def measure(root):
    receipt = read_json(root / 'complete.json')
    if not receipt['passed'] or receipt['completed'] != 80:
        raise ValueError('Expected 80 sealed requests')
    folder = root / 'report'
    commits = {}
    rows = []
    for summary in sorted(root.glob('system/repeat80/*/local/block-*/requests/*/diagnostic.json')):
        stats = read_json(summary)
        block = summary.parents[2]
        if block not in commits:
            commits[block] = read_json(block/'commit.json')['files']
        trace = summary.with_name('timeline.json.gz')
        for artifact in (trace, summary):
            if commits[block][str(artifact.relative_to(block))] != sha_file(artifact):
                raise ValueError(f'Trace integrity failure for {artifact}')
        with gzip.open(trace, 'rt') as fh:
            payload = json.load(fh)
        a = stats['analysis']
        row = intervals(payload['copies'], a['copy_median_ns'], a['copy_p90_ns'])
        if row['copies'] != a['decode_copies'] or payload['request_id'] != stats['request_id']:
            raise ValueError('Request or transfer counts differ')
        rows.append(dict(request_id=stats['request_id'], category=stats['category'], **row))
    if len({row['request_id'] for row in rows}) != 80:
        raise ValueError('Expected 80 unique timelines')
    with (folder/'stream_occupancy_by_request.csv').open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    totals = {k: sum(row[k] for row in rows) for k in
              ('copies','gaps','gaps_p50','gaps_p90','span_ns','idle_ns','idle_p50_ns','idle_p90_ns',
               'between_decode_steps_p50_count','between_decode_steps_p50_ns')}
    fractions = sorted(row['idle_ns'] / row['span_ns'] for row in rows if row['span_ns'])
    atomic_json(folder/'stream_occupancy.json', dict(
        requests=len(rows), totals=totals,
        idle_fraction_of_timed_spans=totals['idle_ns']/totals['span_ns'],
        median_request_idle_fraction=_quantile(fractions, .5),
        source_sha256=sha_file(__file__),
        scope='From first decode copy start to last decode copy end within each request; '
              'expert stream CUDA event envelopes, excludes prefill and intervals outside these edges. '
              'Gaps are observed between copies with no requirement that a forecast was available.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    measure(parser.parse_args().root)
