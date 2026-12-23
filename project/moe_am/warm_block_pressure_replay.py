"""Measure the opportunities retained by a previous-token group trigger on demand LRU."""

import csv
import gzip
import json
from collections import Counter, defaultdict

from .cache_followup_queue import checked_outputs
from .common import read_json, sha_file
from .warm_block_latest_timeline import ROOT as TIMELINE


OUTPUT = TIMELINE.with_name('deepseek_wildchat_lru24g_6544_pressure_replay_v1')
GROUPS = [range(start, min(start + 4, 27)) for start in range(2, 27, 4)]


def replay(tokens, totals):
    previous = None
    for _, _, layers in tokens:
        if len(layers) != 27:
            raise ValueError('Missing physical layer in trace')
        copies = [sum(layers[layer][3] for layer in group) for group in GROUPS]
        for threshold in (0, 1, 2):
            for index, group in enumerate(GROUPS):
                enabled = previous is None or previous[index] >= threshold
                wait = sum(layers[layer][2] for layer in group)
                for scope in ('all', 'first' if previous is None else 'later'):
                    for location in ('all', str(group.start)):
                        row = totals[scope, location, threshold]
                        row.update(groups=1, selected=int(enabled), wait_ns=wait, copies=copies[index])
                        if enabled:
                            row.update(selected_wait_ns=wait, selected_copies=copies[index])
        previous = copies


def main():
    directory = TIMELINE / 'full/r0/lru_ids'
    manifest = read_json(directory / 'complete.json')
    checked_outputs(directory, manifest['files'])
    with (directory / 'requests.csv').open(newline='') as stream:
        requests = list(csv.DictReader(stream))
    totals = defaultdict(Counter)
    for index, row in enumerate(requests):
        name = f'timeline/{index:03d}.json.gz'
        if name not in manifest['files']:
            raise ValueError(f'Missing receipt for {name}')
        with gzip.open(directory / name, 'rt') as stream:
            trace = json.load(stream)
        if (trace['id'], trace['index'], len(trace['tokens'])) != (row['id'], index, int(row['decode_steps'])):
            raise ValueError(f'Wrong trace for request {index}')
        replay(trace['tokens'], totals)
    if len(requests) != 80 or totals['all', 'all', 0]['groups'] != 5093 * len(GROUPS):
        raise ValueError('Incomplete 80-request reference')
    OUTPUT.mkdir(exist_ok=True)
    rows = []
    source_sha = sha_file(directory / 'complete.json')
    for (scope, group, threshold), counts in sorted(totals.items()):
        record = dict(scope=scope, group_start=group, required_previous_copies=threshold,
                      requests=len(requests), reference_sha256=source_sha)
        for key in ('groups', 'selected', 'copies', 'selected_copies', 'wait_ns', 'selected_wait_ns'):
            record[key] = counts[key]
        for name, numerator, denominator in (('trigger_pct', 'selected', 'groups'),
                                              ('wait_covered_pct', 'selected_wait_ns', 'wait_ns'),
                                              ('copies_covered_pct', 'selected_copies', 'copies')):
            record[name] = 100 * counts[numerator] / counts[denominator] if counts[denominator] else None
        rows.append(record)
    output = OUTPUT / 'opportunities.csv'
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == '__main__':
    main()
