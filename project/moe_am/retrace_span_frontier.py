"""Read-only comparison of group counts on the archived 32-request hit table."""
import csv
import sys

from .retrace_span_bench import CALIBRATION, ROOT
from .retrace_span_cost import CAL, N, OLD, optimize, starts
from .common import read_json, sha_file


def main():
    import numpy as np

    schedule = read_json(ROOT/'schedule.json')
    if sha_file(CALIBRATION) != schedule['calibration_sha256']:
        raise ValueError('Different hit table')
    with np.load(CALIBRATION, allow_pickle=False) as data:
        hits = data['hits']
    if hits.shape != (CAL * 63, N, N) or not np.all((0 <= hits) & (hits <= 6)):
        raise ValueError('Invalid calibration matrix')
    count = len(hits)
    sums = hits.sum(axis=0)
    _, curve, _ = optimize(count*6 - sums, 0)
    total = count*N*6

    def score(ends):
        return sum(int(sums[i,j]) for j,i in enumerate(starts(ends)))
    def record(name, ends, prev):
        k = score(ends)
        return [name, len(ends), ' '.join(map(str,ends)), k, total, k/total*100,
                '' if prev is None else (k-prev)/count,
                '' if prev is None else (k-prev)*100/total]
    write = csv.writer(sys.stdout, lineterminator='\n').writerow
    write(['layout','n_groups','end_layers','hits','real_experts','recall_pct',
           'extra_hits_per_token_vs_one_fewer','gain_pp_vs_one_fewer'])
    write(record('original',OLD,None))
    prev = None
    for row in curve:
        out = record('max_hits',row['ends'],prev)
        if total - out[3] != row['cost_ms']:
            raise ValueError('Hit-count reconstruction mismatch')
        write(out)
        prev = out[3]


if __name__ == '__main__':
    main()
