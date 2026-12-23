"""Recompute the paired metrics from exported routing IDs and frozen selections.

Only NumPy and Python 3.10+ needed. Does not require a GPU, checkpoint or project imports.
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np


def read(p):
    with p.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def equal(a, b):
    np.testing.assert_allclose(float(a), float(b), atol=1e-9, rtol=0)


def verify(p):
    meta = json.loads((p/'manifest.json').read_text())
    assert json.loads((p/'passed.json').read_text())['passed']
    with np.load(p/'retrieval.npz') as r, np.load(p/'routing.npz') as y:
        methods = r['methods'].tolist()
        assert methods == y['methods'].tolist() == ['residual', 'scores', 'probabilities', 'relative']
        slots, win = r['slots'].astype(int), r['winners'].astype(int)
        assert r['sources'].tolist() == [0,3,6,9,12,15,18,22]
        assert np.isfinite(r['similarity']).all() and np.abs(r['similarity']).max() < 1.00001
        actual, pred, hits = y['truth'], y['pred'], y['hits']
    n = meta['steps']
    assert n == 10173 and slots.shape == (n,64) and win.shape == (4,8,n)
    assert pred.shape == (4,n,26,6) and actual.shape == (n,26,6)
    for array in [actual, pred]:
        assert array.max() < 64 and (np.diff(np.sort(array.astype(int)), axis=-1)>0).all()
    for i, row in enumerate(slots):
        visible = set(range(384)) | set(row[row>=384])
        assert len(visible) == 384 + int((row >= 384).sum())
        assert max(visible) < 384+i and set(win[:,:,i].flat) <= visible
        assert all(meta['coords'][h][1] >= 1 for h in visible)
    # Recount matches with Boolean indicators instead of the original pairwise comparisons.
    truth = np.zeros((n,26,64), bool)
    np.put_along_axis(truth, actual, True, axis=2)
    counts = np.stack([np.take_along_axis(truth, a, axis=2).sum(axis=2) for a in pred])
    assert np.array_equal(counts, hits)
    rows = read(p/'requests.csv')
    tab = {(r['method'], int(r['index'])):r for r in rows}
    assert len(tab) == len(rows) == 640
    cats = []
    offset = 0
    all_metrics = []
    first = []
    for i,t in enumerate(meta['traces']):
        m = t['steps']
        assert m >= 2
        block = counts[:,offset+1:offset+m]
        cats.append(t['category'])
        for k,method in enumerate(methods):
            row = tab[method,i]
            assert row['category']==cats[-1] and row['id']==t['id'] and m==int(row['steps'])
            equal(block[k].sum(), row['hits'])
            equal((block[k]==6).sum(), row['exact'])
        all_metrics.append(np.stack([block.mean((1,2))/6, (block==6).mean((1,2))], -1)*100)
        first.append(np.stack([counts[:,offset].mean(-1)/6, (counts[:,offset]==6).mean(-1)], -1)*100)
        offset += m
    assert offset == n and len(cats) == 160
    # A single weight matrix is used for both metrics and all four methods.
    scores = np.array(all_metrics)
    mu = scores.mean(axis=0)
    rng = np.random.default_rng(17)
    weights = np.zeros((2000,160), int)
    for category in sorted(set(cats)):
        group = np.flatnonzero(np.asarray(cats)==category)
        assert len(group) == 20
        draws = rng.integers(20,size=(2000,20))
        for i, col in enumerate(group):
            weights[:,col] = (draws==i).sum(axis=1)
    assert (weights.sum(axis=1)==160).all()
    means = (weights@scores.reshape(160,-1)/160).reshape(2000,4,2)
    for fname, unit in [('summary_accuracy.csv','pct'), ('paired.csv','pp')]:
        rows = read(p/fname)
        assert len(rows) == (4 if unit=='pct' else 6)
        for row in rows:
            k = methods.index(row['method'])
            point, samples = mu[k], means[:,k]
            if unit=='pp':
                j = methods.index(row['reference'])
                point, samples = point-mu[j], samples-means[:,j]
            for a,metric in enumerate(['recall','exact']):
                lo,hi = np.quantile(samples[:,a],[.025,.975])
                equal(row[metric+'_'+unit], point[a])
                equal(row[metric+'_low_'+unit],lo)
                equal(row[metric+'_high_'+unit],hi)
    times = read(p/'time_by_request.csv')
    assert len(times)==2560
    for k,row in enumerate(read(p/'timing.csv')):
        assert row['method']==methods[k]
        tt = [r for r in times if r['method']==row['method']]
        equal(row['key_bytes'], 8*448*4*int(row['dimension']))
        equal(row['same_row_as_relative_pct'], (win[k]==win[-1]).mean()*100)
        for rep in range(4):
            assert sum(int(r['lookups']) for r in tt if int(r['repeat'])==rep) == n*8
        for i in range(160):
            assert sorted(int(r['position']) for r in tt if int(r['index'])==i) == [0,1,2,3]
        for name in ['query','search']:
            equal(row[name+'_us'], sum(int(r[name+'_ns']) for r in tt)/(n*8*4*1000))
    print(json.dumps(dict(verified=True, methods=methods, first_pct=np.mean(first,axis=0).tolist(),
                          main_pct=mu.tolist(), queries_per_arm=n*8, scored_per_arm=n*26,
                          main_events_per_arm=(n-160)*26),ensure_ascii=False))


if __name__=='__main__':
    verify(Path(sys.argv[1]))
