"""Compare demand residency policies on archived DeepSeek WildChat native Top-6."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from .policies import POLICIES, STANDARD_LAYOUT, compile_sim, iter_replay
from .trace import cohorts, read_request


def save_csv(path, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def fit_layout(requests):
    """Exact native batch-LRU miss curves. All six requested IDs survive this visit."""
    last = np.full((25, 64), -1, dtype=np.int64)
    clock = 0
    hist = np.zeros((25, 65), dtype=np.int64)
    layers = np.arange(25)[:, None]
    for req in requests:
        for routes in req.ids[:, 1:, :]:
            ids = np.sort(routes, axis=-1)
            seen = last[layers, ids]
            rank = (last[:, :, None] > seen[:, None, :]).sum(axis=1)
            rank[seen < 0] = 64
            np.add.at(hist, (layers, rank), 1)
            last[layers, ids] = clock + np.arange(6)
            clock += 6
    base = STANDARD_LAYOUT[1:]
    # Select the 25 quotas jointly. Break equal miss totals by changing fewer slots.
    choices = {0: (0, 0, ())}
    curves = []
    for idx, nominal in enumerate(base):
        next_choices = {}
        for count in range(nominal - 2, nominal + 3):
            misses = int(hist[idx, count:].sum())
            curves.append(dict(layer=idx+2, slots=count, dev_misses=misses))
            for total, (previous, movement, path) in choices.items():
                key = total + count
                option = (previous+misses, movement+abs(count-nominal), path+(count,))
                if key not in next_choices or option < next_choices[key]:
                    next_choices[key] = option
        choices = next_choices
    best = choices[sum(base)]
    return (64,)+best[2], curves


def routing_stats(requests):
    counts = np.zeros((25, 64), dtype=np.int64)
    counts_same = np.zeros(25, dtype=np.int64)
    transitions = 0
    for req in requests:
        ids = req.ids[:, 1:, :]
        visits = np.zeros((len(ids), 25, 64), dtype=bool)
        np.put_along_axis(visits, ids, True, axis=-1)
        counts += visits.sum(axis=0)
        counts_same += (visits[1:] & visits[:-1]).sum(axis=(0,2))
        transitions += max(0, len(ids)-1)
    return [dict(layer=i+2, selections=int(row.sum()), unique_experts=int((row>0).sum()),
                 top8_share=float(np.sort(row)[-8:].sum()/row.sum()),
                 adjacent_overlap_experts=float(counts_same[i]/transitions),
                 adjacent_overlap_rate=float(counts_same[i]/(6*transitions)))
            for i,row in enumerate(counts)]


def summarise(scope, policy, rows, base_rows, draws):
    keys = ('hits','misses','events','all6_hits','cross_layer_evictions','shared_hits')
    totals = {k: sum(r[k] for r in rows) for k in keys}
    diffs = np.array([100*(r['hits']-b['hits'])/(6*r['events']) for r,b in zip(rows,base_rows,strict=True)])
    ci = np.quantile(diffs[draws].mean(axis=1), [.025,.975])
    return dict(scope=scope,policy=policy,requests=len(rows),**totals,
                hit_pct=100*totals['hits']/(6*totals['events']),
                all6_pct=100*totals['all6_hits']/totals['events'],
                delta_misses=totals['misses']-sum(r['misses'] for r in base_rows),
                request_equal_gain_pp=float(diffs.mean()),lo_pp=float(ci[0]),hi_pp=float(ci[1]))


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    sources = cohorts()
    dev = {r['id']:read_request(r) for r in sources['development']}
    caps, curves = fit_layout(dev.values())
    save_csv(out/'development_marginal.csv',curves)
    save_json(out/'fixed_layout.json',dict(original=STANDARD_LAYOUT,development_only=caps))
    test = {r['id']:read_request(r) for r in sources['17']}
    for attr in ('id','document_group','trace_sha256'):
        if {getattr(r,attr) for r in dev.values()} & {getattr(r,attr) for r in test.values()}:
            raise ValueError('Development and confirmation overlap on '+attr)
    stats=[]; request_rows=[]; layer_rows=[]; raw_rows=[]
    order_manifest = []
    for scope in ('development','17','23'):
        for row in sources[scope]:
            order_manifest.append(dict(scope=scope, **{k:row[k] for k in ('id','document_group','category','trace_sha256','n_decode')}))
    save_csv(out/'input_order.csv.gz',order_manifest)
    save_csv(out/'native_routing_validation.csv',routing_stats(test.values()))
    with tempfile.TemporaryDirectory(prefix='expert-policy-') as tmp:
        binary=compile_sim(tmp)
        for scope,lookup in [('development',dev),('17',test),('23',test)]:
            ordered=[lookup[r['id']] for r in sources[scope]]
            data=((r.id,r.ids,r.probabilities) for r in ordered)
            records = {k:[] for k in POLICIES}
            by_layer = {}
            for rid, result in iter_replay(binary,POLICIES,data,slots_override=caps):
                for pol, obs in result.items():
                    ls=obs['layers']
                    if ls[1]['misses'] or ls[1]['hits']!=lookup[rid].n_decode*6:
                        raise AssertionError('resident first layer')
                    totals = {k:sum(ls[i][k] for i in range(2,27)) for k in ('events','hits','misses','all6_hits','evictions','cross_layer_evictions','shared_hits')}
                    row=dict(scope=scope,policy=pol,id=rid,category=lookup[rid].category,decode=lookup[rid].n_decode,**totals)
                    request_rows.append(row)
                    if totals['events']:
                        records[pol].append(row)
                    for i in range(2,27):
                        raw_rows.append(dict(scope=scope,policy=pol,id=rid,layer=i,**ls[i]))
                        acc=by_layer.setdefault((pol,i),dict.fromkeys(totals,0))
                        for k in acc:
                            acc[k]+=ls[i][k]
            ref=records['lru']
            categories=np.asarray([r['category'] for r in ref])
            rng=np.random.default_rng(17)
            draws=np.column_stack([rng.choice(np.flatnonzero(categories==c),size=(2000,int((categories==c).sum())),replace=True) for c in sorted(set(categories))])
            for pol in POLICIES:
                stats.append(summarise(scope,pol,records[pol],ref,draws))
                for i in range(2,27):
                    a=by_layer[pol,i]
                    layer_rows.append(dict(scope=scope,policy=pol,layer=i,**a,hit_pct=100*a['hits']/(6*a['events']),all6_pct=100*a['all6_hits']/a['events']))
            if scope=='development':
                expected={(r['layer'],r['slots']):r['dev_misses'] for r in curves}
                for i in range(2,27):
                    for name,layout in [('lru',STANDARD_LAYOUT),('static_lru',caps)]:
                        if by_layer[name,i]['misses'] != expected[i,layout[i-1]]:
                            raise AssertionError(f'Independent LRU rank implementation disagrees at {name} layer {i}')
            print(scope, len(ordered), sum(r.n_decode for r in ordered), 'verified',flush=True)
    save_csv(out/'metrics.csv',stats)
    save_csv(out/'by_layer.csv',layer_rows)
    save_csv(out/'by_request.csv.gz',request_rows)
    save_csv(out/'by_request_layer.csv.gz',raw_rows)
    save_json(out/'manifest.json',dict(model='deepseek-ai/DeepSeek-V2-Lite', revision='604d5664dddd88a0433dbae533b7fe9472482de0',
        cpu_only=True,actual_prefill=False,actual_h2d=False,decode_step0=True,cold_start_once_per_replay=True,
        capacity=895,resident_layer1=64,expert_payload_bytes=17301504,policies=POLICIES,
        recent_window=16,shared_slots=50,quota_choices='development-only base +/- 2; sum remains 831 at layers 2-26',
        probability='full previous-token native gate softmax within the same request; history is strictly prior',
        order='each true Top-6 protected together, acquired in ascending expert ID as in shared_during_copy.py',
        intervals='2000 seed17 request-paired bootstrap within category; descriptive, conditional on warm stream',
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.csv*'))},
        sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.iterdir()) if p.suffix in ('.py','.cpp')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('/opt/moe/data/results/deepseek_wildchat_expert_cache_policy_v1'))
    run(p.parse_args().out)
