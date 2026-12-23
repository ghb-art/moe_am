"""Summarize only completed, hash-verified ahead-distance replay receipts."""
from __future__ import annotations
import csv
import gzip
import json
import math
import random
from pathlib import Path
from .common import atomic_json, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_ahead_overlap_v1')


def main():
    done = read_json(ROOT/'accuracy/complete.json')
    if not done.get('passed') or done['requests'] != 50 or done['events_per_distance'] != 73600:
        raise ValueError('The 50-request replay is not complete')
    buckets = {}
    receipts = sorted((ROOT/'accuracy/requests').glob('*/complete.json'))
    if len(receipts) != 50:
        raise ValueError('Expected 50 distinct completed requests')
    for path in receipts:
        receipt = read_json(path); events = path.parent/'events.jsonl.gz'
        if (not receipt.get('passed') or receipt['identity'] != done['identity']
                or sha_file(events) != receipt['events_sha256']):
            raise ValueError('Request event receipt failed')
        count = 0
        with gzip.open(events, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line); count += 1
                if row['request_id'] != receipt['request_id']:
                    raise ValueError('Request identity differs')
                rid, layer, d = row['request_id'], row['target_layer'], row['distance']
                scope = 'cold' if row['decode_step'] == 0 else 'main'
                for method, ids in (('historical',row['predicted_ids']),('zero',row['baseline_ids'])):
                    truth = set(row['truth_ids']); chosen = set(ids)
                    if len(chosen) != 6 or len(truth) != 6:
                        raise ValueError('Invalid Top-6')
                    values = buckets.setdefault((rid,layer,d,scope,method), [])
                    values.append((len(chosen & truth)/6, float(chosen == truth),
                                   float(row['fallback_reason'] is not None) if method == 'historical' else 0.))
        if count != 64*23*3 or count != receipt['events']:
            raise ValueError('Incomplete request events')
    out = ROOT/'report'; out.mkdir(parents=True, exist_ok=True)
    by_request = []
    for (rid,layer,d,scope,method), values in sorted(buckets.items()):
        n = len(values)
        if n != (63 if scope == 'main' else 1):
            raise ValueError('Scope event count differs')
        means = [sum(v[i] for v in values)/n for i in range(3)]
        by_request.append(dict(request_id=rid, target_layer=layer, distance=d,
            scope=scope,method=method,events=n,recall=means[0],exact=means[1],fallback=means[2]))
    def write(name, rows):
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write('accuracy_by_request_layer.csv',by_request)
    aggregated=[]
    for d in (1,2,3):
        for scope in ('main','cold'):
            for method in ('historical','zero'):
                sub=[r for r in by_request if r['distance']==d and r['scope']==scope and r['method']==method]
                for layer in [None,*range(4,27)]:
                    v=[r for r in sub if layer is None or r['target_layer']==layer]
                    if len(v)!=(1150 if layer is None else 50):
                        raise ValueError('Unbalanced target/request cells')
                    aggregated.append({'distance':d,'scope':scope,'method':method,
                        'target_layer':'all_4_to_26' if layer is None else layer,
                        'requests':50,'recall':sum(x['recall'] for x in v)/len(v),
                        'exact':sum(x['exact'] for x in v)/len(v),
                        'fallback':sum(x['fallback'] for x in v)/len(v)})
    write('accuracy_summary.csv',aggregated)
    rows=[]; rng=random.Random(17)
    mainrows=[r for r in by_request if r['scope']=='main' and r['method']=='historical']
    ids=sorted({r['request_id'] for r in mainrows})
    req={(rid,d):[sum(r[k] for r in mainrows if r['request_id']==rid and r['distance']==d)/23
                  for k in ('recall','exact')] for rid in ids for d in (1,2,3)}
    for d in (2,3):
        for idx,metric in enumerate(('recall','exact')):
            delta=[req[rid,d][idx]-req[rid,1][idx] for rid in ids]
            samples=sorted(sum(delta[rng.randrange(50)] for _ in range(50))/50 for _ in range(2000))
            def quantile(p):
                i=(len(samples)-1)*p;a=math.floor(i);b=math.ceil(i)
                return samples[a]+(samples[b]-samples[a])*(i-a)
            rows.append({'comparison':f'd{d}-d1','metric':metric,
                         'mean':sum(delta)/50,'ci_lower':quantile(.025),'ci_upper':quantile(.975)})
    write('paired_intervals.csv',rows)
    atomic_json(out/'complete.json',{'passed':True,'identity':done['identity'],
        'accuracy_receipt_sha256':sha_file(ROOT/'accuracy/complete.json'),
        'outputs':{p.name:sha_file(p) for p in out.glob('*.csv')},
        'live_model_timing':'not measured by replay'})


if __name__=='__main__':main()
