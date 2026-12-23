"""Post-hoc controls to discriminate extra lookups from useful adaptation."""
import csv
import shutil
from pathlib import Path
import numpy as np
import torch
from unittest.mock import patch
from . import retrace_dynamic_quick as q


def fixed_count(hit, count):
    # Minimize calibrated misses among all partitions into exactly count spans.
    n = q.N
    cost = np.full((n+1, count+1), np.inf)
    cost[n,0] = 0
    ends = {}
    avg = hit.mean(0)
    for i in reversed(range(n)):
        misses = np.cumsum(q.K-avg[i,i:])
        for k in range(1,min(n-i,count)+1):
            values = misses+cost[i+1:, k-1]
            cost[i,k] = values.min()
            ends[i,k] = i+1+int(values.argmin())
    start = 0
    result = {}
    for k in reversed(range(1,count+1)):
        result[start+1] = start = ends[start,k]
    assert len(result)==count and start==n
    return result


def paired_policy(hit, score, price):
    # Use exactly the same calibration observations for "keep" and "split",
    # including costs downstream of a split. This is an exploratory control.
    static, cuts, _, _ = q.policy(hit, score, price)
    ends, stop = {}, {}
    for h in range(q.N):
        bins = np.searchsorted(cuts[h], score[:,h], side='right')
        for b in range(3):
            cohort = hit[bins==b]
            if not len(cohort):
                cohort = hit
            mean_hits = cohort.mean(0)
            future = np.zeros(q.N+1)
            for j in reversed(range(h,q.N)):
                end, future[j] = q.choose(j,mean_hits[j],future,price)
            ends[h+1,b] = end
            for j in range(h+2, end):
                for observed in range(q.K+1):
                    part = cohort[cohort[:,h,j-2]==observed]
                    avg = (part.sum(0)+32*mean_hits)/(len(part)+32)
                    same = np.zeros(q.N+1)
                    for s in reversed(range(j,q.N)):
                        _, same[s] = q.choose(s,avg[s],same,price)
                    keep = (q.K-avg[h,j:end]).sum()+same[end]
                    stop[h+1,b,j+1,observed] = bool(same[j]<keep)
    return static, cuts, ends, stop


def study(rows, embedding, prepare, data, gate):
    config = q.read_json(q.OUT/'config.json')
    assert q.sha_file(q.__file__)==config['source']
    assert [r['trace_sha256'] for r in rows]==config['trace_shas']
    with np.load(q.OUT/'calibration.npz') as f:
        hit, score = f['hits'], f['scores']
    matched = fixed_count(hit,15)
    price = config['price']
    pair = paired_policy(hit, score, price)
    nominal = (matched, None, None, None)
    rules = {'fixed15':('static',nominal),'paired':('adaptive',pair),'paired_feedback':('feedback',pair)}
    print('15-group DP',matched,flush=True)
    heads = tuple(range(1,q.N+1))
    model = q.make_model(prepare,heads)
    coarse = q.coarse_deltas(data,gate,model)
    banks = {name:q.History(q.make_model(prepare,q.first_heads(matched) if name=='fixed15' else heads),coarse)
             for name in rules}
    requests, records = [], []
    names = list(rules)
    for i,row in enumerate(rows):
        raw = q.read_trace(row,embedding)
        offset = i%len(names)
        for name in names[offset:]+names[:offset]:
            mode,table = rules[name]
            result, tokens = q.run_one(banks[name],table,mode,row,raw)
            if i>=q.CAL:
                requests.append(dict(result,arm=name))
                records.extend(dict(t,arm=name) for t in tokens)
        if (i+1)%16==0:
            print('controls',i+1,flush=True)
    for name,table in [('requests',requests),('tokens',records)]:
        with (q.OUT/f'control_{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    shutil.copyfile(__file__,q.OUT/Path(__file__).name)
    print('DONE controls',flush=True)


def main():
    _, rows = q.stream()
    original = q.shifted.collect_residuals
    memo = {}

    def capture(*args):
        out = original(*args)
        if len(out[1]) == q.CONFIG['coarse']:
            memo.update(data=out,gate=args[-2])
        return out

    with torch.inference_mode(), patch.object(q.shifted,'collect_residuals',capture), \
            q.deepseek_bank(lambda:None,lambda *a:None,rows) as (embedding,prepare):
        study(rows,embedding,prepare,**memo)


if __name__=='__main__':
    main()
