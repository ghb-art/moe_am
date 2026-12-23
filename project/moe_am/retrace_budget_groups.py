"""Budgeted selection of nested groups using only the first retrieved similarity."""
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch
import csv
import shutil

import numpy as np
import torch

from . import retrace_dynamic_quick as q
from . import retrace_nested_partition as partition

OUT = q.OUT.parent/'deepseek_retrace_budget_groups_v1'
ARMS = ('eight','repartition','cycle','confidence')


def measure_key(model, embedding, rows):
    # CPU cost of constructing an unused anchor key vs reusing an existing
    # key. Both include transferring it to the record. Calibration IDs only.
    times = []
    for row in rows[:8]:
        Z, *_ = q.read_trace(row,embedding)
        p = model.projections
        tmp = np.empty((q.N,64),np.float32)
        for i,z in enumerate(Z):
            keys = {h:p[h].residual_key(p[h].base(z[h-1]))[0][0] for h in p}
            ms = {}
            for build in (bool(i%2),not bool(i%2)):
                start = perf_counter_ns()
                for h in p:
                    if build:
                        ks,valid,_ = p[h].residual_key(p[h].base(z[h-1]))
                        assert all(valid)
                        key = ks[0]
                    else:
                        key = keys[h]
                    tmp[h-1] = key.numpy()
                ms[build] = (perf_counter_ns()-start)/(1e6*q.N)
            times.append(ms[True]-ms[False])
    return float(median(times))


def fit(key_ms, calibration):
    with np.load(q.OUT/'calibration.npz') as data:
        score = data['scores'][:,0]
        hits = data['hits']
    assert hits.shape==(q.CAL*63,q.N,q.N)
    cuts = np.quantile(score,[1/3,2/3]).tolist()
    tier = np.searchsorted(cuts,score,side='right')
    weights = [float(np.mean(tier==k)) for k in range(3)]
    utility = [np.pad(hits[tier==k].sum(0).cumsum(1),((0,0),(1,0))).tolist() for k in range(3)]
    rate = calibration['costs']['search_ms']
    cap = len(q.FIXED)*rate
    bounds, options = partition.optimize(utility,weights,rate,key_ms,cap)
    static = tuple(map(int,q.read_json(q.OUT/'summary.json')['fixed8']['common'][0][0].split('-')))
    assert len(static)==8
    def benefit(ends,k):
        return sum(utility[k][s][e] for s,e in zip((0,)+ends,ends))
    expected = sum(benefit(g,k) for k,g in enumerate(bounds))
    assert expected==max(x[3] for x in options)
    by_band=[]
    for k,end in enumerate(bounds):
        n=int((tier==k).sum())
        by_band.append(dict(n=n,mean_similarity=float(score[tier==k].mean()),
                        baseline_hits=benefit(tuple(q.FIXED.values()),k)/n,
                        layerwise_hits=float(np.trace(hits[tier==k].mean(0))),
                        chosen_hits=benefit(end,k)/n))
    return dict(cuts=cuts, weights=weights, ends=bounds, fixed=static, calibration=by_band,
                key_ms=key_ms,lookup_ms=rate, budget_ms=cap, num_count_combinations=len(options),
                fitted_searches=sum(len(g)*p for g,p in zip(bounds,weights)))


def layout(ends):
    return dict(zip((1,)+tuple(i+1 for i in ends[:-1]),ends))


def replay(bank, plans, cuts, arm, index, row, data):
    Z,A,M,labels=data
    steps=[]
    predicted={}
    search_ns=publish_ns=decision_ns=0
    for t,z in enumerate(Z):
        keyset={}
        preds=[]
        start=perf_counter_ns()
        h=1
        w,base,keyset[h]=q.lookup(bank.model,row,t,h,z[0])
        similarity=w['score']
        before=perf_counter_ns()
        if arm=='confidence':
            choice=bisect_right(cuts,similarity)
        elif arm=='cycle':
            choice=(index*64+t)%3
        else:
            choice=0
        plan=plans[choice]
        decision_ns+=perf_counter_ns()-before
        for h,end in plan.items():
            if h!=1:
                w,base,keyset[h]=q.lookup(bank.model,row,t,h,z[h-1])
            for j in range(h,end+1):
                preds.append(bank.forecast(w,h,j,z[h-1],base))
        mid=perf_counter_ns()
        bank.publish(row,t,z,A[t],M[t],keyset)
        stop=perf_counter_ns()
        search_ns+=mid-start
        publish_ns+=stop-mid
        # No true Gate label is read until every layer has been forecast.
        assert len(keyset)==len(plan) and len(preds)==q.N
        hit=[]
        for j,pred in enumerate(preds,1):
            assert len(pred)==len(set(pred))==q.K
            predicted[t,j]=pred
            hit.append(len(labels[t][j-1].intersection(pred)))
        steps.append(dict(id=row['id'],arm=arm,step=t,similarity=similarity,band=choice,
                          searches=len(keyset),hits=sum(hit),full=hit.count(q.K),
                          per_layer=''.join(map(str,hit))))
    n=len(steps)
    assert n==64
    return dict(id=row['id'],category=row['category'],arm=arm,
                recall=100*sum(r['hits'] for r in steps[1:])/((n-1)*q.K*q.N),
                exact=100*sum(r['full'] for r in steps[1:])/((n-1)*q.N),
                searches=sum(r['searches'] for r in steps)/n,
                forecast_ms=search_ns/(1e6*n),history_ms=publish_ns/(1e6*n),
                cpu_ms=(publish_ns+search_ns)/(1e6*n),select_us=decision_ns/(1e3*n),
                forecast_sha256=q.digest(list(predicted.items()))),steps


def write_table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def study(rows,embedding,prepare,data,gate):
    assert not torch.cuda.is_available()
    cfg=q.read_json(q.OUT/'config.json')
    assert q.sha_file(q.__file__)==cfg['source']
    assert [r['trace_sha256'] for r in rows]==cfg['trace_shas']
    assert [r['id'] for r in rows]==cfg['calibration']+cfg['test']
    assert len(set(r['document_group'] for r in rows))==len(rows)
    reference=q.read_json(cfg['baseline_path'])['requests']
    key_model=q.make_model(prepare,tuple(q.FIXED))
    key_ms=measure_key(key_model,embedding,rows)
    rules=fit(key_ms,cfg)
    print('policy',rules,flush=True)
    q.atomic_json(OUT/'policy.json',rules)
    plans={'eight':(q.FIXED,), 'repartition':(layout(rules['fixed']),)}
    plans['confidence']=plans['cycle']=tuple(layout(p) for p in rules['ends'])
    delta=q.coarse_deltas(data,gate,key_model)
    banks={}
    for name,schedules in plans.items():
        heads=tuple(schedules[0])
        assert all(set(g)<=set(heads) for g in schedules)
        needed={(h,j) for plan in schedules for h,e in plan.items() for j in range(h,e+1)}
        banks[name]=q.History(q.make_model(prepare,heads),{k:delta[k] for k in needed})
    requests,tokens=[],[]
    fixed_ref={r['id']:r['forecast_sha256'] for r in csv.DictReader((q.OUT/'matched_requests.csv').open())
               if r['arm']=='fixed8'}
    for i,row in enumerate(rows):
        trace=q.read_trace(row,embedding)
        # Rotate in blocks so the eight request types each see balanced orders.
        n=(i//8+i)%len(ARMS)
        for arm in ARMS[n:]+ARMS[:n]:
            result,steps=replay(banks[arm],plans[arm],rules['cuts'],arm,i,row,trace)
            if arm=='eight':
                assert reference[i]['id']==row['id'] and reference[i]['forecast_sha256']==result['forecast_sha256']
            if i>=q.CAL:
                if arm=='repartition':
                    assert result['forecast_sha256']==fixed_ref[row['id']]
                requests.append(result)
                tokens.extend(steps)
        if (i+1)%16==0:
            print('done',i+1,flush=True)
    write_table(OUT/'requests.csv',requests)
    write_table(OUT/'tokens.csv',tokens)
    for src in [__file__,partition.__file__]:
        shutil.copyfile(src,OUT/Path(src).name)
    q.atomic_json(OUT/'checks.json',dict(reference_matches=80,fixed8_matches=48,
               calibration_sha256=q.sha_file(q.OUT/'calibration.npz'),config_sha256=q.sha_file(q.OUT/'config.json'),
               calibration_ids=cfg['calibration'],validation_ids=cfg['test']))
    print('finished',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    _,rows=q.stream()
    original=q.shifted.collect_residuals
    memo={}
    def capture(*args):
        out=original(*args)
        if len(out[1])==384:
            memo.update(data=out,gate=args[-2])
        return out
    with torch.inference_mode(),patch.object(q.shifted,'collect_residuals',capture),q.deepseek_bank(
            lambda:None,lambda *a:None,rows) as (embedding,prepare):
        study(rows,embedding,prepare,**memo)


if __name__=='__main__':
    main()
