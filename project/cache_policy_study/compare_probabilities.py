"""Paired, category-stratified request bootstrap of the incremental previous-gate signal."""
import csv
import gzip
from pathlib import Path
import numpy as np

from .run import save_csv


def run(out):
    with gzip.open(out/'by_request.csv.gz','rt') as f:
        rows=list(csv.DictReader(f))
    result=[]
    for scope in ('17','23'):
        ref=[r for r in rows if r['scope']==scope and r['policy']=='recent16' and int(r['events'])]
        blend={r['id']:r for r in rows if r['scope']==scope and r['policy']=='recent16_prob'}
        cats=np.array([r['category'] for r in ref])
        rng=np.random.default_rng(17)
        draws=np.column_stack([rng.choice(np.flatnonzero(cats==c),size=(2000,int((cats==c).sum()))) for c in sorted(set(cats))])
        hits=np.array([int(blend[r['id']]['hits'])-int(r['hits']) for r in ref])
        gain=100*hits/np.array([6*int(r['events']) for r in ref])
        low,high=np.quantile(gain[draws].mean(axis=1),[.025,.975])
        result.append(dict(order=scope,requests=len(ref),delta_hits=hits.sum(),mean_gain_pp=gain.mean(),lo_pp=low,hi_pp=high))
    save_csv(out/'probability_minus_recent16.csv',result)


if __name__=='__main__':
    run(Path('/opt/moe/data/results/deepseek_wildchat_expert_cache_policy_v1'))
