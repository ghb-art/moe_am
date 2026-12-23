"""Test preserving only the six selected expert weights (renormalized on Top-6) of the preceding native gate."""
from pathlib import Path
import tempfile

import numpy as np

from .policies import compile_sim, iter_replay
from .trace import cohorts, read_request
from .run import save_csv

OUT=Path('/opt/moe/data/results/deepseek_wildchat_expert_cache_policy_v1')


def sparse_requests(ordered):
    for r in ordered:
        sparse=np.zeros_like(r.probabilities)
        np.put_along_axis(sparse,r.ids,np.take_along_axis(r.probabilities,r.ids,axis=-1),axis=-1)
        sparse /= sparse.sum(axis=-1,keepdims=True)
        yield r.id,r.ids,sparse


def main():
    sets=cohorts()
    cached={r['id']:read_request(r) for r in sets['17']}
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        binary=compile_sim(tmp)
        for order in ('17','23'):
            reqs=(cached[r['id']] for r in sets[order])
            for rid,values in iter_replay(binary,['recent16_prob'],sparse_requests(reqs)):
                counts=values['recent16_prob']['layers']
                rows.append(dict(order=order,id=rid,**{f:sum(counts[l][f] for l in range(2,27)) for f in ('events','misses','hits','all6_hits')}))
    summary=[]
    for order in ('17','23'):
        data=[v for v in rows if v['order']==order]
        sums={k:sum(v[k] for v in data) for k in ('events','hits','misses','all6_hits')}
        summary.append(dict(order=order,**sums,hit_pct=100*sums['hits']/(6*sums['events']),all6_pct=100*sums['all6_hits']/sums['events']))
    save_csv(OUT/'previous_top6_weight_by_request.csv.gz',rows)
    save_csv(OUT/'previous_top6_weight.csv',summary)


if __name__=='__main__':
    main()
