"""Small scalar reference for causal mechanism contracts, not the GPU runner.

Rows and query histories are references into an evaluator-owned store.  This
module is intentionally slow and must not be used for performance reporting.
"""
from dataclasses import dataclass

from .mechanism_core import admissible, window_weights


@dataclass(frozen=True)
class Row:
    request: str
    group: str
    step: int
    key: object
    m: object
    a: object
    states: tuple = ()

    @property
    def coord(self): return self.request, self.step


def valid_key(x):
    import torch
    return (isinstance(x,torch.Tensor) and x.ndim==2 and x.shape[0]==2
            and bool(torch.isfinite(x).all()) and bool((x.norm(dim=-1)>0).all()))


def valid_pair(row):
    import torch
    return (isinstance(row.m,torch.Tensor) and isinstance(row.a,torch.Tensor)
            and row.m.dtype==torch.bfloat16 and row.a.dtype==torch.bfloat16
            and row.m.shape==row.a.shape and bool(torch.isfinite(row.m).all())
            and bool(torch.isfinite(row.a).all()))


def legal(rows,request,group,step):
    """Frozen shared endpoint pool, including value and both key validity."""
    return sorted((r for r in rows if admissible(r.request,r.group,r.step,request,group,step)
                   and valid_key(r.key) and valid_pair(r)),key=lambda r:r.coord)


def joint_score(x,y):
    if not valid_key(x) or not valid_key(y):return None
    return float((.5*((x[0]*y[0]).sum()+(x[1]*y[1]).sum())).item())


def m1_reference(query,rows):
    """Scalar mathematical oracle; the experiment must use original GPU M1."""
    if not valid_key(query):return None
    best=None;bestscore=None
    for row in sorted(rows,key=lambda r:r.coord):
        s=joint_score(query,row.key)
        if s is not None and (bestscore is None or s>bestscore):best,bestscore=row,s
    return best


def mean_pair(rows):
    import torch
    if not rows:return None
    sm=torch.zeros_like(rows[0].m,dtype=torch.float64)
    sa=torch.zeros_like(rows[0].a,dtype=torch.float64)
    for row in rows:
        if not valid_pair(row):raise ValueError('Invalid value in mean')
        sm+=row.m.float().double();sa+=row.a.float().double()
    return (sm/len(rows)).bfloat16(),(sa/len(rows)).bfloat16()


def window_reference(query_window,rows,queries,length,permutation=None):
    """Newest-first queries; endpoint stays fixed in the shuffle diagnostic."""
    if len(query_window)<length or any(not valid_key(q) for q in query_window[:length]):return None
    if permutation is None:permutation=tuple(range(1,length))
    if sorted(permutation)!=list(range(1,length)):raise ValueError('Invalid permutation')
    weights=window_weights(length);best=None;bestscore=None
    for row in sorted(rows,key=lambda r:r.coord):
        ages=(0,*permutation);keys=[queries.get((row.request,row.step-age)) for age in ages]
        if any(not valid_key(key) for key in keys):continue
        score=sum(w*joint_score(q,k) for w,q,k in zip(weights,query_window,keys))
        if bestscore is None or score>bestscore:best,bestscore=row,score
    return best


def conditional_reference(rows,state_suffix):
    """Count with document groups and use paired mean on the same rows."""
    suffix=tuple(state_suffix)
    chosen=[r for r in rows if len(r.states)>=len(suffix) and tuple(r.states[-len(suffix):])==suffix]
    if len(chosen)<8 or len({r.group for r in chosen})<2:return None,len(chosen)
    return mean_pair(chosen),len(chosen)


def predict(method,query_window,rows,queries,states,zero_pair,m1):
    """Return continuous pair and diagnostic; caller handles native routing."""
    if method=='B0':return zero_pair,{'fallback':None}
    average=mean_pair(rows)
    if method=='B1':return (average or zero_pair),{'fallback':None if average else 'B0'}
    if method=='M1':
        row=m1()
        return ((row.m,row.a) if row else zero_pair),{'fallback':None if row else 'B0'}
    if method in ('M2H2','M2H4'):
        length=2 if method=='M2H2' else 4
        row=window_reference(query_window,rows,queries,length)
        if row is not None:return (row.m,row.a),{'fallback':None,'candidate':row.coord}
        row=m1()
        return ((row.m,row.a) if row else zero_pair),{'fallback':'M1' if row else 'M1_B0'}
    if method in ('M3','M4'):
        lengths=(1,) if method=='M3' else range(min(4,len(states)),0,-1)
        for length in lengths:
            if len(states)<length or any(s is None for s in states[-length:]):continue
            value,count=conditional_reference(rows,states[-length:])
            if value is not None:return value,{'fallback':None,'suffix_length':length,'support':count}
        return (average or zero_pair),{'fallback':'B1' if average else 'B0','suffix_length':0}
    raise ValueError('Unknown method')
