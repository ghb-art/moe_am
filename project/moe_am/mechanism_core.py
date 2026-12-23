"""Causal primitives for local branch-pair mechanism comparisons.

These functions never own true future values: the caller publishes completed
rows only. Window keys are accessed by row index rather than stored windows.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math

MIN_COUNT = 8
MIN_GROUPS = 2
MAX_SUFFIX = 4
METHODS = ('B0','B1','M1','M2H2','M2H4','M3','M4')


def window_weights(length):
    if type(length) is not int or length < 1:raise ValueError('Invalid window length')
    values=[2.0**(-age) for age in range(length)]
    total=sum(values)
    return tuple(value/total for value in values)


def state_for_query(query,anchors,anchor_coordinates):
    """Exact joint cosine, first coordinate wins exact ties.

    Inputs must already be per-branch centered and L2 normalized. The caller
    supplies original M1 projection semantics and validates the zero mask.
    """
    import torch
    if (query.ndim!=2 or query.shape[0]!=2 or anchors.ndim!=3 or anchors.shape[1:]!=query.shape
            or len(anchor_coordinates)!=anchors.shape[0]
            or list(anchor_coordinates)!=sorted(anchor_coordinates)):
        raise ValueError('Invalid joint anchor geometry/order')
    if not bool(torch.isfinite(query).all()) or not bool(torch.isfinite(anchors).all()):return None
    if bool((query.norm(dim=-1)==0).any()) or bool((anchors.norm(dim=-1)==0).any()):return None
    scores=.5*((anchors[:,0,:]@query[0])+(anchors[:,1,:]@query[1]))
    if not bool(torch.isfinite(scores).all()):return None
    # anchors sorted by coordinate; torch.argmax returns first exact maximum.
    index=int(torch.argmax(scores).item())
    return index,float(scores[index].item())


def select_anchors(items, *, seed=17, count=32):
    """Seeded sample from valid C4 keys, tie order fixed by coordinate.

    Items yield (coordinate, preprojected normalized joint key).  The result
    carries references to existing keys; it does not store C4 output values.
    """
    import random
    import torch
    if count<1:raise ValueError('Invalid number of anchors')
    valid=[];seen=set()
    for coord,key in items:
        coord=tuple(coord)
        if coord in seen:raise ValueError('Duplicate calibration coordinate')
        seen.add(coord)
        if (isinstance(key,torch.Tensor) and key.ndim==2 and key.shape[0]==2
                and bool(torch.isfinite(key).all()) and bool((key.norm(dim=-1)>0).all())):
            valid.append((coord,key))
    valid.sort(key=lambda item:item[0])
    if len(valid)<count:raise ValueError('Insufficient valid calibration keys')
    return sorted(random.Random(seed).sample(valid,count),key=lambda item:item[0])


def indexed_window_best(query, endpoint_ranks, endpoint_valid, gather_age, length, *, prefix_permutation=None):
    """Exhaustive weighted window scores, reading indexed keys by age.

    gather_age(age) supplies (keys [N,2,E], valid [N]) for each endpoint,
    without storing window copies. Age zero is the endpoint. A diagnostic
    permutation is applied to candidate ages 1..3, never the endpoint.
    """
    import torch
    if (length not in (1,2,4) or query.ndim!=3 or query.shape[0]!=length
            or query.shape[1]!=2 or endpoint_ranks.ndim!=1 or endpoint_valid.shape!=endpoint_ranks.shape):
        raise ValueError('Invalid window geometry')
    if not bool(torch.isfinite(query).all()) or bool((query.norm(dim=-1)==0).any()):
        return {'candidate':None,'score':None,'valid_candidates':0,'reason':'invalid_query'}
    if prefix_permutation is None:perm=tuple(range(1,length))
    else:
        perm=tuple(prefix_permutation)
        if length!=4 or sorted(perm)!=[1,2,3]:raise ValueError('Invalid diagnostic permutation')
    weights=window_weights(length);scores=torch.zeros(endpoint_ranks.shape,device=query.device,dtype=torch.float32)
    valid=endpoint_valid.clone()
    for age in range(length):
        candidate_age=0 if age==0 else perm[age-1]
        keys,available=gather_age(candidate_age)
        if keys.shape!=(len(scores),*query.shape[1:]) or available.shape!=scores.shape:
            raise ValueError('Indexed window read returned wrong geometry')
        valid &= available & torch.isfinite(keys).all(dim=(-1,-2)) & (keys.norm(dim=-1)>0).all(dim=-1)
        scores += weights[age]*.5*((keys[:,0,:]@query[age,0])+(keys[:,1,:]@query[age,1]))
    valid &= torch.isfinite(scores)
    count=int(valid.sum().item())
    if count==0:return {'candidate':None,'score':None,'valid_candidates':0,'reason':'no_complete_window'}
    best=torch.where(valid,scores,torch.full_like(scores,-float('inf'))).max()
    ties=valid & (scores==best)
    maxrank=torch.iinfo(endpoint_ranks.dtype).max
    rank=torch.where(ties,endpoint_ranks,torch.full_like(endpoint_ranks,maxrank)).min()
    idx=int(torch.nonzero(ties & (endpoint_ranks==rank),as_tuple=False)[0].item())
    return {'candidate':idx,'score':float(best.item()),'valid_candidates':count,'reason':None}


@dataclass
class Entry:
    """Counts and row references for a conditional pair of means."""
    members: list = field(default_factory=list)
    groups: set = field(default_factory=set)
    total_m: object = None
    total_a: object = None

    def supported(self,min_count=MIN_COUNT,min_groups=MIN_GROUPS):
        return len(self.members)>=min_count and len(self.groups)>=min_groups


class ConditionalTable:
    """Sparse state/suffix means with exact online promotion.

    A reference identifies an original BF16 pair through the supplied loader.
    Only supported entries own FP64 sums; unsupported entries own references
    and counts. Each new completed row may update an entry exactly once.
    """
    def __init__(self,loader,*,min_count=MIN_COUNT,min_groups=MIN_GROUPS):
        if not callable(loader) or min_count<1 or min_groups<1:raise ValueError('Invalid table configuration')
        self.loader=loader;self.min_count=min_count;self.min_groups=min_groups
        self.entries={};self.seen=set();self.promotions=0

    def add(self,key,coordinate,group):
        import torch
        key=tuple(key);coordinate=tuple(coordinate)
        if not key or len(key)>MAX_SUFFIX or not isinstance(group,str) or not group:
            raise ValueError('Invalid state suffix or group')
        marker=(key,coordinate)
        if marker in self.seen:raise ValueError('Duplicate table update')
        self.seen.add(marker);entry=self.entries.setdefault(key,Entry())
        already=entry.supported(self.min_count,self.min_groups)
        entry.members.append(coordinate);entry.groups.add(group)
        if already:
            m,a=self.loader(coordinate)
            self._check_pair(m,a)
            entry.total_m+=m.to(torch.float32).to(torch.float64)
            entry.total_a+=a.to(torch.float32).to(torch.float64)
        elif entry.supported(self.min_count,self.min_groups):
            sm=sa=None
            for coord in entry.members:
                m,a=self.loader(coord);self._check_pair(m,a)
                m=m.to(torch.float32).to(torch.float64);a=a.to(torch.float32).to(torch.float64)
                sm=m.clone() if sm is None else sm+m
                sa=a.clone() if sa is None else sa+a
            entry.total_m,entry.total_a=sm,sa;self.promotions+=1

    @staticmethod
    def _check_pair(m,a):
        import torch
        if (not isinstance(m,torch.Tensor) or not isinstance(a,torch.Tensor) or m.dtype!=torch.bfloat16
                or a.dtype!=torch.bfloat16 or m.shape!=a.shape or not bool(torch.isfinite(m).all())
                or not bool(torch.isfinite(a).all())):raise ValueError('Invalid BF16 historical values')

    def lookup(self,key):
        import torch
        key=tuple(key);entry=self.entries.get(key)
        if entry is None:return None,{'count':0,'groups':0,'supported':False}
        meta={'count':len(entry.members),'groups':len(entry.groups),
              'supported':entry.supported(self.min_count,self.min_groups)}
        if not meta['supported']:return None,meta
        if entry.total_m is None or entry.total_a is None:raise RuntimeError('Missing promoted sum')
        return ((entry.total_m/len(entry.members)).to(torch.bfloat16),
                (entry.total_a/len(entry.members)).to(torch.bfloat16)),meta

    def longest(self,states):
        states=tuple(states)
        for k in range(min(MAX_SUFFIX,len(states)),0,-1):
            suffix=states[-k:]
            if any(x is None for x in suffix):continue
            pair,meta=self.lookup(suffix)
            if pair is not None:return pair,{'suffix_length':k,**meta}
        return None,{'suffix_length':0,'count':0,'groups':0,'supported':False}


class Publication:
    """A per-request ledger preventing current/future rows entering history."""
    def __init__(self,targets):
        self.targets=frozenset(targets)
        if not self.targets:raise ValueError('Missing targets')
        self.next_step=0;self.step=None;self.predicted=set();self.completed=[]

    def begin(self,step):
        if self.step is not None or step!=self.next_step:raise ValueError('Invalid token start')
        self.step=step;self.predicted=set()

    def mark(self,layer):
        if self.step is None or layer not in self.targets or layer in self.predicted:
            raise ValueError('Unexpected prediction event')
        self.predicted.add(layer)

    def visible_steps(self):
        return tuple(i for i in range(1,len(self.completed)))

    def commit(self,row):
        if self.step is None or self.predicted!=self.targets:raise ValueError('Incomplete token cannot be published')
        self.completed.append(row);self.next_step+=1;self.step=None;self.predicted=set()


def admissible(rid,group,step,current_rid,current_group,current_step):
    if type(step) is not int or step<1:return False
    if rid==current_rid:return step<current_step
    return group!=current_group


def finite_pair_or_zero(m,a,z):
    import torch
    if m.dtype!=torch.bfloat16 or a.dtype!=torch.bfloat16 or z.dtype!=torch.bfloat16:
        raise ValueError('BF16 residual arithmetic required')
    state=(z+m)+a
    if not bool(torch.isfinite(state).all()):return z,True
    return state,False
