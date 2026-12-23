"""Paper-level policy definitions, independent of tensors and platform control."""
from collections import OrderedDict
import math


class ARC:
    def __init__(self,capacity):
        if type(capacity) is not int or capacity<1:raise ValueError('Positive ARC capacity required')
        self.c=capacity;self.p=0.;self.t1=OrderedDict();self.t2=OrderedDict();self.b1=OrderedDict();self.b2=OrderedDict()

    def adjusted_p(self,key):
        if key in self.b1:return min(self.c,self.p+max(1,len(self.b2)/len(self.b1)))
        if key in self.b2:return max(0,self.p-max(1,len(self.b1)/len(self.b2)))
        return self.p

    def order(self,key):
        p=self.adjusted_p(key)
        recent=bool(self.t1) and (len(self.t1)>p or key in self.b2 and len(self.t1)==p)
        return list(self.t1 if recent else self.t2)+list(self.t2 if recent else self.t1)

    def evict(self,key):
        if key in self.t1:del self.t1[key];self.b1[key]=None
        elif key in self.t2:del self.t2[key];self.b2[key]=None
        else:raise ValueError('Evicted ARC ID was not resident')
        while len(self.b1)>self.c:self.b1.popitem(last=False)
        while len(self.b2)>self.c:self.b2.popitem(last=False)
        while len(self.b1)+len(self.b2)>self.c:
            (self.b1 if self.b1 else self.b2).popitem(last=False)

    def replace(self,key,victim=None):
        ghost=key in self.b1 or key in self.b2
        p=self.adjusted_p(key)
        drop_recent=False
        if not ghost:
            if len(self.t1)+len(self.b1)==self.c:
                if len(self.t1)<self.c:
                    if self.b1:self.b1.popitem(last=False)
                else:drop_recent=True
            elif len(self.t1)+len(self.b1)<self.c and len(self.t1)+len(self.t2)+len(self.b1)+len(self.b2)>=2*self.c:
                if self.b2:self.b2.popitem(last=False)
        if victim is not None:
            if victim in self.t1:
                del self.t1[victim]
                if not drop_recent:self.b1[victim]=None
            elif victim in self.t2:del self.t2[victim];self.b2[victim]=None
            else:raise ValueError('Unknown physical ARC victim')
        self.p=p;self.b1.pop(key,None);self.b2.pop(key,None)
        (self.t2 if ghost else self.t1)[key]=None
        if len(self.t1)+len(self.t2)>self.c:raise ValueError('ARC resident overflow')

    def admit(self,key):
        if key in self.t1 or key in self.t2:raise ValueError('Duplicate ARC admission')
        ghost=key in self.b1 or key in self.b2
        self.p=self.adjusted_p(key)
        self.b1.pop(key,None);self.b2.pop(key,None)
        (self.t2 if ghost else self.t1)[key]=None
        if len(self.t1)+len(self.t2)>self.c:raise ValueError('ARC exceeds physical capacity')

    def hit(self,key):
        if key in self.t1:del self.t1[key];self.t2[key]=None
        elif key in self.t2:self.t2.move_to_end(key)
        else:raise ValueError('Hit on absent ARC ID')


def shallow_counts(total,*,layers=26,experts=64,shallow=4):
    if not 0<total<=layers*experts:raise ValueError('Invalid cache capacity')
    counts={l:0 for l in range(1,layers+1)}
    if total<shallow*experts:
        for l in counts:counts[l]=min(experts,total);total-=counts[l]
    else:
        for l in range(1,shallow+1):counts[l]=experts
        remaining=total-shallow*experts;q,r=divmod(remaining,layers-shallow)
        for l in range(shallow+1,layers+1):counts[l]=q+(l-shallow-1<r)
    return counts


def budget_n(compute_ms,transfer_ms):
    if not math.isfinite(compute_ms) or not math.isfinite(transfer_ms) or compute_ms<0 or transfer_ms<=0:
        raise ValueError('Invalid offline timing calibration')
    return min(64,int(compute_ms//transfer_ms))


def low_popularity(counts,rate):
    if not 0<=rate<=1 or any(type(v) is not int or v<0 for v in counts.values()):raise ValueError('Invalid popularity')
    used=0;result=[];limit=sum(counts.values())*rate
    for e,n in sorted(counts.items(),key=lambda x:(x[1],x[0])):
        if used+n>limit:break
        used+=n;result.append(e)
    return result


def candidate_ids(probabilities,n):
    """Strictly above linearly interpolated p75, then ranked time-budget cap."""
    p=list(map(float,probabilities))
    if len(p)!=64 or any(not math.isfinite(x) for x in p):raise ValueError('Expected 64 finite expert scores')
    ordered=sorted(p);threshold=ordered[47]+.25*(ordered[48]-ordered[47])
    full=sorted((e for e in range(64) if p[e]>threshold),key=lambda e:(-p[e],e))
    return full,full[:max(0,min(64,n))],threshold
