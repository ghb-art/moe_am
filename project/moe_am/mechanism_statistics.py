"""Request- and target-layer-equal mechanism summaries.

Confidence intervals resample whole requests with a shared draw across methods.
They describe this leave-one-request historical library, not independent runs.
"""
from collections import defaultdict
import math
import random


def _mean(values):
    values=list(values)
    return sum(values)/len(values) if values else None


def _quantile(values,p):
    values=sorted(values)
    if not values:return None
    point=(len(values)-1)*p;lo=math.floor(point);hi=math.ceil(point)
    return values[lo]+(point-lo)*(values[hi]-values[lo])


def aggregate(events,metric,*,scope='main'):
    """Return means keyed by (method, layer, request), with duplicate guards."""
    if scope not in ('main','cold_start'):raise ValueError('Invalid scope')
    sums=defaultdict(list);seen=set()
    for e in events:
        rid=e['request_id'];step=e['decode_step'];layer=e['target_layer'];method=e['method']
        key=(rid,step,layer,method)
        if key in seen:raise ValueError('Duplicate prediction event')
        seen.add(key)
        if (step==0)!=(scope=='cold_start'):continue
        value=e.get(metric)
        if value is None:continue
        if not math.isfinite(float(value)):raise ValueError('Nonfinite metric not marked missing')
        sums[method,layer,rid].append(float(value))
    return {k:_mean(v) for k,v in sums.items()}


def paired(means,method_a,method_b,*,layers=tuple(range(2,27)),repetitions=2000,seed=17):
    """B minus A, layer-equal within request; paired bootstrap by request."""
    if repetitions<1:raise ValueError('Invalid bootstrap repetitions')
    requests=sorted({rid for method,layer,rid in means if method in (method_a,method_b) and layer in layers})
    differences=[];missing=[]
    for rid in requests:
        diff=[]
        for layer in layers:
            a=means.get((method_a,layer,rid));b=means.get((method_b,layer,rid))
            if a is None or b is None:missing.append((rid,layer));continue
            diff.append(b-a)
        # Do not silently use fewer target layers for a partially observed request.
        if len(diff)==len(layers):differences.append(_mean(diff))
    if missing:raise ValueError('Paired request/layer coverage is incomplete')
    if not differences:return {'n_requests':0,'difference':None,'ci95_low':None,'ci95_high':None}
    rng=random.Random(seed);n=len(differences)
    boot=[sum(differences[rng.randrange(n)] for _ in range(n))/n for _ in range(repetitions)]
    return {'n_requests':n,'difference':_mean(differences),
            'ci95_low':_quantile(boot,.025),'ci95_high':_quantile(boot,.975)}


def nondominated(rows,quality='recall_at_6',latency='token_ms',memory='resident_bytes'):
    """Return non-dominated IDs only when all three actual measurements exist."""
    valid=[r for r in rows if all(r.get(k) is not None and math.isfinite(float(r[k])) for k in (quality,latency,memory))]
    chosen=[]
    for a in valid:
        dominated=any(b[quality]>=a[quality] and b[latency]<=a[latency] and b[memory]<=a[memory]
                      and (b[quality]>a[quality] or b[latency]<a[latency] or b[memory]<a[memory])
                      for b in valid if b is not a)
        if not dominated:chosen.append(a['method'])
    return chosen
