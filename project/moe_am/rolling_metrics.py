"""Request-equal statistics for actual rolling-prefetch observations."""
from collections import defaultdict
import random


def _experts(value, *, empty=False):
    if value is None and empty:return set()
    if (not isinstance(value,(list,tuple,set)) or len(value)!=6 or len(set(value))!=6
            or any(type(x) is not int or not 0<=x<64 for x in value)):
        raise ValueError('Expert selection must contain six distinct IDs')
    return set(value)


def prediction_measures(truth, prediction, *, timely):
    actual=_experts(truth)
    if type(timely) is not bool:raise ValueError('Timeliness must be explicit')
    candidate=_experts(prediction,empty=True) if timely else set()
    if timely and not candidate:raise ValueError('A timely prediction must contain IDs')
    return {'recall':len(actual & candidate)/6, 'exact':float(actual==candidate),
            'timely':float(timely)}


def per_request_layer(events):
    """Equal token weight within a layer; cold-start and main are separate."""
    buckets=defaultdict(list);seen=set()
    for row in events:
        step,layer=row['step'],row['layer'];key=(step,layer)
        if (type(step) is not int or not 0<=step<64 or type(layer) is not int
                or not 2<=layer<=26 or key in seen):
            raise ValueError('Duplicate or invalid prediction event')
        seen.add(key)
        values={}
        for label in ('first','latest'):
            metrics=prediction_measures(row['truth'],row.get(label),timely=row[label+'_timely'])
            values.update({label+'_'+k:v for k,v in metrics.items()})
        buckets[(layer,'cold' if step==0 else 'main')].append(values)
    output=[]
    for (layer,scope),values in sorted(buckets.items()):
        output.append({'layer':layer,'scope':scope,'events':len(values),
            **{key:sum(x[key] for x in values)/len(values) for key in values[0]}})
    return output


def mean(values):
    values=list(values)
    return sum(values)/len(values) if values else None


def bootstrap_paired(left,right,*,draws=2000,seed=17):
    """Inputs are same-request scalars; return right minus left."""
    if set(left)!=set(right) or len(left)<2 or type(draws) is not int or draws<1:
        raise ValueError('Paired bootstrap requires the same two or more requests')
    ids=sorted(left);diff=[right[i]-left[i] for i in ids]
    rng=random.Random(seed);n=len(diff)
    trials=sorted(sum(diff[rng.randrange(n)] for _ in range(n))/n for _ in range(draws))
    return {'requests':n,'difference':mean(diff),'ci95_low':trials[int(.025*(draws-1))],
            'ci95_high':trials[int(.975*(draws-1))],'draws':draws}


def request_equal_layer_equal(request_layers,field,*,scope='main'):
    """Give each available physical layer one vote within each request."""
    buckets=defaultdict(list)
    for row in request_layers:
        if row['scope']==scope and row.get(field) is not None:
            buckets[row['request_id']].append(float(row[field]))
    return {rid:mean(values) for rid,values in buckets.items() if values}
