"""Load selected layer-1 supplements with exact per-position resumed keys.

Callers must provide independently receipt-verified per-request data. This
module never writes history or changes either selection; it uses saved BF16
m0 and FP32 keys without quantization, aggregation or re-computation.
"""
from __future__ import annotations
from collections import defaultdict


def gather(coordinates, source_items, *, legacy_catalog, load_legacy, load_resumed,
           load_values, load_source_ids, prefix_count=711, guard=lambda:None):
    import numpy as np
    from moe_am.coarse1000_layer1_eval import ATTENTION_VALUES, TARGETS
    from moe_am.fine_sim_lru_state import _flags_valid, _key_valid, _raw_finite
    if not all(callable(x) for x in (load_legacy,load_resumed,load_values,load_source_ids,guard)):
        raise ValueError('Verified loaders and guard are mandatory')
    if type(prefix_count) is not int or not 0<=prefix_count<=len(source_items):
        raise ValueError('Invalid legacy request boundary')
    by_id={x['id']:x for x in source_items}
    if len(by_id)!=len(source_items):raise ValueError('Duplicate source ID')
    legacy={x['id'] for x in source_items[:prefix_count]}
    coords=tuple(coordinates);n=len(coords)
    pairs=[(x['request_id'],x['decode_step']) for x in coords]
    if not 1<=n<=1000 or pairs!=sorted(set(pairs)):
        raise ValueError('Selected coordinates must be unique and canonical')
    if not isinstance(legacy_catalog,dict):raise ValueError('Verified token catalog required')
    ka=np.empty((n,64),np.float32);ke=np.empty_like(ka)
    dense=np.empty((n,2048),np.uint16);flags=np.empty(n,np.uint8)
    per_request=defaultdict(list)
    for i,row in enumerate(coords):
        rid,step=pairs[i];item=by_id.get(rid)
        if (item is None or type(step) is not int or not 1<=step<item['n_decode'] or
                any(row.get(k)!=item.get(k) for k in ('category','document_group','trace_path','trace_sha256'))):
            raise ValueError('Selected coordinate differs from source')
        per_request[rid].append((i,step))
    for rid,entries in per_request.items():
        guard();item=by_id[rid];is_old=rid in legacy
        k=(load_legacy if is_old else load_resumed)(item);v=load_values(item)
        source=np.asarray(load_source_ids(item));count=item['n_decode']
        steps=np.asarray(k['decode_steps']);ids=np.asarray(k['input_token_ids'])
        a=np.asarray(k['keys_a1']);status=np.asarray(k['flags_1'])
        vs=np.asarray(v['decode_steps']);vi=np.asarray(v['input_token_ids']);mv=np.asarray(v['dense_m0'])
        if (source.dtype!=np.int64 or source.shape!=(count,) or steps.dtype!=np.int64 or
                not np.array_equal(steps,np.arange(count,dtype=np.int64)) or ids.dtype!=np.int64 or
                not np.array_equal(ids,source) or a.dtype!=np.float32 or a.shape!=(count,64) or
                status.dtype!=np.uint8 or status.shape!=(count,) or vs.dtype!=np.int64 or vs.ndim!=1 or
                vi.dtype!=np.int64 or vi.shape!=vs.shape or mv.dtype!=np.uint16 or mv.shape!=(len(vs),2048) or
                (len(vs)>1 and (np.diff(vs)<=0).any()) or (vs<0).any() or (vs>=count).any() or
                not np.array_equal(vi,source[vs])):
            raise ValueError('Layer-1 sidecar geometry or source coordinates differ')
        e=None if is_old else np.asarray(k.get('keys_e1'))
        if not is_old and (e.dtype!=np.float32 or e.shape!=(count,64)):
            raise ValueError('Continuation requires exact per-position keys')
        lookup={int(step):j for j,step in enumerate(vs)}
        for out,step in entries:
            if step not in lookup or not bool(_flags_valid(status[step:step+1]).all()):
                raise ValueError('Selected row has missing/invalid value')
            raw=legacy_catalog.get(int(source[step])) if is_old else None
            if is_old and (not isinstance(raw,tuple) or len(raw)!=2 or
                           not isinstance(raw[1],bytes) or len(raw[1])!=256):
                raise ValueError('Legacy key missing from verified catalog')
            ka[out]=a[step]
            ke[out]=np.frombuffer(raw[1],np.float32) if is_old else e[step]
            dense[out]=mv[lookup[step]];flags[out]=status[step]
            if (not bool(_key_valid(ka[out:out+1]).all()) or
                    not bool(_key_valid(ke[out:out+1]).all()) or
                    not bool(_raw_finite(dense[out:out+1]).all())):
                raise ValueError('Selected row contains a nonfinite or zero key, or nonfinite m0')
    return {'coordinates':coords,'attention_values_axis':ATTENTION_VALUES,
            'legacy_ffn_values_axis':tuple(range(1,27)),'target_key_axis':TARGETS,
            'keys_a1':ka,'keys_e1':ke,'dense_m0':dense,'flags_1':flags}
