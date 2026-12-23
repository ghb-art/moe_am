"""Ideal-instant, causal first/corrected prediction expert-cache replay.

At physical layer i, first prediction for target i+1 is applied *before* the
native MoE i demand; the corrected target i+1 prediction is applied only
*after* native MoE i has completed, before target-layer attention/routing.
Native demand is an atomic Top-6 set pinned throughout execution. Both
predictions and transfers are optimistically assumed instantaneous; these
offline predictions have no proven live availability. This is NOT an actual
offloading experiment, GPU memory measurement or inference speed test.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

from .cache_trace_analysis import (EXPERT_BYTES_BF16, K, LAYERS, NATIVE_LAYERS,
                                   ROOT, load_sources, parse_top6, read_events, sha)
from .cache_policy_simulator import (CAPACITY, LRU, bootstrap_mean_diff, split_ids)

POLICIES=('demand_lru','first_only_lru','first_then_corrected_lru')
METRICS=('demand_experts','demand_hits','demand_misses','demand_loads',
         'first_triggers','first_prediction_correct','first_prediction_fallbacks',
         'first_prediction_already_resident','first_prefetch_loads','first_wrong_target_loads',
         'first_prefetch_evictions','first_evicted_current_demand',
         'corrected_triggers','corrected_prediction_correct','corrected_prediction_fallbacks',
         'corrected_new_vs_first','corrected_already_resident','corrected_prefetch_loads',
         'corrected_wrong_target_loads','corrected_prefetch_evictions','corrected_evicted_first_correct',
         'first_correct_resident_at_demand','corrected_correct_resident_at_demand',
         'first_loaded_correct_survived','first_loaded_correct_lost',
         'corrected_loaded_correct_survived','corrected_loaded_correct_lost')


def read_dual_events(item):
    """Validate first/native via shared reader and corrected coords separately."""
    first=read_events(item);corrected={};rid=item['rid'];steps=item['steps']
    with gzip.open(item['event_path'],'rt',encoding='utf-8') as f:
        for line in f:
            e=json.loads(line);key=(e.get('decode_step'),e.get('target_layer'))
            if (e.get('request_id')!=rid or key not in first or key in corrected):
                raise ValueError('Invalid or duplicate corrected event')
            stage=e.get('stages',{}).get('corrected',{}).get('space')
            if not isinstance(stage,dict):raise ValueError('Missing corrected local prediction')
            corrected[key]=(parse_top6(stage.get('predicted_experts')),stage.get('fallback_reason'))
    if set(corrected)!=set(first) or len(corrected)!=steps*len(LAYERS):
        raise ValueError('Corrected prediction coverage differs')
    return {key:(first[key][0],first[key][1],first[key][2],*corrected[key]) for key in first}


def run_request(rid,steps,fields,events,policy,*,capacity=CAPACITY,layers=NATIVE_LAYERS):
    if policy not in POLICIES:raise ValueError('Unknown fixed policy')
    if not layers or tuple(layers)!=tuple(range(1,max(layers)+1)):
        raise ValueError('Contiguous physical layers required')
    cache=LRU(capacity);per_layer=defaultdict(Counter);total=Counter()
    for step in range(steps):
        pending={}
        for layer in layers:
            i=(step*26+layer-1)*K
            native=frozenset((layer,x) for x in fields['expert_ids'][i:i+K])
            if len(native)!=K:raise ValueError('Invalid native Top-6')
            target=layer+1
            if target in layers:
                truth,first,first_fallback,_,_=events[(step,target)]
                predicted=frozenset((target,x) for x in first)
                target_truth=frozenset((target,x) for x in truth)
                # Only predicted keys and cache state are passed to policy.
                before=cache.resident();loaded=evicted=frozenset()
                if policy!='demand_lru':before,loaded,evicted=cache.prefetch(predicted)
                c=per_layer[target];c['first_triggers']+=1
                c['first_prediction_correct']+=len(predicted&target_truth)
                c['first_prediction_fallbacks']+=int(first_fallback is not None)
                c['first_prediction_already_resident']+=len(predicted&before)
                c['first_prefetch_loads']+=len(loaded)
                c['first_wrong_target_loads']+=len(loaded-target_truth)
                c['first_prefetch_evictions']+=len(evicted)
                c['first_evicted_current_demand']+=len(evicted&native)
                pending[target]={'first':predicted,'first_loaded':loaded,'first_truth':target_truth,
                                 'corrected':frozenset(),'corrected_loaded':frozenset()}
            if layer>1:
                truth,first,_,corrected,_=events[(step,layer)]
                if native!=frozenset((layer,x) for x in truth):
                    raise ValueError('Native target and sealed prediction mismatch')
                stage=pending[layer];resident=cache.resident();c=per_layer[layer]
                need1=stage['first_loaded']&native;need2=stage['corrected_loaded']&native
                c['first_correct_resident_at_demand']+=len(stage['first']&native&resident)
                c['first_loaded_correct_survived']+=len(need1&resident)
                c['first_loaded_correct_lost']+=len(need1-resident)
                # The counter is meaningful only in the dual policy where E1
                # has actually been made available and applied.
                c['corrected_correct_resident_at_demand']+=len(stage['corrected']&native&resident)
                c['corrected_loaded_correct_survived']+=len(need2&resident)
                c['corrected_loaded_correct_lost']+=len(need2-resident)
            # Native Top-6 is pinned internally from its first hit/load until
            # the entire current-layer demand has completed.
            hits,misses=cache.demand(native);c=per_layer[layer]
            c['demand_experts']+=K;c['demand_hits']+=hits;c['demand_misses']+=misses;c['demand_loads']+=misses
            # E1 is revealed only after current MoE is complete; no current
            # expert remains executing when correction prefetch can evict.
            if target in layers and policy=='first_then_corrected_lru':
                truth,first,_,corrected,corrected_fallback=events[(step,target)]
                predicted=frozenset((target,x) for x in corrected)
                target_truth=frozenset((target,x) for x in truth)
                before,loaded,evicted=cache.prefetch(predicted)
                c=per_layer[target];c['corrected_triggers']+=1
                c['corrected_prediction_correct']+=len(predicted&target_truth)
                c['corrected_prediction_fallbacks']+=int(corrected_fallback is not None)
                c['corrected_new_vs_first']+=len(predicted-pending[target]['first'])
                c['corrected_already_resident']+=len(predicted&before)
                c['corrected_prefetch_loads']+=len(loaded)
                c['corrected_wrong_target_loads']+=len(loaded-target_truth)
                c['corrected_prefetch_evictions']+=len(evicted)
                c['corrected_evicted_first_correct']+=len(evicted&pending[target]['first']&target_truth)
                pending[target]['corrected']=predicted;pending[target]['corrected_loaded']=loaded
            if len(cache.resident())>capacity:raise RuntimeError('Expert cache exceeded capacity')
    for layer in layers:
        c=per_layer[layer]
        if c['demand_hits']+c['demand_misses']!=c['demand_experts'] or c['demand_loads']!=c['demand_misses']:
            raise RuntimeError('Native demand counters do not conserve events')
        total.update(c)
    return total,per_layer


def write_csv(path,fieldnames,rows):
    with open(path,'x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader();w.writerows(rows)


def run(root,output):
    from .history_v2_budget import v2_budget
    from . import cache_trace_analysis,cache_policy_simulator
    output=Path(output)
    if not output.is_absolute() or not output.resolve().is_relative_to(Path('/opt/moe/data/results').resolve()):
        raise ValueError('Output must be an absolute path under results')
    if output.exists():raise FileExistsError('Refusing to overwrite result')
    partial=output.with_name(output.name+'.partial')
    if partial.exists():raise FileExistsError('Prior partial output requires review')
    v2_budget(16<<20,limit_bytes=24<<30)
    items,source=load_sources(root);splits=split_ids([x['rid'] for x in items]);rows=[];layer_rows=[]
    for item in items:
        events=read_dual_events(item)
        for policy in POLICIES:
            total,layers=run_request(item['rid'],item['steps'],item['fields'],events,policy)
            row={'request_id':item['rid'],'split':splits[item['rid']],'policy':policy,
                 'decode_steps':item['steps'],**{x:total[x] for x in METRICS}}
            row['total_h2d_loads']=row['demand_loads']+row['first_prefetch_loads']+row['corrected_prefetch_loads']
            row['total_h2d_payload_bytes']=row['total_h2d_loads']*EXPERT_BYTES_BF16;rows.append(row)
            for layer in NATIVE_LAYERS:
                layer_rows.append({'request_id':item['rid'],'split':splits[item['rid']],'policy':policy,
                                   'layer':layer,**{x:layers[layer][x] for x in METRICS}})
    by={(x['request_id'],x['policy']):x for x in rows};paired=[]
    for split in ('exploration','confirmation','all'):
        ids=sorted(rid for rid in splits if split=='all' or splits[rid]==split)
        for comparison,policy,base in (('dual_minus_first','first_then_corrected_lru','first_only_lru'),
                                       ('dual_minus_demand','first_then_corrected_lru','demand_lru'),
                                       ('first_minus_demand','first_only_lru','demand_lru')):
            for field in ('demand_hits','demand_misses','total_h2d_loads','first_evicted_current_demand'):
                delta=[by[(rid,policy)][field]-by[(rid,base)][field] for rid in ids]
                mean,lo,hi=bootstrap_mean_diff(delta)
                paired.append({'split':split,'comparison':comparison,'metric':field,'requests':len(ids),
                               'paired_mean_delta':mean,'bootstrap_95_low':lo,'bootstrap_95_high':hi})
    partial.mkdir(parents=True,exist_ok=False)
    write_csv(partial/'request_metrics.csv',list(rows[0]),rows)
    write_csv(partial/'request_layer_metrics.csv',list(layer_rows[0]),layer_rows)
    write_csv(partial/'paired_comparisons.csv',list(paired[0]),paired)
    summary={'passed':True,'dataset':'gsm8k','requests':len(items),'policies':list(POLICIES),
       'capacity_experts':CAPACITY,'expert_bf16_bytes_each':EXPERT_BYTES_BF16,
       'expert_payload_bytes':CAPACITY*EXPERT_BYTES_BF16,'source':source,
       'source_code_sha256':{'cache_dual_phase_simulator.py':sha(Path(__file__)),
           'cache_policy_simulator.py':sha(Path(cache_policy_simulator.__file__)),
           'cache_trace_analysis.py':sha(Path(cache_trace_analysis.__file__))},
       'request_split_seed':17,'request_split':splits,'bootstrap_samples':2000,
       'policy_definitions':{'demand_lru':'no prefetch',
         'first_only_lru':'first/E0 Top-6 instantaneous prefetch, LRU hit refresh',
         'first_then_corrected_lru':'first/E0 and corrected/E1 Top-6 instantaneous prefetch, each refreshes LRU; no artificial invalidation of first results'},
       'event_schedule':'at each layer i: E0 prediction for target i+1 and first prefetch; native MoE i demand protected through completion; then E1 corrected prediction and prefetch for i+1; after next layer attention, E0 of i+2 precedes native MoE i+1',
       'timing_assumption':'first and corrected predictions and both transfers assumed instant and timely; saved traces do not prove availability, actual memory residency or speedup',
       'wrong_prediction_definition':'newly prefetched expert absent from the corresponding target Top-6; it could still benefit a later token',
       'first_evicted_current_demand_definition':'first-stage prefetch evicted experts demanded by immediately subsequent current-layer MoE; current target truth is not supplied to policy',
       'corrected_evicted_first_correct_definition':'correction prefetch evicted experts that first predicted correctly for the same target',
       'budget':'512 equal-size routed expert payloads only; 13G total feasibility and transient residency are not modeled',
       'split_note':'fixed policies and seed17 25/25 request split; no holdout tuning; predictor histories overlap requests, so split is not pristine independent model validation',
       'limitations':['no prompt/prefill routing trace','cache starts empty per request','within-layer ascending expert order is an explicit model convention','all current demand experts pinned during execution','false predictions may be useful later','offload must separately verify numeric parity','no bandwidth or transfer overlap model']}
    summary['outputs_sha256']={p.name:sha(p) for p in partial.iterdir() if p.is_file()}
    with open(partial/'summary.json','x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2);f.write('\n')
    partial.rename(output)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();s=run(args.source,args.output)
    print(json.dumps({'passed':s['passed'],'requests':s['requests'],'output':str(args.output)}))


if __name__=='__main__':main()
