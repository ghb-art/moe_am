"""First-prediction cache replay with fixed 1/2/3 missing-expert budgets.

Target expert IDs are an unordered native Top-6 set: prediction array order
is NEVER interpreted as router score. At E0, rank predicted-but-absent keys
by same-layer cumulative native activation count from fully completed prior
tokens, descending, then expert ID ascending. With no past history the score
is zero for every key, so expert ID alone decides. Only chosen missing keys
are prefetched; resident prediction hits do not refresh the LRU.

All decisions are made at target l's E0 before the actual layer l-1 demand.
Instantaneous predictions and transfers are hypothetical; no actual timing,
GPU memory feasibility, offloading correctness or inference speed is tested.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from pathlib import Path

from .cache_trace_analysis import (EXPERT_BYTES_BF16, K, NATIVE_LAYERS, ROOT,
                                   load_sources, read_events, sha)
from .cache_policy_simulator import CAPACITY, LRU, bootstrap_mean_diff, split_ids
from .cache_first_filter_simulator_v2 import selection, prefetch_missing_no_refresh

POLICIES=('demand_lru','eager_top6_lru','miss_only_no_refresh',
          'previous_token_miss_only','last_two_tokens_miss_only',
          'frequency_ranked_missing_1','frequency_ranked_missing_2','frequency_ranked_missing_3')
LIMITS={'frequency_ranked_missing_1':1,'frequency_ranked_missing_2':2,
        'frequency_ranked_missing_3':3}
METRICS=('demand_experts','demand_hits','demand_misses','demand_loads',
         'prediction_triggers','prediction_fallbacks','prediction_correct',
         'predicted_already_resident','filter_selected','filter_omitted',
         'filter_omitted_correct_missing','selected_correct_missing',
         'prefetch_loads','wrong_target_prefetch_loads','prefetch_evictions',
         'trigger_evicted_current_demand','correct_prefetch_survived_to_demand',
         'correct_prefetch_lost_before_demand','correct_pred_resident_at_demand')


def rank_missing(predicted,resident,layer,frequency,limit):
    """Rank missing predicted keys without using original Top-6 array order."""
    if type(layer) is not int or type(limit) is not int or not 1<=limit<=3:
        raise ValueError('Invalid physical target layer or fixed budget')
    predicted=frozenset(predicted);resident=frozenset(resident)
    if any(not isinstance(k,tuple) or len(k)!=2 or k[0]!=layer or type(k[1]) is not int
           or not 0<=k[1]<64 for k in predicted):
        raise ValueError('Predictions must belong to one target physical layer')
    if any(type(k) is not int or type(v) is not int or not 0<=k<64 or v<0
           for k,v in frequency.items()):raise ValueError('Invalid past-count table')
    missing=predicted-resident
    return tuple(sorted(missing,key=lambda key:(-frequency.get(key[1],0),key[1]))[:limit])


def prefetch_ranked(cache,ordered):
    """Admit already-ranked missing experts in that deterministic order."""
    before=cache.resident();admitted=[];evicted=[]
    if len(ordered)!=len(set(ordered)) or any(k in before for k in ordered):
        raise ValueError('Ranked prefetch must contain unique missing experts')
    for key in ordered:
        evicted.extend(cache._admit(key,set()));admitted.append(key)
    return before,frozenset(admitted),frozenset(evicted)


def run_request(rid,steps,fields,events,policy,*,capacity=CAPACITY,layers=NATIVE_LAYERS):
    if policy not in POLICIES:raise ValueError('Unknown fixed policy')
    if not layers or tuple(layers)!=tuple(range(1,max(layers)+1)):
        raise ValueError('Contiguous physical layers required')
    cache=LRU(capacity);history=defaultdict(lambda:deque(maxlen=2))
    frequency=defaultdict(Counter);per_layer=defaultdict(Counter)
    for step in range(steps):
        completed_current={};fresh_for_target={}
        for layer in layers:
            i=(step*26+layer-1)*K
            native=frozenset((layer,x) for x in fields['expert_ids'][i:i+K])
            if len(native)!=K:raise ValueError('Invalid native Top-6')
            target=layer+1
            if target in layers:
                truth,pred,fallback=events[(step,target)]
                predicted=frozenset((target,x) for x in pred);before=cache.resident()
                if policy in LIMITS:
                    ordered=rank_missing(predicted,before,target,frequency[target],LIMITS[policy])
                    chosen=frozenset(ordered)
                else:
                    ordered=();chosen=selection(policy,predicted,tuple(history[target]))
                if not chosen<=predicted:raise RuntimeError('Unpredicted expert selected')
                admitted=evicted=frozenset()
                if policy=='eager_top6_lru':before,admitted,evicted=cache.prefetch(chosen)
                elif policy in LIMITS:before,admitted,evicted=prefetch_ranked(cache,ordered)
                elif policy!='demand_lru':before,admitted,evicted=prefetch_missing_no_refresh(cache,chosen)
                target_truth=frozenset((target,x) for x in truth)
                correct_missing=(predicted&target_truth)-before;c=per_layer[target]
                c['prediction_triggers']+=1;c['prediction_fallbacks']+=int(fallback is not None)
                c['prediction_correct']+=len(predicted&target_truth)
                c['predicted_already_resident']+=len(predicted&before)
                c['filter_selected']+=len(chosen);c['filter_omitted']+=len(predicted-chosen)
                c['filter_omitted_correct_missing']+=len(correct_missing-chosen)
                c['selected_correct_missing']+=len(correct_missing&chosen)
                c['prefetch_loads']+=len(admitted);c['wrong_target_prefetch_loads']+=len(admitted-target_truth)
                c['prefetch_evictions']+=len(evicted);c['trigger_evicted_current_demand']+=len(evicted&native)
                fresh_for_target[target]=admitted
            if layer>1:
                truth,pred,_=events[(step,layer)]
                if native!=frozenset((layer,x) for x in truth):
                    raise ValueError('Native target and sealed prediction mismatch')
                resident=cache.resident();predicted=frozenset((layer,x) for x in pred)
                need=fresh_for_target.get(layer,frozenset())&native;c=per_layer[layer]
                c['correct_prefetch_survived_to_demand']+=len(need&resident)
                c['correct_prefetch_lost_before_demand']+=len(need-resident)
                c['correct_pred_resident_at_demand']+=len(predicted&native&resident)
            hits,misses=cache.demand(native);c=per_layer[layer]
            c['demand_experts']+=K;c['demand_hits']+=hits;c['demand_misses']+=misses;c['demand_loads']+=misses
            completed_current[layer]=native
            if len(cache.resident())>capacity:raise RuntimeError('Expert capacity exceeded')
        if set(completed_current)!=set(layers):raise RuntimeError('Incomplete native token')
        # Frequency and last-1/2 history are only updated after complete token.
        for layer,native in completed_current.items():
            history[layer].append(native)
            frequency[layer].update(x for _,x in native)
    total=Counter()
    for layer in layers:
        c=per_layer[layer]
        if c['demand_hits']+c['demand_misses']!=c['demand_experts'] or c['demand_loads']!=c['demand_misses']:
            raise RuntimeError('Native demand counters do not conserve events')
        total.update(c)
    return total,per_layer


def write_csv(path,fields,rows):
    with open(path,'x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def run(root,output):
    from .history_v2_budget import v2_budget
    from . import cache_trace_analysis,cache_policy_simulator,cache_first_filter_simulator_v2
    output=Path(output)
    if not output.is_absolute() or not output.resolve().is_relative_to(Path('/opt/moe/data/results').resolve()):
        raise ValueError('Output must be an absolute path under results')
    if output.exists():raise FileExistsError('Refusing to overwrite any result')
    partial=output.with_name(output.name+'.partial')
    if partial.exists():raise FileExistsError('Prior partial result requires review')
    v2_budget(16<<20,limit_bytes=24<<30)
    items,source=load_sources(root);splits=split_ids([x['rid'] for x in items]);rows=[];layer_rows=[]
    for item in items:
        events=read_events(item)
        for policy in POLICIES:
            total,layers=run_request(item['rid'],item['steps'],item['fields'],events,policy)
            row={'request_id':item['rid'],'split':splits[item['rid']],'policy':policy,
                 'decode_steps':item['steps'],**{x:total[x] for x in METRICS}}
            row['total_h2d_loads']=row['demand_loads']+row['prefetch_loads']
            row['total_h2d_payload_bytes']=row['total_h2d_loads']*EXPERT_BYTES_BF16;rows.append(row)
            for layer in NATIVE_LAYERS:
                layer_rows.append({'request_id':item['rid'],'split':splits[item['rid']],'policy':policy,
                                   'layer':layer,**{x:layers[layer][x] for x in METRICS}})
    by={(x['request_id'],x['policy']):x for x in rows};paired=[]
    for split in ('exploration','confirmation','all'):
        ids=sorted(rid for rid in splits if split=='all' or splits[rid]==split)
        for policy in POLICIES[1:]:
            for base in ('demand_lru','eager_top6_lru'):
                if base==policy:continue
                for field in ('demand_hits','demand_misses','total_h2d_loads','wrong_target_prefetch_loads','trigger_evicted_current_demand'):
                    delta=[by[(rid,policy)][field]-by[(rid,base)][field] for rid in ids]
                    mean,lo,hi=bootstrap_mean_diff(delta)
                    paired.append({'split':split,'policy':policy,'baseline':base,'metric':field,
                                   'requests':len(ids),'paired_mean_delta':mean,
                                   'bootstrap_95_low':lo,'bootstrap_95_high':hi})
    partial.mkdir(parents=True,exist_ok=False)
    write_csv(partial/'request_metrics.csv',list(rows[0]),rows)
    write_csv(partial/'request_layer_metrics.csv',list(layer_rows[0]),layer_rows)
    write_csv(partial/'paired_comparisons.csv',list(paired[0]),paired)
    summary={'passed':True,'dataset':'gsm8k','requests':len(items),'policies':list(POLICIES),
       'capacity_experts':CAPACITY,'expert_bf16_bytes_each':EXPERT_BYTES_BF16,
       'expert_payload_bytes':CAPACITY*EXPERT_BYTES_BF16,'source':source,
       'source_code_sha256':{'cache_first_ranked_simulator_v3.py':sha(Path(__file__)),
           'cache_first_filter_simulator_v2.py':sha(Path(cache_first_filter_simulator_v2.__file__)),
           'cache_policy_simulator.py':sha(Path(cache_policy_simulator.__file__)),
           'cache_trace_analysis.py':sha(Path(cache_trace_analysis.__file__))},
       'request_split_seed':17,'request_split':splits,'bootstrap_samples':2000,
       'policy_definitions':{'demand_lru':'native demand only global LRU',
          'eager_top6_lru':'all first predictions; refresh resident LRU hits and prefetch missing',
          'miss_only_no_refresh':'all first predicted experts; only absent keys admitted, resident keys not refreshed',
          'previous_token_miss_only':'prediction intersect previous fully completed token same-layer native experts; missing only',
          'last_two_tokens_miss_only':'prediction intersect last two fully completed tokens same-layer native experts; missing only',
          'frequency_ranked_missing_1/2/3':'choose at most 1/2/3 predicted missing experts by same-layer prior completed-token native activation frequency descending, expert ID ascending; no hit refresh'},
       'ranking_note':'Top-6 prediction is treated as an unordered set. Rank is NOT a predicted router score; zero-history ties resolve by expert ID.',
       'event_schedule':'each token and physical layer i: select first E0 prediction for i+1 using cache and prior COMPLETED token history only, instant prefetch before native demand i; all actual Top-6 pinned during native set demand; publish frequency/history only after all layers of the token complete',
       'timing_assumption':'first prediction and every transfer assumed instant and timely; saved traces do not prove live availability or real speedup',
       'wrong_prediction_definition':'newly prefetched expert absent from corresponding target Top-6; it could still benefit a later token',
       'trigger_eviction_definition':'prefetch for target i+1 evicted experts later demanded by the immediately following native layer i; truth is not supplied to policy',
       'budget':'512 routed expert payloads only; nonexpert/shared weights, KV, activations, allocator, transfer buffers and predictor are excluded; 13GB total and transient residency not verified',
       'split_note':'all budgets and policies fixed before evaluation, seed17 25/25 request split; confirmation not used to choose policies; old leave-one-out predictor histories overlap requests, so split is not pristine independent model validation',
       'limitations':['cache starts empty per request','no prompt/prefill route trace or cross-request persistence','native layer1 included but has no earlier predictor','zero history ranks by expert ID','Top-6 demand ascending within-layer order is a simulation convention','no bandwidth/transfer-overlap or predictor-ready model','offload numerical parity and generated tokens not established by replay']}
    summary['outputs_sha256']={p.name:sha(p) for p in partial.iterdir() if p.is_file()}
    with open(partial/'summary.json','x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2);f.write('\n')
    partial.rename(output)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();s=run(args.source,args.output)
    print(json.dumps({'passed':s['passed'],'requests':s['requests'],'output':str(args.output)}))


if __name__=='__main__':main()
