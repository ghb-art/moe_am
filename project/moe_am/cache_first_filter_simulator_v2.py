"""Fixed, causal first-prediction cache-admission study on saved GSM8K traces.

Five preregistered 512-slot policies: demand LRU; all-first-Top6 prefetch
with LRU refresh; miss-only no-refresh; miss-only same-layer prior-token
intersection; and miss-only same-layer last-two-completed-tokens intersection.

At physical layer i, the saved first prediction for i+1 is assumed available
at E0, before native MoE i demand. Only fully completed past tokens are
visible for temporal filters. All prefetch and H2D are idealized as instant;
offline events do not establish readiness, real GPU memory fit, or speedup.
No corrected prediction is read or used.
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

POLICIES=('demand_lru','eager_top6_lru','miss_only_no_refresh',
          'previous_token_miss_only','last_two_tokens_miss_only')
METRICS=('demand_experts','demand_hits','demand_misses','demand_loads',
         'prediction_triggers','prediction_fallbacks','prediction_correct',
         'predicted_already_resident','filter_selected','filter_omitted',
         'filter_omitted_correct_missing','selected_correct_missing',
         'prefetch_loads','wrong_target_prefetch_loads','prefetch_evictions',
         'trigger_evicted_current_demand','correct_prefetch_survived_to_demand',
         'correct_prefetch_lost_before_demand','correct_pred_resident_at_demand')


def selection(policy,predicted,completed_same_layer):
    """Return only keys eligible at E0; do not pass native current/future truth."""
    if policy not in POLICIES:raise ValueError('Unknown fixed policy')
    if policy=='demand_lru':return frozenset()
    if policy in ('eager_top6_lru','miss_only_no_refresh'):return predicted
    if policy=='previous_token_miss_only':
        return predicted & (completed_same_layer[-1] if completed_same_layer else frozenset())
    past=frozenset().union(*tuple(completed_same_layer)[-2:]) if completed_same_layer else frozenset()
    return predicted & past


def prefetch_missing_no_refresh(cache, keys):
    """LRU admit only absent keys; already resident keys retain their recency."""
    before=cache.resident();admitted=[];evicted=[]
    for key in sorted(keys-before):
        evicted.extend(cache._admit(key,set()));admitted.append(key)
    return before,frozenset(admitted),frozenset(evicted)


def run_request(rid,steps,fields,events,policy,*,capacity=CAPACITY,layers=NATIVE_LAYERS):
    if policy not in POLICIES:raise ValueError('Unknown fixed policy')
    if not layers or tuple(layers)!=tuple(range(1,max(layers)+1)):
        raise ValueError('Contiguous physical layers required')
    cache=LRU(capacity);history=defaultdict(lambda:deque(maxlen=2));per_layer=defaultdict(Counter)
    for step in range(steps):
        completed_current={};fresh_for_target={}
        for layer in layers:
            i=(step*26+layer-1)*K
            native=frozenset((layer,x) for x in fields['expert_ids'][i:i+K])
            if len(native)!=K:raise ValueError('Invalid native Top-6')
            target=layer+1
            if target in layers:
                truth,pred,fallback=events[(step,target)]
                predicted=frozenset((target,x) for x in pred)
                # The policy sees only first prediction, own cache and actual
                # routes from completed previous tokens; never target truth.
                chosen=selection(policy,predicted,tuple(history[target]))
                if not chosen<=predicted:raise RuntimeError('Filter admitted unpredicted expert')
                before=cache.resident();admitted=evicted=frozenset()
                if policy=='eager_top6_lru':before,admitted,evicted=cache.prefetch(chosen)
                elif policy!='demand_lru':before,admitted,evicted=prefetch_missing_no_refresh(cache,chosen)
                # Ground truth below is solely used for retrospective scoring.
                target_truth=frozenset((target,x) for x in truth)
                correct_missing=(predicted & target_truth)-before
                c=per_layer[target];c['prediction_triggers']+=1
                c['prediction_fallbacks']+=int(fallback is not None)
                c['prediction_correct']+=len(predicted&target_truth)
                c['predicted_already_resident']+=len(predicted&before)
                c['filter_selected']+=len(chosen);c['filter_omitted']+=len(predicted-chosen)
                c['filter_omitted_correct_missing']+=len(correct_missing-chosen)
                c['selected_correct_missing']+=len(correct_missing&chosen)
                c['prefetch_loads']+=len(admitted)
                c['wrong_target_prefetch_loads']+=len(admitted-target_truth)
                c['prefetch_evictions']+=len(evicted)
                c['trigger_evicted_current_demand']+=len(evicted&native)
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
        # Historical routes become visible atomically only after every layer
        # of the current token has completed; no same-token information leaks.
        if set(completed_current)!=set(layers):raise RuntimeError('Incomplete native token')
        for layer,native in completed_current.items():history[layer].append(native)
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
    from . import cache_trace_analysis,cache_policy_simulator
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
       'source_code_sha256':{'cache_first_filter_simulator_v2.py':sha(Path(__file__)),
           'cache_policy_simulator.py':sha(Path(cache_policy_simulator.__file__)),
           'cache_trace_analysis.py':sha(Path(cache_trace_analysis.__file__))},
       'request_split_seed':17,'request_split':splits,'bootstrap_samples':2000,
       'policy_definitions':{'demand_lru':'global native demand only',
          'eager_top6_lru':'all first predictions; refresh resident LRU hits and prefetch missing',
          'miss_only_no_refresh':'all first predicted experts; only absent keys admitted, resident keys not refreshed',
          'previous_token_miss_only':'filter first prediction to prior fully completed token native experts of same physical target layer; prefetch absent keys only',
          'last_two_tokens_miss_only':'filter first prediction to native experts used in either of last two fully completed tokens of the same physical target layer; prefetch absent keys only'},
       'event_schedule':'for each token and physical layer i=1..26: filter first E0 prediction for i+1 and instant prefetch before native demand i; all actual Top-6 pinned during native set demand; only publish token route history after all 26 layers complete',
       'timing_assumption':'first prediction and every transfer assumed instant and timely; saved traces do not prove live availability or any real speedup',
       'wrong_prediction_definition':'newly prefetched expert absent from corresponding target Top-6; it could still benefit a later token',
       'trigger_eviction_definition':'prefetch for target i+1 evicted experts later demanded by the immediately following native layer i; truth is not supplied to policy',
       'budget':'512 routed expert payloads only; nonexpert/shared weights, KV, activations, allocator, transfer buffers and predictor are excluded; 13G total and transient residency are not verified',
       'split_note':'fixed policies and seed17 25/25 request split; confirmation not used to choose/filter policies; old leave-one-out predictor histories overlap requests, so split is not pristine independent model validation',
       'limitations':['cache starts empty per request','no prompt/prefill route trace or cross-request persistence','native layer1 included but has no earlier predictor','first decode has no earlier token history','Top-6 ascending within-layer tie is a simulation convention','no bandwidth/transfer-overlap or predictor-ready model','offload numerical parity and generated tokens not established by replay']}
    summary['outputs_sha256']={p.name:sha(p) for p in partial.iterdir() if p.is_file()}
    with open(partial/'summary.json','x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2);f.write('\n')
    partial.rename(output)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();s=run(args.source,args.output)
    print(json.dumps({'passed':s['passed'],'requests':s['requests'],'output':str(args.output)}))


if __name__=='__main__':main()
