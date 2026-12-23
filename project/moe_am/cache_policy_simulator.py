"""Counterfactual expert-cache replay on existing local-cross-layer predictions.

Fixed policies only: global demand-only LRU; instantaneous Top-6 prefetch
with LRU; and a 448/64 protected-demand/probation cache that only admits
missing predictions into probation. All have exactly 512 expert slots.

Prediction for target l is triggered before native MoE demand for l-1. At
each physical layer i, apply the prediction for i+1 *before* demand i. The
actor is given only predicted IDs and cache state; target truth is withheld
until after its decision, used exclusively for retrospective counters. Demand
is a simultaneous Top-6 set, with all six experts protected from eviction.

This is an ideal instantaneous prefetch thought experiment; the recorded
predictions have no live readiness timestamps. Nothing here measures H2D
timing, real 13 GB memory use, or model throughput.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import statistics

from .cache_trace_analysis import (EXPERT_BYTES_BF16, K, LAYERS, NATIVE_LAYERS,
                                   ROOT, load_sources, read_events, sha)

CAPACITY = 512
PROBATION = 64
POLICIES = ('demand_lru', 'eager_top6_lru', 'protected_448_probation_64')
METRICS = ('demand_experts', 'demand_hits', 'demand_misses', 'demand_loads',
           'prefetch_triggers', 'prediction_fallbacks', 'prediction_correct', 'predicted_already_resident',
           'prefetch_loads', 'wrong_target_prefetch_loads',
           'prefetch_evictions', 'trigger_evicted_current_demand',
           'correct_prefetch_survived_to_demand', 'correct_prefetch_lost_before_demand',
           'correct_pred_resident_at_demand', 'wrong_pred_resident_at_target_demand',
           'wrong_new_prefetch_resident_at_target_demand')


class LRU:
    def __init__(self, capacity):
        if type(capacity) is not int or capacity < K: raise ValueError('Invalid capacity')
        self.capacity=capacity; self.entries=OrderedDict()

    def resident(self): return frozenset(self.entries)

    def _admit(self, key, pinned):
        evicted=[]
        if len(self.entries)>=self.capacity:
            victim=next((x for x in self.entries if x not in pinned),None)
            if victim is None: raise RuntimeError('All experts pinned')
            del self.entries[victim];evicted.append(victim)
        self.entries[key]=None
        return evicted

    def prefetch(self, keys):
        before=self.resident();admitted=[];evicted=[]
        # Canonical order is a simulation convention, not gate execution order.
        for key in sorted(keys):
            if key in self.entries:self.entries.move_to_end(key)
            else:evicted.extend(self._admit(key,set()));admitted.append(key)
        return before, frozenset(admitted), frozenset(evicted)

    def demand(self, keys):
        if len(keys)!=K:raise ValueError('Native Top-6 demand must be a unique set')
        before=self.resident(); hits=keys&before
        for key in sorted(hits):self.entries.move_to_end(key)
        for key in sorted(keys-before):self._admit(key,keys)
        if not keys<=self.resident():raise RuntimeError('Demand experts were not protected')
        return len(hits),len(keys-before)


class Probation:
    """Bounded speculative zone, no prefetch-side refresh of resident experts."""
    def __init__(self, capacity, probation):
        if (type(capacity) is not int or type(probation) is not int or
                probation < K or capacity-probation < K):raise ValueError('Invalid partition')
        self.main_capacity=capacity-probation;self.probation_capacity=probation
        self.main=OrderedDict();self.probation=OrderedDict();self.capacity=capacity

    def resident(self):return frozenset(self.main)|frozenset(self.probation)

    def prefetch(self,keys):
        before=self.resident();admitted=[];evicted=[]
        for key in sorted(keys-before):
            if len(self.probation)>=self.probation_capacity:
                victim,_=self.probation.popitem(last=False);evicted.append(victim)
            self.probation[key]=None;admitted.append(key)
        return before,frozenset(admitted),frozenset(evicted)

    def _main_insert(self,key,pinned):
        if len(self.main)>=self.main_capacity:
            victim=next((x for x in self.main if x not in pinned),None)
            if victim is None:raise RuntimeError('No evictable main-zone expert')
            del self.main[victim]
        self.main[key]=None

    def demand(self,keys):
        if len(keys)!=K:raise ValueError('Native Top-6 demand must be a unique set')
        before=self.resident();hits=keys&before
        # Protect the whole demanded set, including entries not yet processed.
        for key in sorted(keys):
            if key in self.main:self.main.move_to_end(key)
            elif key in self.probation:
                del self.probation[key];self._main_insert(key,keys)
            else:self._main_insert(key,keys)
        if not keys<=self.resident() or len(self.resident())>self.capacity:
            raise RuntimeError('Demand protection or capacity violated')
        return len(hits),len(keys-before)


def run_request(rid,steps,fields,events,policy,*,capacity=CAPACITY,probation=PROBATION,layers=NATIVE_LAYERS):
    """Consume a single real request; empty cache, no cross-request reuse."""
    if policy not in POLICIES:raise ValueError('Unknown fixed policy')
    if tuple(layers)!=tuple(range(1,max(layers)+1)):raise ValueError('Contiguous physical layers required')
    cache=Probation(capacity,probation) if policy=='protected_448_probation_64' else LRU(capacity)
    total=Counter(); per_layer=defaultdict(Counter)
    for step in range(steps):
        fresh_for_target={}
        for layer in layers:
            i=(step*26+layer-1)*K
            native=frozenset((layer,x) for x in fields['expert_ids'][i:i+K])
            if len(native)!=K:raise ValueError('Invalid native demand')
            # The next-layer forecast is revealed before current-layer MoE.
            target=layer+1
            if target in layers:
                truth,pred,fallback=events[(step,target)]
                predicted=frozenset((target,x) for x in pred)
                # These truths are evaluator data, never passed to prefetch().
                target_truth=frozenset((target,x) for x in truth)
                before=cache.resident(); admitted=evicted=frozenset()
                if policy!='demand_lru': before,admitted,evicted=cache.prefetch(predicted)
                if len(cache.resident())>capacity:raise RuntimeError('Over capacity')
                c=per_layer[target];c['prefetch_triggers']+=1
                c['prediction_fallbacks']+=int(fallback is not None)
                c['prediction_correct']+=len(predicted&target_truth)
                c['predicted_already_resident']+=len(predicted&before)
                c['prefetch_loads']+=len(admitted)
                c['wrong_target_prefetch_loads']+=len(admitted-target_truth)
                c['prefetch_evictions']+=len(evicted)
                c['trigger_evicted_current_demand']+=len(evicted&native)
                fresh_for_target[target]=admitted
            if layer>1:
                target_truth,pred,_=events[(step,layer)]
                if native!=frozenset((layer,x) for x in target_truth):
                    raise ValueError('Native target and saved prediction event differ')
                resident=cache.resident(); predicted=frozenset((layer,x) for x in pred)
                fresh=fresh_for_target.get(layer,frozenset());needed=fresh&native
                c=per_layer[layer]
                c['correct_prefetch_survived_to_demand']+=len(needed&resident)
                c['correct_prefetch_lost_before_demand']+=len(needed-resident)
                c['correct_pred_resident_at_demand']+=len(predicted&native&resident)
                c['wrong_pred_resident_at_target_demand']+=len((predicted-native)&resident)
                c['wrong_new_prefetch_resident_at_target_demand']+=len((fresh-native)&resident)
            hits,misses=cache.demand(native);c=per_layer[layer]
            c['demand_experts']+=K;c['demand_hits']+=hits;c['demand_misses']+=misses;c['demand_loads']+=misses
    for layer in layers:
        c=per_layer[layer]
        if c['demand_hits']+c['demand_misses']!=c['demand_experts'] or c['demand_loads']!=c['demand_misses']:
            raise RuntimeError('Demand counters do not conserve accesses')
        total.update(c)
    return total,per_layer


def split_ids(ids):
    values=sorted(ids)
    if len(values)!=50 or len(set(values))!=50:raise ValueError('Require 50 unique requests')
    random.Random(17).shuffle(values)
    return {rid:('exploration' if n<25 else 'confirmation') for n,rid in enumerate(values)}


def bootstrap_mean_diff(values,*,seed=17,repetitions=2000):
    if not values:raise ValueError('No request paired effects')
    rng=random.Random(seed);n=len(values)
    samples=sorted(statistics.mean(values[rng.randrange(n)] for _ in range(n)) for _ in range(repetitions))
    return statistics.mean(values),samples[int(.025*repetitions)],samples[int(.975*repetitions)-1]


def write_csv(path,fields,rows):
    with open(path,'x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def run(root,output):
    from .history_v2_budget import v2_budget
    output=Path(output)
    if not output.is_absolute() or not output.resolve().is_relative_to(Path('/opt/moe/data/results').resolve()):
        raise ValueError('Output must be an absolute path under results')
    if output.exists():raise FileExistsError('Refusing to overwrite any result')
    partial=output.with_name(output.name+'.partial')
    if partial.exists():raise FileExistsError('Prior partial result requires review')
    v2_budget(16<<20,limit_bytes=24<<30)
    items,source=load_sources(root);splits=split_ids([x['rid'] for x in items])
    rows=[];layer_rows=[]
    for item in items:
        e=read_events(item)
        for policy in POLICIES:
            totals,layers=run_request(item['rid'],item['steps'],item['fields'],e,policy)
            row={'request_id':item['rid'],'split':splits[item['rid']],'policy':policy,
                 'decode_steps':item['steps'],**{x:totals[x] for x in METRICS}}
            row['total_h2d_loads']=row['demand_loads']+row['prefetch_loads']
            row['total_h2d_payload_bytes']=row['total_h2d_loads']*EXPERT_BYTES_BF16
            rows.append(row)
            for layer in NATIVE_LAYERS:
                layer_rows.append({'request_id':item['rid'],'split':splits[item['rid']],'policy':policy,
                                   'layer':layer,**{x:layers[layer][x] for x in METRICS}})
    paired=[];by={(r['request_id'],r['policy']):r for r in rows}
    for split in ('exploration','confirmation','all'):
        ids=sorted(rid for rid in splits if split=='all' or splits[rid]==split)
        for policy in POLICIES[1:]:
            for field in ('demand_hits','demand_misses','total_h2d_loads','trigger_evicted_current_demand'):
                delta=[by[(rid,policy)][field]-by[(rid,'demand_lru')][field] for rid in ids]
                mean,lo,hi=bootstrap_mean_diff(delta)
                paired.append({'split':split,'policy':policy,'metric':field,'requests':len(ids),
                               'paired_mean_delta':mean,'bootstrap_95_low':lo,'bootstrap_95_high':hi})
    partial.mkdir(parents=True,exist_ok=False)
    write_csv(partial/'request_metrics.csv',list(rows[0]),rows)
    write_csv(partial/'request_layer_metrics.csv',list(layer_rows[0]),layer_rows)
    write_csv(partial/'paired_comparisons.csv',list(paired[0]),paired)
    from . import cache_trace_analysis
    summary={'passed':True,'dataset':'gsm8k','requests':len(items),'capacity_experts':CAPACITY,
        'source_code_sha256':{'cache_policy_simulator.py':sha(Path(__file__)),
                              'cache_trace_analysis.py':sha(Path(cache_trace_analysis.__file__))},
        'expert_bf16_bytes_each':EXPERT_BYTES_BF16,'expert_payload_bytes':CAPACITY*EXPERT_BYTES_BF16,
        'policy_definitions':{'demand_lru':'demand only, global LRU',
          'eager_top6_lru':'prefetch all predicted missing immediately into global LRU; resident predictions refresh LRU',
          'protected_448_probation_64':'448 demand/main slots and 64 speculative probation slots; prefetch missing only, resident predictions do not refresh, demand promotes probation hits'},
        'source':source,'request_split_seed':17,'request_split':splits,'bootstrap_samples':2000,
        'schedule':'for each token and physical layer i=1..26: predict i+1 before native demand i; all native Top-6 are pinned during their set demand; deterministic ascending expert order is a simulation convention',
        'timing_assumption':'zero-latency instantaneous prediction and H2D, even though observed predictions lack such timing; this is not an end-to-end speedup or proof of a physically achievable upper bound',
        'weight_scope':'512 routed expert payloads only; nonexpert/shared weights, KV, activation, allocator, transfer buffers and predictor are excluded; no 13G feasibility assertion',
        'exploration_confirmation_note':'predefined fixed policies and seed split; confirmation was not used to choose policies; existing predictor history overlaps requests so this is not a pristine independent model/training validation',
        'wrong_prediction_definition':'A newly prefetched expert absent from the corresponding target Top-6 is counted as wrong for that target, even if used by a later token.',
        'trigger_eviction_definition':'At target i+1 trigger, a prefetch evicts an expert later demanded at the immediately following native layer i; attribution is retrospective and native truth is never supplied to the policy.',
        'limits':['cold cache reset per request, including main metrics','layer 1 native demand included; no predictor for layer 1','no prefill expert trace, no cross-request persistent cache','Top-6 within-layer sorted order is a modeling convention','correct_prefetch_survived/lost consider only newly loaded entries for the target','no transfer concurrency or bandwidth model','replay assumes offloading and execution preserve native activations and routes; this is not verified by simulation']}
    summary['outputs_sha256']={p.name:sha(p) for p in partial.iterdir() if p.is_file()}
    with open(partial/'summary.json','x',encoding='utf-8') as f:json.dump(summary,f,indent=2,ensure_ascii=False);f.write('\n')
    partial.rename(output)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();s=run(args.source,args.output)
    print(json.dumps({'passed':s['passed'],'requests':s['requests'],'output':str(args.output)}))


if __name__=='__main__':main()
