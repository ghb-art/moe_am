"""Causal 320-slot replacement-policy exploration; saved traces only.

Prefetch selection stays fixed: first prediction only, choose at most 1/2/3
missing predicted experts by same-layer cumulative activation frequency from
completed past tokens, breaking ties by expert ID. Replacement compares LRU,
segmented LRU (two fixed protected limits), and saturating/decaying demand
frequency plus recency (two fixed decay periods). 15 comparisons are fixed
before looking at confirmation data. Native Top-6 sets are pinned throughout
their demand; no current or future target truth is supplied to a policy.

All predictions and transfers are assumed instantaneous. This is a
counterfactual reference stream, not real inference, measured 13 GB VRAM,
observed transfer latency, or proof of a speedup.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
import csv
import heapq
import json
from pathlib import Path

from .cache_trace_analysis import EXPERT_BYTES_BF16, K, NATIVE_LAYERS, ROOT, load_sources, read_events, sha
from .cache_policy_simulator import LRU, bootstrap_mean_diff, split_ids
from .cache_first_ranked_simulator_v3 import METRICS, rank_missing

CAPACITY=320
CACHES=('lru','segmented_192','segmented_240','aged_frequency_8','aged_frequency_16')
BUDGETS=(1,2,3)
POLICIES=('demand_lru',)+tuple(f'{cache}_prefetch_{k}' for cache in CACHES for k in BUDGETS)


class SegmentedLRU:
    """Protected LRU plus probation LRU with shared, dynamically used capacity.

    New demand and prefetched entries enter probation; a real demand *hit* in
    probation promotes to protected. If protected reaches its fixed limit,
    its oldest unpinned item is demoted. A prefetch hit does not refresh any
    recency. No two entries can represent the same (physical layer, expert).
    """
    def __init__(self,capacity,protected_limit):
        if (type(capacity) is not int or type(protected_limit) is not int or
                protected_limit<K or capacity-protected_limit<K):
            raise ValueError('Need at least six entries in both target regions')
        self.capacity=capacity;self.protected_limit=protected_limit
        self.protected=OrderedDict();self.probation=OrderedDict()

    def resident(self):return frozenset(self.protected)|frozenset(self.probation)

    def _oldest_unpinned(self,which,pinned):
        return next((key for key in which if key not in pinned),None)

    def _admit(self,key,pinned):
        if key in self.resident():raise ValueError('Expected absent expert')
        evicted=[]
        if len(self.resident())>=self.capacity:
            victim=self._oldest_unpinned(self.probation,pinned)
            region=self.probation
            if victim is None:
                victim=self._oldest_unpinned(self.protected,pinned);region=self.protected
            if victim is None:raise RuntimeError('All residents are pinned')
            del region[victim];evicted.append(victim)
        self.probation[key]=None
        return evicted

    def _promote(self,key,pinned):
        del self.probation[key]
        if len(self.protected)>=self.protected_limit:
            victim=self._oldest_unpinned(self.protected,pinned)
            if victim is None:raise RuntimeError('No unpinned protected expert to demote')
            del self.protected[victim];self.probation[victim]=None
        self.protected[key]=None

    def demand(self,keys):
        if len(keys)!=K:raise ValueError('Expected unique native Top-6')
        before=self.resident();hits=keys&before
        for key in sorted(keys):
            if key in self.protected:self.protected.move_to_end(key)
            elif key in self.probation:self._promote(key,keys)
            else:self._admit(key,keys)
        if not keys<=self.resident() or len(self.resident())>self.capacity:
            raise RuntimeError('Native demand protection or capacity violated')
        return len(hits),len(keys-before)

    def end_token(self,completed_steps):pass


class AgedDemandFrequency:
    """Frequency-first victim, LRU tie; only actual demand updates counters.

    Counts are 4-bit saturated, retained for all encountered physical experts
    within the current request, and floor-halved every fixed 8 or 16 complete
    tokens. A bounded stale-entry heap implements victim order; every change
    pushes an entry, and the heap is rebuilt above 4x capacity.
    """
    def __init__(self,capacity,decay_period):
        if type(capacity) is not int or capacity<K or decay_period not in (8,16):
            raise ValueError('Invalid aged frequency configuration')
        self.capacity=capacity;self.decay_period=decay_period;self.entries={}
        self.counts=Counter();self.heap=[];self.tick=0

    def resident(self):return frozenset(self.entries)

    def _push(self,key):heapq.heappush(self.heap,(self.counts[key],self.entries[key],key))

    def _compact(self):
        if len(self.heap)>4*self.capacity:
            self.heap=[(self.counts[k],age,k) for k,age in self.entries.items()];heapq.heapify(self.heap)

    def _victim(self,pinned):
        held=[];chosen=None
        while self.heap:
            freq,age,key=heapq.heappop(self.heap)
            if key not in self.entries or self.entries[key]!=age or self.counts[key]!=freq:continue
            if key in pinned:held.append((freq,age,key));continue
            chosen=key;break
        for x in held:heapq.heappush(self.heap,x)
        if chosen is None:raise RuntimeError('No unpinned frequency victim')
        return chosen

    def _admit(self,key,pinned):
        if key in self.entries:raise ValueError('Expected absent expert')
        evicted=[]
        if len(self.entries)>=self.capacity:
            victim=self._victim(pinned);del self.entries[victim];evicted.append(victim)
        self.tick+=1;self.entries[key]=self.tick;self._push(key);self._compact()
        return evicted

    def demand(self,keys):
        if len(keys)!=K:raise ValueError('Expected unique native Top-6')
        before=self.resident();hits=keys&before
        for key in sorted(hits):
            self.tick+=1;self.entries[key]=self.tick;self._push(key)
        for key in sorted(keys-before):self._admit(key,keys)
        for key in keys:
            self.counts[key]=min(15,self.counts[key]+1);self._push(key)
        self._compact()
        if not keys<=self.resident() or len(self.entries)>self.capacity:
            raise RuntimeError('Native demand protection or capacity violated')
        return len(hits),len(keys-before)

    def end_token(self,completed_steps):
        if completed_steps%self.decay_period==0:
            for key in list(self.counts):self.counts[key]//=2
            self.heap=[(self.counts[k],age,k) for k,age in self.entries.items()];heapq.heapify(self.heap)


class DemandLRU(LRU):
    def end_token(self,completed_steps):pass


def new_cache(name,capacity=CAPACITY):
    if name=='lru':return DemandLRU(capacity)
    if name=='segmented_192':return SegmentedLRU(capacity,192)
    if name=='segmented_240':return SegmentedLRU(capacity,240)
    if name=='aged_frequency_8':return AgedDemandFrequency(capacity,8)
    if name=='aged_frequency_16':return AgedDemandFrequency(capacity,16)
    raise ValueError('Unknown replacement cache')


def parse_policy(policy):
    if policy=='demand_lru':return 'lru',0
    for name in CACHES:
        for k in BUDGETS:
            if policy==f'{name}_prefetch_{k}':return name,k
    raise ValueError('Unknown fixed policy')


def prefetch_batch(cache,ordered):
    """Admit one forecast batch without evicting an earlier member of it."""
    before=cache.resident();admitted=[];evicted=[];pinned=set(ordered)
    if len(ordered)!=len(pinned) or any(k in before for k in ordered):
        raise ValueError('Expected unique missing forecast keys')
    for key in ordered:
        evicted.extend(cache._admit(key,pinned));admitted.append(key)
    if not pinned<=cache.resident():raise RuntimeError('Prefetch batch lost an admitted key')
    return before,frozenset(admitted),frozenset(evicted)


def run_request(rid,steps,fields,events,policy,*,capacity=CAPACITY,layers=NATIVE_LAYERS,cache_factory=new_cache):
    cache_name,budget=parse_policy(policy)
    if not layers or tuple(layers)!=tuple(range(1,max(layers)+1)):
        raise ValueError('Contiguous physical layers required')
    cache=cache_factory(cache_name,capacity);predict_frequency=defaultdict(Counter);per_layer=defaultdict(Counter)
    for step in range(steps):
        completed_current={};fresh_for_target={}
        for layer in layers:
            i=(step*26+layer-1)*K;native=frozenset((layer,x) for x in fields['expert_ids'][i:i+K])
            if len(native)!=K:raise ValueError('Invalid native Top-6')
            target=layer+1
            if target in layers:
                truth,pred,fallback=events[(step,target)]
                predicted=frozenset((target,x) for x in pred);before=cache.resident()
                ordered=rank_missing(predicted,before,target,predict_frequency[target],budget) if budget else ()
                # Policy sees predicted keys, previous completed-token counts,
                # and current cache only. Truth is scored retrospectively.
                if ordered:
                    _,admitted,evicted=prefetch_batch(cache,ordered)
                else:admitted=evicted=frozenset()
                target_truth=frozenset((target,x) for x in truth)
                correct_missing=(predicted&target_truth)-before;c=per_layer[target];chosen=frozenset(ordered)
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
                    raise ValueError('Native target and prediction event differ')
                resident=cache.resident();predicted=frozenset((layer,x) for x in pred)
                need=fresh_for_target.get(layer,frozenset())&native;c=per_layer[layer]
                c['correct_prefetch_survived_to_demand']+=len(need&resident)
                c['correct_prefetch_lost_before_demand']+=len(need-resident)
                c['correct_pred_resident_at_demand']+=len(predicted&native&resident)
            hits,misses=cache.demand(native);c=per_layer[layer]
            c['demand_experts']+=K;c['demand_hits']+=hits;c['demand_misses']+=misses;c['demand_loads']+=misses
            completed_current[layer]=native
            if len(cache.resident())>capacity:raise RuntimeError('Cache capacity exceeded')
        if set(completed_current)!=set(layers):raise RuntimeError('Incomplete native token')
        for layer,native in completed_current.items():predict_frequency[layer].update(x for _,x in native)
        cache.end_token(step+1)
    total=Counter()
    for layer in layers:
        c=per_layer[layer]
        if c['demand_hits']+c['demand_misses']!=c['demand_experts'] or c['demand_loads']!=c['demand_misses']:
            raise RuntimeError('Native demand conservation failed')
        total.update(c)
    return total,per_layer


def write_csv(path,fields,rows):
    with open(path,'x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def run(root,output):
    from .history_v2_budget import v2_budget
    from . import cache_trace_analysis,cache_policy_simulator,cache_first_filter_simulator_v2,cache_first_ranked_simulator_v3
    output=Path(output)
    if not output.is_absolute() or not output.resolve().is_relative_to(Path('/opt/moe/data/results').resolve()):
        raise ValueError('Output must be an absolute path under results')
    if output.exists():raise FileExistsError('Refusing to overwrite any result')
    partial=output.with_name(output.name+'.partial')
    if partial.exists():raise FileExistsError('Prior partial result requires review')
    v2_budget(16<<20,limit_bytes=24<<30)
    source_paths={'cache_replacement_exploration_v1.py':Path(__file__),
        'cache_first_ranked_simulator_v3.py':Path(cache_first_ranked_simulator_v3.__file__),
        'cache_first_filter_simulator_v2.py':Path(cache_first_filter_simulator_v2.__file__),
        'cache_policy_simulator.py':Path(cache_policy_simulator.__file__),
        'cache_trace_analysis.py':Path(cache_trace_analysis.__file__)}
    frozen_sources={name:sha(path) for name,path in source_paths.items()}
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
        for cache in CACHES:
            for k in BUDGETS:
                policy=f'{cache}_prefetch_{k}'
                bases=('demand_lru',) if cache=='lru' else ('demand_lru',f'lru_prefetch_{k}')
                for base in bases:
                    for field in ('demand_hits','demand_misses','total_h2d_loads','wrong_target_prefetch_loads','trigger_evicted_current_demand'):
                        delta=[by[(rid,policy)][field]-by[(rid,base)][field] for rid in ids]
                        mean,lo,hi=bootstrap_mean_diff(delta)
                        paired.append({'split':split,'policy':policy,'baseline':base,'metric':field,
                                       'requests':len(ids),'paired_mean_delta':mean,
                                       'bootstrap_95_low':lo,'bootstrap_95_high':hi})
    if frozen_sources!={name:sha(path) for name,path in source_paths.items()}:
        raise RuntimeError('Simulation source changed; refusing result')
    partial.mkdir(parents=True,exist_ok=False)
    write_csv(partial/'request_metrics.csv',list(rows[0]),rows)
    write_csv(partial/'request_layer_metrics.csv',list(layer_rows[0]),layer_rows)
    write_csv(partial/'paired_comparisons.csv',list(paired[0]),paired)
    summary={'passed':True,'dataset':'gsm8k','requests':len(items),'policies':list(POLICIES),
       'capacity_experts':CAPACITY,'expert_bf16_bytes_each':EXPERT_BYTES_BF16,
       'expert_payload_bytes':CAPACITY*EXPERT_BYTES_BF16,'source':source,'source_code_sha256':frozen_sources,
       'request_split_seed':17,'request_split':splits,'bootstrap_samples':2000,
       'predeclared_multiplicity':'15 cache/budget combinations plus one demand-only baseline; two protected limits, two decay periods, three budgets; report all; intervals unadjusted and exploratory',
       'prefetch_selection':'first-predicted missing experts ranked by same physical layer cumulative real activation frequency from complete prior tokens; at most k=1,2,3; ID ascending ties; no predicted score order',
       'replacement_policies':{'lru':'global LRU demand hits/loads refresh; prefetch existing hits never refresh',
          'segmented_192/240':'dynamic global capacity, demand/promoted protected LRU limited to 192 or 240 slots, new demand/prefetch entries in probation, only actual demand hit promotes, oldest unpinned protected demoted if needed',
          'aged_frequency_8/16':'per physical expert counts updated only on actual demand, saturate at 15 and floor-halve every 8 or 16 completed tokens; evict lowest count then oldest recency, then (layer, expert) tie'},
       'event_schedule':'for each native layer i: first E0 target i+1 and predicted prefetch before native demand i; prefetch batch pinned while inserted; all native Top-6 pinned during demand; update prediction frequency only after all layers of the token complete',
       'timing_assumption':'first prediction and transfers instantaneous; no timing, bandwidth, actual overlap or speedup measured',
       'wrong_prediction_definition':'newly prefetched expert absent from target Top-6; it may still benefit a later token',
       'budget':'320 routed expert payloads only; nonexpert/shared weights, KV, activations, allocator, staging and predictor excluded; 13GB total not verified',
       'split_note':'same seed17 fixed 25/25 split and candidate matrix declared before evaluation; no tuning on confirmation; existing predictor leave-one-out histories overlap requests',
       'limitations':['empty cache each request','no prefill or cross-request cache traces','native layer1 included but has no predictor','native Top-6 within-layer order is a deterministic convention','no ready time/transfer overlap model','no actual offload numerical parity or generated-token verification']}
    summary['outputs_sha256']={p.name:sha(p) for p in partial.iterdir() if p.is_file()}
    with open(partial/'summary.json','x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2);f.write('\n')
    partial.rename(output);return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();s=run(args.source,args.output)
    print(json.dumps({'passed':s['passed'],'requests':s['requests'],'output':str(args.output)}))


if __name__=='__main__':main()
