"""Causal rank-6 admission replay; no model, GPU, prefill or latency.

The admission rule was suggested after seeing five timing requests. Neither
fixed 25-request half is blind to that prior exploration. All copies complete
instantaneously; the existing offline LRU demand-order convention differs from
native sorted expert execution. This is a cache counterfactual, not timing.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from .cache_trace_analysis import K, NATIVE_LAYERS, ROOT, load_sources, parse_top6, sha
from .cache_first_ranked_simulator_v3 import METRICS, rank_missing
from .cache_policy_simulator import split_ids, bootstrap_mean_diff
from .cache_replacement_exploration_v1 import CAPACITY, new_cache, prefetch_batch, write_csv

SOURCE = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
POLICIES = ('lru_prefetch_1','lru_skip_rank6','segmented_192_prefetch_1','segmented_192_skip_rank6')
EXTRA_METRICS = ('rank6_skipped',)


def run_request(rid, steps, fields, events, policy, *, capacity=CAPACITY,
                layers=NATIVE_LAYERS, cache_factory=new_cache):
    if policy not in POLICIES:
        raise ValueError('Unknown rank6 replay policy')
    if not layers or tuple(layers) != tuple(range(1, max(layers)+1)):
        raise ValueError('Contiguous physical layers required')
    cache_name = 'segmented_192' if policy.startswith('segmented_192_') else 'lru'
    skip_rank6 = policy.endswith('_skip_rank6')
    cache = cache_factory(cache_name, capacity)
    frequency = defaultdict(Counter)
    per_layer = defaultdict(Counter)
    for step in range(steps):
        completed_current, fresh_for_target = {}, {}
        for layer in layers:
            i = (step*26+layer-1)*K
            native = frozenset((layer,x) for x in parse_top6(list(fields['expert_ids'][i:i+K])))
            target = layer+1
            if target in layers:
                truth,pred,fallback = events[(step,target)]
                predicted = frozenset((target,x) for x in parse_top6(list(pred)))
                before = cache.resident()
                ordered = rank_missing(predicted,before,target,frequency[target],1)
                # Selection uses only prediction, resident keys, and committed
                # counts. Truth is read exclusively for retrospective metrics.
                ranked = tuple(sorted(predicted, key=lambda k:(-frequency[target].get(k[1],0),k[1])))
                rank6 = bool(ordered and len(ranked)==K and ordered[0] == ranked[5])
                c = per_layer[target]
                c['rank6_skipped'] += int(skip_rank6 and rank6)
                if skip_rank6 and rank6:
                    ordered = ()
                if ordered:
                    _,admitted,evicted = prefetch_batch(cache,ordered)
                else:
                    admitted = evicted = frozenset()
                target_truth = frozenset((target,x) for x in parse_top6(list(truth)))
                correct_missing = (predicted & target_truth)-before
                chosen = frozenset(ordered)
                c['prediction_triggers'] += 1
                c['prediction_fallbacks'] += int(fallback is not None)
                c['prediction_correct'] += len(predicted & target_truth)
                c['predicted_already_resident'] += len(predicted & before)
                c['filter_selected'] += len(chosen)
                c['filter_omitted'] += len(predicted-chosen)
                c['filter_omitted_correct_missing'] += len(correct_missing-chosen)
                c['selected_correct_missing'] += len(correct_missing & chosen)
                c['prefetch_loads'] += len(admitted)
                c['wrong_target_prefetch_loads'] += len(admitted-target_truth)
                c['prefetch_evictions'] += len(evicted)
                c['trigger_evicted_current_demand'] += len(evicted & native)
                fresh_for_target[target] = admitted
            if layer>1:
                truth,pred,_ = events[(step,layer)]
                if native != frozenset((layer,x) for x in parse_top6(list(truth))):
                    raise ValueError('Native target and prediction event differ')
                resident = cache.resident()
                predicted = frozenset((layer,x) for x in parse_top6(list(pred)))
                need = fresh_for_target.get(layer,frozenset()) & native
                c = per_layer[layer]
                c['correct_prefetch_survived_to_demand'] += len(need & resident)
                c['correct_prefetch_lost_before_demand'] += len(need-resident)
                c['correct_pred_resident_at_demand'] += len(predicted & native & resident)
            hits,misses = cache.demand(native)
            c = per_layer[layer]
            c['demand_experts'] += K; c['demand_hits'] += hits
            c['demand_misses'] += misses; c['demand_loads'] += misses
            completed_current[layer] = native
            if len(cache.resident()) > capacity:
                raise RuntimeError('Cache capacity exceeded')
        if set(completed_current) != set(layers):
            raise RuntimeError('Incomplete native token')
        for layer,native in completed_current.items():
            frequency[layer].update(x for _,x in native)
        cache.end_token(step+1)
    total=Counter()
    for layer in layers:
        c=per_layer[layer]
        if c['demand_hits']+c['demand_misses'] != c['demand_experts'] or c['demand_loads'] != c['demand_misses']:
            raise RuntimeError('Native demand conservation failed')
        total.update(c)
    return total,per_layer


def read_local_first(item, source=SOURCE):
    """Bind local-first outputs to frozen five-core receipt and native trace."""
    source = Path(source).resolve(); base = source/'evaluation'
    complete = json.loads((base/'complete.json').read_text())
    rid = item['rid']; stem = hashlib.sha256(rid.encode()).hexdigest()[:24]
    marker = base/'local_first'/'requests'/stem/'complete.json'
    if complete.get('passed') is not True or complete.get('request_receipts',{}).get(str(marker.relative_to(base))) != sha(marker):
        raise ValueError('LocalFirst accuracy receipt missing or changed')
    receipt=json.loads(marker.read_text()); path=marker.parent/'events.jsonl.gz'
    if (receipt.get('passed') is not True or receipt.get('request_id') != rid
            or receipt.get('method') != 'local_first' or receipt.get('events_sha256') != sha(path)
            or receipt.get('trace_sha256') != item['trace_sha256']):
        raise ValueError('LocalFirst prediction/trace identity differs')
    out={}; fields=item['fields']; steps=item['steps']
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            row=json.loads(line);step=row.get('decode_step');layer=row.get('target_layer')
            if (row.get('request_id')!=rid or row.get('dataset')!='gsm8k'
                    or row.get('method')!='local_first' or row.get('stage')!='first'
                    or row.get('trigger')!='E0' or type(step) is not int or not 0<=step<steps
                    or layer not in range(2,27) or (step,layer) in out
                    or row.get('input_token_id')!=fields['input_token_ids'][step]
                    or row.get('absolute_position')!=fields['absolute_positions'][step]):
                raise ValueError('Unexpected local-first event')
            pos=(step*26+layer-1)*K
            native=frozenset(fields['expert_ids'][pos:pos+K])
            if parse_top6(row['native_selected_experts']) != native:
                raise ValueError('LocalFirst native gate differs from source trace')
            out[(step,layer)] = (native,parse_top6(row['predicted_experts']),row.get('fallback_reason'))
    if set(out)!={(step,layer) for step in range(steps) for layer in range(2,27)}:
        raise ValueError('Incomplete LocalFirst predictions')
    return out,{'receipt_sha256':sha(marker),'events_sha256':sha(path)}


def run(root, source, output):
    from .history_v2_budget import v2_budget
    output=Path(output)
    if not output.is_absolute() or not output.resolve().is_relative_to(Path('/opt/moe/data/results').resolve()):
        raise ValueError('Output must be absolute and under results')
    partial=output.with_name(output.name+'.partial')
    if output.exists() or partial.exists():raise FileExistsError('Preserve prior result and partials')
    v2_budget(16<<20,limit_bytes=24<<30)
    paths=[Path(__file__),Path(__file__).with_name('cache_trace_analysis.py'),
           Path(__file__).with_name('cache_replacement_exploration_v1.py'),
           Path(__file__).with_name('cache_first_ranked_simulator_v3.py'),
           Path(__file__).with_name('cache_first_filter_simulator_v2.py'),
           Path(__file__).with_name('cache_policy_simulator.py')]
    frozen={str(p):sha(p) for p in paths}
    prediction_receipt_sha=sha(Path(source)/'evaluation'/'complete.json')
    items,prior=load_sources(root)
    splits=split_ids([x['rid'] for x in items]);rows=[];layer_rows=[];audits={}
    for item in items:
        events,audit=read_local_first(item,source);audits[item['rid']]=audit
        for policy in POLICIES:
            total,layers=run_request(item['rid'],item['steps'],item['fields'],events,policy)
            fields=METRICS+EXTRA_METRICS
            rows.append({'request_id':item['rid'],'split':splits[item['rid']], 'policy':policy,
                         'decode_steps':item['steps'],**{x:total[x] for x in fields},
                         'total_loads':total['demand_loads']+total['prefetch_loads']})
            for layer in NATIVE_LAYERS:
                layer_rows.append({'request_id':item['rid'],'split':splits[item['rid']],
                    'policy':policy,'layer':layer,**{x:layers[layer][x] for x in fields}})
    by={(x['request_id'],x['policy']):x for x in rows};paired=[]
    for split in ('exploration','confirmation','all'):
        ids=sorted(r for r in splits if split=='all' or splits[r]==split)
        for cache in ('lru','segmented_192'):
            a=cache+'_skip_rank6'; b=cache+'_prefetch_1'
            for metric in ('demand_misses','prefetch_loads','total_loads','wrong_target_prefetch_loads',
                           'prefetch_evictions','trigger_evicted_current_demand','correct_prefetch_survived_to_demand'):
                delta=[by[(rid,a)][metric]-by[(rid,b)][metric] for rid in ids]
                mean,lo,hi=bootstrap_mean_diff(delta)
                paired.append({'split':split,'policy':a,'baseline':b,'metric':metric,'requests':len(ids),
                               'paired_mean_delta':mean,'bootstrap_95_low':lo,'bootstrap_95_high':hi})
    if frozen!={str(p):sha(p) for p in paths}:raise RuntimeError('Replay sources changed')
    if prediction_receipt_sha!=sha(Path(source)/'evaluation'/'complete.json'):
        raise RuntimeError('LocalFirst accuracy receipt changed')
    partial.mkdir(parents=True,exist_ok=False)
    write_csv(partial/'request_metrics.csv',list(rows[0]),rows)
    write_csv(partial/'request_layer_metrics.csv',list(layer_rows[0]),layer_rows)
    write_csv(partial/'paired_comparisons.csv',list(paired[0]),paired)
    summary={'passed':True,'requests':len(items),'request_split_seed':17,'request_split':splits,
             'capacity':CAPACITY,'policies':POLICIES,'source':prior,'five_core_events':audits,
             'five_core_complete_sha256':prediction_receipt_sha,
             'source_code_sha256':frozen,'bootstrap_samples':2000,
             'limitations':['rule selected after seeing five requests; neither half is a blind confirmation',
                'counterfactual instantaneous copy, no transfer or inference timing',
                'empty cache each request, no prefill; 320 expert payload slots only, no 13GB verification',
                'offline LRU handles sorted hits before sorted misses; this differs from native global sorted order',
                'saved first predictions held fixed; truth used only retrospectively',
                'cross-request prediction histories overlap; confidence intervals describe this dataset only']}
    summary['outputs_sha256']={p.name:sha(p) for p in partial.iterdir() if p.is_file()}
    with open(partial/'summary.json','x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2);f.write('\n')
    partial.rename(output)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--predictions',type=Path,default=SOURCE)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();summary=run(a.source,a.predictions,a.output)
    print(json.dumps({'passed':summary['passed'],'requests':summary['requests'],'output':str(a.output)}))

if __name__=='__main__':main()
