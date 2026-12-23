"""Demand-only replacement ablation, bound to the prior 320-slot replay.

Each request starts empty. Native Top-6 sets for physical layers 1..26 are
consumed in order; no predictor or prefetch operation is invoked. Five fixed
caches are compared: demand LRU, SLRU with protected limit 192 or 240, and
aged demand frequency with an 8- or 16-token decay period. Completed old
replacement+prefetch rows are only joined after their receipts, source hashes,
split and input identity have been verified.

This examines transfer counts on saved routes, not actual GPU memory use,
transfer times, predictor readiness, native offload parity or inference speed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from . import cache_replacement_exploration_v1 as replacement
from .cache_trace_analysis import EXPERT_BYTES_BF16, K, NATIVE_LAYERS, ROOT, load_sources, read_events, sha
from .cache_policy_simulator import bootstrap_mean_diff, split_ids

CAPACITY=320
POLICIES=('demand_lru','segmented_192_demand','segmented_240_demand',
          'aged_frequency_8_demand','aged_frequency_16_demand')
REPLACEMENTS=('segmented_192','segmented_240','aged_frequency_8','aged_frequency_16')
METRICS=('demand_experts','demand_hits','demand_misses','demand_loads')
PRIOR=Path('/opt/moe/data/results/cache_replacement_gsm8k_320_v1/analysis')
PRIOR_RECEIPT=Path('/opt/moe/data/execution/cache_replacement_gsm8k_320_v1/complete.json')
PROJECT=Path('/opt/moe/project')


def native_demand_cache_name(policy):
    if policy=='demand_lru':return 'lru'
    for name in REPLACEMENTS:
        if policy==name+'_demand':return name
    raise ValueError('Unknown preregistered no-prefetch policy')


def simulate_request(steps,fields,policy,*,capacity=CAPACITY,layers=NATIVE_LAYERS,cache_factory=replacement.new_cache):
    """Only consume true native routes in model order; all six stay pinned."""
    if not layers or tuple(layers)!=tuple(range(1,max(layers)+1)):
        raise ValueError('Contiguous physical layers required')
    cache=cache_factory(native_demand_cache_name(policy),capacity);per_layer=defaultdict(Counter)
    for step in range(steps):
        for layer in layers:
            i=(step*26+layer-1)*K
            keys=frozenset((layer,x) for x in fields['expert_ids'][i:i+K])
            if len(keys)!=K or any(not 0<=x[1]<64 for x in keys):
                raise ValueError('Invalid native Top-6')
            hits,misses=cache.demand(keys);c=per_layer[layer]
            c['demand_experts']+=K;c['demand_hits']+=hits;c['demand_misses']+=misses;c['demand_loads']+=misses
            if len(cache.resident())>capacity:raise RuntimeError('Cache capacity exceeded')
        cache.end_token(step+1)
    total=Counter()
    for layer in layers:
        c=per_layer[layer]
        if c['demand_hits']+c['demand_misses']!=c['demand_experts'] or c['demand_loads']!=c['demand_misses']:
            raise RuntimeError('Native demand conservation failed')
        total.update(c)
    return total,per_layer


def validate_prior(prior=PRIOR,receipt_path=PRIOR_RECEIPT):
    prior=Path(prior);receipt_path=Path(receipt_path)
    summary_path=prior/'summary.json'
    if any(p.is_symlink() or not p.is_file() for p in (summary_path,receipt_path)):
        raise ValueError('Missing or unsafe prior summary/receipt')
    with summary_path.open(encoding='utf-8') as f:summary=json.load(f)
    with receipt_path.open(encoding='utf-8') as f:receipt=json.load(f)
    if (summary.get('passed') is not True or receipt.get('passed') is not True or
            summary.get('requests')!=50 or summary.get('capacity_experts')!=CAPACITY or
            tuple(summary.get('policies',()))!=replacement.POLICIES or
            receipt.get('expert_slots')!=CAPACITY or receipt.get('summary_sha256')!=sha(summary_path)):
        raise ValueError('Prior replacement receipt, scope or capacity differs')
    outputs=summary.get('outputs_sha256',{})
    if set(outputs)!={'request_metrics.csv','request_layer_metrics.csv','paired_comparisons.csv'}:
        raise ValueError('Prior output manifest incomplete')
    for name,digest in outputs.items():
        p=prior/name
        if p.is_symlink() or not p.is_file() or sha(p)!=digest or receipt.get('outputs_sha256',{}).get(name)!=digest:
            raise ValueError('Prior output SHA differs: '+name)
    source=summary.get('source_code_sha256',{})
    for name,digest in source.items():
        p=PROJECT/'moe_am'/name
        if p.is_symlink() or not p.is_file() or sha(p)!=digest or receipt.get('source_sha256',{}).get('moe_am/'+name)!=digest:
            raise ValueError('Prior scientific source SHA differs: '+name)
    expected={'cache_replacement_exploration_v1.py','cache_first_ranked_simulator_v3.py',
              'cache_first_filter_simulator_v2.py','cache_policy_simulator.py','cache_trace_analysis.py'}
    if set(source)!=expected:raise ValueError('Prior source manifest differs')
    with (prior/'request_metrics.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    by={(r['request_id'],r['policy']):r for r in rows}
    if (len(rows)!=50*len(replacement.POLICIES) or len(by)!=len(rows) or
            set(r['policy'] for r in rows)!=set(replacement.POLICIES)):
        raise ValueError('Prior request metrics coverage differs')
    return summary,by,{'summary_sha256':sha(summary_path),'receipt_sha256':sha(receipt_path),
                       'request_metrics_sha256':outputs['request_metrics.csv'],
                       'source_code_sha256':source}


def evaluate_factorial(new_by,old_by,ids,split):
    """Descriptive paired effects; selection happened after previous exploration."""
    output=[]
    for name in REPLACEMENTS:
        for k in (1,2,3):
            for metric in ('demand_hits','demand_misses','total_h2d_loads'):
                def cell(rid):
                    r0=new_by[(rid,name+'_demand')][metric]
                    l0=new_by[(rid,'demand_lru')][metric]
                    r1=int(old_by[(rid,f'{name}_prefetch_{k}')][metric])
                    l1=int(old_by[(rid,f'lru_prefetch_{k}')][metric])
                    return r0,l0,r1,l1
                cells=[cell(rid) for rid in ids]
                effects={'replace_without_prefetch':[a-b for a,b,c,d in cells],
                         'prefetch_effect_under_replacement':[c-a for a,b,c,d in cells],
                         'prefetch_effect_under_lru':[d-b for a,b,c,d in cells],
                         'interaction':[(c-a)-(d-b) for a,b,c,d in cells]}
                for effect,delta in effects.items():
                    mean,lo,hi=bootstrap_mean_diff(delta)
                    output.append({'split':split,'replacement':name,'prefetch_budget':k,'metric':metric,
                        'effect':effect,'requests':len(ids),'paired_mean_delta':mean,
                        'bootstrap_95_low':lo,'bootstrap_95_high':hi,
                        'lower_count':sum(x<0 for x in delta),'equal_count':sum(x==0 for x in delta),
                        'higher_count':sum(x>0 for x in delta)})
    return output


def factorial_by_request(new_by,old_by,splits):
    """Keep the four raw factorial cells and effects for each request."""
    rows=[]
    for rid in sorted(splits):
        for name in REPLACEMENTS:
            for k in (1,2,3):
                for metric in ('demand_hits','demand_misses','total_h2d_loads'):
                    r0=new_by[(rid,name+'_demand')][metric];l0=new_by[(rid,'demand_lru')][metric]
                    r1=int(old_by[(rid,f'{name}_prefetch_{k}')][metric]);l1=int(old_by[(rid,f'lru_prefetch_{k}')][metric])
                    rows.append({'request_id':rid,'split':splits[rid],'replacement':name,
                        'prefetch_budget':k,'metric':metric,'replacement_no_prefetch':r0,
                        'lru_no_prefetch':l0,'replacement_prefetch':r1,'lru_prefetch':l1,
                        'replace_without_prefetch':r0-l0,'prefetch_effect_under_replacement':r1-r0,
                        'prefetch_effect_under_lru':l1-l0,'interaction':(r1-r0)-(l1-l0)})
    return rows


def write_csv(path,fields,rows):
    with open(path,'x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def run(root,output):
    from .history_v2_budget import v2_budget
    from . import cache_trace_analysis,cache_policy_simulator,cache_first_filter_simulator_v2,cache_first_ranked_simulator_v3
    output=Path(output)
    if not output.is_absolute() or not output.resolve().is_relative_to(Path('/opt/moe/data/results').resolve()):
        raise ValueError('Output must be an absolute path under results')
    if output.exists():raise FileExistsError('Refusing to overwrite result')
    partial=output.with_name(output.name+'.partial')
    if partial.exists():raise FileExistsError('Prior partial output requires review')
    v2_budget(16<<20,limit_bytes=24<<30)
    paths={'cache_replacement_noprefetch_ablation_v1.py':Path(__file__),
           'cache_replacement_exploration_v1.py':Path(replacement.__file__),
           'cache_first_ranked_simulator_v3.py':Path(cache_first_ranked_simulator_v3.__file__),
           'cache_first_filter_simulator_v2.py':Path(cache_first_filter_simulator_v2.__file__),
           'cache_policy_simulator.py':Path(cache_policy_simulator.__file__),
           'cache_trace_analysis.py':Path(cache_trace_analysis.__file__)}
    sources={k:sha(v) for k,v in paths.items()};prior,old_by,prior_identity=validate_prior()
    items,source=load_sources(root);splits=split_ids([x['rid'] for x in items])
    if prior.get('source')!=source or prior.get('request_split')!=splits:
        raise ValueError('Prior replay uses different source identity or request split')
    if set(old_by)!={(x['rid'],p) for x in items for p in replacement.POLICIES}:
        raise ValueError('Prior and ablation requests differ')
    rows=[];layer_rows=[]
    for item in items:
        # Event verification ensures native IDs and token positions agree with
        # the SHA-bound prediction source. No prediction is used to act.
        read_events(item)
        for policy in POLICIES:
            total,layers=simulate_request(item['steps'],item['fields'],policy)
            row={'request_id':item['rid'],'split':splits[item['rid']],'policy':policy,
                 'decode_steps':item['steps'],**{x:total[x] for x in METRICS}}
            row['prefetch_loads']=0;row['total_h2d_loads']=row['demand_loads']
            row['total_h2d_payload_bytes']=row['total_h2d_loads']*EXPERT_BYTES_BF16
            if policy=='demand_lru':
                old=old_by[(item['rid'],'demand_lru')]
                if (old['split']!=row['split'] or int(old['decode_steps'])!=row['decode_steps'] or
                    any(int(old[k])!=row[k] for k in (*METRICS,'total_h2d_loads'))):
                    raise ValueError('Fresh baseline differs from prior replay: '+item['rid'])
            rows.append(row)
            for layer in NATIVE_LAYERS:
                layer_rows.append({'request_id':item['rid'],'split':splits[item['rid']],'policy':policy,
                                   'layer':layer,**{x:layers[layer][x] for x in METRICS}})
    by={(x['request_id'],x['policy']):x for x in rows};paired=[]
    individual=factorial_by_request(by,old_by,splits)
    for split in ('exploration','confirmation','all'):
        ids=sorted(rid for rid in splits if split=='all' or splits[rid]==split)
        paired.extend(evaluate_factorial(by,old_by,ids,split))
    if sources!={name:sha(path) for name,path in paths.items()}:
        raise RuntimeError('Simulation source changed; refusing result')
    prior_after=validate_prior()[2]
    if prior_after!=prior_identity:raise RuntimeError('Prior identity changed during replay')
    partial.mkdir(parents=True,exist_ok=False)
    write_csv(partial/'request_metrics.csv',list(rows[0]),rows)
    write_csv(partial/'request_layer_metrics.csv',list(layer_rows[0]),layer_rows)
    write_csv(partial/'factorial_by_request.csv',list(individual[0]),individual)
    write_csv(partial/'factorial_comparisons.csv',list(paired[0]),paired)
    summary={'passed':True,'dataset':'gsm8k','requests':len(items),'policies':list(POLICIES),
        'capacity_experts':CAPACITY,'expert_bf16_bytes_each':EXPERT_BYTES_BF16,
        'expert_payload_bytes':CAPACITY*EXPERT_BYTES_BF16,'source':source,'prior_replacement':prior_identity,
        'source_code_sha256':sources,'request_split_seed':17,'request_split':splits,'bootstrap_samples':2000,
        'scope':'No prefetch; all native decode MoE demands for physical layers 1..26, step 0 included, reset empty cache per request, E0 forecasts not consulted.',
        'native_demand':'Top-6 treated as an atomic set and pinned until execution completed; deterministic ascending expert ID within each set is a simulation convention.',
        'factorial_definitions':{'replace_without_prefetch':'R0 - L0','prefetch_effect_under_replacement':'Rk - R0',
          'prefetch_effect_under_lru':'Lk - L0','interaction':'(Rk - R0) - (Lk - L0)',
          'symbols':'R0=replacement no prefetch; L0=LRU no prefetch; Rk=replacement with first-prediction limit k; Lk=LRU with same limit k'},
        'selection_and_multiplicity':'Post-hoc ablation motivated by earlier 15-combination exploration and already inspected confirmation outcomes; 4 replacements, 3 budgets, multiple metrics and effects. All intervals unadjusted and exploratory, not independent confirmatory evidence.',
        'timing_assumption':'Prior prediction+prefetch rows assumed instant; this ablation performs no prefetch. Counts are not real H2D timing, inference speedup or prediction readiness.',
        'budget':'320 expert payload slots only; total GPU process 13GB and transient/staging memory are unmeasured.',
        'limits':['no prefill expert routes','no cross-request cache persistence','saved trace assumes offload preserves native activations and routing','prediction history library overlaps requests','expert within-layer order is a deterministic simulation convention']}
    summary['outputs_sha256']={p.name:sha(p) for p in partial.iterdir() if p.is_file()}
    with open(partial/'summary.json','x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2);f.write('\n')
    partial.rename(output);return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();s=run(args.source,args.output)
    print(json.dumps({'passed':s['passed'],'requests':s['requests'],'output':str(args.output)}))


if __name__=='__main__':main()
