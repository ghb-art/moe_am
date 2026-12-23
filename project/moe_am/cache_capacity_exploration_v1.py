"""Fixed-capacity, saved-route exploration; CPU only, no live model or GPU.

These are ideal immediate-delivery counterfactual counts, not timings or a
claim that any slot count fits the entire process in 13 GB. No prefill is
available and the cache starts empty for every request. Never reuse a result
folder. The existing prediction/trace loader verifies the old source chain.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from .cache_trace_analysis import ROOT, EXPERT_BYTES_BF16, load_sources, read_events, sha
from .cache_policy_simulator import split_ids
from .cache_replacement_exploration_v1 import DemandLRU, SegmentedLRU, run_request

CAPACITIES = (320, 384, 416, 448)
VARIANTS = ('lru_demand', 'lru_first1', 'seg192_demand', 'seg192_first1',
            'seg60_demand', 'seg60_first1')
TIMING_IDS = ('gsm8k:test:642', 'gsm8k:test:504', 'gsm8k:test:4',
              'gsm8k:test:426', 'gsm8k:test:363')
PRIOR = Path('/opt/moe/data/results/cache_replacement_gsm8k_320_v1/analysis')
PRIOR_RECEIPT = Path('/opt/moe/data/execution/cache_replacement_gsm8k_320_v1/complete.json')
ABLATION = Path('/opt/moe/data/results/cache_replacement_noprefetch_320_v1/analysis')
ABLATION_RECEIPT = Path('/opt/moe/data/execution/cache_replacement_noprefetch_320_v1/complete.json')
OUTROOT = Path('/opt/moe/data/results')


def variant_config(capacity, variant):
    if capacity not in CAPACITIES or variant not in VARIANTS:
        raise ValueError('Expected a predeclared capacity and variant')
    limit = None if variant.startswith('lru_') else (192 if variant.startswith('seg192_') else capacity * 3 // 5)
    return {'capacity': capacity, 'variant': variant, 'protected_limit': limit,
            'prefetch_limit': int(variant.endswith('first1'))}


def replay(item, events, capacity, variant):
    config = variant_config(capacity, variant)
    def factory(_name, actual_capacity):
        if actual_capacity != capacity: raise ValueError('Capacity mismatch')
        return (DemandLRU(capacity) if config['protected_limit'] is None else
                SegmentedLRU(capacity, config['protected_limit']))
    policy = 'lru_prefetch_1' if config['prefetch_limit'] else 'demand_lru'
    total, _ = run_request(item['rid'], item['steps'], item['fields'], events,
                           policy, capacity=capacity, cache_factory=factory)
    return {'request_id': item['rid'], 'decode_steps': item['steps'], **config,
            'demand_experts': total['demand_experts'], 'demand_hits': total['demand_hits'],
            'demand_misses': total['demand_misses'], 'prefetch_loads': total['prefetch_loads'],
            'wrong_target_prefetch_loads': total['wrong_target_prefetch_loads'],
            'trigger_evicted_current_demand': total['trigger_evicted_current_demand'],
            'total_h2d_loads': total['demand_loads'] + total['prefetch_loads'],
            'expert_payload_bytes': capacity * EXPERT_BYTES_BF16}


def verify_prior():
    summary = json.loads((PRIOR/'summary.json').read_text())
    receipt = json.loads(PRIOR_RECEIPT.read_text())
    if (summary.get('passed') is not True or receipt.get('passed') is not True
            or summary.get('requests') != 50 or summary.get('capacity_experts') != 320
            or receipt.get('summary_sha256') != sha(PRIOR/'summary.json')):
        raise ValueError('Prior replacement receipt or scope differs')
    for name, digest in summary['outputs_sha256'].items():
        if sha(PRIOR/name) != digest or receipt['outputs_sha256'].get(name) != digest:
            raise ValueError('Prior output SHA differs: '+name)
    ablation = json.loads((ABLATION/'summary.json').read_text())
    second = json.loads(ABLATION_RECEIPT.read_text())
    if (ablation.get('passed') is not True or second.get('passed') is not True
            or ablation.get('requests') != 50 or ablation.get('capacity_experts') != 320
            or second.get('summary_sha256') != sha(ABLATION/'summary.json')
            or ablation.get('source') != summary.get('source')
            or ablation.get('request_split') != summary.get('request_split')):
        raise ValueError('Prior demand-only ablation identity differs')
    for name, digest in ablation['outputs_sha256'].items():
        if sha(ABLATION/name) != digest or second['outputs_sha256'].get(name) != digest:
            raise ValueError('Prior ablation output SHA differs: '+name)
    return summary, (sha(PRIOR_RECEIPT), sha(ABLATION_RECEIPT))


def run(output, scope):
    """Explicitly invoked offline replay; caller supplies CPU/resource guard."""
    from .history_v2_budget import v2_budget
    output = Path(output)
    if (not output.is_absolute() or not output.resolve().is_relative_to(OUTROOT.resolve())
            or output.exists() or output.with_name(output.name+'.partial').exists()):
        raise ValueError('Output must be a fresh absolute results path')
    if scope not in ('five', 'fifty'): raise ValueError('Fixed five/fifty scopes only')
    v2_budget(16 << 20, limit_bytes=24 << 30)
    import moe_am.cache_trace_analysis as trace, moe_am.cache_policy_simulator as policy
    import moe_am.cache_first_ranked_simulator_v3 as ranked, moe_am.cache_replacement_exploration_v1 as replacement
    modules = (Path(__file__), Path(trace.__file__), Path(policy.__file__), Path(ranked.__file__), Path(replacement.__file__),
               Path('/opt/moe/project/moe_am/cache_first_filter_simulator_v2.py'))
    frozen = {str(p): sha(p) for p in modules}
    prior, prior_sha = verify_prior(); items, source = load_sources(ROOT)
    splits = split_ids([x['rid'] for x in items])
    if source != prior.get('source') or splits != prior.get('request_split'):
        raise ValueError('Prior request/source identity or split differs')
    if not set(TIMING_IDS) <= {x['rid'] for x in items}:raise ValueError('Missing fixed timing requests')
    selected = [x for x in items if scope == 'fifty' or x['rid'] in TIMING_IDS]
    if len(selected) != (50 if scope == 'fifty' else 5):raise ValueError('Request coverage differs')
    prior_rows = {(r['request_id'],r['policy']):r for r in csv.DictReader(open(PRIOR/'request_metrics.csv',newline=''))}
    ablation_rows = {(r['request_id'],r['policy']):r for r in csv.DictReader(open(ABLATION/'request_metrics.csv',newline=''))}
    rows=[]
    for item in selected:
        events=read_events(item)
        for capacity in CAPACITIES:
            for variant in VARIANTS:
                row = replay(item,events,capacity,variant);row['split']=splits[item['rid']]
                old_name={'lru_demand':'demand_lru','lru_first1':'lru_prefetch_1',
                          'seg192_first1':'segmented_192_prefetch_1',
                          'seg60_first1':'segmented_192_prefetch_1'}.get(variant)
                if capacity == 320 and old_name:
                    old=prior_rows[(item['rid'],old_name)]
                    for key in ('demand_experts','demand_hits','demand_misses','prefetch_loads',
                                'wrong_target_prefetch_loads','trigger_evicted_current_demand','total_h2d_loads'):
                        if int(old[key]) != row[key]:raise ValueError('Prior 320 replay mismatch: '+key)
                if capacity == 320 and variant in ('seg192_demand','seg60_demand'):
                    old=ablation_rows[(item['rid'],'segmented_192_demand')]
                    for key in ('demand_experts','demand_hits','demand_misses','total_h2d_loads'):
                        if int(old[key]) != row[key]:raise ValueError('Prior 320 ablation mismatch: '+key)
                rows.append(row)
    if frozen != {str(p):sha(p) for p in modules} or verify_prior()[1] != prior_sha:
        raise RuntimeError('Frozen source or prior receipt changed during replay')
    v2_budget(16 << 20, limit_bytes=24 << 30)
    partial=output.with_name(output.name+'.partial');partial.mkdir(parents=True)
    with (partial/'request_metrics.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={'passed':True,'requests':len(selected),'scope':scope,'source':source,'source_sha256':frozen,
             'prior_receipt_sha256':list(prior_sha),'request_split':{x['rid']:splits[x['rid']] for x in selected},
             'capacities':list(CAPACITIES),'variants':list(VARIANTS),
             'fixed_ratio':'protected = floor(3*capacity/5); at 320 seg60 duplicates seg192',
             'first_prediction':'one missing first.space prediction, previous completed-token layer frequency then ID',
             'limitations':['no prefill','empty cache per request','instantaneous prediction and transfers',
                'no real GPU inference or 13 GB feasibility measured','previous exploration and overlapping prediction libraries'],
             'outputs_sha256':{'request_metrics.csv':sha(partial/'request_metrics.csv')}}
    with (partial/'summary.json').open('x') as f:json.dump(summary,f,indent=2);f.write('\n')
    partial.rename(output);return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scope',choices=('five','fifty'),required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result=run(args.output,args.scope);print(json.dumps({'passed':True,'requests':result['requests']}))


if __name__ == '__main__':main()
