"""320-slot first-only policy replay with exactly the frozen v3 policies.

Unlike v3's 512-slot replay, this executable fixes the abstract expert cache
at 320 slots. It calls the same v3 causal simulation and the same seed-17
25/25 request split and bootstrap. No corrected prediction is read. Instant
prediction and zero-time transfers are counterfactual assumptions, not a
live 13GB memory, PCIe, timing or throughput measurement.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import cache_first_ranked_simulator_v3 as v3
from .cache_trace_analysis import EXPERT_BYTES_BF16, NATIVE_LAYERS, ROOT, load_sources, read_events, sha
from .cache_policy_simulator import bootstrap_mean_diff, split_ids

CAPACITY=320
POLICIES=v3.POLICIES
METRICS=v3.METRICS


def run_request(rid,steps,fields,events,policy):
    """No policy or causal rule changes; only explicit slot capacity differs."""
    return v3.run_request(rid,steps,fields,events,policy,capacity=CAPACITY)


def write_csv(path,fields,rows):
    with open(path,'x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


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
    source_paths={'cache_first_ranked_simulator_v4.py':Path(__file__),
        'cache_first_ranked_simulator_v3.py':Path(v3.__file__),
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
        for policy in POLICIES[1:]:
            for base in ('demand_lru','eager_top6_lru'):
                if base==policy:continue
                for field in ('demand_hits','demand_misses','total_h2d_loads','wrong_target_prefetch_loads','trigger_evicted_current_demand'):
                    delta=[by[(rid,policy)][field]-by[(rid,base)][field] for rid in ids]
                    mean,lo,hi=bootstrap_mean_diff(delta)
                    paired.append({'split':split,'policy':policy,'baseline':base,'metric':field,
                                   'requests':len(ids),'paired_mean_delta':mean,
                                   'bootstrap_95_low':lo,'bootstrap_95_high':hi})
    if frozen_sources!={name:sha(path) for name,path in source_paths.items()}:
        raise RuntimeError('Simulation source changed during execution; refusing result')
    partial.mkdir(parents=True,exist_ok=False)
    write_csv(partial/'request_metrics.csv',list(rows[0]),rows)
    write_csv(partial/'request_layer_metrics.csv',list(layer_rows[0]),layer_rows)
    write_csv(partial/'paired_comparisons.csv',list(paired[0]),paired)
    summary={'passed':True,'dataset':'gsm8k','requests':len(items),'policies':list(POLICIES),
       'capacity_experts':CAPACITY,'expert_bf16_bytes_each':EXPERT_BYTES_BF16,
       'expert_payload_bytes':CAPACITY*EXPERT_BYTES_BF16,'source':source,
       'source_code_sha256':frozen_sources,
       'request_split_seed':17,'request_split':splits,'bootstrap_samples':2000,
       'policy_definitions':{'demand_lru':'native demand only global LRU',
          'eager_top6_lru':'all first predictions; refresh resident LRU hits and prefetch missing',
          'miss_only_no_refresh':'all first predicted experts; only absent keys admitted, resident keys not refreshed',
          'previous_token_miss_only':'prediction intersect previous fully completed token same-layer native experts; missing only',
          'last_two_tokens_miss_only':'prediction intersect last two fully completed tokens same-layer native experts; missing only',
          'frequency_ranked_missing_1/2/3':'choose at most 1/2/3 predicted missing experts by same-layer prior completed-token native activation frequency descending, expert ID ascending; no hit refresh'},
       'ranking_note':'Top-6 prediction is an unordered set. Rank is NOT a predicted router score; zero-history ties resolve by expert ID.',
       'event_schedule':'same v3 scheduler: each token and physical layer i selects first E0 prediction for i+1 using cache and prior COMPLETED token history, instant prefetch before native demand i; all actual Top-6 pinned; publish frequency/history only after all layers complete',
       'timing_assumption':'first prediction and every transfer assumed instant and timely; no conclusion about live availability or real speedup',
       'wrong_prediction_definition':'newly prefetched expert absent from target Top-6; it could still be used later',
       'trigger_eviction_definition':'prefetch for target i+1 evicted experts later demanded by native layer i; target truth not supplied to policy',
       'budget':'320 routed expert payloads only; nonexpert/shared weights, KV, activations, allocator, transfer buffers and predictor excluded; 13GB total/transient residency not verified',
       'split_note':'same deterministic seed17 25/25 request split and fixed policies as v3; confirmation not used for tuning; prior leave-one-out predictor histories overlap requests',
       'limitations':['empty cache per request','no prefill route trace or cross-request persistence','native layer1 included but no earlier predictor','zero history ranks by expert ID','Top-6 demand ascending within-layer order is a simulation convention','no bandwidth/transfer-overlap or predictor-ready model','offload parity and generated tokens not established by replay']}
    summary['outputs_sha256']={p.name:sha(p) for p in partial.iterdir() if p.is_file()}
    with open(partial/'summary.json','x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2);f.write('\n')
    partial.rename(output)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();s=run(args.source,args.output)
    print(json.dumps({'passed':s['passed'],'requests':s['requests'],'output':str(args.output)}))


if __name__=='__main__':main()
