"""Write independently auditable results for the fixed 320-slot prototype.

Only run through the CPU guard after the concurrent GPU trial has finished.
No prefill, real predictor latency, transfers, inference or memory-fit claim.
"""
import argparse
import csv
import json
from pathlib import Path

from . import cache_layer_distance_exploration_v1 as experiment
from .cache_capacity_exploration_v1 import (PRIOR, ABLATION, verify_prior)
from .cache_first_ranked_simulator_v3 import METRICS
from .cache_policy_simulator import bootstrap_mean_diff
from .cache_trace_analysis import EXPERT_BYTES_BF16, NATIVE_LAYERS, ROOT, load_sources, read_events, sha

OUTPUT = Path('/opt/moe/data/results/cache_layer_distance_gsm8k_320_v1/analysis')
COMPARISONS = tuple((f'distance_lru_{mode}', f'{base}_{mode}')
                    for mode in ('demand', 'first1') for base in ('lru', 'segmented192'))
COMPARISONS += tuple((f'{name}_first1', f'{name}_demand')
                     for name in ('lru', 'segmented192', 'distance_lru'))
PAIR_METRICS = ('demand_misses', 'total_h2d_loads', 'demand_hits')
PREDICTION_ONLY_METRICS = frozenset(('prediction_triggers','prediction_fallbacks','prediction_correct',
    'predicted_already_resident','filter_selected','filter_omitted','filter_omitted_correct_missing',
    'selected_correct_missing','correct_prefetch_survived_to_demand','correct_prefetch_lost_before_demand',
    'correct_pred_resident_at_demand'))
PROJECT = Path('/opt/moe/project')
SOURCES = ('moe_am/cache_layer_distance_output_v1.py', 'moe_am/cache_layer_distance_exploration_v1.py',
           'moe_am/cache_replacement_exploration_v1.py', 'moe_am/cache_replacement_noprefetch_ablation_v1.py',
           'moe_am/cache_capacity_exploration_v1.py', 'moe_am/cache_first_ranked_simulator_v3.py',
           'moe_am/cache_first_filter_simulator_v2.py', 'moe_am/cache_policy_simulator.py',
           'moe_am/cache_trace_analysis.py')


def source_hashes():
    return {name: sha(PROJECT/name) for name in SOURCES}


def read_prior_rows():
    with (PRIOR/'request_metrics.csv').open(newline='', encoding='utf8') as stream:
        old = {(x['request_id'], x['policy']): x for x in csv.DictReader(stream)}
    with (ABLATION/'request_metrics.csv').open(newline='', encoding='utf8') as stream:
        ablation = {(x['request_id'], x['policy']): x for x in csv.DictReader(stream)}
    return old, ablation


def publish_metrics(counter, policy):
    # The evaluator inspects saved predictions to check trace consistency;
    # demand-only is not a model prediction call and must not report them.
    return {name: ('' if policy.endswith('_demand') and name in PREDICTION_ONLY_METRICS else counter[name])
            for name in METRICS}


def check_reference(row, old, ablation):
    """Block publication unless all four baseline cells reproduce saved data."""
    policy, rid = row['policy'], row['request_id']
    names = {'lru_demand': 'demand_lru', 'lru_first1': 'lru_prefetch_1',
             'segmented192_first1': 'segmented_192_prefetch_1'}
    if policy in names:
        prior = old[(rid, names[policy])]
        fields = tuple(name for name in METRICS if row[name] != '') + ('total_h2d_loads',)
    elif policy == 'segmented192_demand':
        prior = ablation[(rid, 'segmented_192_demand')]
        fields = ('demand_experts','demand_hits','demand_misses','total_h2d_loads')
    else:
        return
    for field in fields:
        if int(prior[field]) != row[field]:
            raise ValueError('Frozen reference mismatch: '+rid+' '+policy+' '+field)


def paired_rows(rows, splits):
    by = {(r['request_id'], r['policy']): r for r in rows}
    if len(by) != 50*len(experiment.POLICIES):
        raise ValueError('Incomplete paired source rows')
    output=[]
    for part in ('exploration','confirmation','all'):
        ids = sorted(rid for rid in splits if part == 'all' or splits[rid] == part)
        for policy, baseline in COMPARISONS:
            for field in PAIR_METRICS:
                values=[by[(rid,policy)][field]-by[(rid,baseline)][field] for rid in ids]
                mean,low,high=bootstrap_mean_diff(values, seed=17, repetitions=2000)
                output.append({'split':part,'policy':policy,'baseline':baseline,'metric':field,
                               'requests':len(ids),'mean_difference':mean,'bootstrap_95_low':low,
                               'bootstrap_95_high':high})
    return output


def write_csv(path, rows):
    with path.open('x',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run(output=OUTPUT):
    from .history_v2_budget import v2_budget
    output=Path(output)
    if output != OUTPUT or output.exists() or output.with_name(output.name+'.partial').exists():
        raise ValueError('Refusing noncanonical, existing, or partial output')
    v2_budget(16<<20,limit_bytes=24<<30)
    frozen=source_hashes();prior,receipts=verify_prior();items,source=load_sources(ROOT)
    splits=experiment.frozen_split([x['rid'] for x in items])
    if source!=prior.get('source') or splits!=prior.get('request_split'):
        raise ValueError('Original request identities or seed17 split differ')
    old,ablation=read_prior_rows();rows=[];layers=[]
    for item in items:
        events=read_events(item)
        for policy in experiment.POLICIES:
            totals,layer_stats=experiment.run_request(item['rid'],item['steps'],item['fields'],events,policy)
            row={'request_id':item['rid'],'split':splits[item['rid']],'policy':policy,
                 'decode_steps':item['steps'],**publish_metrics(totals,policy)}
            row['total_h2d_loads']=row['demand_loads']+row['prefetch_loads']
            row['total_h2d_payload_bytes']=row['total_h2d_loads']*EXPERT_BYTES_BF16
            check_reference(row,old,ablation);rows.append(row)
            for layer in NATIVE_LAYERS:
                layers.append({'request_id':item['rid'],'split':splits[item['rid']],
                               'policy':policy,'layer':layer,**publish_metrics(layer_stats[layer],policy)})
    pairs=paired_rows(rows,splits)
    if frozen!=source_hashes() or verify_prior()[1]!=receipts:
        raise RuntimeError('Source or baseline receipts changed during replay')
    v2_budget(16<<20,limit_bytes=24<<30)
    partial=output.with_name(output.name+'.partial');partial.mkdir(parents=True)
    for name,data in (('request_metrics.csv',rows),('request_layer_metrics.csv',layers),('paired_comparisons.csv',pairs)):
        write_csv(partial/name,data)
    summary={'passed':True,'dataset':'gsm8k','requests':50,'capacity_experts':320,
        'expert_payload_bytes':320*EXPERT_BYTES_BF16,'policies':list(experiment.POLICIES),
        'source':source,'source_sha256':frozen,'prior_receipt_sha256':list(receipts),
        'request_split_seed':17,'request_split':splits,'comparisons':[list(x) for x in COMPARISONS],
        'pair_metrics':list(PAIR_METRICS),'bootstrap_samples':2000,
        'reference_check':'four LRU/segmented control cells compared to sealed 320-slot request outputs',
        'policy':'cyclic next possible layer opportunity, maximum distance victim and LRU within layer; E0 cursor current layer; native Gate cursor next layer; full native Top6 pinned',
        'selection':'first.space at most one missing, past completed token layer frequency descending then expert ID',
        'demand_only_note':'saved prediction is read only by evaluator for alignment; no predictor call and prediction-only fields are not applicable',
        'limitations':['offline post hoc exploration, confirmation is non-blind and predictor leave-one-out libraries overlap',
            'no prefill; cold cache for each request; LRU and distance process sorted hits before sorted misses, not necessarily native fully sorted order',
            'prediction and transfer instantaneous; no actual inference time or speedup',
            '320 expert payloads only; whole-model 13 GB feasibility not established',
            'distance denotes earliest possible layer use, not knowledge of future Gate choices',
            'not a reproduction of SpecMD; frequent experts may be repeatedly evicted'],
        'outputs_sha256':{name:sha(partial/name) for name in ('request_metrics.csv','request_layer_metrics.csv','paired_comparisons.csv')}}
    with (partial/'summary.json').open('x',encoding='utf8') as stream:
        json.dump(summary,stream,ensure_ascii=False,indent=2);stream.write('\n')
    partial.rename(output)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args();result=run(args.output)
    print(json.dumps({'passed':result['passed'],'requests':result['requests']}))


if __name__=='__main__':main()
