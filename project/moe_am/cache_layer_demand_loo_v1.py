"""Native-only demand-cache LOO diagnostic; no Local prediction input.

The 45 training requests are replayed from a cold 320-slot cache. The current
native Top6 is exposed only at its Gate, with its full batch pinned. Priors
exclude the current request's document group. Time is Python replay cost only.
"""
from collections import Counter,defaultdict
from pathlib import Path
import random
import statistics
import time

from .cache_temporal_feature_diagnostic_v1 import per_document_frequency,training_prior
from .cache_truncated_layer_eviction_v1 import BoundedWait,TimedSegmented,checked_spec
from .common import atomic_json,check_lease,digest,read_json,sha_file
from .deepseek_layer_distance_timing_v3 import ROOT as TIMING_ROOT
from .pinned_hot_trace_audit import MANIFEST,checked_sha,read_native_ids,select_training,verify_manifest_bindings
from .prefill_oracle_lower_bound_v2 import validate_guard_root,commit_partial
from .selected_layer_real_timing_config_v1 import validate_selection

ROOT=Path('/opt/moe/data/results/cache_layer_demand_loo_v1')
EXECUTION=Path('/opt/moe/data/execution/cache_layer_demand_loo_v1')
TRUNCATED_ROOT=Path('/opt/moe/data/results/cache_truncated_layer_eviction_v1')
TRUNCATED_RECEIPT=Path('/opt/moe/data/execution/cache_truncated_layer_eviction_v1/complete.json')
ARMS=('segmented_demand','bounded_wait_demand')


def truncated_identity():
    receipt_path=TRUNCATED_RECEIPT;summary_path=TRUNCATED_ROOT/'summary.json'
    if any(p.is_symlink() or not p.is_file() for p in (receipt_path,summary_path)):
        raise ValueError('Prior candidate receipt missing')
    receipt,summary=read_json(receipt_path),read_json(summary_path);outputs=receipt.get('outputs_sha256')
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('summary_sha256')!=sha_file(summary_path) or summary.get('passed') is not True
            or summary.get('requests')!=5 or summary.get('spec_sha256')!=checked_spec()
            or not isinstance(outputs,dict) or outputs!=summary.get('outputs_sha256')):
        raise ValueError('Prior candidate or specification identity differs')
    # Prior output hashes are recorded for identity only. Prediction-event
    # bodies are never opened or consumed by this native-only diagnostic.
    return {'truncated_receipt_sha256':sha_file(receipt_path),'truncated_summary_sha256':sha_file(summary_path),
            'truncated_outputs_sha256':outputs,'spec_sha256':checked_spec()}


def fixed_prior(frequencies,groups,training_ids,excluded_group):
    usable=[rid for rid in training_ids if groups[rid]!=excluded_group]
    if not usable:raise ValueError('No out-of-group documents')
    raw=training_prior(frequencies,groups,training_ids,excluded_group)
    # 45 remains the predeclared effective prior weight from the fixed spec;
    # the empirical mean itself contains only the remaining LOO documents.
    prior0=[{e:(45*layer[e]+5*(6/64))/50 for e in range(64)} for layer in raw]
    return prior0,usable


def replay_native(steps,arm,prior0):
    if arm not in ARMS or not steps:raise ValueError('Unknown arm or empty native sequence')
    cache=TimedSegmented(320,192) if arm=='segmented_demand' else BoundedWait(320,192)
    if arm=='bounded_wait_demand':cache.prior0=prior0
    if cache.resident():raise RuntimeError('Native LOO must begin cold')
    by_layer=defaultdict(Counter);by_token=[];start_wall=time.perf_counter_ns();start_cpu=time.process_time_ns()
    for step,token in enumerate(steps):
        if len(token)!=26:raise ValueError('Expected 26 physical MoE layers')
        token_count=Counter()
        for layer,ids in enumerate(token,1):
            if (len(ids)!=6 or len(set(ids))!=6 or any(type(x) is not int or not 0<=x<64 for x in ids)):
                raise ValueError('Invalid native Top6')
            keys={(layer,expert) for expert in ids}
            # Current Gate has finished and entire true batch is protected;
            # no Local prediction, prefetch, or future Gate is exposed.
            hits,misses=cache.demand(keys)
            if hits+misses!=6 or not keys<=cache.resident() or len(cache.resident())>320:
                raise RuntimeError('Native Top6 pin or cache capacity violated')
            by_layer[layer]['demand_hits']+=hits;by_layer[layer]['demand_misses']+=misses
            token_count['demand_hits']+=hits;token_count['demand_misses']+=misses
        if arm=='bounded_wait_demand' and (cache.completed_tokens!=step+1 or cache.pending):
            raise RuntimeError('Candidate history was not published at token completion')
        by_token.append({'decode_step':step,**token_count})
    wall=time.perf_counter_ns()-start_wall;cpu=time.process_time_ns()-start_cpu
    result={'decode_steps':len(steps),'demand_hits':sum(x['demand_hits'] for x in by_token),
        'demand_misses':sum(x['demand_misses'] for x in by_token),'prefetch_loads':0,
        'total_loads':sum(x['demand_misses'] for x in by_token),
        'replay_wall_ns':wall,'replay_process_cpu_ns':cpu,'admit_calls':cache.admit_calls,
        'admit_wall_ns':cache.admit_ns,'changed_victims':getattr(cache,'changed_victims',0),
        'max_history_tokens':getattr(cache,'max_window',0)}
    if result['demand_hits']+result['demand_misses']!=len(steps)*26*6:raise RuntimeError('Demand not conserved')
    return result,by_layer,by_token


def paired_summary(rows,train_ids,layers):
    if len(train_ids)!=45 or len(set(train_ids))!=45:raise ValueError('Expected 45 unique paired requests')
    by={(x['request_id'],x['arm']):x for x in rows};diffs=[]
    if len(rows)!=90 or set(by)!={(rid,arm) for rid in train_ids for arm in ARMS}:
        raise ValueError('Paired request coverage differs')
    for index,metric in enumerate(('demand_misses','total_loads','replay_wall_ns','replay_process_cpu_ns','admit_wall_ns')):
        values={rid:by[(rid,ARMS[1])][metric]-by[(rid,ARMS[0])][metric] for rid in train_ids}
        vals=list(values.values());rng=random.Random(17+index)
        bootstrap=sorted(statistics.mean(rng.choice(vals) for _ in vals) for _ in range(2000))
        def quantile(q):
            x=(len(bootstrap)-1)*q;i=int(x);j=min(i+1,len(bootstrap)-1)
            return bootstrap[i]+(bootstrap[j]-bootstrap[i])*(x-i)
        diffs.append({'metric':metric,'candidate_minus_baseline_by_request':values,
                      'mean_difference':sum(values.values())/45,
                      'paired_request_bootstrap_95':[quantile(.025),quantile(.975)],
                      'lower_count':sum(x<0 for x in values.values()),
                      'equal_count':sum(x==0 for x in values.values()),'higher_count':sum(x>0 for x in values.values())})
    by_layer={(r['request_id'],r['arm'],r['layer']):r for r in layers}
    if len(layers)!=45*2*26 or set(by_layer)!={(rid,arm,layer) for rid in train_ids for arm in ARMS for layer in range(1,27)}:
        raise ValueError('Paired physical-layer coverage differs')
    layer_differences=[{'layer':layer,'mean_demand_miss_difference':statistics.mean(
        by_layer[(rid,ARMS[1],layer)]['demand_misses']-by_layer[(rid,ARMS[0],layer)]['demand_misses']
        for rid in train_ids)} for layer in range(1,27)]
    return diffs,layer_differences


def run(lease):
    from .history_v2_budget import v2_budget
    if not lease:raise ValueError('CPU guard lease required')
    check_lease(lease);validate_guard_root(ROOT);v2_budget(32<<20,limit_bytes=24<<30)
    spec_sha=checked_spec();selection=validate_selection();prior_result=truncated_identity()
    config_path=TIMING_ROOT/'run_config.json';config=read_json(config_path);config_sha=sha_file(config_path)
    if digest({k:v for k,v in config.items() if k!='identity'})!=config.get('identity'):
        raise ValueError('Frozen timing config identity differs')
    if read_json(TRUNCATED_ROOT/'summary.json').get('source',{}).get('timing_config_sha256')!=config_sha:
        raise ValueError('Prior simulation used another frozen timing configuration')
    manifest_sha=sha_file(MANIFEST)
    if config.get('inputs',{}).get(str(MANIFEST))!=manifest_sha:raise ValueError('Manifest not bound')
    manifest=read_json(MANIFEST);verify_manifest_bindings(manifest,config['inputs'])
    train,excluded=select_training(manifest['traces'],manifest['timing_request_ids'])
    if len(train)!=45 or len(excluded)!=5:raise ValueError('Expected 45/5 group split')
    groups={r['id']:r['document_group'] for r in manifest['traces']};traces={}
    for record in train:
        check_lease(lease)
        if (checked_sha(record['trace_path'],lease)!=record['trace_sha256']
                or checked_sha(record['metadata_path'],lease)!=record['metadata_sha256']):raise ValueError('Native input SHA differs')
        traces[record['id']]=read_native_ids(record['trace_path'],lease)
    prior_start_wall=time.perf_counter_ns();prior_start_cpu=time.process_time_ns()
    frequencies=per_document_frequency(traces);train_ids=[r['id'] for r in train]
    prior_cost={'wall_ns':time.perf_counter_ns()-prior_start_wall,'process_cpu_ns':time.process_time_ns()-prior_start_cpu,
        'scope':'one-time Python document-frequency construction after native file reads'}
    rows=[];layers=[];tokens=[];folds=[]
    for rid in train_ids:
        check_lease(lease);prior,usable=fixed_prior(frequencies,groups,train_ids,groups[rid])
        if rid in usable or any(groups[x]==groups[rid] for x in usable) or len(usable)!=44:
            raise ValueError('Training fold violates same-group exclusion')
        folds.append({'request_id':rid,'excluded_group':groups[rid],'prior_document_count':len(usable),
                      'prior_document_ids':usable,'effective_prior_weight':45})
        for arm in ARMS:
            result,by_layer,by_token=replay_native(traces[rid],arm,prior)
            rows.append({'request_id':rid,'arm':arm,**result})
            layers.extend({'request_id':rid,'arm':arm,'layer':layer,**counts}
                          for layer,counts in sorted(by_layer.items()))
            tokens.extend({'request_id':rid,'arm':arm,**row} for row in by_token)
    if (len(rows)!=90 or truncated_identity()!=prior_result or checked_spec()!=spec_sha
            or sha_file(MANIFEST)!=manifest_sha or sha_file(config_path)!=config_sha
            or validate_selection()!=selection):raise ValueError('Source identity changed')
    diffs,layer_differences=paired_summary(rows,train_ids,layers)
    partial=ROOT.with_name(ROOT.name+'.partial');partial.mkdir(parents=True)
    for name,obj in (('per_request.json',rows),('per_layer.json',layers),('per_token.json',tokens),('folds.json',folds)):
        atomic_json(partial/name,obj)
    summary={'passed':True,'requests':45,'arms':list(ARMS),'spec_sha256':spec_sha,
        'source':{'truncated':prior_result,'training_manifest_sha256':manifest_sha,'timing_config_sha256':config_sha,
                  'selection':selection},'paired_differences':diffs,'layer_differences':layer_differences,
        'document_frequency_preparation_cost':prior_cost,
        'prior_scope':'LOO by entire document group: mean of remaining 44 original native requests; fixed spec weight45 and 5 base pseudodocs',
        'limitations':['native Top6 only; no historical LocalFirst prediction event is read or used',
            'cold decode cache with no prefill and no prefetch differs from previous five warmed prediction replays',
            'fixed prior and heuristic are not trained predictors and are not calibrated probabilities',
            'Python CPU replay timings depend on simulation order/instrumentation and do not establish GPU speed',
            '45 requests have overlapping leave-group-out prior pools; paired request bootstrap is descriptive, not independent deployment validation'],
        'outputs_sha256':{name:sha_file(partial/name) for name in ('per_request.json','per_layer.json','per_token.json','folds.json')}}
    atomic_json(partial/'summary.json',summary);commit_partial(ROOT,partial);return summary


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--lease-path',required=True)
    print('Completed native LOO:',run(p.parse_args().lease_path)['requests'],'requests')
