"""Request-paired physical-load analysis for completed three-arm v3 timing.

Import is inert. Run only through the separate guarded CPU launcher after the
45-trial formal receipt is committed. Counts describe observed copy starts,
not elapsed transfer time or hidden latency.
"""
import json
import math
import statistics
from pathlib import Path

from . import deepseek_layer_distance_analysis_v3 as base
from .cache_policy_simulator import bootstrap_mean_diff
from .common import atomic_json,read_json,sha_file
from .local_single_pipeline import check_stage,check_worker_receipt,verify

ROOT=base.ROOT
STAGE=base.STAGE
OUTPUT=ROOT/STAGE/'paired_load_analysis_v1.json'
CONTRASTS=(('distance_first1','lru_first1'),('distance_first1','segmented192_first1'),
           ('segmented192_first1','lru_first1'))
METRICS=('decode_demand_misses','decode_predicted_prefetch_started','decode_total_loads',
         'prefill_demand_misses','combined_total_loads')


def _natural(value):
    if type(value) is not int or value<0:raise ValueError('Invalid physical load counter')
    return value


def trial_counts(row):
    decode=row.get('decode_expert_demand');prefill=row.get('prefill_expert_demand')
    accounting=row.get('prediction_accounting')
    if not isinstance(decode,dict) or not isinstance(prefill,dict) or not isinstance(accounting,dict):
        raise ValueError('Missing decode/prefill physical-load counters')
    misses=_natural(decode.get('demand_misses'));spec=_natural(decode.get('prefetch_started'))
    pref_miss=_natural(prefill.get('demand_misses'));pref_spec=_natural(prefill.get('prefetch_started'))
    if pref_spec or _natural(prefill.get('prefetch_skipped')):
        raise ValueError('Prediction activity during prefill')
    if (_natural(accounting.get('transport_before'))!=pref_miss
            or _natural(accounting.get('transport_started'))!=misses+spec
            or accounting.get('cache_delta',{}).get('demand_misses')!=misses
            or accounting.get('cache_delta',{}).get('prefetch_started')!=spec):
        raise ValueError('Decode action and physical copy counts do not conserve')
    return {'decode_demand_misses':misses,'decode_predicted_prefetch_started':spec,
            'decode_total_loads':misses+spec,'prefill_demand_misses':pref_miss,
            'combined_total_loads':pref_miss+misses+spec}


def summarize(rows,ids):
    if len(ids)!=5 or len(set(ids))!=5 or len(rows)!=45:raise ValueError('Require exact five-request/45-trial coverage')
    by={}
    for row in rows:
        job=row.get('job',{});key=(job.get('request_id'),job.get('round'),job.get('policy'))
        if key in by:raise ValueError('Duplicate request/round/policy')
        base.audit_trial(row,job);by[key]=row
    expected={(rid,r,p) for rid in ids for r in range(3) for p in base.POLICIES}
    if set(by)!=expected:raise ValueError('Missing or unknown trial')
    per=[]
    for rid in ids:
        attempts={by[(rid,r,p)]['attempt_id'] for r in range(3) for p in base.POLICIES}
        if len(attempts)!=1:raise ValueError('A request pair spans attempts')
        for p in base.POLICIES:
            counts=[trial_counts(by[(rid,r,p)]) for r in range(3)]
            per.append({'request_id':rid,'policy':p,'attempt_id':next(iter(attempts)),
                        'rounds':counts,**{name:statistics.mean(x[name] for x in counts) for name in METRICS}})
    means={p:{name:statistics.mean(x[name] for x in per if x['policy']==p) for name in METRICS}
           for p in base.POLICIES}
    pairs=[];lookup={(x['request_id'],x['policy']):x for x in per}
    for index,(left,right) in enumerate(CONTRASTS):
        for name in METRICS:
            diffs=[lookup[(rid,left)][name]-lookup[(rid,right)][name] for rid in ids]
            mean,low,high=bootstrap_mean_diff(diffs,seed=17+index,repetitions=2000)
            pairs.append({'left':left,'right':right,'metric':name,
                          'request_differences':dict(zip(ids,diffs)),'mean_difference':mean,
                          'paired_request_bootstrap_95':[low,high]})
    return {'requests':5,'trials':45,'rounds_per_request_policy':3,'per_request':per,
            'policy_mean_loads_per_request':means,'contrasts':pairs,
            'scope':'Actual copy starts: decode native demand misses plus started predicted prefetch; prefill demand separately. No inferred latency or speedup.',
            'confidence_scope':'Five request-level paired averages, 2000 bootstrap resamples, conditional and descriptive; repeated rounds are not independent requests.'}


def run():
    from .deepseek_layer_distance_timing_v3 import checked_trial,schedule,trial_key
    if OUTPUT.exists():raise FileExistsError('Preserve existing paired-load analysis')
    record=read_json(ROOT/'run_config.json');verify(record,ROOT)
    if not check_stage(ROOT,STAGE,record['identity']):raise ValueError('Formal timing stage incomplete')
    check_worker_receipt(ROOT,STAGE,record['identity'])
    summary=read_json(ROOT/STAGE/'summary.json');setup=read_json(ROOT/STAGE/'setup.json')
    primary=read_json(ROOT/STAGE/'independent_analysis.json')
    if (primary.get('identity')!=record['identity'] or summary.get('trial_count')!=45 or
            primary.get('formal_summary_sha256')!=sha_file(ROOT/STAGE/'summary.json')):
        raise ValueError('Primary independent analysis or formal coverage differs')
    ids=list(dict.fromkeys(x['request_id'] for x in setup['schedule']))
    jobs=schedule(ids,list(base.POLICIES),rounds=3,seed=17)
    if jobs!=setup['schedule']:raise ValueError('Frozen schedule differs')
    refs=summary.get('request_groups');by_id={x.get('request_id'):x for x in refs or []}
    if len(refs or [])!=5 or len(by_id)!=5 or set(by_id)!=set(ids):raise ValueError('Request groups incomplete')
    rows=[]
    for rid in ids:
        _,items=base.read_request_group(ROOT,STAGE,record['identity'],rid,
            [x for x in jobs if x['request_id']==rid],by_id[rid],trial_key,checked_trial)
        rows.extend(row for _,row,_,_ in items)
    report=summarize(rows,ids)
    for policy,means in report['policy_mean_loads_per_request'].items():
        primary_policy=primary['policies'][policy]
        if (not math.isclose(means['decode_demand_misses']*15,primary_policy['demand_misses'],abs_tol=1e-7) or
                not math.isclose(means['decode_predicted_prefetch_started']*15,primary_policy['predicted_prefetch_started'],abs_tol=1e-7)):
            raise ValueError('Independent load and primary timing summaries differ')
    report.update(identity=record['identity'],formal_summary_sha256=sha_file(ROOT/STAGE/'summary.json'),
                  primary_analysis_sha256=sha_file(ROOT/STAGE/'independent_analysis.json'),
                  run_config_sha256=sha_file(ROOT/'run_config.json'))
    atomic_json(OUTPUT,report);return report


if __name__=='__main__':
    result=run();print(json.dumps({'passed':True,'requests':result['requests']}))
