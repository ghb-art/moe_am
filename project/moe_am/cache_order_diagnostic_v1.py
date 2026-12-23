"""Five-request, CPU-only controlled demand-order diagnostic.

Both simulated variants start cold and use the identical saved predictions,
64-step native routes, instantaneous prefetch, capacity and victim rule. Only
the order in which a true layer's already-pinned six IDs touch the cache is
changed. The real model uses sorted expert IDs; the frozen replay used hits
first and misses second. This diagnostic does not model prefill or GPU timing.
"""
import csv
import json
import statistics
from pathlib import Path
from unittest.mock import patch

from . import cache_layer_distance_exploration_v1 as sim
from .cache_capacity_exploration_v1 import TIMING_IDS
from .cache_replacement_launcher_v1 import input_manifest
from .cache_trace_analysis import read_trace,read_events,sha
from .common import atomic_json,read_json
from .deepseek_layer_distance_timing_v3 import ROOT as REAL_ROOT,STAGE as REAL_STAGE,checked_trial

OUTPUT=Path('/opt/moe/data/results/cache_order_diagnostic_v1/analysis')
SIM_ROOT=Path('/opt/moe/data/results/cache_layer_distance_gsm8k_320_v1/analysis')
SIM_RECEIPT=Path('/opt/moe/data/execution/cache_layer_distance_gsm8k_320_v1/complete.json')
REAL_RECEIPT=Path('/opt/moe/data/execution/deepseek_layer_distance_analysis_guard_v1/complete.json')
POLICIES=('lru_first1','segmented192_first1','distance_lru_first1')
REAL_POLICIES={'lru_first1':'lru_first1','segmented192_first1':'segmented192_first1',
               'distance_lru_first1':'distance_first1'}
ORDERINGS=('hits_first','sorted_all')


def sorted_distance_demand(cache, keys):
    if len(keys)!=6:raise ValueError('Native Top6 must be unique')
    before=cache.resident();hits=keys&before
    for key in sorted(keys):
        if key in cache.buckets[key[0]]:cache.buckets[key[0]].move_to_end(key)
        else:cache._admit(key,keys)
    if not keys<=cache.resident() or len(cache.resident())>cache.capacity:
        raise RuntimeError('Native demand pin/capacity violated')
    return len(hits),len(keys-before)


def sorted_lru_demand(cache,keys):
    if len(keys)!=6:raise ValueError('Native Top6 must be unique')
    before=cache.resident();hits=keys&before
    for key in sorted(keys):
        if key in cache.entries:cache.entries.move_to_end(key)
        else:cache._admit(key,keys)
    if not keys<=cache.resident() or len(cache.resident())>cache.capacity:
        raise RuntimeError('Native demand pin/capacity violated')
    return len(hits),len(keys-before)


def replay(item,events,policy,ordering):
    if policy not in POLICIES or ordering not in ORDERINGS:raise ValueError('Unknown fixed diagnostic')
    selection=[];original_rank=sim.rank_missing
    def record(predicted,resident,layer,frequency,limit):
        chosen=original_rank(predicted,resident,layer,frequency,limit)
        selection.append({'layer':layer,'predicted_ids':sorted(x[1] for x in predicted),
            'present_ids':sorted(x[1] for x in predicted if x in resident),
            'chosen_ids':[x[1] for x in chosen]})
        return chosen
    cls=sim.LayerDistanceLRU if policy=='distance_lru_first1' else sim.DemandLRU
    method=sorted_distance_demand if policy=='distance_lru_first1' else sorted_lru_demand
    with patch.object(sim,'rank_missing',side_effect=record):
        # Segmented reference already processes all experts in sorted order.
        if ordering=='sorted_all' and policy!='segmented192_first1':
            with patch.object(cls,'demand',method):
                total,_=sim.run_request(item['rid'],item['steps'],item['fields'],events,policy)
        else:
            total,_=sim.run_request(item['rid'],item['steps'],item['fields'],events,policy)
    if len(selection)!=item['steps']*25:raise RuntimeError('Prediction event count differs')
    return total,selection


def compare_events(selection,real_events):
    if len(selection)!=len(real_events):raise ValueError('Real versus replay event coverage differs')
    mismatched_choices=mismatched_residency=0;first_choice=None
    for i,(a,b) in enumerate(zip(selection,real_events)):
        step,layer=divmod(i,25);layer+=2
        if (a['layer']!=layer or b.get('step')!=step or b.get('layer')!=layer
                or a['predicted_ids']!=sorted(b.get('predicted_ids',[]))):
            raise ValueError('Actual and offline native prediction identity differs')
        bad_choice=a['chosen_ids']!=b.get('chosen_nonresident')
        mismatched_choices+=bad_choice
        mismatched_residency+=a['present_ids']!=sorted(b.get('already_present_or_inflight',[]))
        if bad_choice and first_choice is None:first_choice={'step':step,'target_layer':layer}
    return {'events':len(selection),'different_residency_events':mismatched_residency,
            'different_selected_events':mismatched_choices,'first_selected_difference':first_choice}


def verify_priors():
    from .cache_layer_distance_launcher_v1 import verify_output
    from .local_single_pipeline import verify,check_stage,check_worker_receipt
    old=read_json(SIM_RECEIPT);manifest=input_manifest()
    if old.get('passed') is not True or old.get('input_manifest')!=manifest:
        raise ValueError('Original 50-request simulation identity changed')
    verify_output(SIM_ROOT,old['source_sha256'],manifest,old['prior_receipt_sha256'])
    real=read_json(REAL_RECEIPT);config=read_json(REAL_ROOT/'run_config.json');verify(config,REAL_ROOT)
    if (real.get('passed') is not True or real.get('gpu_requested') is not False or
            real.get('identity')!=config.get('identity') or real.get('trial_count')!=45 or
            sha(Path(real['paired_load_path']))!=real.get('paired_load_sha256') or
            sha(Path(real['analysis_path']))!=real.get('analysis_sha256') or
            not check_stage(REAL_ROOT,REAL_STAGE,config['identity'])):
        raise ValueError('Frozen actual timing or independent analysis differs')
    check_worker_receipt(REAL_ROOT,REAL_STAGE,config['identity'])
    return manifest,config,{'simulation_receipt_sha256':sha(SIM_RECEIPT),'timing_analysis_receipt_sha256':sha(REAL_RECEIPT),
        'simulation_summary_sha256':sha(SIM_ROOT/'summary.json'),
        'timing_summary_sha256':sha(REAL_ROOT/REAL_STAGE/'summary.json')}


def run():
    from .history_v2_budget import v2_budget
    if OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists():raise FileExistsError('Preserve existing diagnostic')
    v2_budget(16<<20,limit_bytes=24<<30)
    manifest,config,prior=verify_priors();summary=read_json(REAL_ROOT/REAL_STAGE/'summary.json')
    real_rows={(x['job']['request_id'],x['job']['policy']):x for x in summary['trials'] if x['job']['round']==0}
    with (SIM_ROOT/'request_metrics.csv').open(newline='') as f:
        old={(x['request_id'],x['policy']):x for x in csv.DictReader(f)}
    rows=[];details=[]
    for rid in TIMING_IDS:
        info=manifest['requests'][rid];steps,fields=read_trace(Path(info['trace_path']),info['trace_sha256_expected'])
        event_path=Path(info['event_path'])
        if sha(event_path)!=info['event_sha256_expected']:raise ValueError('Prediction event SHA differs')
        item={'rid':rid,'steps':steps,'fields':fields,'event_path':event_path};events=read_events(item)
        for policy in POLICIES:
            saved=old[(rid,policy)];entry=real_rows[(rid,REAL_POLICIES[policy])];job=entry['job']
            folder=(REAL_ROOT/entry['receipt']).parent
            if sha(folder/'complete.json')!=entry['receipt_sha256']:raise ValueError('Real trial receipt differs')
            actual=checked_trial(folder,config['identity'],job)
            if actual is None or actual['decode_forwards']!=steps:raise ValueError('Actual decode coverage differs')
            for ordering in ORDERINGS:
                total,selection=replay(item,events,policy,ordering)
                metric={'demand_misses':total['demand_misses'],'prefetch_loads':total['prefetch_loads'],
                        'total_h2d_loads':total['demand_misses']+total['prefetch_loads']}
                if ordering=='hits_first' and any(metric[k]!=int(saved[k]) for k in metric):
                    raise ValueError('Original replay differs from sealed result: '+rid+' '+policy)
                match=compare_events(selection,actual['prediction_events'])
                rows.append({'request_id':rid,'policy':policy,'ordering':ordering,**metric,**match})
                if policy!='segmented192_first1':
                    details.append({'request_id':rid,'policy':policy,'ordering':ordering,**match})
    if verify_priors()[2]!=prior:raise RuntimeError('Frozen prior identity changed')
    v2_budget(4<<20,limit_bytes=24<<30)
    partial=OUTPUT.with_name(OUTPUT.name+'.partial');partial.mkdir(parents=True)
    with (partial/'request_metrics.json').open('x') as f:json.dump(rows,f,indent=2);f.write('\n')
    means={}
    for policy in POLICIES:
        for ordering in ORDERINGS:
            group=[r for r in rows if r['policy']==policy and r['ordering']==ordering]
            means[policy+'_'+ordering]={k:statistics.mean(r[k] for r in group) for k in
                ('demand_misses','prefetch_loads','total_h2d_loads','different_residency_events','different_selected_events')}
    result={'passed':True,'requests':len(TIMING_IDS),'policies':list(POLICIES),'orderings':list(ORDERINGS),
        'scope':'Only the native demand cache-touch order changes, same cold cache, no prefill, prediction/copy instantaneous',
        'segmented_control':'Historical segmented implementation already uses globally sorted native demand, so its two labels are deliberately identical controls.',
        'event_comparison':'Compare saved predictions and trigger resident/inflight sets to real first trial; no future truth is used in replay choices',
        'limitations':['No actual prefill, transfer availability, execution timing or cache busy state model',
            'Sorted-order result is not actual model inference and does not explain all differences alone',
            'Five previously explored requests; no independence or statistical generalization claim'],
        'prior':prior,'means':means,'outputs_sha256':{'request_metrics.json':sha(partial/'request_metrics.json')}}
    with (partial/'summary.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    partial.rename(OUTPUT);return result


if __name__=='__main__':
    result=run();print(json.dumps({'passed':result['passed'],'requests':result['requests']}))
