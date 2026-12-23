"""Five-request prefill-warmed LocalFirst top1/top2 ideal CPU replay.

The policy sees only saved first predictions, current logical cache and counts
from completed tokens. The existing simulator evaluates ground truth only
after the choice. All prefetches are instantaneous: there is no staging,
busy-skip, H2D contention, model execution, or latency estimate here.
"""
from pathlib import Path
from unittest.mock import patch

from . import cache_layer_distance_exploration_v1 as sim
from .cache_order_diagnostic_v1 import compare_events
from .cache_replacement_launcher_v1 import input_manifest
from .cache_trace_analysis import read_events,read_trace,sha
from .common import atomic_json,check_lease,read_json,sha_file
from .deepseek_layer_distance_timing_v3 import ROOT as TIMING_ROOT,STAGE as TIMING_STAGE,checked_trial
from .local_single_pipeline import verify,check_stage,check_worker_receipt
from .prefill_cross_policy_diagnostic_v1 import check_prior,replay as traced_replay
from .prefill_oracle_lower_bound_v2 import validate_guard_root,commit_partial

ROOT=Path('/opt/moe/data/results/local_prefetch_two_ideal_v1')
EXECUTION=Path('/opt/moe/data/execution/local_prefetch_two_ideal_v1')
ARMS=('top1','top2')


def choose(predicted,resident,layer,frequency,count):
    """Pure E0 decision: no truth or future-token data accepted."""
    if count not in (1,2) or type(layer) is not int or not 2<=layer<=26:
        raise ValueError('Invalid target layer or fixed admission cap')
    if len(predicted)!=6 or any(not isinstance(k,tuple) or len(k)!=2 or k[0]!=layer
                                or type(k[1]) is not int or not 0<=k[1]<64 for k in predicted):
        raise ValueError('Expected six unique prediction keys')
    return sim.rank_missing(predicted,resident,layer,frequency,count)


def replay_arm(item,events,snapshot,arm):
    if arm not in ARMS:raise ValueError('Unknown frozen arm')
    rank=sim.rank_missing;decisions=[];cap=1 if arm=='top1' else 2
    def record(predicted,resident,layer,frequency,limit):
        step,offset=divmod(len(decisions),25)
        if step>=item['steps'] or layer!=offset+2 or limit!=1:
            raise ValueError('Unexpected phase or event coordinates')
        # Keep a reference to the real function: rank_missing is patched only
        # while the simulator evaluates, and no native truth enters selection.
        chosen=rank(predicted,resident,layer,frequency,cap)
        if len(chosen)!=min(cap,len(predicted-resident)) or len(set(chosen))!=len(chosen):
            raise ValueError('Invalid prediction admission')
        decisions.append({'step':step,'layer':layer,
            'predicted_ids':sorted(k[1] for k in predicted),
            'present_ids':sorted(k[1] for k in predicted if k in resident),
            'chosen_ids':[k[1] for k in chosen]})
        return chosen
    with patch.object(sim,'rank_missing',side_effect=record):
        total,_steps,layers=traced_replay(item,events,'segmented192_first1',snapshot=snapshot)
    if len(decisions)!=item['steps']*25:raise ValueError('Incomplete prediction events')
    return total,layers,decisions


def run(lease):
    from .history_v2_budget import v2_budget
    if not lease:raise ValueError('CPU guard lease required')
    check_lease(lease);validate_guard_root(ROOT);v2_budget(32<<20,limit_bytes=24<<30)
    meta,snapshots,prior,identity=check_prior();source=input_manifest()
    cfgpath=TIMING_ROOT/'run_config.json';cfg=read_json(cfgpath);verify(cfg,TIMING_ROOT)
    if sha_file(cfgpath)!=identity['timing_config_sha256'] or not check_stage(TIMING_ROOT,TIMING_STAGE,cfg['identity']):
        raise ValueError('Frozen real baseline identity changed')
    check_worker_receipt(TIMING_ROOT,TIMING_STAGE,cfg['identity'])
    actual_summary=read_json(TIMING_ROOT/TIMING_STAGE/'summary.json')
    references={(x['job']['request_id'],x['job']['policy']):x for x in actual_summary['trials'] if x['job']['round']==0}
    old={(x['request_id'],x['policy']):x for x in prior};rows=[];details=[];audits=[];source_hashes={}
    if len(meta['request_ids'])!=5 or len(set(meta['request_ids']))!=5:raise ValueError('Expected five fixed requests')
    for rid in meta['request_ids']:
        check_lease(lease);entry=source['requests'][rid]
        n,fields=read_trace(Path(entry['trace_path']),entry['trace_sha256_expected'])
        path=Path(entry['event_path'])
        if n!=64 or sha(path)!=entry['event_sha256_expected']:raise ValueError('Trace or prediction identity changed')
        item={'rid':rid,'steps':n,'fields':fields,'event_path':path};events=read_events(item)
        snap=snapshots[(rid,'segmented192_first1')]
        if (snap['source']['native_trace_sha256']!=entry['trace_sha256_expected']
                or snap['source']['native_metadata_sha256']!=entry['trace_metadata_sha256']
                or snap['source']['timing_config_sha256']!=identity['timing_config_sha256']
                or snap['first_generated_token_id']!=fields['input_token_ids'][0]):
            raise ValueError('Snapshot identity differs')
        ref=references[(rid,'segmented192_first1')];folder=(TIMING_ROOT/ref['receipt']).parent
        if sha_file(folder/'complete.json')!=ref['receipt_sha256']:raise ValueError('Reference receipt changed')
        actual=checked_trial(folder,cfg['identity'],ref['job'])
        if actual is None or actual['decode_forwards']!=n:raise ValueError('Real baseline incomplete')
        source_hashes[rid]={'native_trace_sha256':entry['trace_sha256_expected'],
            'prediction_events_sha256':entry['event_sha256_expected'],
            'baseline_receipt_sha256':ref['receipt_sha256']}
        for arm in ARMS:
            check_lease(lease);total,layers,decisions=replay_arm(item,events,snap,arm)
            misses,prefetch=total['demand_misses'],total['prefetch_loads']
            if arm=='top1':
                comparison=compare_events(decisions,actual['prediction_events']);r=old[(rid,'segmented192_first1')]
                if (comparison['different_residency_events'] or comparison['different_selected_events']
                    or misses!=r['real_decode_demand_misses'] or prefetch!=r['real_decode_prefetch_loads']):
                    raise ValueError('Top1 must exactly reproduce real baseline decisions and copy counts')
            rows.append({'request_id':rid,'arm':arm,'demand_misses':misses,'prefetch_loads':prefetch,
                'total_loads':misses+prefetch,'wrong_target_prefetch_loads':total['wrong_target_prefetch_loads'],
                'correct_prefetch_survived_to_demand':total['correct_prefetch_survived_to_demand'],
                'trigger_evicted_current_demand':total['trigger_evicted_current_demand']})
            details.extend({'request_id':rid,'arm':arm,'step':s,'layer':l,
                'demand_hits':v['demand_hits'],'demand_misses':v['demand_misses'],'prefetch_loads':v['prefetch_loads']}
                for (s,l),v in sorted(layers.items()))
            audits.extend({'request_id':rid,'arm':arm,**x} for x in decisions)
    if check_prior()[3]!=identity or input_manifest()!=source:raise ValueError('Source changed during replay')
    by={(r['request_id'],r['arm']):r for r in rows};paired={}
    for key in ('demand_misses','prefetch_loads','total_loads','wrong_target_prefetch_loads',
                'correct_prefetch_survived_to_demand','trigger_evicted_current_demand'):
        values={rid:by[(rid,'top2')][key]-by[(rid,'top1')][key] for rid in meta['request_ids']}
        paired[key]={'per_request':values,'mean':sum(values.values())/len(values)}
    check_lease(lease);v2_budget(8<<20,limit_bytes=24<<30)
    partial=ROOT.with_name(ROOT.name+'.partial');partial.mkdir(parents=True)
    for name,obj in (('per_request.json',rows),('per_layer_token.json',details),('prediction_events.json',audits)):
        atomic_json(partial/name,obj)
    summary={'passed':True,'requests':5,'arms':list(ARMS),'source':identity,'source_hashes':source_hashes,
        'paired_top2_minus_top1':paired,'rule':'same request-frequency ranking; limit 1 vs 2; same initial prefill metadata; selected batch protected',
        'limitations':['Previously inspected requests, overlapping prediction histories: exploratory only.',
          'All copies and predictions instant, no staging pressure, busy skips, waiting, GPU or model timing.',
          'Logical snapshots derive from independent prefill; not proof of identical full state/timing.',
          'Top1 matches observed count and event metadata; it is not full asynchronous cache reconstruction.',
          'False speculation, transfer contention and CPU staging may make real latency worse.'],
        'outputs_sha256':{name:sha_file(partial/name) for name in ('per_request.json','per_layer_token.json','prediction_events.json')}}
    atomic_json(partial/'summary.json',summary);commit_partial(ROOT,partial);return summary


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--lease-path',required=True)
    print('Completed guarded ideal replay:',run(p.parse_args().lease_path)['requests'],'requests')
