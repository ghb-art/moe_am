"""Select twelve layers from 45 native histories; idealized CPU replay only.

Selection sees no target-five trace or prediction. Replaying these five is an
exploratory comparison, not blind confirmation: they were inspected before,
and their frozen Local prediction histories overlap. No timing is measured.
"""
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from . import cache_layer_distance_exploration_v1 as sim
from .cache_order_diagnostic_v1 import compare_events
from .cache_replacement_launcher_v1 import input_manifest
from .cache_trace_analysis import read_events,read_trace,sha
from .common import atomic_json,read_json,sha_file
from .deepseek_layer_distance_timing_v3 import ROOT as TIMING_ROOT,STAGE as TIMING_STAGE,checked_trial
from .pinned_hot_trace_audit import MANIFEST,checked_sha,read_native_ids,select_training
from .prefill_cross_policy_diagnostic_v1 import check_prior,replay as traced_replay
from .prefill_oracle_lower_bound_v2 import validate_guard_root,commit_partial

ROOT=Path('/opt/moe/data/results/prefill_temporal_layer_selection_v1')
EXECUTION=Path('/opt/moe/data/execution/prefill_temporal_layer_selection_v1')
ARMS=('none','selected12','all25')


def native_scores(traces):
    """Equal-request average of adjacent-set intersection/6, layers 2..26."""
    if len(traces)!=45:raise ValueError('Expected 45 non-evaluation-group native histories')
    scores=defaultdict(list)
    for rid,steps in traces.items():
        if len(steps)<2:raise ValueError('Request lacks adjacent decode tokens: '+rid)
        for layer in range(2,27):
            values=[]
            for t in range(1,len(steps)):
                before,now=steps[t-1][layer-1],steps[t][layer-1]
                if len(before)!=6 or len(now)!=6 or len(set(before))!=6 or len(set(now))!=6:
                    raise ValueError('Native Top6 corrupted')
                values.append(len(set(before)&set(now))/6)
            scores[layer].append(sum(values)/len(values))
    result={layer:sum(values)/len(values) for layer,values in scores.items()}
    if set(result)!=set(range(2,27)) or any(len(v)!=45 for v in scores.values()):raise ValueError('Incomplete layers')
    return result


def pick_layers(scores):
    if set(scores)!=set(range(2,27)):raise ValueError('Expected layers 2..26')
    return sorted(scores,key=lambda l:(scores[l],l))[:12]


def replay_arm(item,events,snapshot,arm,selected):
    if arm not in ARMS or len(set(selected))!=12 or not set(selected)<=set(range(2,27)):
        raise ValueError('Invalid arm or layer selection')
    audit=[];rank=sim.rank_missing
    def masked_rank(predicted,resident,layer,frequency,limit):
        step,offset=divmod(len(audit),25)
        if layer!=offset+2 or limit!=1:raise ValueError('Unexpected E0 order')
        enabled=arm=='all25' or (arm=='selected12' and layer in selected)
        chosen=rank(predicted,resident,layer,frequency,limit) if enabled else ()
        audit.append({'step':step,'layer':layer,'enabled':enabled,
            'predicted_ids':sorted(k[1] for k in predicted) if enabled else None,
            'present_ids':sorted(k[1] for k in predicted if k in resident) if enabled else None,
            'chosen_ids':[k[1] for k in chosen]})
        return chosen
    with patch.object(sim,'rank_missing',side_effect=masked_rank):
        total,steps,layers=traced_replay(item,events,'segmented192_first1',snapshot=snapshot)
    if len(audit)!=item['steps']*25:raise ValueError('Incomplete E0 events')
    expected={'none':0,'selected12':item['steps']*12,'all25':item['steps']*25}[arm]
    if sum(a['enabled'] for a in audit)!=expected:raise ValueError('Selected trigger count differs')
    return total,layers,audit


def train_native(lease,manifest,source):
    train,excluded=select_training(manifest['traces'],manifest['timing_request_ids'])
    if len(train)!=45 or len(excluded)!=5:raise ValueError('Expected five excluded groups and 45 disjoint requests')
    result={}
    for record in train:
        rid=record['id'];entry=source['requests'][rid]
        if (record['trace_path']!=entry['trace_path'] or record['trace_sha256']!=entry['trace_sha256_expected']
                or record['metadata_sha256']!=entry['trace_metadata_sha256']
                or checked_sha(record['trace_path'],lease)!=record['trace_sha256']):
            raise ValueError('Native training trace identity differs: '+rid)
        result[rid]=read_native_ids(record['trace_path'],lease)
    return result,[x['id'] for x in train],[{'id':x['id'],'document_group':x['document_group']} for x in excluded]


def run(lease):
    from .history_v2_budget import v2_budget
    if not lease:raise ValueError('CPU guard lease required')
    validate_guard_root(ROOT);v2_budget(24<<20,limit_bytes=24<<30)
    metadata,snapshots,prior,identity=check_prior();source=input_manifest()
    man_sha=sha_file(MANIFEST);manifest=read_json(MANIFEST)
    cfg_path=TIMING_ROOT/'run_config.json';cfg=read_json(cfg_path)
    if sha_file(cfg_path)!=identity['timing_config_sha256'] or cfg.get('inputs',{}).get(str(MANIFEST))!=man_sha:
        raise ValueError('Training manifest not bound to frozen timing identity')
    if set(metadata['request_ids'])!=set(manifest['timing_request_ids']):raise ValueError('Evaluation IDs differ')
    training,train_ids,excluded=train_native(lease,manifest,source)
    scores=native_scores(training);selected=pick_layers(scores)
    reference={(r['request_id'],r['policy']):r for r in prior};rows=[];layers=[];audit=[]
    ts=read_json(TIMING_ROOT/TIMING_STAGE/'summary.json')
    real={(r['job']['request_id'],r['job']['policy']):r for r in ts['trials'] if r['job']['round']==0}
    for rid in metadata['request_ids']:
        entry=source['requests'][rid];n,fields=read_trace(Path(entry['trace_path']),entry['trace_sha256_expected'])
        event_path=Path(entry['event_path'])
        if sha(event_path)!=entry['event_sha256_expected']:raise ValueError('Predictions changed')
        item={'rid':rid,'steps':n,'fields':fields,'event_path':event_path};events=read_events(item)
        snap=snapshots[(rid,'segmented192_first1')]
        if (snap['source']['native_trace_sha256']!=entry['trace_sha256_expected']
                or snap['source']['native_metadata_sha256']!=entry['trace_metadata_sha256']
                or snap['source']['timing_config_sha256']!=identity['timing_config_sha256']
                or snap['first_generated_token_id']!=fields['input_token_ids'][0]):raise ValueError('Snapshot identity differs')
        ref=real[(rid,'segmented192_first1')];folder=(TIMING_ROOT/ref['receipt']).parent
        if sha_file(folder/'complete.json')!=ref['receipt_sha256']:raise ValueError('Trial receipt changed')
        actual=checked_trial(folder,cfg['identity'],ref['job'])
        if actual is None or actual['decode_forwards']!=n:raise ValueError('Trial invalid')
        for arm in ARMS:
            total,per_layer,decisions=replay_arm(item,events,snap,arm,selected)
            if arm=='all25':
                compare=compare_events(decisions,actual['prediction_events'])
                if (compare['different_residency_events'] or compare['different_selected_events']
                        or total['demand_misses']!=reference[(rid,'segmented192_first1')]['real_decode_demand_misses']
                        or total['prefetch_loads']!=reference[(rid,'segmented192_first1')]['real_decode_prefetch_loads']):
                    raise ValueError('Baseline does not match actual full event sequence')
            rows.append({'request_id':rid,'arm':arm,'decode_steps':n,
                'prediction_calls':sum(x['enabled'] for x in decisions),'demand_misses':total['demand_misses'],
                'prefetch_loads':total['prefetch_loads'],'total_loads':total['demand_misses']+total['prefetch_loads']})
            for (step,layer),c in sorted(per_layer.items()):layers.append({'request_id':rid,'arm':arm,'decode_step':step,
                'layer':layer,'demand_misses':c['demand_misses'],'prefetch_loads':c['prefetch_loads']})
            audit.extend({'request_id':rid,'arm':arm,**x} for x in decisions)
    if check_prior()[3]!=identity or input_manifest()!=source or sha_file(MANIFEST)!=man_sha:raise ValueError('Identity changed')
    partial=ROOT.with_name(ROOT.name+'.partial');partial.mkdir(parents=True)
    for name,value in (('per_request.json',rows),('per_layer_token.json',layers),('events.json',audit),
                       ('training_layer_scores.json',{'scores':scores,'selected':selected,'training_ids':train_ids,'excluded':excluded})):
        atomic_json(partial/name,value)
    means={arm:{k:sum(x[k] for x in rows if x['arm']==arm)/5 for k in
                ('prediction_calls','demand_misses','prefetch_loads','total_loads')} for arm in ARMS}
    summary={'passed':True,'source':identity,'training_manifest_sha256':man_sha,'selected_layers':selected,
        'training_request_count':45,'evaluation_request_count':5,'means':means,
        'rule':'lowest request-equal mean adjacent native Top6 overlap, fixed twelve layers, ties physical ID',
        'limitations':['only previously examined five evaluation requests; not blind confirmation',
            'saved Local prediction histories overlap across evaluation requests',
            'prefill excluded, transfers and prediction idealized instantaneously; no timing measured',
            'prediction calls counted by trigger; actual computation cost requires real forward'],
        'outputs_sha256':{name:sha_file(partial/name) for name in
            ('per_request.json','per_layer_token.json','events.json','training_layer_scores.json')}}
    atomic_json(partial/'summary.json',summary);commit_partial(ROOT,partial);return summary


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--lease-path',required=True)
    print('Completed selected-layer audit:',run(p.parse_args().lease_path)['selected_layers'])
