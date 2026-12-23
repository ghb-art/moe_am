"""CPU-only metadata restoration and hypothetical sorted-order decode replay.

No model forward is performed. Only fully observed-ready prefill snapshots are
eligible; later CUDA fences, copy durations and scheduling are not simulated.
"""
import json
from pathlib import Path

from .cache_replacement_launcher_v1 import input_manifest
from .cache_trace_analysis import read_trace,read_events,sha
from .cache_order_diagnostic_v1 import compare_events,replay as replay_cold
from .common import atomic_json,read_json,sha_file
from .deepseek_layer_distance_timing_v3 import ROOT as TIMING_ROOT,STAGE as TIMING_STAGE,checked_trial
from .local_single_pipeline import check_stage,check_worker_receipt,verify
from .prefill_cache_snapshot_capture_v1 import ROOT,STAGE,POLICIES
from .prefill_cache_snapshot_v1 import SIM_POLICY,replay_from_snapshot,validate_metadata

OUTPUT=ROOT/'prefill_initialized_replay'


def load_capture():
    receipt_path=ROOT/'receipts'/(STAGE+'.json');summary_path=ROOT/STAGE/'summary.json'
    if any(path.is_symlink() or not path.is_file() for path in (receipt_path,summary_path)):
        raise ValueError('Capture receipt missing or symbolic')
    receipt=read_json(receipt_path);summary=read_json(summary_path)
    if (receipt.get('passed') is not True or summary.get('passed') is not True
            or receipt.get('summary_sha256')!=sha_file(summary_path)
            or receipt.get('items')!=summary.get('items') or len(receipt.get('items',[]))!=15
            or summary.get('policies')!=list(POLICIES) or len(set(summary.get('request_ids',[])))!=5
            or receipt.get('source_timing_identity')!=summary.get('source_timing_identity')):
        raise ValueError('Incomplete capture or receipt mismatch')
    snapshots={}
    for item in receipt['items']:
        path=ROOT/item['receipt']
        if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to((ROOT/STAGE/'requests').resolve())
                or sha_file(path)!=item.get('receipt_sha256')):
            raise ValueError('Snapshot arm receipt differs')
        arm=read_json(path);snap_path=path.parent/'snapshot.json';resource=path.parent/'resource_release.json'
        if (arm.get('passed') is not True or (arm.get('request_id'),arm.get('policy'))!=(item.get('request_id'),item.get('policy'))
                or any(p.is_symlink() or not p.is_file() for p in (snap_path,resource))
                or arm.get('snapshot_sha256')!=sha_file(snap_path) or arm.get('resource_sha256')!=sha_file(resource)):
            raise ValueError('Snapshot arm contents differ')
        snap=read_json(snap_path);validate_metadata(snap);release=read_json(resource)
        key=(snap['request_id'],snap['policy'])
        if (key in snapshots or key!=(item['request_id'],item['policy']) or release.get('policy')!=key[1]
                or release.get('live_slot_tensors')!=0 or release.get('live_cache_owners')!=0
                or type(release.get('allocated_before_bytes')) is not int or type(release.get('allocated_after_bytes')) is not int
                or not 0<=release['allocated_after_bytes']<=release['allocated_before_bytes']):
            raise ValueError('Snapshot identity or release evidence differs')
        snapshots[key]=snap
    if set(snapshots)!={(rid,p) for rid in summary['request_ids'] for p in POLICIES}:
        raise ValueError('Snapshot arms incomplete')
    return summary,snapshots


def run():
    from .history_v2_budget import v2_budget
    if OUTPUT.exists() or OUTPUT.with_name(OUTPUT.name+'.partial').exists():raise FileExistsError('Preserve previous replay')
    v2_budget(16<<20,limit_bytes=24<<30)
    summary,snapshots=load_capture();record=read_json(TIMING_ROOT/'run_config.json');verify(record,TIMING_ROOT)
    if (summary['source_timing_identity']!=record['identity'] or
            not check_stage(TIMING_ROOT,TIMING_STAGE,record['identity'])):
        raise ValueError('Timing identity/stage differs')
    check_worker_receipt(TIMING_ROOT,TIMING_STAGE,record['identity'])
    timing=read_json(TIMING_ROOT/TIMING_STAGE/'summary.json');manifest=input_manifest()
    real={(x['job']['request_id'],x['job']['policy']):x for x in timing['trials'] if x['job']['round']==0}
    rows=[]
    for rid in summary['request_ids']:
        entry=manifest['requests'][rid];steps,fields=read_trace(Path(entry['trace_path']),entry['trace_sha256_expected'])
        event_path=Path(entry['event_path'])
        if sha(event_path)!=entry['event_sha256_expected']:raise ValueError('Prediction input SHA differs')
        item={'rid':rid,'steps':steps,'fields':fields,'event_path':event_path};events=read_events(item)
        for policy in POLICIES:
            snap=snapshots[(rid,policy)];ref=real[(rid,policy)];folder=(TIMING_ROOT/ref['receipt']).parent
            if sha_file(folder/'complete.json')!=ref['receipt_sha256']:raise ValueError('Real trial receipt differs')
            trial=checked_trial(folder,record['identity'],ref['job'])
            if trial is None or trial['decode_forwards']!=steps:raise ValueError('Real trial coverage differs')
            if (snap['source']['native_trace_sha256']!=entry['trace_sha256_expected']
                    or snap['source']['native_metadata_sha256']!=entry['trace_metadata_sha256']
                    or snap['source']['timing_config_sha256']!=sha_file(TIMING_ROOT/'run_config.json')
                    or snap['first_generated_token_id']!=fields['input_token_ids'][0]):
                raise ValueError('Snapshot, input token or frozen trace identity differs')
            unready=sum(not event['ready'] for event in snap['events'])
            row={'request_id':rid,'policy':policy,'snapshot_unready_event_count':unready}
            if unready:
                row.update(status='unavailable_unready_snapshot',reason='Cannot replace unready events with ready events silently')
            else:
                total,selection=replay_from_snapshot(snap,item,events,ordering='sorted_all')
                cold,_=replay_cold(item,events,SIM_POLICY[policy],'sorted_all')
                match=compare_events(selection,trial['prediction_events'])
                row.update(status='ideal_ready_replay',demand_misses=total['demand_misses'],
                    prefetch_loads=total['prefetch_loads'],total_h2d_loads=total['demand_misses']+total['prefetch_loads'],
                    cold_demand_misses=cold['demand_misses'],cold_prefetch_loads=cold['prefetch_loads'],
                    cold_total_h2d_loads=cold['demand_misses']+cold['prefetch_loads'],
                    real_decode_demand_misses=trial['decode_expert_demand']['demand_misses'],
                    real_decode_prefetch_loads=trial['decode_expert_demand']['prefetch_started'],**match)
            rows.append(row)
    if len(rows)!=15:raise RuntimeError('Replay coverage incomplete')
    partial=OUTPUT.with_name(OUTPUT.name+'.partial');partial.mkdir(parents=True)
    atomic_json(partial/'request_metrics.json',rows)
    result={'passed':True,'requests':5,'policy_rows':15,
        'ready_rows':sum(x['status']=='ideal_ready_replay' for x in rows),
        'unready_rows':sum(x['status']=='unavailable_unready_snapshot' for x in rows),
        'capture_receipt_sha256':sha_file(ROOT/'receipts'/(STAGE+'.json')),
        'timing_config_sha256':sha_file(TIMING_ROOT/'run_config.json'),
        'scope':'restored prefill logical cache with sorted native demand and instantaneous completed copies; not actual GPU timing',
        'limitations':['snapshot event queries are non-atomic','future transfer and fence timing is not replayed',
            'five non-blind requests; this is diagnostic, not proof of a performance effect'],
        'outputs_sha256':{'request_metrics.json':sha_file(partial/'request_metrics.json')}}
    atomic_json(partial/'summary.json',result);partial.rename(OUTPUT);return result


if __name__=='__main__':
    result=run();print(json.dumps({'passed':result['passed'],'ready_rows':result['ready_rows']}))
