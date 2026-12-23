"""Exploratory causal soft-layer-quota eviction using real prefill snapshots.

No inference: saved first-stage predictions and past completed-token counts
drive at-most-one prefetch; the next real batch is exposed only at demand.
Prefill is fixed to the same 320-slot segmented snapshot in all arms. Copies
are idealized instantaneously; this does not measure latency or 13-GiB fit.
"""
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from . import cache_layer_distance_exploration_v1 as sim
from .cache_replacement_launcher_v1 import input_manifest
from .cache_trace_analysis import read_events,read_trace,sha
from .common import atomic_json,read_json,sha_file
from .prefill_cross_policy_diagnostic_v1 import check_prior,replay as traced_replay
from .prefill_oracle_lower_bound_v2 import validate_guard_root,commit_partial

ROOT=Path('/opt/moe/data/results/prefill_layer_quota_exploration_v1')
EXECUTION=Path('/opt/moe/data/execution/prefill_layer_quota_exploration_v1')
ORACLE=Path('/opt/moe/data/results/prefill_oracle_lower_bound_v2')
ORACLE_RECEIPT=Path('/opt/moe/data/execution/prefill_oracle_lower_bound_v2/complete.json')
ARMS=('segmented_baseline','quota8','quota12')


class QuotaSegmented(sim.SegmentedLRU):
    """Try to protect under-quota layers during eviction, never override pins.

    Eligible means the resident's layer currently has strictly more than the
    fixed quota. In region order probation then protected, choose the oldest
    unpinned eligible resident. If none exists, use ordinary SLRU eviction.
    Promotions/demotions retain ordinary SLRU behavior; quota is not a hard
    partition or guarantee. Counts are derived from current residents only.
    """
    quota=None

    def _admit(self,key,pinned):
        if key in self.resident():raise ValueError('Expected absent expert')
        if type(self.quota) is not int or self.quota<1:raise ValueError('Invalid quota')
        evicted=[]
        if len(self.resident())>=self.capacity:
            counts=Counter(k[0] for k in self.resident());victim=None;region=None
            for which in (self.probation,self.protected):
                victim=next((k for k in which if k not in pinned and counts[k[0]]>self.quota),None)
                if victim is not None:region=which;break
            if victim is None:
                for which in (self.probation,self.protected):
                    victim=self._oldest_unpinned(which,pinned)
                    if victim is not None:region=which;break
            if victim is None:raise RuntimeError('All experts pinned')
            del region[victim];evicted.append(victim)
        self.probation[key]=None
        return evicted


class Quota8(QuotaSegmented):quota=8
class Quota12(QuotaSegmented):quota=12
CLASSES={'segmented_baseline':sim.SegmentedLRU,'quota8':Quota8,'quota12':Quota12}


def replay_arm(item,events,snapshot,arm):
    if arm not in CLASSES:raise ValueError('Unknown frozen arm')
    choices=[];original=sim.rank_missing
    def rank(predicted,resident,layer,frequency,limit):
        event_index=len(choices);step,offset=divmod(event_index,25)
        if layer!=offset+2 or limit!=1:raise ValueError('Prediction event order changed')
        chosen=original(predicted,resident,layer,frequency,limit)
        choices.append({'decode_step':step,'target_layer':layer,
            'predicted_ids':sorted(k[1] for k in predicted),
            'prior_completed_token_counts':{str(k[1]):frequency[k[1]] for k in sorted(predicted)},
            'resident_predicted_ids':sorted(k[1] for k in predicted if k in resident),
            'chosen_nonresident_ids':[k[1] for k in chosen]})
        return chosen
    with patch.object(sim,'SegmentedLRU',CLASSES[arm]),patch.object(sim,'rank_missing',side_effect=rank):
        total,steps,layers=traced_replay(item,events,'segmented192_first1',snapshot=snapshot)
    if len(choices)!=item['steps']*25:raise ValueError('Prediction event coverage differs')
    return total,steps,layers,choices


def oracle_identity(prior):
    if ORACLE_RECEIPT.is_symlink() or not ORACLE_RECEIPT.is_file():raise ValueError('Oracle receipt missing')
    receipt=read_json(ORACLE_RECEIPT);summary=ORACLE/'summary.json'
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('prior_sha256')!=prior or receipt.get('summary_sha256')!=sha_file(summary)):
        raise ValueError('Oracle identity differs')
    result=read_json(summary);outputs=receipt.get('outputs_sha256')
    if (result.get('passed') is not True or result.get('source')!=prior or result.get('capacity')!=320
            or result.get('outputs_sha256')!=outputs or set(outputs or {})!={'per_request.json','per_layer.json','per_token.json'}):
        raise ValueError('Oracle summary differs')
    for name,expected in outputs.items():
        path=ORACLE/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=expected:raise ValueError('Oracle output SHA differs')
    return {'oracle_receipt_sha256':sha_file(ORACLE_RECEIPT),'oracle_summary_sha256':sha_file(summary),
            'oracle_request_sha256':outputs['per_request.json']}


def run():
    from .history_v2_budget import v2_budget
    validate_guard_root(ROOT);v2_budget(16<<20,limit_bytes=24<<30)
    metadata,snapshots,prior,identity=check_prior();manifest=input_manifest();oracle=oracle_identity(identity)
    old={(x['request_id'],x['policy']):x for x in prior}
    bounds={x['request_id']:x for x in read_json(ORACLE/'per_request.json')}
    if set(bounds)!=set(metadata['request_ids']):raise ValueError('Oracle requests differ')
    rows=[];details=[];predictions=[]
    for rid in metadata['request_ids']:
        entry=manifest['requests'][rid];n,fields=read_trace(Path(entry['trace_path']),entry['trace_sha256_expected'])
        path=Path(entry['event_path'])
        if sha(path)!=entry['event_sha256_expected']:raise ValueError('Prediction event SHA differs')
        item={'rid':rid,'steps':n,'fields':fields,'event_path':path};events=read_events(item)
        snap=snapshots[(rid,'segmented192_first1')]
        if (snap['source']['native_trace_sha256']!=entry['trace_sha256_expected']
                or snap['source']['native_metadata_sha256']!=entry['trace_metadata_sha256']
                or snap['source']['timing_config_sha256']!=identity['timing_config_sha256']
                or snap['first_generated_token_id']!=fields['input_token_ids'][0]):raise ValueError('Snapshot identity differs')
        for arm in ARMS:
            total,steps,layers,choice=replay_arm(item,events,snap,arm)
            misses,prefetch=total['demand_misses'],total['prefetch_loads'];loads=misses+prefetch
            reference=old[(rid,'segmented192_first1')]
            if arm=='segmented_baseline' and (misses!=reference['real_decode_demand_misses']
                    or prefetch!=reference['real_decode_prefetch_loads']):raise ValueError('Baseline real count differs')
            lower=bounds[rid]['oracle_demand_loads']
            if loads<lower:raise ValueError('Causal count below offline optimal lower bound')
            rows.append({'request_id':rid,'arm':arm,'decode_steps':n,'demand_misses':misses,
                         'prefetch_loads':prefetch,'total_loads':loads,'oracle_lower_bound':lower})
            for (step,layer),m in sorted(layers.items()):
                details.append({'request_id':rid,'arm':arm,'decode_step':step,'layer':layer,
                    'demand_hits':m['demand_hits'],'demand_misses':m['demand_misses'],
                    'prefetch_loads':m['prefetch_loads']})
            predictions.extend({'request_id':rid,'arm':arm,**p} for p in choice)
    if len(rows)!=15 or check_prior()[3]!=identity or oracle_identity(identity)!=oracle or input_manifest()!=manifest:
        raise ValueError('Identity or request coverage changed')
    partial=ROOT.with_name(ROOT.name+'.partial');partial.mkdir(parents=True)
    for name,obj in (('per_request.json',rows),('per_layer_token.json',details),('prediction_events.json',predictions)):
        atomic_json(partial/name,obj)
    means={arm:{key:sum(r[key] for r in rows if r['arm']==arm)/5 for key in
        ('demand_misses','prefetch_loads','total_loads','oracle_lower_bound')} for arm in ARMS}
    by={(r['request_id'],r['arm']):r for r in rows};diffs=[]
    for arm in ARMS[1:]:
        for metric in ('demand_misses','prefetch_loads','total_loads'):
            vals={rid:by[(rid,arm)][metric]-by[(rid,ARMS[0])][metric] for rid in metadata['request_ids']}
            diffs.append({'arm':arm,'minus':ARMS[0],'metric':metric,'per_request':vals,'mean':sum(vals.values())/5})
    summary={'passed':True,'requests':5,'arms':list(ARMS),'source':identity,'oracle':oracle,'means':means,'paired_differences':diffs,
        'scope':'saved first1 predictions and native decode only; identical segmented prefill, 320 slots, instantaneous transfers',
        'limitations':['five previously inspected requests, exploratory only; not independent confirmation',
            'quota is soft, not a reservation; eviction protects full current native batch or chosen predicted batch',
            'oracle knows all future real demand and is only a non-causal theoretical lower bound',
            'no prediction latency, real copy, allocator costs, prefill work or throughput measured'],
        'outputs_sha256':{name:sha_file(partial/name) for name in ('per_request.json','per_layer_token.json','prediction_events.json')}}
    atomic_json(partial/'summary.json',summary);commit_partial(ROOT,partial);return summary


if __name__=='__main__':print('Completed',run()['requests'],'requests')
