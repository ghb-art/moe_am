"""Causal 16-token demand-frequency victim candidates; CPU saved-trace replay.

Three arms use the same real segmented prefill, 320 slots and frozen first1
prediction events. Only probation victim choice changes. Copy/prediction are
instantaneous; no actual GPU latency, throughput, or blind confirmation.
"""
from collections import Counter,deque
from pathlib import Path
from unittest.mock import patch

from . import cache_layer_distance_exploration_v1 as sim
from .cache_order_diagnostic_v1 import compare_events
from .cache_replacement_launcher_v1 import input_manifest
from .cache_temporal_feature_diagnostic_v1 import per_document_frequency,training_prior
from .cache_trace_analysis import read_events,read_trace,sha
from .common import atomic_json,check_lease,read_json,sha_file
from .deepseek_layer_distance_timing_v3 import ROOT as TIMING_ROOT,STAGE as TIMING_STAGE,checked_trial
from .pinned_hot_trace_audit import MANIFEST,checked_sha,read_native_ids,select_training
from .prefill_cross_policy_diagnostic_v1 import check_prior,replay as traced_replay
from .prefill_layer_quota_exploration_v1 import oracle_identity
from .prefill_oracle_lower_bound_v2 import validate_guard_root,commit_partial
from .local_single_pipeline import verify,check_stage,check_worker_receipt

ROOT=Path('/opt/moe/data/results/cache_past16_eviction_replay_v1')
EXECUTION=Path('/opt/moe/data/execution/cache_past16_eviction_replay_v1')
FEATURE_ROOT=Path('/opt/moe/data/results/cache_temporal_feature_diagnostic_v1')
FEATURE_RECEIPT=Path('/opt/moe/data/execution/cache_temporal_feature_diagnostic_v1/complete.json')
ARMS=('segmented_baseline','past16_lru','past16_prior_lru')
EXPECTED_RULES=[
    'Within the existing probation region evict the unpinned resident with minimum prior-16-token demand count; ties use existing SLRU age. If no probation candidate, use existing protected-region fallback.',
    'Same candidate but break equal prior-16-token counts by lower fixed 45-document same-layer prior, then existing SLRU age.']


class Past16Segmented(sim.SegmentedLRU):
    """Only probation victim differs; 16-token history is committed at layer26."""
    prior=None
    def __init__(self,capacity,protected_limit):
        super().__init__(capacity,protected_limit)
        self.history=deque();self.counts=Counter();self.pending=[];self.expected_layer=1
        self.max_window=0;self.max_count_entries=0;self.completed_tokens=0

    def _admit(self,key,pinned):
        if key in self.resident():raise ValueError('Expected absent expert')
        evicted=[]
        if len(self.resident())>=self.capacity:
            available=[candidate for candidate in self.probation if candidate not in pinned]
            if available:
                def score(candidate):
                    freq=self.counts[candidate]
                    if self.prior is None:return (freq,)
                    return (freq,self.prior[candidate[0]-1][candidate[1]])
                # min() preserves probation's original LRU order on equal keys.
                victim=min(available,key=score);region=self.probation
            else:
                victim=self._oldest_unpinned(self.protected,pinned);region=self.protected
            if victim is None:raise RuntimeError('All residents pinned')
            del region[victim];evicted.append(victim)
        self.probation[key]=None
        return evicted

    def demand(self,keys):
        if not keys or any(k[0]!=self.expected_layer for k in keys):
            raise ValueError('Expected consecutive real physical-layer demands')
        result=super().demand(keys);self.pending.extend(keys)
        if self.expected_layer==26:
            # No intervening decisions exist between the last real layer and
            # token completion in this idealized single-token replay.
            if len(self.pending)!=26*6:raise ValueError('Incomplete native token')
            if len(self.history)==16:
                for key in self.history.popleft():
                    self.counts[key]-=1
                    if not self.counts[key]:del self.counts[key]
            complete=tuple(self.pending);self.history.append(complete);self.counts.update(complete)
            self.completed_tokens+=1;self.pending=[];self.expected_layer=1
            self.max_window=max(self.max_window,len(self.history))
            self.max_count_entries=max(self.max_count_entries,len(self.counts))
        else:self.expected_layer+=1
        return result


def feature_identity(prior):
    receipt=read_json(FEATURE_RECEIPT);summary=FEATURE_ROOT/'summary.json';report=read_json(summary)
    if (FEATURE_RECEIPT.is_symlink() or summary.is_symlink() or receipt.get('passed') is not True
            or receipt.get('gpu_requested') is not False or receipt.get('summary_sha256')!=sha_file(summary)
            or report.get('passed') is not True or report.get('source')!=prior
            or report.get('training_requests')!=45 or report.get('exploratory_requests')!=5
            or report.get('predeclared_candidate_rules')!=EXPECTED_RULES):
        raise ValueError('Feature diagnostic identity or candidate declarations differ')
    return {'feature_receipt_sha256':sha_file(FEATURE_RECEIPT),'feature_summary_sha256':sha_file(summary),
            'feature_source_sha256':receipt['source_sha256'][str(Path(__file__).with_name('cache_temporal_feature_diagnostic_v1.py'))]}


def replay_arm(item,events,snapshot,arm,prior):
    if arm not in ARMS:raise ValueError('Unknown fixed arm')
    original=sim.SegmentedLRU;rank=sim.rank_missing;holder=[];decisions=[]
    class Candidate(Past16Segmented):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);holder.append(self)
            self.prior=prior if arm=='past16_prior_lru' else None
    cls=original if arm=='segmented_baseline' else Candidate
    def record(predicted,resident,layer,frequency,limit):
        step,offset=divmod(len(decisions),25)
        if layer!=offset+2 or limit!=1:raise ValueError('Unexpected first1 coordinate')
        chosen=rank(predicted,resident,layer,frequency,limit)
        decisions.append({'step':step,'layer':layer,'predicted_ids':sorted(k[1] for k in predicted),
            'present_ids':sorted(k[1] for k in predicted if k in resident),'chosen_ids':[k[1] for k in chosen]})
        return chosen
    with patch.object(sim,'SegmentedLRU',cls),patch.object(sim,'rank_missing',side_effect=record):
        total,steps,layers=traced_replay(item,events,'segmented192_first1',snapshot=snapshot)
    if len(decisions)!=item['steps']*25:raise ValueError('First1 event coverage differs')
    state={'max_history_tokens':0,'max_nonzero_count_entries':0,'prior_entries':0,'completed_tokens':item['steps']}
    if holder:
        if len(holder)!=1 or holder[0].completed_tokens!=item['steps'] or holder[0].pending:
            raise ValueError('History publication coverage differs')
        state={'max_history_tokens':holder[0].max_window,'max_nonzero_count_entries':holder[0].max_count_entries,
            'prior_entries':26*64 if arm=='past16_prior_lru' else 0,'completed_tokens':holder[0].completed_tokens}
    return total,layers,decisions,state


def run(lease):
    from .history_v2_budget import v2_budget
    if not lease:raise ValueError('CPU guard lease required')
    check_lease(lease);validate_guard_root(ROOT);v2_budget(32<<20,limit_bytes=24<<30)
    metadata,snapshots,old,identity=check_prior();source=input_manifest();oracle=oracle_identity(identity);feature=feature_identity(identity)
    manifest_sha=sha_file(MANIFEST);manifest=read_json(MANIFEST)
    frozen_path=TIMING_ROOT/'run_config.json';frozen=read_json(frozen_path)
    if (sha_file(frozen_path)!=identity['timing_config_sha256'] or frozen.get('inputs',{}).get(str(MANIFEST))!=manifest_sha
            or read_json(FEATURE_ROOT/'summary.json').get('manifest_sha256')!=manifest_sha):
        raise ValueError('Training manifest is not bound to frozen timing/feature sources')
    verify(frozen,TIMING_ROOT)
    if not check_stage(TIMING_ROOT,TIMING_STAGE,frozen['identity']):raise ValueError('Original formal stage missing')
    check_worker_receipt(TIMING_ROOT,TIMING_STAGE,frozen['identity'])
    train,excluded=select_training(manifest['traces'],manifest['timing_request_ids'])
    if len(train)!=45 or len(excluded)!=5 or set(metadata['request_ids'])!=set(manifest['timing_request_ids']):
        raise ValueError('45/5 source groups differ')
    training={};groups={r['id']:r['document_group'] for r in manifest['traces']}
    for r in train:
        rid=r['id'];entry=source['requests'][rid]
        if (r['trace_path']!=entry['trace_path'] or r['trace_sha256']!=entry['trace_sha256_expected']
                or r['metadata_sha256']!=entry['trace_metadata_sha256']
                or checked_sha(r['trace_path'],lease)!=r['trace_sha256']):raise ValueError('Training trace identity differs')
        training[rid]=read_native_ids(r['trace_path'],lease)
    prior=training_prior(per_document_frequency(training),groups,list(training))
    summary=read_json(TIMING_ROOT/TIMING_STAGE/'summary.json')
    real={(x['job']['request_id'],x['job']['policy']):x for x in summary['trials'] if x['job']['round']==0}
    reference={(r['request_id'],r['policy']):r for r in old}
    bounds={x['request_id']:x['oracle_demand_loads'] for x in read_json('/opt/moe/data/results/prefill_oracle_lower_bound_v2/per_request.json')}
    rows=[];details=[];all_decisions=[];states=[]
    for rid in metadata['request_ids']:
        check_lease(lease);entry=source['requests'][rid];n,fields=read_trace(Path(entry['trace_path']),entry['trace_sha256_expected'])
        event_path=Path(entry['event_path'])
        if sha(event_path)!=entry['event_sha256_expected']:raise ValueError('Prediction SHA differs')
        item={'rid':rid,'steps':n,'fields':fields,'event_path':event_path};events=read_events(item)
        snap=snapshots[(rid,'segmented192_first1')]
        if (snap['source']['native_trace_sha256']!=entry['trace_sha256_expected']
                or snap['source']['native_metadata_sha256']!=entry['trace_metadata_sha256']
                or snap['source']['timing_config_sha256']!=identity['timing_config_sha256']
                or snap['first_generated_token_id']!=fields['input_token_ids'][0]):raise ValueError('Snapshot identity differs')
        ref=real[(rid,'segmented192_first1')];folder=(TIMING_ROOT/ref['receipt']).parent
        if sha_file(folder/'complete.json')!=ref['receipt_sha256']:raise ValueError('Real trial receipt differs')
        actual=checked_trial(folder,frozen['identity'],ref['job'])
        if actual is None or actual['decode_forwards']!=n:raise ValueError('Real trial incomplete')
        for arm in ARMS:
            total,layers,decisions,state=replay_arm(item,events,snap,arm,prior)
            misses,prefetch=total['demand_misses'],total['prefetch_loads'];loads=misses+prefetch
            if arm=='segmented_baseline':
                comparison=compare_events(decisions,actual['prediction_events']);oldrow=reference[(rid,'segmented192_first1')]
                if (comparison['different_residency_events'] or comparison['different_selected_events']
                        or misses!=oldrow['real_decode_demand_misses'] or prefetch!=oldrow['real_decode_prefetch_loads']):
                    raise ValueError('Segmented baseline event/copy trace differs')
            if loads<bounds[rid]:raise ValueError('Causal result below offline oracle bound')
            rows.append({'request_id':rid,'arm':arm,'demand_misses':misses,'prefetch_loads':prefetch,
                         'total_loads':loads,'oracle_lower_bound':bounds[rid]})
            details.extend({'request_id':rid,'arm':arm,'decode_step':step,'layer':layer,
                'demand_hits':m['demand_hits'],'demand_misses':m['demand_misses'],'prefetch_loads':m['prefetch_loads']}
                for (step,layer),m in sorted(layers.items()))
            all_decisions.extend({'request_id':rid,'arm':arm,**x} for x in decisions)
            states.append({'request_id':rid,'arm':arm,**state})
    if (len(rows)!=15 or check_prior()[3]!=identity or input_manifest()!=source or sha_file(MANIFEST)!=manifest_sha
            or oracle_identity(identity)!=oracle or feature_identity(identity)!=feature):raise ValueError('Inputs changed')
    partial=ROOT.with_name(ROOT.name+'.partial');partial.mkdir(parents=True)
    for name,obj in (('per_request.json',rows),('per_layer_token.json',details),('prediction_events.json',all_decisions),('extra_state.json',states)):
        atomic_json(partial/name,obj)
    means={arm:{key:sum(r[key] for r in rows if r['arm']==arm)/5 for key in
        ('demand_misses','prefetch_loads','total_loads','oracle_lower_bound')} for arm in ARMS}
    by={(r['request_id'],r['arm']):r for r in rows};contrasts=[]
    for arm in ARMS[1:]:
        for metric in ('demand_misses','prefetch_loads','total_loads'):
            diff={rid:by[(rid,arm)][metric]-by[(rid,ARMS[0])][metric] for rid in metadata['request_ids']}
            contrasts.append({'arm':arm,'minus':ARMS[0],'metric':metric,'per_request':diff,'mean':sum(diff.values())/5})
    report={'passed':True,'requests':5,'arms':list(ARMS),'source':identity,'feature':feature,'oracle':oracle,
        'manifest_sha256':manifest_sha,'means':means,'paired_differences':contrasts,
        'extra_state_scope':'counts/window/prior entries are logical CPU state only; no measured byte or GPU cost',
        'limitations':['five requests examined before, exploratory rather than independent confirmation',
            'prefill cost excluded, prediction and transfer instantaneous; no actual latency or speed benefit',
            'first1 online ranking uses completed prior tokens; previous 16-token eviction counts update only after full token',
            'same-batch Top6 protected only after native Gate; E0 may protect only forecast admission',
            'oracle knows future and is only a theoretical load lower bound'],
        'outputs_sha256':{name:sha_file(partial/name) for name in
            ('per_request.json','per_layer_token.json','prediction_events.json','extra_state.json')}}
    atomic_json(partial/'summary.json',report);commit_partial(ROOT,partial);return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--lease-path',required=True)
    print('Completed causal victim replay:',run(p.parse_args().lease_path)['requests'],'requests')
