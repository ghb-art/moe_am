"""Fixed phase-aware bounded-wait victim heuristic; CPU trace simulation only."""
from pathlib import Path
import time
from unittest.mock import patch

from . import cache_layer_distance_exploration_v1 as sim
from .cache_order_diagnostic_v1 import compare_events
from .cache_past16_eviction_replay_v1 import Past16Segmented,feature_identity
from .cache_replacement_launcher_v1 import input_manifest
from .cache_temporal_feature_diagnostic_v1 import per_document_frequency,training_prior
from .cache_trace_analysis import read_events,read_trace,sha
from .common import atomic_json,check_lease,read_json,sha_file
from .deepseek_layer_distance_timing_v3 import ROOT as TIMING_ROOT,STAGE as TIMING_STAGE,checked_trial
from .local_single_pipeline import verify,check_stage,check_worker_receipt
from .pinned_hot_trace_audit import MANIFEST,checked_sha,read_native_ids,select_training
from .prefill_cross_policy_diagnostic_v1 import check_prior,replay as traced_replay
from .prefill_layer_quota_exploration_v1 import oracle_identity
from .prefill_oracle_lower_bound_v2 import validate_guard_root,commit_partial

ROOT=Path('/opt/moe/data/results/cache_truncated_layer_eviction_v1')
EXECUTION=Path('/opt/moe/data/execution/cache_truncated_layer_eviction_v1')
SPEC=Path(__file__).with_suffix('.spec.json')
PAST_ROOT=Path('/opt/moe/data/results/cache_past16_eviction_replay_v1')
PAST_RECEIPT=Path('/opt/moe/data/execution/cache_past16_eviction_replay_v1/complete.json')
ARMS=('segmented_baseline','bounded_wait')
BASE=sim.SegmentedLRU
EXPECTED_SPEC={'version':1,'capacity':320,'history_window_tokens':16,'minimum_completed_tokens':16,
    'oldest_probation_limit':16,'training_documents':45,'prior_pseudodocuments':5,
    'base_demand_probability':.09375,'prior_strength':16,'horizon_cycles':2,'change_margin_layers':13,
    'layer_count':26,'prefetch':'frozen_localfirst_25_layers_first1',
    'pin_rule':'E0 predicted admissions only; after native Gate full Top6'}


def checked_spec():
    if SPEC.is_symlink() or not SPEC.is_file() or read_json(SPEC)!=EXPECTED_SPEC:raise ValueError('Predeclared candidate differs')
    return sha_file(SPEC)


def wait_score(layer,cursor,count,p0):
    if (type(layer) is not int or not 1<=layer<=26 or type(cursor) is not int or not 1<=cursor<=26
            or type(count) is not int or not 0<=count<=16 or type(p0) not in (int,float) or not 0<p0<1):
        raise ValueError('Invalid causal waiting-score inputs')
    p=(count+16*p0)/32
    return ((layer-cursor)%26)+26*((1-p)+(1-p)**2)


class TimedSegmented(BASE):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.admit_calls=0;self.admit_ns=0
    def _admit(self,key,pinned):
        start=time.perf_counter_ns()
        try:return super()._admit(key,pinned)
        finally:self.admit_calls+=1;self.admit_ns+=time.perf_counter_ns()-start


class BoundedWait(Past16Segmented):
    prior0=None
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.cursor=None;self.phase_name=None
        self.admit_calls=0;self.admit_ns=0;self.changed_victims=0;self.full_evictions=0;self.scored_candidates=0
    def pre_gate(self,layer):
        if type(layer) is not int or layer!=self.expected_layer or not 1<=layer<=25:
            raise ValueError('E0 must occur before the current physical layer Gate')
        self.cursor=layer;self.phase_name='e0'
    def demand(self,keys):
        if not keys or any(k[0]!=self.expected_layer for k in keys):raise ValueError('Invalid native Gate layer')
        layer=self.expected_layer;self.cursor=layer%26+1;self.phase_name='after_gate'
        return super().demand(keys)
    def _admit(self,key,pinned):
        start=time.perf_counter_ns()
        try:
            if key in self.resident():raise ValueError('Expected absent expert')
            if len(self.resident())<self.capacity:return BASE._admit(self,key,pinned)
            self.full_evictions+=1
            if self.cursor is None or self.phase_name not in ('e0','after_gate'):
                raise ValueError('Eviction lacks a causal phase')
            candidates=[x for x in self.probation if x not in pinned][:16]
            if not candidates or self.completed_tokens<16:
                return BASE._admit(self,key,pinned)
            if self.prior0 is None:raise ValueError('Fixed training prior missing')
            scores=[wait_score(x[0],self.cursor,self.counts[x],self.prior0[x[0]-1][x[1]]) for x in candidates]
            self.scored_candidates+=len(candidates);best=max(range(len(scores)),key=lambda i:scores[i]);victim=candidates[0]
            if scores[best]-scores[0]>=13:
                victim=candidates[best]
                if best:self.changed_victims+=1
            del self.probation[victim];self.probation[key]=None
            return [victim]
        finally:self.admit_calls+=1;self.admit_ns+=time.perf_counter_ns()-start


def past_identity(prior,oracle,feature):
    if PAST_RECEIPT.is_symlink() or not PAST_RECEIPT.is_file():raise ValueError('Past16 receipt missing')
    receipt=read_json(PAST_RECEIPT);summary_path=PAST_ROOT/'summary.json';summary=read_json(summary_path)
    outputs=receipt.get('outputs_sha256');worker_feature={k:feature[k] for k in ('feature_receipt_sha256','feature_summary_sha256','feature_source_sha256')}
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('summary_sha256')!=sha_file(summary_path) or receipt.get('input_snapshot',{}).get('prior')!=prior
            or receipt.get('input_snapshot',{}).get('oracle')!=oracle or summary.get('source')!=prior
            or summary.get('oracle')!=oracle or summary.get('feature')!=worker_feature
            or summary.get('passed') is not True or summary.get('requests')!=5
            or outputs!=summary.get('outputs_sha256') or set(outputs or {})!={'per_request.json','per_layer_token.json','prediction_events.json','extra_state.json'}):
        raise ValueError('Past16 result identity differs')
    for name,want in outputs.items():
        path=PAST_ROOT/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=want:raise ValueError('Past16 output SHA differs')
    return {'past_receipt_sha256':sha_file(PAST_RECEIPT),'past_summary_sha256':sha_file(summary_path),
            'past_outputs_sha256':outputs}


def replay_arm(item,events,snapshot,arm,prior0):
    if arm not in ARMS:raise ValueError('Unknown fixed arm')
    original=sim.SegmentedLRU;rank=sim.rank_missing;holder=[];decisions=[]
    class Baseline(TimedSegmented):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);holder.append(self)
    class Candidate(BoundedWait):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.prior0=prior0;holder.append(self)
    cls=Baseline if arm=='segmented_baseline' else Candidate
    def record(predicted,resident,layer,frequency,limit):
        step,offset=divmod(len(decisions),25)
        if layer!=offset+2 or limit!=1 or len(holder)!=1:raise ValueError('Unexpected first1 coordinate')
        if arm=='bounded_wait':holder[0].pre_gate(layer-1)
        chosen=rank(predicted,resident,layer,frequency,limit)
        decisions.append({'step':step,'layer':layer,'predicted_ids':sorted(k[1] for k in predicted),
            'present_ids':sorted(k[1] for k in predicted if k in resident),'chosen_ids':[k[1] for k in chosen]})
        return chosen
    started_wall=time.perf_counter_ns();started_cpu=time.process_time_ns()
    with patch.object(sim,'SegmentedLRU',cls),patch.object(sim,'rank_missing',side_effect=record):
        total,steps,layers=traced_replay(item,events,'segmented192_first1',snapshot=snapshot)
    if len(holder)!=1 or len(decisions)!=item['steps']*25:raise ValueError('First1 event coverage differs')
    cache=holder[0];state={'admit_calls':cache.admit_calls,'admit_wall_ns':cache.admit_ns,
        'replay_wall_ns':time.perf_counter_ns()-started_wall,'replay_process_cpu_ns':time.process_time_ns()-started_cpu,
        'timer_scope':'Python simulation only; per-call perf_counter overhead included; no model/runtime estimate'}
    if arm=='bounded_wait':
        if cache.completed_tokens!=item['steps'] or cache.pending:raise ValueError('Incomplete history commit')
        state.update(completed_tokens=cache.completed_tokens,max_history_tokens=cache.max_window,
            max_nonzero_count_entries=cache.max_count_entries,prior_entries=26*64,
            changed_victims=cache.changed_victims,full_evictions=cache.full_evictions,scored_candidates=cache.scored_candidates)
    return total,layers,decisions,state


def run(lease):
    from .history_v2_budget import v2_budget
    if not lease:raise ValueError('CPU guard lease required')
    check_lease(lease);validate_guard_root(ROOT);v2_budget(32<<20,limit_bytes=24<<30);spec_sha=checked_spec()
    metadata,snapshots,old,identity=check_prior();source=input_manifest();oracle=oracle_identity(identity);feature=feature_identity(identity)
    from .cache_past16_eviction_guard_v1 import feature_identity as full_feature_identity
    full_feature=full_feature_identity(identity);past=past_identity(identity,oracle,full_feature)
    manifest_sha=sha_file(MANIFEST);manifest=read_json(MANIFEST);config_path=TIMING_ROOT/'run_config.json';frozen=read_json(config_path)
    if (sha_file(config_path)!=identity['timing_config_sha256'] or frozen.get('inputs',{}).get(str(MANIFEST))!=manifest_sha):
        raise ValueError('Training manifest is not bound to original timing')
    verify(frozen,TIMING_ROOT)
    if not check_stage(TIMING_ROOT,TIMING_STAGE,frozen['identity']):raise ValueError('Original formal stage missing')
    check_worker_receipt(TIMING_ROOT,TIMING_STAGE,frozen['identity'])
    train,excluded=select_training(manifest['traces'],manifest['timing_request_ids'])
    if len(train)!=45 or len(excluded)!=5 or set(metadata['request_ids'])!=set(manifest['timing_request_ids']):
        raise ValueError('45/5 source groups differ')
    traces={};groups={r['id']:r['document_group'] for r in manifest['traces']}
    for r in train:
        rid=r['id'];entry=source['requests'][rid]
        if (r['trace_path']!=entry['trace_path'] or r['trace_sha256']!=entry['trace_sha256_expected']
                or r['metadata_sha256']!=entry['trace_metadata_sha256']
                or checked_sha(r['trace_path'],lease)!=r['trace_sha256']):raise ValueError('Training trace differs')
        traces[rid]=read_native_ids(r['trace_path'],lease)
    prior_wall=time.perf_counter_ns();prior_cpu=time.process_time_ns()
    raw=training_prior(per_document_frequency(traces),groups,list(traces))
    prior0=[{expert:(45*layer[expert]+5*(6/64))/50 for expert in range(64)} for layer in raw]
    prior_cost={'wall_ns':time.perf_counter_ns()-prior_wall,'process_cpu_ns':time.process_time_ns()-prior_cpu,
                'scope':'Python simulation prior preparation after trace reads; not deployed inference cost'}
    summary=read_json(TIMING_ROOT/TIMING_STAGE/'summary.json');real={(x['job']['request_id'],x['job']['policy']):x for x in summary['trials'] if x['job']['round']==0}
    old_rows={(r['request_id'],r['policy']):r for r in old}
    bounds={x['request_id']:x['oracle_demand_loads'] for x in read_json('/opt/moe/data/results/prefill_oracle_lower_bound_v2/per_request.json')}
    rows=[];details=[];all_decisions=[];states=[]
    for rid in metadata['request_ids']:
        check_lease(lease);entry=source['requests'][rid];n,fields=read_trace(Path(entry['trace_path']),entry['trace_sha256_expected'])
        event_path=Path(entry['event_path'])
        if sha(event_path)!=entry['event_sha256_expected']:raise ValueError('Prediction SHA differs')
        item={'rid':rid,'steps':n,'fields':fields,'event_path':event_path};events=read_events(item)
        snap=snapshots[(rid,'segmented192_first1')]
        if (snap['source']['native_trace_sha256']!=entry['trace_sha256_expected'] or snap['source']['native_metadata_sha256']!=entry['trace_metadata_sha256']
                or snap['source']['timing_config_sha256']!=identity['timing_config_sha256']
                or snap['first_generated_token_id']!=fields['input_token_ids'][0]):raise ValueError('Snapshot identity differs')
        ref=real[(rid,'segmented192_first1')];folder=(TIMING_ROOT/ref['receipt']).parent
        if sha_file(folder/'complete.json')!=ref['receipt_sha256']:raise ValueError('Real trial receipt differs')
        actual=checked_trial(folder,frozen['identity'],ref['job'])
        if actual is None or actual['decode_forwards']!=n:raise ValueError('Real trial incomplete')
        for arm in ARMS:
            total,layers,decisions,state=replay_arm(item,events,snap,arm,prior0)
            misses,prefetch=total['demand_misses'],total['prefetch_loads'];loads=misses+prefetch
            if arm=='segmented_baseline':
                comparison=compare_events(decisions,actual['prediction_events']);oldrow=old_rows[(rid,'segmented192_first1')]
                if (comparison['different_residency_events'] or comparison['different_selected_events']
                        or misses!=oldrow['real_decode_demand_misses'] or prefetch!=oldrow['real_decode_prefetch_loads']):
                    raise ValueError('Segmented baseline event/copy trace differs')
            if loads<bounds[rid]:raise ValueError('Causal result below offline oracle')
            rows.append({'request_id':rid,'arm':arm,'demand_misses':misses,'prefetch_loads':prefetch,
                         'total_loads':loads,'oracle_lower_bound':bounds[rid]})
            details.extend({'request_id':rid,'arm':arm,'decode_step':step,'layer':layer,
                'demand_hits':m['demand_hits'],'demand_misses':m['demand_misses'],'prefetch_loads':m['prefetch_loads']}
                for (step,layer),m in sorted(layers.items()))
            all_decisions.extend({'request_id':rid,'arm':arm,**x} for x in decisions);states.append({'request_id':rid,'arm':arm,**state})
    if (len(rows)!=10 or check_prior()[3]!=identity or input_manifest()!=source or checked_spec()!=spec_sha
            or sha_file(MANIFEST)!=manifest_sha or oracle_identity(identity)!=oracle
            or feature_identity(identity)!=feature or past_identity(identity,oracle,full_feature)!=past):raise ValueError('Inputs changed')
    partial=ROOT.with_name(ROOT.name+'.partial');partial.mkdir(parents=True)
    for name,obj in (('per_request.json',rows),('per_layer_token.json',details),('prediction_events.json',all_decisions),('simulation_cost.json',states)):
        atomic_json(partial/name,obj)
    by={(r['request_id'],r['arm']):r for r in rows};diff=[]
    for metric in ('demand_misses','prefetch_loads','total_loads'):
        values={rid:by[(rid,'bounded_wait')][metric]-by[(rid,'segmented_baseline')][metric] for rid in metadata['request_ids']}
        diff.append({'metric':metric,'per_request':values,'mean':sum(values.values())/5})
    report={'passed':True,'requests':5,'arms':list(ARMS),'source':identity,'oracle':oracle,'feature':feature,'past':past,
        'manifest_sha256':manifest_sha,'spec_sha256':spec_sha,'paired_differences':diff,'prior_preparation_cost':prior_cost,
        'state_estimate':'16x26 uint64 bitmaps + 26x64 uint8 counts + 26x64 float32 prior = 11648 bytes raw compact payload; not measured Python memory or GPU memory',
        'limitations':['five requests repeatedly inspected: exploratory, not independent confirmation',
            'all transfers and predictions instantaneous; no real model runtime or speed claim',
            'perf_counter_ns includes Python instrumentation and is only CPU simulation cost',
            'truncated waiting score is an uncalibrated heuristic, not a true future probability',
            'offline oracle knows future real demand and is not deployable'],
        'outputs_sha256':{name:sha_file(partial/name) for name in ('per_request.json','per_layer_token.json','prediction_events.json','simulation_cost.json')}}
    atomic_json(partial/'summary.json',report);commit_partial(ROOT,partial);return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--lease-path',required=True)
    print('Completed bounded-wait replay:',run(p.parse_args().lease_path)['requests'],'requests')
