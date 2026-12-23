"""Resumable real-request three-arm phase-aware expert-cache timing worker.

Import is inert. Each trial starts with an empty fixed-size expert cache;
prefill populates it and decode keeps that exact cache. Prediction never
changes native Gate/experts. Saved old outputs are used solely to validate
greedy tokens; previous trajectories are used only by the leave-group-out
history index. No full branch tracing or oracle routing occurs while timing.
"""
import argparse
import csv
import hashlib
import json
import gc
import weakref
import uuid
import re
import os
import random
import resource
import tempfile
import time
from contextlib import ExitStack,contextmanager
from pathlib import Path

from .common import atomic_json, check_lease, now, read_json, sha_file
from .local_single_pipeline import REVISION, budget, check_worker_receipt, validate_config, verify
from .deepseek_13gb_native_smoke_v5 import (TOTAL_LIMIT_BYTES, EXPERT_BYTES, SampledMemoryGuard,
    nvml_compute_processes, validate_cap_probe_prior)
from .cuda_driver_uuid import verify_current_cuda_uuid
from .deepseek_layer_distance_adapter_v2 import LayerDistancePhaseHooks
from .expert_cache_bounded_wait_v1 import BoundedExpertSlotCache

ROOT = Path('/opt/moe/data/results/bounded_wait_real_timing_v1')
STAGE = 'bounded_wait_real_timing'
SMOKE_STAGE = 'bounded_wait_real_smoke'
SOURCE = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
MANIFEST = SOURCE/'source_manifest.json'
SMOKE_ROOT = Path('/opt/moe/data/results/deepseek_13gb_local_prefetch_smoke_v2')
LOCAL_PRIOR_STAGE = 'local_first_prefetch_smoke'
POLICIES = {'segmented_demand':1,'segmented_local1':1,'bounded_local1':1}
SEGMENTED_POLICIES = frozenset(POLICIES)
PRIOR_ROOT = Path('/opt/moe/data/results/bounded_wait_prior_v1')
PRIOR_RECEIPT = Path('/opt/moe/data/execution/bounded_wait_prior_v1/complete.json')
FIXED_PRIOR = None
SEGMENTED_ROOT = Path('/opt/moe/data/results/deepseek_13gb_segmented_smoke_v1')
SEGMENTED_STAGE = 'segmented_192_smoke'
STATS = ('demand_hits','demand_inflight_hits','demand_misses','prefetch_started',
         'prefetch_skipped','evictions','transfer_waits')
BOUNDED_STATS=('bounded_chosen_different_victim_attempts',)
SMOKE_REQUEST_ID = 'gsm8k:test:642'
SMOKE_STEPS = 17


@contextmanager
def native_hook_scope(gate,callback,observer,verifier_factory=None):
    """Release each installed hook even if a later verifier enter fails."""
    with ExitStack() as stack:
        stack.callback(observer.detach)
        handle=gate.register_forward_hook(callback)
        stack.callback(handle.remove)
        verifier=None
        if verifier_factory is not None:
            verifier=verifier_factory()
            # TraceVerifier itself removes partial hooks on enter failure; the
            # extra exit callback also protects against a partial implementation.
            stack.callback(verifier.__exit__,None,None,None)
            verifier.__enter__()
        yield verifier


class BoundedPhaseHooks(LayerDistancePhaseHooks):
    """Use identical native phase hooks in all arms; bounded sees its cursor."""
    def __init__(self,*args,smoke_trace=False,**kwargs):
        super().__init__(*args,**kwargs);self.smoke_trace=bool(smoke_trace);self.smoke_layer_states=[]

    def _set_bounded_phase(self,layer,known):
        if isinstance(self.cache,BoundedExpertSlotCache):
            try:self.cache.set_phase(layer,gate_known=known)
            except BaseException:self.cache.poisoned=True;raise

    def _attention(self,layer,args,kwargs):
        super()._attention(layer,args,kwargs)
        self._set_bounded_phase(layer,False)

    def gate_begin(self,cache,layer,weights,ids):
        super().gate_begin(cache,layer,weights,ids)
        self._set_bounded_phase(layer,True)

    def gate_end(self,cache,layer):
        super().gate_end(cache,layer)
        if self.smoke_trace and self.active=='decode':
            self.smoke_layer_states.append({'step':self.decode_forwards,'layer':layer,'signature':prefill_signature(cache)})


class SmokeAuditedBoundedCache(BoundedExpertSlotCache):
    """Independently recompute eligible victim scores only in the short smoke."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.smoke_score_checks=0;self.smoke_busy_skips=0
        self.smoke_margin_min_abs=None;self.smoke_exact_boundary=0
        self.smoke_min_completed_tokens=None;self.smoke_max_completed_tokens=None
        self.smoke_score_events=[]

    def _choose(self,protected,*,blocking):
        if self.decode_step is None or self.completed_tokens<16:
            return super()._choose(protected,blocking=blocking)
        if any(slot.key is None and slot.pins==0 for slot in self._slots):
            return super()._choose(protected,blocking=blocking)
        candidates=[]
        for key in self.probation:
            slot=self._by_key[key]
            if key not in protected and slot.pins==0:
                candidates.append((key,slot))
                if len(candidates)==16:break
        if not candidates:return super()._choose(protected,blocking=blocking)
        def independent_score(item):
            (layer,expert),_=item
            chance=(self.counts[(layer-1)*64+expert]+16*self.prior0[layer-1][expert])/32
            return ((layer-self.cursor)%26)+26*((1-chance)+(1-chance)*(1-chance))
        scores=[independent_score(item) for item in candidates]
        best=max(range(len(scores)),key=lambda index:scores[index])
        margin=scores[best]-scores[0]-13
        chosen=best if margin>=0 else 0
        expected_key,expected_slot=candidates[chosen]
        before=self.stats['bounded_chosen_different_victim_attempts']
        result=super()._choose(protected,blocking=blocking)
        if self.stats['bounded_chosen_different_victim_attempts']-before!=int(chosen!=0):
            self.poisoned=True;raise RuntimeError('Smoke bounded victim choice differs from independent score')
        if result is not None and (result is not expected_slot or result.key!=expected_key):
            self.poisoned=True;raise RuntimeError('Smoke bounded chosen slot differs from independent score')
        if result is None:
            if blocking or (expected_slot.transfer is None and not expected_slot.fences):
                self.poisoned=True;raise RuntimeError('Smoke bounded nonblocking skip lacks in-flight victim')
            self.smoke_busy_skips+=1
        self.smoke_margin_min_abs=(abs(margin) if self.smoke_margin_min_abs is None else min(self.smoke_margin_min_abs,abs(margin)))
        self.smoke_exact_boundary+=int(margin==0.0)
        self.smoke_min_completed_tokens=(self.completed_tokens if self.smoke_min_completed_tokens is None else
                                         min(self.smoke_min_completed_tokens,self.completed_tokens))
        self.smoke_max_completed_tokens=(self.completed_tokens if self.smoke_max_completed_tokens is None else
                                         max(self.smoke_max_completed_tokens,self.completed_tokens))
        self.smoke_score_events.append({'completed_tokens':self.completed_tokens,'decode_step':self.decode_step,
            'phase':'after_gate' if self.gate_known else 'e0','phase_layer':self.phase_layer,'cursor':self.cursor,
            'expected_victim':list(expected_key),'different_from_lru':bool(chosen),'margin_to_13':margin,
            'nonblocking_busy_skip':result is None})
        self.smoke_score_checks+=1
        return result


def prefill_signature(cache):
    """Bind physical slot content/recency and segment order, no device copies."""
    value={'slots':[{'key':slot.key,'touched':slot.touched} for slot in cache._slots],
           'probation':list(cache.probation),'protected':list(cache.protected)}
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def bind_training_prior(record):
    """Require a frozen prior derived only from non-evaluation native traces."""
    import math
    paths=(PRIOR_RECEIPT,PRIOR_ROOT/'prior.json',PRIOR_ROOT/'summary.json')
    for path in paths:
        if path.is_symlink() or not path.is_file() or record.get('inputs',{}).get(str(path))!=sha_file(path):
            raise ValueError('Training prior not SHA-bound: '+str(path))
    receipt=read_json(paths[0]);data=read_json(paths[1]);summary=read_json(paths[2])
    from .cache_truncated_layer_eviction_v1 import checked_spec
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('prior_sha256')!=sha_file(paths[1])
            or receipt.get('summary_sha256')!=sha_file(paths[2])
            or summary.get('passed') is not True or summary.get('outputs_sha256',{}).get('prior.json')!=sha_file(paths[1])
            or receipt.get('input_identity')!=data.get('source') or summary.get('inputs')!=data.get('source')
            or data.get('schema')!='bounded-wait-prior-v1' or data.get('spec_sha256')!=checked_spec()
            or data.get('manifest_sha256')!=sha_file(MANIFEST) or data.get('arithmetic')!='Python binary64, no FP32 conversion'):
        raise ValueError('Training prior receipt, source or spec differs')
    manifest=read_json(MANIFEST);records=manifest.get('traces');held=manifest.get('timing_request_ids')
    if not isinstance(records,list) or len(records)!=50 or not isinstance(held,list) or len(set(held))!=5:
        raise ValueError('Training/evaluation manifest coverage differs')
    held_groups={r.get('document_group') for r in records if r.get('id') in held}
    training={r['id'] for r in records if r.get('id') not in held and r.get('document_group') not in held_groups}
    excluded={r['id'] for r in records if r['id'] not in training}
    if (None in held_groups or len(training)!=45 or len(excluded)!=5
            or set(data.get('training_ids',[]))!=training or len(data.get('training_ids',[]))!=45
            or set(data.get('excluded_ids',[]))!=excluded or len(data.get('excluded_ids',[]))!=5):
        raise ValueError('Training prior includes evaluation request or group')
    prior=data.get('prior0')
    if (not isinstance(prior,list) or len(prior)!=26
            or any(not isinstance(row,list) or len(row)!=64 for row in prior)
            or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<v<1 for row in prior for v in row)):
        raise ValueError('Invalid frozen 26 by 64 prior')
    return prior


def policy_layers(policy):
    if policy=='segmented_demand':return ()
    if policy in ('segmented_local1','bounded_local1'):return tuple(range(2,27))
    raise ValueError('Unknown real timing arm')


def prediction_reference_paths(request_id):
    if request_id!=SMOKE_REQUEST_ID:
        raise ValueError('The original fixed first timing request must be gsm8k:test:642')
    base=SOURCE/'evaluation';stem=hashlib.sha256(request_id.encode()).hexdigest()[:24]
    folder=base/'local_first'/'requests'/stem
    return base/'complete.json',folder/'complete.json',folder/'events.jsonl.gz'


def check_smoke_callback(limit,smoke_reference,comparison):
    if smoke_reference is not None and limit and comparison is None:
        raise ValueError('Predicted smoke requires its old per-event reference')
    if smoke_reference is None and comparison is not None:
        raise ValueError('Prediction audit is only permitted in the diagnostic smoke')


def validate_prediction_reference(record,request_id,manifest):
    overall,marker,events=prediction_reference_paths(request_id)
    for path in (overall,marker,events):
        if path.is_symlink() or not path.is_file() or record.get('inputs',{}).get(str(path))!=sha_file(path):
            raise ValueError('Prior full prediction events/receipt are not SHA-bound: '+str(path))
    complete=read_json(overall);receipt=read_json(marker)
    wanted=complete.get('request_receipts',{}).get(str(marker.relative_to(overall.parent)))
    trace=next((x for x in manifest['traces'] if x['id']==request_id),None)
    if (complete.get('passed') is not True or wanted!=sha_file(marker)
            or receipt.get('passed') is not True or receipt.get('request_id')!=request_id
            or receipt.get('method')!='local_first' or receipt.get('events_sha256')!=sha_file(events)
            or trace is None or receipt.get('trace_sha256')!=trace.get('trace_sha256')):
        raise ValueError('Prior LocalFirst reference identity or receipt differs')
    return {'request_id':request_id,'overall_sha256':sha_file(overall),'receipt_sha256':sha_file(marker),
            'events_sha256':sha_file(events)}


class ProcessSamples:
    """Preserve NVML compute-process samples without assuming PID translation."""
    def __init__(self, snapshot=nvml_compute_processes, *, maximum=50000):
        if not callable(snapshot) or type(maximum) is not int or maximum < 1:
            raise ValueError('Invalid process sampling policy')
        self.snapshot=snapshot;self.maximum=maximum;self.samples=[]
    def __call__(self):
        processes=self.snapshot()
        if len(self.samples)>=self.maximum:
            raise RuntimeError('NVML process sample budget reached')
        self.samples.append({'observed_at':now(),'sample_monotonic_ns':time.monotonic_ns(),'processes':processes})
        return processes


class DeviceSamples:
    """Preserve the same global NVML observations used by the hard stop."""
    def __init__(self, snapshot, *, maximum=50000):
        if not callable(snapshot) or type(maximum) is not int or maximum < 1:
            raise ValueError('Invalid device sampling policy')
        self.snapshot=snapshot;self.maximum=maximum;self.samples=[]
    def __call__(self):
        sample=dict(self.snapshot())
        if len(self.samples)>=self.maximum:raise RuntimeError('NVML device sample budget reached')
        sample['sample_monotonic_ns']=time.monotonic_ns()
        self.samples.append(sample)
        return sample


def schedule(ids, policies, rounds=3, seed=17):
    if (not isinstance(ids,list) or len(ids)!=5 or len(set(ids))!=5
            or not isinstance(policies,list) or len(policies)!=3 or set(policies)!=set(POLICIES)
            or type(rounds) is not int or rounds!=3 or type(seed) is not int):
        raise ValueError('Expected five unique requests, all three policies, and three rounds')
    order=policies[:];random.Random(seed).shuffle(order);result=[]
    for i,rid in enumerate(ids):
        for r in range(rounds):
            offset=(r+i)%len(order)
            for policy in order[offset:]+order[:offset]:
                result.append({'request_id':rid,'round':r,'policy':policy})
    return result


def cache_stats_delta(before,after):
    out={}
    for name in STATS:
        x,y=before.get(name),after.get(name)
        if type(x) is not int or type(y) is not int or x<0 or y<x:
            raise ValueError('Cache counters are invalid or decreasing: '+name)
        out[name]=y-x
    if out['demand_inflight_hits']>out['demand_hits']:
        raise ValueError('In-flight hits exceed all demand hits')
    out['demand_ready_hits']=out['demand_hits']-out['demand_inflight_hits']
    return out


def stop_reason(tokens,eos_ids,max_new):
    if not tokens:raise ValueError('Generated output is empty')
    if tokens[-1] in eos_ids:return 'eos'
    if len(tokens)==max_new:return 'max_new_tokens'
    return 'other'


def trial_key(job):
    return hashlib.sha256(json.dumps(job,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]


def checked_trial(folder,identity,job,*,attempt_id=None):
    folder=Path(folder);marker=folder/'complete.json'
    if not marker.exists():return None
    if marker.is_symlink():raise ValueError('Completed trial receipt is symbolic')
    receipt=read_json(marker);data=folder/'trial.json';memory=folder/'memory_samples.json'
    if (receipt.get('passed') is not True or receipt.get('identity')!=identity or receipt.get('job')!=job
            or attempt_id is not None and receipt.get('attempt_id')!=attempt_id
            or not data.is_file() or data.is_symlink() or receipt.get('trial_sha256')!=sha_file(data)
            or not memory.is_file() or memory.is_symlink() or receipt.get('memory_sha256')!=sha_file(memory)):
        raise ValueError('Completed trial receipt or content differs')
    result=read_json(data)
    if (result.get('job')!=job or result.get('tokens_equal_saved') is not True
            or attempt_id is not None and result.get('attempt_id')!=attempt_id):
        raise ValueError('Completed trial is not a verified full request')
    samples=read_json(memory);check_memory_samples(samples,job)
    if attempt_id is not None and samples.get('attempt_id')!=attempt_id:
        raise ValueError('Memory samples attempt identity differs')
    return result


def check_memory_samples(value,job):
    if not isinstance(value,dict) or value.get('job')!=job:
        raise ValueError('Memory samples belong to another trial')
    start,end=value.get('trial_monotonic_start_ns'),value.get('trial_monotonic_end_ns')
    if type(start) is not int or type(end) is not int or not 0<start<end:
        raise ValueError('Memory sample timing interval is invalid')
    for key in ('device_samples','process_samples'):
        rows=value.get(key)
        if not isinstance(rows,list) or not rows:raise ValueError('A completed trial lacks '+key)
        times=[x.get('sample_monotonic_ns') for x in rows if isinstance(x,dict)]
        if (len(times)!=len(rows) or any(type(t) is not int or not start<=t<=end for t in times)
                or times!=sorted(times)):
            raise ValueError('Memory sample timestamps are invalid')
        for row in rows:
            if key=='device_samples':
                if (not isinstance(row.get('uuid'),str) or not row['uuid'].startswith('GPU-')
                        or any(type(row.get(k)) is not int or row[k]<0 for k in ('used_bytes','total_bytes','free_bytes'))
                        or row['used_bytes']+(1<<20)>TOTAL_LIMIT_BYTES):
                    raise ValueError('NVML device sample invalid or above 13GB guard')
            else:
                processes=row.get('processes')
                if (not isinstance(processes,list) or any(not isinstance(x,dict)
                        or type(x.get('pid')) is not int or x['pid']<=0
                        or type(x.get('used_bytes')) is not int or not 0<=x['used_bytes']<=TOTAL_LIMIT_BYTES
                        for x in processes) or len({x['pid'] for x in processes})!=len(processes)):
                    raise ValueError('NVML process sample invalid')
    return True


def rss():
    result={'peak_rss_kib':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
    for path,key in (('/proc/self/status','rss_kib'),('/proc/self/smaps_rollup','pss_kib')):
        prefix='VmRSS:' if key=='rss_kib' else 'Pss:'
        try:
            lines=Path(path).read_text().splitlines()
            result[key]=int(next(x for x in lines if x.startswith(prefix)).split()[1])
        except (OSError,ValueError,StopIteration,IndexError): result[key]=None
    return result


def array_bytes(value):
    if isinstance(value,dict):return sum(array_bytes(x) for x in value.values())
    if isinstance(value,(list,tuple)):return sum(array_bytes(x) for x in value)
    return int(getattr(value,'nbytes',0))


def atomic_csv(path, fieldnames, rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fieldnames);writer.writeheader();writer.writerows(rows)
            stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def trial_table_rows(results):
    rows=[]
    for result in results:
        stats=result['decode_expert_demand'];gpu=result['gpu_after']
        rows.append({'request_id':result['job']['request_id'],'round':result['job']['round'],
            'policy':result['job']['policy'],'request_ms':result['request_wall_ns']/1e6,
            'prefill_ms':result['prefill_ns']/1e6,'decode_ms':result['decode_ns']/1e6,
            'decode_forwards':result['decode_forwards'],
            'ms_per_decode':result['decode_ns']/1e6/result['decode_forwards'] if result['decode_forwards'] else '',
            'tokenize_ms':result['tokenize_ns']/1e6,'cache_setup_ms':result['cache_setup_ns']/1e6,
            'predictor_view_ms':result['request_predictor_view_ns']/1e6,'hook_setup_ms':result['hook_setup_ns']/1e6,
            'ready_hits':stats['demand_ready_hits'],
            'inflight_hits':stats['demand_inflight_hits'],'misses':stats['demand_misses'],
            'prefetch_started':stats['prefetch_started'],'prefetch_skipped':stats['prefetch_skipped'],
            'gpu_peak_allocated_bytes':gpu['peak_allocated'],'gpu_peak_reserved_bytes':gpu['peak_reserved']})
    return rows


def validate_sources(record):
    inputs=record.get('inputs',{});source_config=SMOKE_ROOT/'run_config.json'
    old=read_json(source_config);verify(old,SMOKE_ROOT)
    receipt=check_worker_receipt(SMOKE_ROOT,LOCAL_PRIOR_STAGE,old['identity'])
    summary_path=SMOKE_ROOT/LOCAL_PRIOR_STAGE/'summary.json';summary=read_json(summary_path)
    for path in (source_config,receipt,summary_path,MANIFEST):
        if path.is_symlink() or inputs.get(str(path))!=sha_file(path):
            raise ValueError('Prerequisite is not SHA-bound: '+str(path))
    policies=summary.get('policies',[])
    if (summary.get('passed') is not True or len(policies)!=4
            or {x.get('policy') for x in policies}!={'demand_only','local_first_1','local_first_2','local_first_3'}
            or any(x.get('old_local_prediction_checks')!=75 for x in policies if x.get('policy')!='demand_only')):
        raise ValueError('Four-policy real-model correctness smoke did not pass')
    manifest=read_json(MANIFEST)
    if (manifest.get('passed') is not True or manifest.get('model_revision')!=REVISION
            or manifest.get('model_path')!=record.get('model_path') or manifest.get('request_count')!=50
            or len(manifest.get('traces',[]))!=50):
        raise ValueError('Fixed 50-request history manifest differs')
    prompt_path=Path(manifest['prompt_path'])
    if (prompt_path.is_symlink() or inputs.get(str(prompt_path))!=sha_file(prompt_path)
            or manifest.get('prompts_sha256')!=sha_file(prompt_path)):
        raise ValueError('Original prompt bytes differ')
    rows={}
    for line in prompt_path.read_text().splitlines():
        if not line.strip():continue
        row=json.loads(line);rid=row.get('id')
        if rid in rows or not isinstance(rid,str) or not isinstance(row.get('prompt'),str):
            raise ValueError('Malformed or duplicate prompt')
        if hashlib.sha256(row['prompt'].encode()).hexdigest()!=row.get('text_sha256'):
            raise ValueError('Prompt text hash differs')
        rows[rid]=row
    metas={};seen=set()
    for item in manifest['traces']:
        rid=item['id']
        if rid in seen or not item.get('document_group'):raise ValueError('Duplicate history identity/group')
        seen.add(rid)
        for key,hashkey in (('metadata_path','metadata_sha256'),('trace_path','trace_sha256')):
            path=Path(item[key]);expected=item[hashkey]
            if path.is_symlink() or inputs.get(str(path))!=expected or sha_file(path)!=expected:
                raise ValueError('Frozen history source differs: '+str(path))
        if rid in manifest['timing_request_ids']:
            meta=read_json(item['metadata_path'])
            if (meta.get('passed') is not True or meta.get('id')!=rid or rid not in rows
                    or meta.get('n_decode')!=len(meta.get('generated_token_ids',[]))-1
                    or not isinstance(meta.get('input_ids'),list)):
                raise ValueError('Timing request metadata is incomplete')
            metas[rid]=meta
    ids=manifest.get('timing_request_ids')
    if (not isinstance(ids,list) or len(ids)!=5 or len(set(ids))!=5 or set(ids)!=set(metas)
            or ids[0]!=SMOKE_REQUEST_ID):
        raise ValueError('Fixed five timing IDs differ')
    return manifest,rows,metas,ids


def validate_segmented_prior(record):
    inputs=record.get('inputs',{});config=SEGMENTED_ROOT/'run_config.json'
    prior=read_json(config);verify(prior,SEGMENTED_ROOT)
    receipt=check_worker_receipt(SEGMENTED_ROOT,SEGMENTED_STAGE,prior['identity'])
    summary_path=SEGMENTED_ROOT/SEGMENTED_STAGE/'summary.json';summary=read_json(summary_path)
    for path in (config,receipt,summary_path):
        if path.is_symlink() or inputs.get(str(path))!=sha_file(path):
            raise ValueError('Segmented smoke prerequisite is not SHA-bound: '+str(path))
    rows=summary.get('policies');wanted={'attention':81,'ffn':81,'residual':78,
        'router_logits':78,'expert_weights':78,'expert_ids':78}
    if (summary.get('passed') is not True or summary.get('identity')!=prior['identity']
            or summary.get('protected_limit')!=192 or summary.get('cuda_nvml_device_binding',{}).get('matched') is not True
            or not isinstance(rows,list) or [x.get('policy') for x in rows]!=[
                'segmented_192_demand_only','segmented_192_local_first_1']
            or any(x.get('native_bitwise_counts')!=wanted or x.get('segment_consistent') is not True for x in rows)
            or rows[1].get('old_local_prediction_checks')!=75
            or rows[0].get('generated_token_ids')!=rows[1].get('generated_token_ids')):
        raise ValueError('Real segmented smoke is incomplete or incompatible')
    return {'identity':prior['identity'],'receipt_sha256':sha_file(receipt),'summary_sha256':sha_file(summary_path)}


def validate_distance_prior(record):
    """Require SHA-bound, controller-committed v2 real-model four-arm smoke."""
    from .deepseek_layer_distance_real_smoke_v2 import ROOT as root, STAGE as stage, POLICIES as policies
    from .local_single_pipeline import check_stage
    config=root/'run_config.json';marker=root/'stages'/(stage+'.json')
    receipt=root/'receipts'/(stage+'.json');summary_path=root/stage/'summary.json'
    inputs=record.get('inputs',{})
    for path in (config,marker,receipt,summary_path):
        if path.is_symlink() or not path.is_file() or inputs.get(str(path))!=sha_file(path):
            raise ValueError('V2 smoke evidence not SHA-bound: '+str(path))
    old=read_json(config);verify(old,root)
    if not check_stage(root,stage,old['identity']):raise ValueError('V2 real smoke stage not committed')
    check_worker_receipt(root,stage,old['identity'])
    summary=read_json(summary_path);arms=summary.get('policies');released=summary.get('arm_resource_release')
    wanted={'attention':81,'ffn':81,'residual':78,'router_logits':78,'expert_weights':78,'expert_ids':78}
    if (summary.get('passed') is not True or summary.get('identity')!=old['identity']
            or summary.get('request_id')!=SMOKE_REQUEST_ID
            or summary.get('cuda_nvml_device_binding',{}).get('matched') is not True
            or not isinstance(arms,list)
            or [x.get('policy') for x in arms]!=list(policies) or not isinstance(released,list)
            or [x.get('policy') for x in released]!=list(policies)):
        raise ValueError('V2 real smoke arm coverage/identity differs')
    tokens=None
    for arm,resource in zip(arms,released):
        if (arm.get('native_bitwise_counts')!=wanted or arm.get('cache_growth_verified') is not True
                or arm.get('prefill_moe_calls')!=26
                or arm.get('native_residual_arithmetic')!={'layers':27,'decode_steps':3,'residual_addition_checks':162}
                or arm.get('accounting',{}).get('norm_pre_checks')!=75
                or arm.get('accounting',{}).get('actual_first_checks')!=75*policies[arm['policy']]
                or policies[arm['policy']] and arm.get('old_local_prediction_checks')!=75):
            raise ValueError('V2 real smoke native/old prediction check differs')
        if tokens is None:tokens=arm.get('generated_token_ids')
        if not isinstance(tokens,list) or len(tokens)!=4 or arm.get('generated_token_ids')!=tokens:
            raise ValueError('V2 smoke output token identity differs')
        before,after=resource.get('allocated_before_bytes'),resource.get('allocated_after_bytes')
        if (resource.get('live_slot_tensors')!=0 or resource.get('live_cache_owners')!=0
                or type(before) is not int or type(after) is not int or not 0<=after<=before
                or any(type(resource.get(k)) is not int or resource[k]<0
                       for k in ('reserved_before_bytes','reserved_after_bytes','python_gc_collected'))):
            raise ValueError('V2 smoke arm resources did not release')
    return {'identity':old['identity'],'receipt_sha256':sha_file(receipt),'summary_sha256':sha_file(summary_path)}


def _valid_ids(value):
    return (isinstance(value,list) and len(value)==6 and all(type(i) is int and 0<=i<64 for i in value)
            and len(set(value))==6)


def adopt_empty_segmented_cache(base,*,observe,bounded=False,prior0=None,smoke_audit=False):
    """Transfer the same 320 slots, retaining old owner on guard failure."""
    from .expert_cache_runtime import ExpertSlotCache
    from .expert_cache_segmented192 import SegmentedExpertSlotCache
    from .expert_cache_bounded_wait_v1 import BoundedExpertSlotCache
    if type(base) is not ExpertSlotCache or not callable(observe):
        raise ValueError('Expected fresh allocated base cache')
    base._check();observe()
    if (len(base._slots)!=320 or base._by_key or base.slot_bytes!=EXPERT_BYTES
            or base.payload_bytes!=320*EXPERT_BYTES or base.cache_budget_bytes!=320*EXPERT_BYTES
            or any(s.key is not None or s.pins or s.transfer is not None or s.fences for s in base._slots)
            or any(base.stats.values()) or getattr(base.transport,'closed',False)
            or getattr(base.transport,'poisoned',False)
            or len(getattr(base.transport,'staging_slots',()))!=2
            or len(getattr(base.transport,'pending',()))!=2
            or getattr(base.transport,'pinned_payload_bytes',None)!=2*EXPERT_BYTES
            or any(x is not None for x in getattr(base.transport,'pending',()))):
        raise ValueError('Only fresh 320-slot/two-stage cache can be adopted')
    slots=[slot.value for slot in base._slots]
    if type(bounded) is not bool or (bounded and prior0 is None):raise ValueError('Invalid bounded prior')
    if type(smoke_audit) is not bool or smoke_audit and not bounded:
        raise ValueError('Only bounded smoke may audit victim scores')
    klass=(SmokeAuditedBoundedCache if smoke_audit else BoundedExpertSlotCache) if bounded else SegmentedExpertSlotCache
    kwargs={'prior0':prior0} if bounded else {}
    cache=klass(slots,slot_bytes=base.slot_bytes,
        cache_budget_bytes=base.cache_budget_bytes,transport=base.transport,protected_limit=192,**kwargs)
    if (cache.payload_bytes!=base.payload_bytes or cache.transport is not base.transport
            or any(cache._slots[i].value is not slots[i] for i in range(320))):
        raise RuntimeError('Segmented adoption changed slot ownership')
    # Never retire original until the final failure-prone guard succeeds.
    observe();base.closed=True
    return cache


def verify_native_events(events,reference_ids,steps):
    """Validate all 26 native Gates, including non-predicted layers."""
    if (type(steps) is not int or not 0<=steps<=64 or not isinstance(events,list)
            or not isinstance(reference_ids,list) or len(reference_ids)!=steps
            or any(not isinstance(row,list) or len(row)!=26 for row in reference_ids)):
        raise ValueError('Invalid native trace shape or decode count')
    coords=set()
    for event in events:
        if not isinstance(event,dict):raise ValueError('Malformed native event')
        step,layer=event.get('step'),event.get('layer')
        if (type(step) is not int or type(layer) is not int or not 0<=step<steps
                or not 1<=layer<=26 or (step,layer) in coords
                or not _valid_ids(event.get('native_ids'))
                or event['native_ids']!=reference_ids[step][layer-1]):
            raise ValueError('Native Gate event or trace differs')
        coords.add((step,layer))
    if len(coords)!=steps*26:raise ValueError('Missing native Gate event')
    return True


def verify_old_events(events,expected,steps,*,layers):
    """Check all emitted candidate/fallback/Top6 vs prior after timing ends.

    BF16 state hashes and filter counts are independently checked by the
    three-step diagnostic smoke callback, not measured in this path.
    """
    if not isinstance(expected,dict) or len(events)!=steps*len(layers):
        raise ValueError('Invalid old prediction reference coverage')
    seen=set()
    for event in events:
        key=(event.get('step'),event.get('layer'),'first');old=expected.get(key)
        if (key in seen or old is None or not _valid_ids(event.get('predicted_ids'))
                or set(event['predicted_ids'])!=set(old.get('predicted_experts',[]))
                or event.get('candidate')!=old.get('candidate')
                or event.get('fallback_reason')!=old.get('fallback_reason')):
            raise ValueError('LocalFirst candidate, fallback or Top6 differs from prior')
        seen.add(key)
    if seen!={(step,layer,'first') for step in range(steps) for layer in layers}:
        raise ValueError('Missing old prediction event')
    return True


def validate_prediction_accounting(events,before,after,transport_before,transport_after,*,steps,layers):
    """Cross-check all predictive submissions, cache counters and copies.

    This uses only metadata emitted during the actual forward and is called
    after the timed request wall, without triggering additional GPU work.
    """
    if (type(steps) is not int or not 0<=steps<=64 or type(transport_before) is not int
            or type(transport_after) is not int or not 0<=transport_before<=transport_after
            or not isinstance(events,list)):
        raise ValueError('Invalid accounting inputs')
    delta=cache_stats_delta(before,after);seen=set();starts=skips=0
    for event in events:
        if not isinstance(event,dict):raise ValueError('Malformed prediction event')
        step,layer=event.get('step'),event.get('layer');ids=event.get('predicted_ids')
        choices=event.get('chosen_nonresident');actions=event.get('actions')
        if (type(step) is not int or not 0<=step<steps or type(layer) is not int or not 2<=layer<=26
                or (step,layer) in seen or not _valid_ids(ids)
                or not isinstance(choices,list) or len(choices)>1
                or any(type(x) is not int or x not in ids for x in choices)
                or not isinstance(actions,list) or len(actions)!=len(choices)):
            raise ValueError('Prediction actions or coordinates malformed')
        seen.add((step,layer))
        for chosen,action in zip(choices,actions):
            if (not isinstance(action,dict) or type(action.get('expert')) is not int or action.get('expert')!=chosen
                    or type(action.get('started')) is not bool
                    or action.get('status') not in ('started_not_proven_complete','skipped')
                    or (action['status']=='started_not_proven_complete')!=action['started']):
                raise ValueError('Predicted prefetch action status differs')
            starts+=int(action['started']);skips+=int(not action['started'])
    if (seen!={(step,layer) for step in range(steps) for layer in layers}
            or starts!=delta['prefetch_started'] or skips!=delta['prefetch_skipped']
            or delta['demand_hits']+delta['demand_misses']!=steps*26*6
            or transport_after-transport_before!=delta['demand_misses']+starts):
        raise ValueError('Prediction/copy/cache accounting differs')
    return {'prediction_events':len(seen),'action_started':starts,'action_skipped':skips,
        'cache_delta':delta,'transport_before':transport_before,'transport_after':transport_after,
        'transport_started':transport_after-transport_before}


def verify_resource_release(policy,base_ref,cache_ref,slot_refs,before,after,res_before,res_after,collected):
    if (policy not in POLICIES or not callable(base_ref) or not callable(cache_ref)
            or not isinstance(slot_refs,list) or len(slot_refs)!=640 or any(not callable(x) for x in slot_refs)
            or any(type(x) is not int or x<0 for x in (before,after,res_before,res_after,collected))):
        raise ValueError('Invalid resource-release evidence')
    live_slots=sum(ref() is not None for ref in slot_refs)
    # base and active are the same for LRU; do not double-count one owner.
    base=base_ref();cache=cache_ref()
    live_owners=int(base is not None)+int(cache is not None and cache is not base)
    if live_slots or live_owners or after>before:
        raise RuntimeError('Cache resources retained after trial')
    return {'policy':policy,'allocated_before_bytes':before,'allocated_after_bytes':after,
        'reserved_before_bytes':res_before,'reserved_after_bytes':res_after,
        'live_slot_tensors':live_slots,'live_cache_owners':live_owners,'python_gc_collected':collected}


def validate_smoke_score_audit(score_audit,steps):
    """Require a genuine independently scored eviction after warmup."""
    import math
    if (type(steps) is not int or steps!=SMOKE_STEPS or not isinstance(score_audit,dict)
            or type(score_audit.get('checked')) is not int or score_audit['checked']<1
            or type(score_audit.get('nonblocking_busy_skips')) is not int
            or not 0<=score_audit['nonblocking_busy_skips']<=score_audit['checked']
            or type(score_audit.get('exact_boundary_count')) is not int
            or not 0<=score_audit['exact_boundary_count']<=score_audit['checked']
            or type(score_audit.get('min_abs_margin_to_13')) not in (int,float)
            or not math.isfinite(score_audit['min_abs_margin_to_13']) or score_audit['min_abs_margin_to_13']<0
            or type(score_audit.get('min_completed_tokens')) is not int
            or type(score_audit.get('max_completed_tokens')) is not int
            or score_audit['min_completed_tokens']!=16 or score_audit['max_completed_tokens']!=16):
        raise ValueError('Bounded smoke needs an independently checked post-16-token victim score')
    events=score_audit.get('events')
    if not isinstance(events,list) or len(events)!=score_audit['checked']:
        raise ValueError('Bounded smoke score-event coverage differs')
    margins=[];busy=0
    for event in events:
        if not isinstance(event,dict):raise ValueError('Malformed bounded smoke score event')
        layer=event.get('phase_layer');cursor=event.get('cursor');phase=event.get('phase');victim=event.get('expected_victim')
        margin=event.get('margin_to_13');different=event.get('different_from_lru');skipped=event.get('nonblocking_busy_skip')
        if (event.get('completed_tokens')!=16 or event.get('decode_step')!=16
                or type(layer) is not int or not 1<=layer<=26 or phase not in ('e0','after_gate')
                or (phase=='e0' and layer==26)
                or type(cursor) is not int or cursor!=(layer if phase=='e0' else layer%26+1)
                or not isinstance(victim,list) or len(victim)!=2 or type(victim[0]) is not int or not 1<=victim[0]<=26
                or type(victim[1]) is not int or not 0<=victim[1]<64
                or type(margin) not in (int,float) or not math.isfinite(margin)
                or type(different) is not bool or different!=(margin>=0)
                or type(skipped) is not bool or (skipped and phase!='e0')):
            raise ValueError('Bounded smoke score-event causal metadata differs')
        margins.append(abs(margin));busy+=int(skipped)
    if (min(margins)!=score_audit['min_abs_margin_to_13']
            or sum(margin==0.0 for margin in (event['margin_to_13'] for event in events))!=score_audit['exact_boundary_count']
            or busy!=score_audit['nonblocking_busy_skips']):
        raise ValueError('Bounded smoke score-event aggregate differs')
    return True


def validate_reused_result(value,job,meta,old_sha,*,smoke=False):
    """Fail closed on resume; only complete matching trial receipts count."""
    if not isinstance(value,dict) or value.get('job')!=job:
        raise ValueError('Resumed trial identity differs')
    if (value.get('bounded_choice_time_ns') is not None or value.get('bounded_choice_time_scope')!=
            'not measured in main timing; optional diagnostics disabled in all arms'):
        raise ValueError('Main timing cannot claim per-choice diagnostic timing')
    steps=value.get('decode_forwards');tokens=value.get('generated_token_ids');layers=policy_layers(job['policy'])
    if (type(steps) is not int or not 0<=steps<=64 or not isinstance(tokens,list)
            or len(tokens)!=steps+1 or tokens!=meta.get('generated_token_ids',[])[:len(tokens)]
            or value.get('tokens_equal_saved') is not True or value.get('native_gate_ids_equal_saved') is not True
            or value.get('old_local_full_event_checks')!=steps*len(layers)
            or value.get('old_local_full_events_sha256')!=old_sha
            or not isinstance(value.get('prediction_events'),list)
            or len(value['prediction_events'])!=steps*len(layers)
            or not isinstance(value.get('native_events'),list) or len(value['native_events'])!=steps*26
            or not isinstance(value.get('token_rows'),list) or len(value['token_rows'])!=steps
            or type(value.get('release_check_ns')) is not int or value['release_check_ns']<0):
        raise ValueError('Resumed trial content or full prediction coverage differs')
    if (smoke and (steps!=SMOKE_STEPS or value.get('stop_reason')!='warmup_prefix')
            or not smoke and (tokens!=meta.get('generated_token_ids') or value.get('stop_reason')!=meta.get('stop_reason'))):
        raise ValueError('Resumed trial output or stop reason differs')
    score_audit=value.get('bounded_smoke_score_audit')
    if smoke and job['policy']=='bounded_local1':
        validate_smoke_score_audit(score_audit,steps)
    elif score_audit is not None:
        raise ValueError('Smoke score diagnostics unexpectedly enabled')
    accounting=value.get('prediction_accounting')
    if not isinstance(accounting,dict) or not isinstance(accounting.get('cache_delta'),dict):
        raise ValueError('Resumed trial lacks prediction accounting')
    rebuilt=validate_prediction_accounting(value['prediction_events'],{name:0 for name in STATS},
        accounting['cache_delta'],accounting.get('transport_before'),accounting.get('transport_after'),steps=steps,layers=layers)
    if rebuilt!=accounting:raise ValueError('Resumed prediction accounting differs')
    token_rows=value['token_rows']
    for i,row in enumerate(token_rows):
        if not isinstance(row,dict) or row.get('decode_step')!=i or not isinstance(row.get('native_expert_demand'),dict):
            raise ValueError('Resumed token accounting differs')
        delta=row.get('bounded_delta');commit=row.get('bounded_commit_ns')
        if job['policy']=='bounded_local1':
            if (type(commit) is not int or commit<0 or not isinstance(delta,dict) or set(delta)!=set(BOUNDED_STATS)
                    or any(type(delta[name]) is not int or delta[name]<0 for name in BOUNDED_STATS)
                    or i<16 and delta['bounded_chosen_different_victim_attempts']):
                raise ValueError('Bounded token cost or sixteen-token warmup differs')
        elif delta is not None or commit is not None:
            raise ValueError('Non-bounded arm contains bounded accounting')
    for name in STATS:
        if sum(row['native_expert_demand'].get(name,-1) for row in token_rows)!=accounting['cache_delta'][name]:
            raise ValueError('Per-token cache accounting differs')
    if job['policy']=='bounded_local1':
        totals=value.get('bounded_decode_stats');memory=value.get('bounded_history_memory')
        if (not isinstance(totals,dict) or set(totals)!=set(BOUNDED_STATS)
                or any(totals[name]!=sum(row['bounded_delta'][name] for row in token_rows) for name in BOUNDED_STATS)
                or not isinstance(memory,dict)
                or any(type(memory.get(name)) is not int or memory[name]<0 for name in
                       ('owned_history_bytes','owned_counts_bytes','owned_pending_bytes','owned_total_bytes',
                        'shared_prior_referenced_bytes'))
                or memory.get('observed_temp_peak_bytes') is not None or memory.get('score_boundary_min_abs') is not None):
            raise ValueError('Bounded cost or Python memory audit differs')
    elif value.get('bounded_decode_stats') is not None or value.get('bounded_history_memory') is not None:
        raise ValueError('Non-bounded arm contains bounded state')
    resource=value.get('resource_release')
    if not isinstance(resource,dict) or resource.get('policy')!=job['policy']:
        raise ValueError('Resumed trial lacks resource release evidence')
    before,after=resource.get('allocated_before_bytes'),resource.get('allocated_after_bytes')
    if (type(before) is not int or type(after) is not int or not 0<=after<=before
            or resource.get('live_slot_tensors')!=0 or resource.get('live_cache_owners')!=0
            or any(type(resource.get(k)) is not int or resource[k]<0
                   for k in ('reserved_before_bytes','reserved_after_bytes','python_gc_collected'))):
        raise ValueError('Resumed trial resource release failed')
    return True


def request_group_path(stage,request_id):
    if stage not in (STAGE,SMOKE_STAGE) or not isinstance(request_id,str) or not request_id:
        raise ValueError('Invalid request group')
    key=hashlib.sha256(request_id.encode()).hexdigest()[:24]
    return ROOT/stage/'requests'/(key+'.json')


def validate_attempt(attempt):
    if not isinstance(attempt,str) or re.fullmatch('[0-9a-f]{32}',attempt) is None:
        raise ValueError('Invalid worker attempt identity')
    return attempt


def verify_prefill_and_smoke_group(out,stage):
    if len({x.get('prefill_cache_signature') for x in out})!=1 or any(
            not isinstance(x.get('prefill_cache_signature'),str) or len(x['prefill_cache_signature'])!=64 for x in out):
        raise ValueError('Prefill segmented cache state differs across paired arms')
    if stage==SMOKE_STAGE:
        by_policy={x['job']['policy']:x for x in out}
        if set(by_policy)!=set(POLICIES):raise ValueError('Smoke policy coverage differs')
        a,b=by_policy['segmented_local1'],by_policy['bounded_local1']
        left=[x for x in a.get('smoke_layer_states',[]) if x['step']<16]
        right=[x for x in b.get('smoke_layer_states',[]) if x['step']<16]
        if len(left)!=16*26 or left!=right:raise ValueError('First sixteen token layer-by-layer cache states differ')
        for step in range(16):
            x,y=a['token_rows'][step],b['token_rows'][step]
            if (not isinstance(x.get('cache_state_signature'),str)
                    or x['cache_state_signature']!=y.get('cache_state_signature')):
                raise ValueError('First sixteen token cache states differ from native SLRU')
            ex=[e for e in a['prediction_events'] if e['step']==step]
            ey=[e for e in b['prediction_events'] if e['step']==step]
            keys=('layer','predicted_ids','candidate','fallback_reason','chosen_nonresident','already_present_or_inflight','actions')
            if len(ex)!=25 or len(ey)!=25 or any(any(u.get(k)!=v.get(k) for k in keys) for u,v in zip(ex,ey)):
                raise ValueError('First sixteen token prediction/prefetch events differ from native SLRU')
    return True


def load_request_group(stage,rid,jobs,identity,metas,old_priors):
    """Reuse only a whole request group committed by one worker attempt."""
    path=request_group_path(stage,rid)
    if not path.exists():return None
    if path.is_symlink():raise ValueError('Request group marker cannot be symbolic')
    marker=read_json(path);attempt=validate_attempt(marker.get('attempt_id'))
    entries=marker.get('trials')
    if (marker.get('passed') is not True or marker.get('identity')!=identity or marker.get('request_id')!=rid
            or not isinstance(entries,list) or len(entries)!=len(jobs)
            or [x.get('job') for x in entries]!=jobs):
        raise ValueError('Incomplete request group or mismatched order')
    out=[]
    for entry,job in zip(entries,jobs):
        folder=ROOT/stage/'attempts'/attempt/'trials'/trial_key(job)
        expected=str((folder/'complete.json').relative_to(ROOT))
        if (entry.get('receipt')!=expected or not (folder/'complete.json').is_file()
                or entry.get('receipt_sha256')!=sha_file(folder/'complete.json')):
            raise ValueError('Grouped trial receipt/hash differs')
        value=checked_trial(folder,identity,job,attempt_id=attempt)
        if value is None:raise ValueError('Grouped trial missing')
        validate_reused_result(value,job,metas[rid],old_priors[rid]['events_sha256'],smoke=(stage==SMOKE_STAGE))
        out.append(value)
    verify_prefill_and_smoke_group(out,stage)
    return {'request_id':rid,'attempt_id':attempt,'receipt':str(path.relative_to(ROOT)),
            'receipt_sha256':sha_file(path),'trials':entries,'results':out}


def _measure_one_inner(job,model,tokenizer,layout,plan,cap,move,index,history_by_id,rows,metas,guard,
                 *,identity,execution,warmup=False,smoke_reference=None,smoke_prediction_reference=None):
    import sys
    import torch
    from safetensors import safe_open
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext,allocate_expert_cache
    from .selected_layer_first_observer import SelectedLayerLocalFirst
    from .deepseek_layer_distance_real_smoke import cleanup_unclosed_cache,ZTriggerVerifier
    from .deepseek_layer_distance_adapter_v2 import (LayerDistancePhaseHooks,PhaseAwarePrefetchProxy,
        layer_distance_cached_experts_forward)
    from .deepseek_13gb_native_smoke_v5 import TraceVerifier
    policy=job['policy'];rid=job['request_id'];limit=POLICIES[policy];layers_enabled=policy_layers(policy);row=rows[rid];meta=metas[rid]
    check_smoke_callback(limit,smoke_reference,smoke_prediction_reference)
    expected=meta['generated_token_ids'];maximum=(SMOKE_STEPS+1 if smoke_reference is not None else 4 if warmup else 65)
    torch.cuda.synchronize();guard();torch.cuda.reset_peak_memory_stats()
    mem_before=rss();before_alloc=int(torch.cuda.memory_allocated());before_res=int(torch.cuda.memory_reserved())
    t0=time.perf_counter_ns();ids=tokenizer.encode(row['prompt'],add_special_tokens=True,truncation=False)
    if ids!=meta['input_ids'] or len(ids)!=meta['prompt_length']:
        raise ValueError('Real tokenizer does not reproduce saved input IDs')
    t_tokenized=time.perf_counter_ns();check_lease(guard.lease_path)
    cache=None;observer=None;verifier=None
    try:
        cache,_=allocate_expert_cache(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,
                                       move_receipt=move,observe=guard)
        base_ref=weakref.ref(cache)
        slot_refs=[weakref.ref(value) for slot in cache._slots for value in slot.value]
        if policy in SEGMENTED_POLICIES:
            base=cache;cache=adopt_empty_segmented_cache(base,observe=guard,
                bounded=(policy=='bounded_local1'),prior0=FIXED_PRIOR,
                smoke_audit=(policy=='bounded_local1' and smoke_reference is not None));del base
        cache_ref=weakref.ref(cache)
        if cache._by_key:raise RuntimeError('Each prefill must start with a cold cache')
        if policy=='bounded_local1' and cache.profile_diagnostics:
            raise ValueError('Per-choice diagnostics must be disabled for main timing')
        cache_setup_ns=time.perf_counter_ns()-t_tokenized
        t_predictor=time.perf_counter_ns()
        predictor=index.for_request({'id':rid,'document_group':history_by_id[rid]['document_group']},capacity=64)
        predictor_view_ns=time.perf_counter_ns()-t_predictor
        predictor_memory={'offline_bytes':array_bytes(predictor.offline),'online_bytes':array_bytes(predictor.online)}
        t_hooks=time.perf_counter_ns();tokens=[];token_rows=[];past=None;events=[];native_events=[];smoke_counts=None
        inputs=torch.tensor([ids],dtype=torch.long,device='cuda:0');mask=torch.ones_like(inputs)
        with torch.inference_mode(),BoundedPhaseHooks(model,cache,observe=guard,
                                                      smoke_trace=(smoke_reference is not None)) as phase:
            def runner(experts,layer,hidden,actual_ids,actual_weights,real_cache):
                return layer_distance_cached_experts_forward(experts,layer,hidden,actual_ids,actual_weights,
                                                            real_cache,controller=phase)
            if smoke_reference is not None:
                zaudit=ZTriggerVerifier(model,smoke_reference,phase,observe=guard).__enter__()
            else:zaudit=None
            try:
                proxy=PhaseAwarePrefetchProxy(cache,phase)
                class SelectedObserver(SelectedLayerLocalFirst):
                    def first(self,target,z):
                        if zaudit is not None and self.step is not None and target in self.selected:
                            zaudit.first(target,z)
                        return super().first(target,z)
                observer=SelectedObserver(predictor,proxy,layers=layers_enabled,observe=guard,
                    check_prediction=smoke_prediction_reference).attach(model)
                layer1=[]
                def capture_layer1(_module,_args,output):
                    if observer is None or observer.step is None:return
                    if not isinstance(output,tuple) or len(output)!=3:raise ValueError('Native layer1 Gate signature differs')
                    layer1.append({'step':observer.step,'layer':1,'native_ids':observer._ids(output[2])})
                factory=(lambda:TraceVerifier(model,smoke_reference,decode_steps=SMOKE_STEPS,observe=guard)) if smoke_reference is not None else None
                with native_hook_scope(model.model.layers[1].mlp.gate,capture_layer1,observer,factory) as verifier:
                    hook_setup_ns=time.perf_counter_ns()-t_hooks
                    with CachedExpertForwardContext(model,cache,layout=layout,runner=runner):
                        t_prefill=time.perf_counter_ns();phase.begin_forward('prefill')
                        output=model(input_ids=inputs,attention_mask=mask,use_cache=True);past=output.past_key_values
                        phase.end_forward();first=int(output.logits[:,-1,:].argmax(dim=-1).item())
                        prefill_end=time.perf_counter_ns()
                        if past is None or past.get_seq_length()!=len(ids) or first!=expected[0]:
                            raise ValueError('Prefill cache or greedy token differs')
                        tokens.append(first);prefill_stats=dict(cache.stats);resident_after_prefill=len(cache._by_key)
                        if (not resident_after_prefill or cache.stats['prefetch_started']
                                or cache.stats['prefetch_skipped']):
                            raise RuntimeError('Prefill cache or no-prediction invariant failed')
                        prefill_cache_signature=prefill_signature(cache)
                        eos=model.generation_config.eos_token_id
                        eos_ids=set(eos if isinstance(eos,(list,tuple)) else [eos]) if eos is not None else set()
                        transport_before=cache.transport.started
                        t_decode=time.perf_counter_ns();step=0
                        while len(tokens)<maximum and tokens[-1] not in eos_ids:
                            guard();stats_before=dict(cache.stats);t_step=time.perf_counter_ns()
                            if verifier is not None:verifier.step=step
                            if zaudit is not None:zaudit.step=step
                            observer.begin_decode(step);token=torch.tensor([[tokens[-1]]],dtype=torch.long,device='cuda:0')
                            mask=torch.ones((1,len(ids)+step+1),dtype=torch.long,device='cuda:0')
                            if policy=='bounded_local1':cache.begin_decode_token(step)
                            phase.begin_forward('decode')
                            output=model(input_ids=token,attention_mask=mask,past_key_values=past,use_cache=True)
                            past=output.past_key_values;phase.end_forward()
                            if past is None or past.get_seq_length()!=len(ids)+step+1:
                                raise ValueError('Decode cache length differs')
                            generated=int(output.logits[:,-1,:].argmax(dim=-1).item())
                            if step+1>=len(expected) or generated!=expected[step+1]:
                                raise ValueError('Greedy generated token differs from saved reference')
                            tokens.append(generated);t_maintain=time.perf_counter_ns();parts=observer.finish_decode()
                            started_commit=time.perf_counter_ns()
                            if policy=='bounded_local1':
                                cache.commit_native_token()
                                if cache.completed_tokens!=step+1:raise ValueError('Bounded history commit differs')
                            elapsed_commit=time.perf_counter_ns()-started_commit
                            bounded_commit_ns=elapsed_commit if policy=='bounded_local1' else None
                            maintenance_ns=time.perf_counter_ns()-t_maintain
                            stats=cache_stats_delta(stats_before,cache.stats)
                            if stats['demand_hits']+stats['demand_misses']!=26*6:
                                raise RuntimeError('Native expert demand differs from 26 x Top6')
                            token_row={'decode_step':step,'token_wall_ns':time.perf_counter_ns()-t_step,
                                'prediction_cpu_ready_sum_ns':sum(x['prediction_cpu_ready_ns'] for x in parts),
                                'prefetch_submit_sum_ns':sum(x['prefetch_submission_ns'] for x in parts),
                                'history_commit_ns':maintenance_ns,'bounded_commit_ns':bounded_commit_ns,
                                'native_expert_demand':stats}
                            token_row['bounded_delta']=({name:cache.stats[name]-stats_before[name] for name in BOUNDED_STATS}
                                                        if policy=='bounded_local1' else None)
                            if verifier is not None:token_row['cache_state_signature']=prefill_signature(cache)
                            token_rows.append(token_row)
                            if observer.completed_native is None or set(observer.completed_native)!=set(range(2,27)):
                                raise ValueError('Native gate coverage incomplete')
                            native_events.extend({'step':step,'layer':layer,'native_ids':ids}
                                                 for layer,ids in sorted(observer.completed_native.items()))
                            events.extend(parts);step+=1
                        torch.cuda.synchronize();decode_end=time.perf_counter_ns()
                        if phase.decode_forwards!=step:raise ValueError('Phase decode coverage differs')
                        if verifier is not None:
                            verifier.step=None;zaudit.step=None;smoke_counts=verifier.validate()
                            if (len(events)!=SMOKE_STEPS*len(layers_enabled) or len(smoke_prediction_reference.seen)!=SMOKE_STEPS*len(layers_enabled)
                                    or len(zaudit.norm_coords)!=SMOKE_STEPS*25 or len(zaudit.first_coords)!=SMOKE_STEPS*len(layers_enabled)):
                                raise RuntimeError('Incomplete exact E0/old prediction smoke checks')
                        if policy in SEGMENTED_POLICIES:cache.assert_consistent()
                verifier=None;observer=None
            finally:
                if zaudit is not None:zaudit.__exit__(None,None,None)
        text=tokenizer.decode(tokens,skip_special_tokens=True);finished=time.perf_counter_ns()
        if tokens!=expected[:len(tokens)]:raise ValueError('Generated token sequence mismatch')
        if not warmup and (tokens!=expected or stop_reason(tokens,eos_ids,maximum)!=meta['stop_reason']):
            raise ValueError('Full token sequence or stopping reason differs')
        # Only after all model forward work and after the measured wall, inspect
        # the saved per-layer gate IDs; saved truth never enters the predictor.
        # _records entries need not expose the trace path, so use the immutable manifest.
        source=next(x for x in read_json(MANIFEST)['traces'] if x['id']==rid)
        with safe_open(source['trace_path'],framework='pt',device='cpu') as handle:
            reference_ids=handle.get_tensor('expert_ids')[:step].tolist()
        native_events.extend(layer1)
        verify_native_events(native_events,reference_ids,step)
        from .five_core_live import _prediction_reference
        old=_prediction_reference(SOURCE,rid,'local_first',maximum=step)
        verify_old_events(events,old.expected,step,layers=layers_enabled)
        stats_total=cache_stats_delta({x:0 for x in STATS},cache.stats)
        accounting=validate_prediction_accounting(events,prefill_stats,cache.stats,
            transport_before,cache.transport.started,steps=step,layers=layers_enabled)
        if int(torch.cuda.max_memory_reserved())>cap.stored_limit_bytes:
            raise RuntimeError('PyTorch allocator peak exceeds checked cap')
        result={'job':job,'tokens_equal_saved':True,'native_gate_ids_equal_saved':True,
            'old_local_full_event_checks':len(events),'old_local_full_events_sha256':old.events_sha256,
            'enabled_target_layers':list(layers_enabled),'native_events':native_events,
            'smoke_layer_states':phase.smoke_layer_states if smoke_reference is not None else None,
            'generated_token_ids':tokens,'generated_text':text,
            'stop_reason':'warmup_prefix' if warmup else meta['stop_reason'],
            'native_bitwise_smoke_counts':smoke_counts,
            'true_e0_smoke_checks':None if zaudit is None else len(zaudit.first_coords),
            'old_local_prediction_checks':None if smoke_prediction_reference is None else len(smoke_prediction_reference.seen),
            'old_local_events_sha256':None if smoke_prediction_reference is None else smoke_prediction_reference.events_sha256,
            'expert_adapter':'layer_distance_phase_actual_gate','prefetch_interface':'phase_singleton',
            'segment_stats':({name:cache.stats[name] for name in ('segment_promotions','segment_demotions',
                'probation_evictions','protected_evictions')} if policy in SEGMENTED_POLICIES else None),
            'bounded_stats':({name:cache.stats[name] for name in BOUNDED_STATS} if policy=='bounded_local1' else None),
            'bounded_decode_stats':({name:cache.stats[name]-prefill_stats[name] for name in BOUNDED_STATS}
                                    if policy=='bounded_local1' else None),
            'bounded_history_memory':(cache.history_memory_bytes() if policy=='bounded_local1' else None),
            'bounded_smoke_score_audit':({'checked':cache.smoke_score_checks,'nonblocking_busy_skips':cache.smoke_busy_skips,
                 'min_abs_margin_to_13':cache.smoke_margin_min_abs,'exact_boundary_count':cache.smoke_exact_boundary,
                 'min_completed_tokens':cache.smoke_min_completed_tokens,'max_completed_tokens':cache.smoke_max_completed_tokens,
                 'events':cache.smoke_score_events}
                if policy=='bounded_local1' and smoke_reference is not None else None),
            'bounded_choice_time_ns':None,
            'bounded_choice_time_scope':'not measured in main timing; optional diagnostics disabled in all arms',
            'request_wall_ns':finished-t0,'tokenize_ns':t_tokenized-t0,'cache_setup_ns':cache_setup_ns,
            'request_predictor_view_ns':predictor_view_ns,'hook_setup_ns':hook_setup_ns,
            'prefill_ns':prefill_end-t_prefill,'decode_ns':decode_end-t_decode,'decode_forwards':step,
            'prefill_cache_signature':prefill_cache_signature,
            'post_decode_to_text_ready_ns':finished-decode_end,'resident_after_prefill':resident_after_prefill,
            'prefill_expert_demand':cache_stats_delta({x:0 for x in STATS},prefill_stats),
            'decode_expert_demand':cache_stats_delta(prefill_stats,cache.stats),'all_expert_demand':stats_total,
            'token_rows':token_rows,'prediction_events':events,'request_predictor_memory':predictor_memory,
            'prediction_accounting':accounting,
            'cpu_before':mem_before,'cpu_after':rss(),'gpu_before':{'allocated':before_alloc,'reserved':before_res},
            'gpu_after':{'allocated':int(torch.cuda.memory_allocated()),'reserved':int(torch.cuda.memory_reserved()),
                'peak_allocated':int(torch.cuda.max_memory_allocated()),'peak_reserved':int(torch.cuda.max_memory_reserved())}}
        return result,base_ref,cache_ref,slot_refs
    finally:
        try:
            if verifier is not None:verifier.__exit__(None,None,None)
            if observer is not None:observer.detach()
        finally:
            active_error=sys.exc_info()[1];was_open=cache is not None and not cache.closed
            try:cleanup_unclosed_cache(cache)
            except BaseException as cleanup_error:
                if active_error is not None:
                    active_error.add_note('Expert cache abort failed: '+repr(cleanup_error))
                    raise active_error from cleanup_error
                raise
            if was_open and active_error is None:
                raise RuntimeError('Expert context left an unclosed cache')


def _measure_one(job,*args,**kwargs):
    """Keep each request in a scoped arm; prove old cache slots released."""
    import torch
    if len(args)<11 or not callable(args[-1]):raise ValueError('Live resource guard required')
    guard=args[-1];guard();torch.cuda.synchronize()
    before_alloc=int(torch.cuda.memory_allocated());before_reserved=int(torch.cuda.memory_reserved())
    result,base_ref,cache_ref,slot_refs=_measure_one_inner(job,*args,**kwargs)
    started=time.perf_counter_ns();collected=gc.collect();torch.cuda.synchronize();guard()
    after_alloc=int(torch.cuda.memory_allocated());after_reserved=int(torch.cuda.memory_reserved())
    result['resource_release']=verify_resource_release(job['policy'],base_ref,cache_ref,slot_refs,
        before_alloc,after_alloc,before_reserved,after_reserved,collected)
    result['release_check_ns']=time.perf_counter_ns()-started
    return result


def run(job):
    global FIXED_PRIOR
    stage=job.get('stage')
    if (stage not in (SMOKE_STAGE,STAGE) or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()
            or job.get('model_revision')!=REVISION or not job.get('identity')):
        raise ValueError('Expected dedicated guarded real-request timing job')
    record=read_json(job['run_config_path']);verify(record,ROOT)
    if record.get('identity')!=job['identity']:raise ValueError('Frozen timing identity differs')
    FIXED_PRIOR=bind_training_prior(record)
    _,execution,_,_=validate_config(record['config']);check_lease(job['lease_path']);budget(64<<20,execution=execution)
    manifest,rows,metas,ids=validate_sources(record);cap_prior=validate_cap_probe_prior(record)
    segmented_prior=validate_segmented_prior(record)
    distance_prior=validate_distance_prior(record)
    prediction_prior=validate_prediction_reference(record,ids[0],manifest)
    from .rank6_admission_timing import validate_all_prediction_references
    full_prediction_priors=validate_all_prediction_references(record,manifest,ids)
    policies=job.get('policies',['segmented_demand','segmented_local1','bounded_local1']);rounds=job.get('rounds',3)
    formal_jobs=schedule(ids,policies,rounds=rounds,seed=17)
    if stage==SMOKE_STAGE:
        jobs=[{'request_id':ids[0],'round':0,'policy':policy} for policy in policies]
    else:
        from .local_single_pipeline import check_stage
        if not check_stage(ROOT,SMOKE_STAGE,job['identity']):
            raise ValueError('Three-arm smoke stage was not committed by controller')
        check_worker_receipt(ROOT,SMOKE_STAGE,job['identity'])
        smoke=read_json(ROOT/SMOKE_STAGE/'summary.json')
        if (smoke.get('passed') is not True or smoke.get('scope_tag')!='short_smoke_not_benchmark'
                or smoke.get('trial_count')!=len(policies)):
            raise ValueError('Matching short real-model timing smoke has not passed')
        wanted={'attention':SMOKE_STEPS*27,'ffn':SMOKE_STEPS*27,'residual':SMOKE_STEPS*26,
                'router_logits':SMOKE_STEPS*26,'expert_weights':SMOKE_STEPS*26,'expert_ids':SMOKE_STEPS*26}
        smoke_jobs=[{'request_id':ids[0],'round':0,'policy':policy} for policy in policies]
        smoke_group=load_request_group(SMOKE_STAGE,ids[0],smoke_jobs,job['identity'],metas,full_prediction_priors)
        if smoke_group is None:raise ValueError('Same-attempt three-arm smoke group missing')
        for smoke_row in smoke_group['results']:
            enabled=policy_layers(smoke_row['job']['policy'])
            if (smoke_row.get('native_bitwise_smoke_counts')!=wanted
                    or smoke_row.get('true_e0_smoke_checks')!=SMOKE_STEPS*len(enabled)
                    or smoke_row.get('old_local_prediction_checks')!=SMOKE_STEPS*len(enabled)
                    or smoke_row.get('old_local_events_sha256')!=prediction_prior['events_sha256']):
                raise ValueError('Three-arm native/LocalFirst smoke equivalence incomplete')
        jobs=formal_jobs
    from .cache_transfer_probe import nvml_snapshot,enforce_device_limit
    from .deepseek_13gb_assembly_v2 import MemoryPlan,configure_allocator_cap,load_fixed_deepseek_cpu,move_nonrouted_to_cuda
    process_samples=ProcessSamples()
    device_samples=DeviceSamples(nvml_snapshot)
    guard=SampledMemoryGuard(device_samples,enforce_device_limit,job['lease_path'],
        process_snapshot=process_samples,fault_path=ROOT/(stage+'_fatal.json')).start()
    try:
        import torch
        from .history_capture_v2 import GateBank,runtime_precision
        from .five_core_live import _records,_prediction_reference
        from .safe_local_index import SafeSharedLocalIndex
        from .deepseek_13gb_local_prefetch import verify_gatebank_against_native
        if torch.__version__!='2.11.0+cu130' or torch.version.cuda!='13.0':raise ValueError('Pinned runtime differs')
        if any(runtime_precision()!=metas[r]['identity']['binding']['precision'] for r in ids):
            raise ValueError('Precision differs from saved reference')
        plan=MemoryPlan(fixed_nonrouted_bytes=3_000_000_000,per_expert_bytes=EXPERT_BYTES,expert_slots=320,
            pinned_staging_slots=2,external_context_reserve=2_000_000_000,kv_reserve=900_000_000,
            workspace_reserve=800_000_000,prediction_reserve=300_000_000,allocator_slack=400_000_000,
            total_gpu_limit=TOTAL_LIMIT_BYTES)
        setup_start=time.perf_counter_ns();cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,
            expected_torch_git=cap_prior['torch_git_commit'])
        torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize('cuda:0')
        binding=verify_current_cuda_uuid(torch,guard.latest['uuid'])
        if cap.physical_bytes!=cap_prior['device_total_bytes'] or binding['cuda_uuid']!=cap_prior['cuda_uuid']:
            raise ValueError('GPU identity differs from allocator probe')
        torch.manual_seed(17)
        model,tokenizer,layout,proof=load_fixed_deepseek_cpu(job['model_path'],revision=REVISION,
                                                              plan=plan,allocator_receipt=cap)
        move=move_nonrouted_to_cuda(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,observe=guard)
        history=_records(manifest,'local_first',SOURCE);history_by_id={r['id']:r for r in history}
        gatebank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
        gate_audit=verify_gatebank_against_native(model,gatebank,observe=guard)
        index=SafeSharedLocalIndex(history,gatebank,lease_path=job['lease_path'])
        smoke_reference=None
        if stage==SMOKE_STAGE:
            from safetensors import safe_open
            item=next(x for x in manifest['traces'] if x['id']==ids[0])
            with safe_open(item['trace_path'],framework='pt',device='cpu') as handle:
                names=('a','ffn','router_residual','router_logits','expert_weights','expert_ids',
                       'decode_steps','input_token_ids','next_token_ids')
                if not set(names)<=set(handle.keys()):raise ValueError('Smoke native reference is incomplete')
                smoke_reference={name:handle.get_tensor(name)[:SMOKE_STEPS].contiguous() for name in names}
            if (smoke_reference['decode_steps'].tolist()!=list(range(SMOKE_STEPS))
                    or smoke_reference['input_token_ids'].tolist()!=metas[ids[0]]['generated_token_ids'][:SMOKE_STEPS]
                    or smoke_reference['next_token_ids'].tolist()!=metas[ids[0]]['generated_token_ids'][1:SMOKE_STEPS+1]):
                raise ValueError('Smoke native reference coordinates differ')
        setup={'identity':job['identity'],'setup_ns':time.perf_counter_ns()-setup_start,'model_proof':proof,
            'cuda_nvml_device_binding':binding,'allocator_cap':vars(cap),'memory_plan':vars(plan),
            'segmented_smoke_prior':segmented_prior,'distance_smoke_prior':distance_prior,
            'smoke_prediction_prior':prediction_prior,'full_prediction_priors':full_prediction_priors,
            'gatebank_audit':gate_audit,'runtime_precision':runtime_precision(),'policies':policies,
            'fixed_prior_sha256':sha_file(PRIOR_ROOT/'prior.json'),
            'schedule':jobs,'rounds':rounds,'seed':17,'history_requests':len(history),
            'memory_after_setup':{'cpu':rss(),'gpu_allocated_bytes':int(torch.cuda.memory_allocated()),
                'gpu_reserved_bytes':int(torch.cuda.memory_reserved()),
                'raw_history_bytes':sum(int(r[k].numel()*r[k].element_size()) for r in history for k in ('a','ffn')),
                'shared_index_bytes':array_bytes(index.keys),
                'cache_payload_bytes':plan.cache_payload_bytes,
                'pinned_staging_payload_bytes':plan.pinned_staging_payload_bytes},
            'memory_scope':'13e9 target; NVML device-wide finite-rate sampling is not a hard process limit'}
        atomic_json(ROOT/stage/'setup.json',setup)
        # Warm each policy on a fresh cache; warmup is not a measured request.
        warm_start=time.perf_counter_ns()
        if stage==STAGE:
            for policy in policies:
                _measure_one({'request_id':ids[0],'round':-1,'policy':policy},model,tokenizer,layout,plan,cap,move,
                    index,history_by_id,rows,metas,guard,identity=job['identity'],execution=execution,warmup=True)
        warm_ns=time.perf_counter_ns()-warm_start
        completed=[];trial_results=[];request_groups=[];stage_start=time.perf_counter_ns()
        attempt_id=uuid.uuid4().hex
        # Each entire 9-trial request group must use a single model worker.
        # Incomplete groups from an earlier attempt are immutable evidence but
        # are never reused in a later attempt's paired result.
        request_ids=list(dict.fromkeys(t['request_id'] for t in jobs))
        for rid in request_ids:
            group_jobs=[t for t in jobs if t['request_id']==rid]
            expected_group_size=3 if stage==SMOKE_STAGE else 9
            if len(group_jobs)!=expected_group_size:
                raise ValueError('Unexpected request group size')
            guard();check_lease(job['lease_path']);budget(4<<20,execution=execution)
            group=load_request_group(stage,rid,group_jobs,job['identity'],metas,full_prediction_priors)
            if group is None:
                entries=[]
                for trial in group_jobs:
                    guard();check_lease(job['lease_path']);budget(4<<20,execution=execution)
                    folder=ROOT/stage/'attempts'/attempt_id/'trials'/trial_key(trial)
                    if folder.exists():raise ValueError('Fresh attempt trial path already exists')
                    interval_start=time.monotonic_ns()
                    device_index=len(device_samples.samples);process_index=len(process_samples.samples)
                    comparison=(_prediction_reference(SOURCE,ids[0],'local_first',maximum=SMOKE_STEPS)
                                if stage==SMOKE_STAGE else None)
                    result=_measure_one(trial,model,tokenizer,layout,plan,cap,move,index,history_by_id,
                        rows,metas,guard,identity=job['identity'],execution=execution,
                        warmup=(stage==SMOKE_STAGE),smoke_reference=smoke_reference,
                        smoke_prediction_reference=comparison)
                    result['attempt_id']=attempt_id
                    interval_end=time.monotonic_ns()
                    samples={'job':trial,'attempt_id':attempt_id,
                        'trial_monotonic_start_ns':interval_start,'trial_monotonic_end_ns':interval_end,
                        'scope':'NVML device and all visible compute PID samples; host/container PID mapping not assumed',
                        'device_samples':[x for x in device_samples.samples[device_index:]
                                          if interval_start<=x['sample_monotonic_ns']<=interval_end],
                        'process_samples':[x for x in process_samples.samples[process_index:]
                                           if interval_start<=x['sample_monotonic_ns']<=interval_end]}
                    check_memory_samples(samples,trial)
                    validate_reused_result(result,trial,metas[rid],full_prediction_priors[rid]['events_sha256'],
                                           smoke=(stage==SMOKE_STAGE))
                    check_lease(job['lease_path']);budget(2<<20,execution=execution)
                    atomic_json(folder/'memory_samples.json',samples)
                    atomic_json(folder/'trial.json',result)
                    atomic_json(folder/'complete.json',{'passed':True,'identity':job['identity'],'job':trial,
                        'attempt_id':attempt_id,'trial_sha256':sha_file(folder/'trial.json'),
                        'memory_sha256':sha_file(folder/'memory_samples.json'),'completed_at':now()})
                    entries.append({'job':trial,'receipt':str((folder/'complete.json').relative_to(ROOT)),
                                    'receipt_sha256':sha_file(folder/'complete.json')})
                marker=request_group_path(stage,rid)
                if marker.exists():raise ValueError('Request group marker appeared unexpectedly')
                check_lease(job['lease_path']);budget(1<<20,execution=execution)
                atomic_json(marker,{'passed':True,'identity':job['identity'],'request_id':rid,
                    'attempt_id':attempt_id,'trials':entries,'completed_at':now()})
                group=load_request_group(stage,rid,group_jobs,job['identity'],metas,full_prediction_priors)
                if group is None:raise RuntimeError('Complete request group did not commit')
            completed.extend(group['trials']);trial_results.extend(group['results'])
            request_groups.append({k:group[k] for k in ('request_id','attempt_id','receipt','receipt_sha256')})
        sampled=guard.stop();summary=ROOT/stage/'summary.json'
        process_path=ROOT/stage/'nvml_process_samples.json'
        atomic_json(process_path,{'scope':'current worker attempt only; NVML compute process and device lists; '
                                   'PID namespace mapping not assumed; every completed trial has its own sample file',
                                  'process_samples':process_samples.samples,'device_samples':device_samples.samples})
        table=ROOT/stage/'timing_trials.csv';table_rows=trial_table_rows(trial_results)
        if not table_rows:raise RuntimeError('No complete timing trials')
        atomic_csv(table,list(table_rows[0]),table_rows)
        atomic_json(summary,{'passed':True,'identity':job['identity'],'trial_count':len(completed),
            'trials':completed,'request_groups':request_groups,'current_attempt_id':attempt_id,
            'warmup_ns':warm_ns,'stage_run_ns':time.perf_counter_ns()-stage_start,
            'scope_tag':'short_smoke_not_benchmark' if stage==SMOKE_STAGE else 'formal_full_requests',
            'warmup_scope':('three decode forwards per policy; not proof of timing stability' if stage==STAGE
                            else 'no separate warmup; smoke has seventeen decode forwards'),
            'per_trial_memory_coverage':{'verified_trials':len(completed),
                'device_and_process_samples_sha_verified':True,
                'resume_policy':'each completed trial owns a separate immutable memory sample file'},
            'sampled_memory':sampled,
            'scope':'Each request group uses one model worker; groups may resume in distinct attempts. '
                    'Cold expert cache before each prefill; prefill-warmed cache for decode',
            'latency_scope':'tokenization through decoded text after cache/forward work; includes cache allocation, '
                'per-request history view, hooks, safety guard checks, event accounting, saved-token validation '
                'and required synchronization',
            'cache_policy_scope':'All three arms use segmented192 prefill and the same phase adapter and actual native Gate; '
                'bounded_local1 applies bounded probation eviction after 16 complete decode tokens; no demand overlap',
            'bounded_counter_scope':'A non-LRU choice is a victim-selection attempt; a busy victim or staging skip may prevent actual eviction. '
                'Per-choice timing and temporary memory diagnostics are disabled in the main timing and are unmeasured.',
            'none_scope':'segmented_demand still captures Local-required attention a[1..26] and FFN/MoE m[0..25] and builds online history, but calls no predictor.first; '
                'it is a controlled no-prediction arm, not a no-predictor best-case baseline',
            'selection_scope':'Fixed bounded prior from 45 native histories excludes all five evaluation document groups; '
                'five requests have been inspected previously and frozen LocalFirst libraries overlap; exploratory only',
            'cross_experiment_note':'Only three arms in this worker are paired; do not combine with other workers'})
        check_lease(job['lease_path']);budget(16<<20,execution=execution)
        outputs={str(summary.relative_to(ROOT)):sha_file(summary),str((ROOT/stage/'setup.json').relative_to(ROOT)):sha_file(ROOT/stage/'setup.json')}
        outputs[str(process_path.relative_to(ROOT))]=sha_file(process_path);outputs[str(table.relative_to(ROOT))]=sha_file(table)
        for group in request_groups:
            outputs[group['receipt']]=group['receipt_sha256']
        for item in completed:
            outputs[item['receipt']]=item['receipt_sha256']
            data=(ROOT/item['receipt']).parent/'trial.json'
            outputs[str(data.relative_to(ROOT))]=sha_file(data)
            memory=(ROOT/item['receipt']).parent/'memory_samples.json'
            outputs[str(memory.relative_to(ROOT))]=sha_file(memory)
        atomic_json(ROOT/'receipts'/(stage+'.json'),{'passed':True,'stage':stage,'identity':job['identity'],
                    'completed_at':now(),'outputs':outputs})
    finally:
        guard.stop_event.set()
        if guard.thread is not None:guard.thread.join(timeout=10)
        if guard.watchdog is not None:guard.watchdog.join(timeout=10)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',required=True)
    run(read_json(p.parse_args().job))


if __name__=='__main__':main()
