"""Resumable real-request four-arm grouped expert-cache timing worker.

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
import os
import random
import resource
import tempfile
import time
from pathlib import Path

from .common import atomic_json, check_lease, now, read_json, sha_file
from .local_single_pipeline import REVISION, budget, check_worker_receipt, validate_config, verify
from .deepseek_13gb_native_smoke_v5 import (TOTAL_LIMIT_BYTES, EXPERT_BYTES, SampledMemoryGuard,
    nvml_compute_processes, validate_cap_probe_prior)
from .cuda_driver_uuid import verify_current_cuda_uuid

ROOT = Path('/opt/moe/data/results/deepseek_13gb_demand_overlap_timing_v1')
STAGE = 'paired_overlap_timing'
SMOKE_STAGE = 'paired_overlap_smoke'
SOURCE = Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
MANIFEST = SOURCE/'source_manifest.json'
SMOKE_ROOT = Path('/opt/moe/data/results/deepseek_13gb_local_prefetch_smoke_v2')
LOCAL_PRIOR_STAGE = 'local_first_prefetch_smoke'
POLICIES = {'segmented_local1_off':1,'segmented_local1_on':1}
SEGMENTED_POLICIES = frozenset(POLICIES)
SEGMENTED_ROOT = Path('/opt/moe/data/results/deepseek_13gb_segmented_smoke_v1')
SEGMENTED_STAGE = 'segmented_192_smoke'
STATS = ('demand_hits','demand_inflight_hits','demand_misses','prefetch_started',
         'prefetch_skipped','evictions','transfer_waits')
SMOKE_REQUEST_ID = 'gsm8k:test:642'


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


def validate_demand_smoke(record):
    """Fail closed until the independent real-model demand smoke is committed."""
    from .local_single_pipeline import check_stage
    from .deepseek_13gb_demand_overlap_smoke import ROOT as prior_root, STAGE as prior_stage
    path=prior_root/'run_config.json'
    prior=read_json(path);verify(prior,prior_root)
    if not check_stage(prior_root,prior_stage,prior['identity']):
        raise ValueError('Actual-demand overlap real-model smoke has not passed')
    for item in (path,prior_root/'stages'/(prior_stage+'.json'),
                 prior_root/'receipts'/(prior_stage+'.json'),prior_root/prior_stage/'summary.json'):
        if item.is_symlink() or record.get('inputs',{}).get(str(item))!=sha_file(item):
            raise ValueError('Actual-demand smoke prerequisite is not SHA-bound: '+str(item))
    summary=read_json(prior_root/prior_stage/'summary.json')
    rows=summary.get('policies')
    expected={'attention':81,'ffn':81,'residual':78,'router_logits':78,'expert_weights':78,'expert_ids':78}
    if (summary.get('passed') is not True or summary.get('identity')!=prior['identity']
            or summary.get('cuda_nvml_device_binding',{}).get('matched') is not True
            or not isinstance(rows,list) or len(rows)!=4
            or {x.get('policy') for x in rows}!={'lru','lru_local1','segmented192','segmented192_local1'}):
        raise ValueError('Real-model overlap smoke identity/coverage differs')
    for row in rows:
        if (row.get('native_bitwise_counts')!=expected
                or row.get('native_residual_arithmetic',{}).get('residual_addition_checks')!=162
                or row.get('prefill_moe_calls')!=26 or row.get('cold_before_prefill') is not True
                or row.get('generated_token_ids')!=rows[0].get('generated_token_ids')
                or row.get('accounting',{}).get('actual_demand_lookahead',{}).get('started',0)<1
                or (row['policy'].endswith('local1') and row.get('old_local_prediction_checks')!=75)):
            raise ValueError('Real-model overlap smoke has incomplete native or prediction evidence')
    return {'identity':prior['identity'],'summary_sha256':sha_file(prior_root/prior_stage/'summary.json')}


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


def schedule(ids, policies, rounds=4, seed=17):
    if (not isinstance(ids,list) or len(ids)!=5 or len(set(ids))!=5
            or not isinstance(policies,list) or len(policies)!=2 or set(policies)!=set(POLICIES)
            or type(rounds) is not int or rounds!=4 or type(seed) is not int):
        raise ValueError('Expected five unique requests, both policies, and four rounds')
    order=policies[:];random.Random(seed).shuffle(order);result=[]
    for r in range(rounds):
        for i,rid in enumerate(ids):
            offset=(r+i)%len(order)
            for policy in order[offset:]+order[:offset]:
                result.append({'request_id':rid,'round':r,'policy':policy})
    return result


def make_runner(policy, observer, events, grouped, overlap):
    """Inject only actual-Gate overlap; prefill always uses grouped demand."""
    if policy not in POLICIES or not callable(grouped) or not callable(overlap):
        raise ValueError('Invalid timing policy or expert adapter')
    def completed(layer, stats):
        if observer.step is None:
            raise RuntimeError('Overlap fired during prefill')
        events.append({'step':observer.step,'layer':layer,'stats':stats})
    def runner(experts,layer,hidden,actual_ids,actual_weights,real_cache):
        if policy=='segmented_local1_on':
            return overlap(experts,layer,hidden,actual_ids,actual_weights,real_cache,
                           decode=observer.step is not None,on_complete=completed)
        return grouped(experts,layer,hidden,actual_ids,actual_weights,real_cache)
    return runner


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


def checked_trial(folder,identity,job):
    folder=Path(folder);marker=folder/'complete.json'
    if not marker.exists():return None
    if marker.is_symlink():raise ValueError('Completed trial receipt is symbolic')
    receipt=read_json(marker);data=folder/'trial.json';memory=folder/'memory_samples.json'
    if (receipt.get('passed') is not True or receipt.get('identity')!=identity or receipt.get('job')!=job
            or not data.is_file() or data.is_symlink() or receipt.get('trial_sha256')!=sha_file(data)
            or not memory.is_file() or memory.is_symlink() or receipt.get('memory_sha256')!=sha_file(memory)):
        raise ValueError('Completed trial receipt or content differs')
    result=read_json(data)
    if result.get('job')!=job or result.get('tokens_equal_saved') is not True:
        raise ValueError('Completed trial is not a verified full request')
    check_memory_samples(read_json(memory),job)
    return result


def check_memory_samples(value,job):
    if not isinstance(value,dict) or value.get('job')!=job:
        raise ValueError('Memory samples belong to another trial')
    start,end=value.get('trial_monotonic_start_ns'),value.get('trial_monotonic_end_ns')
    if type(start) is not int or type(end) is not int or not 0<start<end:
        raise ValueError('Memory sample timing interval is invalid')
    for key in ('device_samples','process_samples'):
        rows=value.get(key)
        if not isinstance(rows,list) or not rows:
            raise ValueError('A completed trial lacks '+key)
        times=[x.get('sample_monotonic_ns') for x in rows if isinstance(x,dict)]
        if len(times)!=len(rows) or any(type(t) is not int or not start<=t<=end for t in times):
            raise ValueError('Memory sample lies outside its trial interval')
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


def _measure_one(job,model,tokenizer,layout,plan,cap,move,index,history_by_id,rows,metas,guard,
                 *,identity,execution,warmup=False,smoke_reference=None,smoke_prediction_reference=None):
    import torch
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext,allocate_expert_cache
    from .deepseek_13gb_local_prefetch import LocalFirstPrefetch
    from .deepseek_13gb_segmented_smoke import adopt_empty_cache
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    from .deepseek_demand_overlap import demand_overlap_forward
    from .deepseek_13gb_demand_overlap_smoke import validate_policy_counts
    from .deepseek_13gb_grouped_prefetch import GroupedPrefetchProxy
    from .deepseek_13gb_native_smoke_v5 import TraceVerifier
    policy=job['policy'];rid=job['request_id'];limit=POLICIES[policy];row=rows[rid];meta=metas[rid]
    check_smoke_callback(limit,smoke_reference,smoke_prediction_reference)
    expected=meta['generated_token_ids'];maximum=4 if warmup else 65
    torch.cuda.synchronize();guard();torch.cuda.reset_peak_memory_stats()
    mem_before=rss();before_alloc=int(torch.cuda.memory_allocated());before_res=int(torch.cuda.memory_reserved())
    t0=time.perf_counter_ns()
    ids=tokenizer.encode(row['prompt'],add_special_tokens=True,truncation=False)
    if ids!=meta['input_ids'] or len(ids)!=meta['prompt_length']:
        raise ValueError('Real tokenizer does not reproduce saved input IDs')
    t_tokenized=time.perf_counter_ns();check_lease(guard.lease_path)
    cache,_=allocate_expert_cache(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,
                                   move_receipt=move,observe=guard)
    if policy in SEGMENTED_POLICIES:
        base=cache;cache=adopt_empty_cache(base,observe=guard);del base
    if cache._by_key:raise RuntimeError('Each prefill must start with a cold expert cache')
    cache_setup_ns=time.perf_counter_ns()-t_tokenized
    t_predictor=time.perf_counter_ns()
    predictor=index.for_request({'id':rid,'document_group':history_by_id[rid]['document_group']},capacity=64) if limit else None
    predictor_view_ns=time.perf_counter_ns()-t_predictor
    predictor_memory = None if predictor is None else {'offline_bytes':array_bytes(predictor.offline),
                                                         'online_bytes':array_bytes(predictor.online)}
    t_hooks=time.perf_counter_ns()
    observer=LocalFirstPrefetch(predictor,GroupedPrefetchProxy(cache),limit=limit,observe=guard,
                                check_prediction=smoke_prediction_reference).attach(model)
    hook_setup_ns=time.perf_counter_ns()-t_hooks
    tokens=[];token_rows=[];past=None;events=[];overlap_events=[]
    runner=make_runner(policy,observer,overlap_events,grouped_cached_experts_forward,demand_overlap_forward)
    inputs=torch.tensor([ids],dtype=torch.long,device='cuda:0');mask=torch.ones_like(inputs)
    verifier=None;smoke_counts=None
    try:
        if smoke_reference is not None:
            verifier=TraceVerifier(model,smoke_reference,decode_steps=3,observe=guard).__enter__()
        with torch.inference_mode(),CachedExpertForwardContext(model,cache,layout=layout,
                                                               runner=runner):
            t_prefill=time.perf_counter_ns()
            output=model(input_ids=inputs,attention_mask=mask,use_cache=True);past=output.past_key_values
            first=int(output.logits[:,-1,:].argmax(dim=-1).item())
            prefill_end=time.perf_counter_ns()
            if first!=expected[0]:raise ValueError('Prefill generated token differs from saved greedy reference')
            tokens.append(first);prefill_stats=dict(cache.stats);resident_after_prefill=len(cache._by_key)
            if not resident_after_prefill:raise RuntimeError('Prefill did not leave a warm cache')
            eos=model.generation_config.eos_token_id
            eos_ids=set(eos if isinstance(eos,(list,tuple)) else [eos]) if eos is not None else set()
            transport_before=cache.transport.started
            t_decode=time.perf_counter_ns();step=0
            while len(tokens)<maximum and tokens[-1] not in eos_ids:
                guard();stats_before=dict(cache.stats);t_step=time.perf_counter_ns()
                if verifier is not None:verifier.step=step
                observer.begin_decode(step);token=torch.tensor([[tokens[-1]]],dtype=torch.long,device='cuda:0')
                mask=torch.ones((1,len(ids)+step+1),dtype=torch.long,device='cuda:0')
                output=model(input_ids=token,attention_mask=mask,past_key_values=past,use_cache=True)
                past=output.past_key_values;generated=int(output.logits[:,-1,:].argmax(dim=-1).item())
                if step+1>=len(expected) or generated!=expected[step+1]:
                    raise ValueError('Greedy generated token differs from saved reference')
                tokens.append(generated);t_maintain=time.perf_counter_ns();parts=observer.finish_decode()
                maintenance_ns=time.perf_counter_ns()-t_maintain
                event_predict_ns=sum(x['prediction_cpu_ready_ns'] for x in parts)
                event_prefetch_ns=sum(x['prefetch_submission_ns'] for x in parts)
                stats=cache_stats_delta(stats_before,cache.stats)
                if stats['demand_hits']+stats['demand_misses']!=26*6:
                    raise RuntimeError('Single-token native expert demand count differs from 26×Top6')
                token_rows.append({'decode_step':step,'token_wall_ns':time.perf_counter_ns()-t_step,
                    'prediction_cpu_ready_sum_ns':event_predict_ns,'prefetch_submit_sum_ns':event_prefetch_ns,
                    'history_commit_ns':maintenance_ns,'native_expert_demand':stats})
                events.extend(parts);step+=1
            torch.cuda.synchronize();decode_end=time.perf_counter_ns()
            if verifier is not None:
                verifier.step=None;smoke_counts=verifier.validate()
                if limit and len(events)!=75:raise RuntimeError('Incomplete LocalFirst smoke event coverage')
                if limit and len(smoke_prediction_reference.seen)!=75:
                    raise RuntimeError('Incomplete prior LocalFirst per-event equality checks')
                if policy in SEGMENTED_POLICIES:cache.assert_consistent()
        observer.detach();text=tokenizer.decode(tokens,skip_special_tokens=True)
        finished=time.perf_counter_ns()
        if tokens!=expected[:len(tokens)]:raise ValueError('Generated token sequence mismatch')
        if not warmup and (tokens!=expected or stop_reason(tokens,eos_ids,maximum)!=meta['stop_reason']):
            raise ValueError('Full token sequence or stopping reason differs')
        if policy=='segmented_local1_on':
            accounting=validate_policy_counts(1,overlap_events,events,prefill_stats,cache.stats,
                                              transport_before,cache.transport.started,steps=step)
        else:
            if overlap_events or cache.transport.started-transport_before != (
                    cache.stats['demand_misses']-prefill_stats['demand_misses']
                    +cache.stats['prefetch_started']-prefill_stats['prefetch_started']):
                raise RuntimeError('Off-arm native demand/transfer accounting differs')
            accounting={'actual_demand_lookahead':None}
        stats_total=cache_stats_delta({x:0 for x in STATS},cache.stats)
        return {'job':job,'tokens_equal_saved':True,'generated_token_ids':tokens,'generated_text':text,
            'stop_reason':'warmup_prefix' if warmup else meta['stop_reason'],
            'native_bitwise_smoke_counts':smoke_counts,
            'old_local_prediction_checks':None if smoke_prediction_reference is None else len(smoke_prediction_reference.seen),
            'old_local_events_sha256':None if smoke_prediction_reference is None else smoke_prediction_reference.events_sha256,
            'expert_adapter':'actual_gate_demand_overlap' if policy=='segmented_local1_on' else 'grouped_actual_gate',
            'prefetch_interface':'protected_singleton_batch',
            'segment_stats':({name:cache.stats[name] for name in ('segment_promotions','segment_demotions',
                'probation_evictions','protected_evictions')} if policy in SEGMENTED_POLICIES else None),
            'request_wall_ns':finished-t0,'tokenize_ns':t_tokenized-t0,'cache_setup_ns':cache_setup_ns,
            'request_predictor_view_ns':predictor_view_ns,'hook_setup_ns':hook_setup_ns,
            'prefill_ns':prefill_end-t_prefill,'decode_ns':decode_end-t_decode,'decode_forwards':step,
            'post_decode_to_text_ready_ns':finished-decode_end,'resident_after_prefill':resident_after_prefill,
            'prefill_expert_demand':cache_stats_delta({x:0 for x in STATS},prefill_stats),
            'decode_expert_demand':cache_stats_delta(prefill_stats,cache.stats),'all_expert_demand':stats_total,
            'token_rows':token_rows,'prediction_events':events,
            'overlap_events':overlap_events,'overlap_accounting':accounting,
            'request_predictor_memory':predictor_memory,
            'cpu_before':mem_before,'cpu_after':rss(),'gpu_before':{'allocated':before_alloc,'reserved':before_res},
            'gpu_after':{'allocated':int(torch.cuda.memory_allocated()),'reserved':int(torch.cuda.memory_reserved()),
                'peak_allocated':int(torch.cuda.max_memory_allocated()),'peak_reserved':int(torch.cuda.max_memory_reserved())}}
    finally:
        if verifier is not None:verifier.__exit__(None,None,None)
        observer.detach()


def run(job):
    stage=job.get('stage')
    if (stage not in (SMOKE_STAGE,STAGE) or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()
            or job.get('model_revision')!=REVISION or not job.get('identity')):
        raise ValueError('Expected dedicated guarded real-request timing job')
    record=read_json(job['run_config_path']);verify(record,ROOT)
    validate_demand_smoke(record)
    if record.get('identity')!=job['identity']:raise ValueError('Frozen timing identity differs')
    _,execution,_,_=validate_config(record['config']);check_lease(job['lease_path']);budget(64<<20,execution=execution)
    manifest,rows,metas,ids=validate_sources(record);cap_prior=validate_cap_probe_prior(record)
    segmented_prior=validate_segmented_prior(record)
    prediction_prior=validate_prediction_reference(record,ids[0],manifest)
    policies=job.get('policies',['segmented_local1_off','segmented_local1_on']);rounds=job.get('rounds',4)
    formal_jobs=schedule(ids,policies,rounds=rounds,seed=17)
    if stage==SMOKE_STAGE:
        jobs=[{'request_id':ids[0],'round':0,'policy':policy} for policy in policies]
    else:
        check_worker_receipt(ROOT,SMOKE_STAGE,job['identity'])
        smoke=read_json(ROOT/SMOKE_STAGE/'summary.json')
        if (smoke.get('passed') is not True or smoke.get('scope_tag')!='short_smoke_not_benchmark'
                or smoke.get('trial_count')!=len(policies)):
            raise ValueError('Matching short real-model timing smoke has not passed')
        wanted={'attention':81,'ffn':81,'residual':78,'router_logits':78,'expert_weights':78,'expert_ids':78}
        for policy in policies:
            smoke_job={'request_id':ids[0],'round':0,'policy':policy}
            smoke_row=checked_trial(ROOT/SMOKE_STAGE/'trials'/trial_key(smoke_job),job['identity'],smoke_job)
            if smoke_row is None or smoke_row.get('native_bitwise_smoke_counts')!=wanted:
                raise ValueError('A grouped four-arm native bitwise smoke is incomplete')
            if POLICIES[policy] and (smoke_row.get('old_local_prediction_checks')!=75
                    or smoke_row.get('old_local_events_sha256')!=prediction_prior['events_sha256']):
                raise ValueError('A predicted smoke lacks prior per-event equivalence')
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
        from .local_cross_layer_index import SharedLocalIndex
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
        index=SharedLocalIndex(history,gatebank,lease_path=job['lease_path'])
        smoke_reference=None
        if stage==SMOKE_STAGE:
            from safetensors import safe_open
            item=next(x for x in manifest['traces'] if x['id']==ids[0])
            with safe_open(item['trace_path'],framework='pt',device='cpu') as handle:
                names=('a','ffn','router_residual','router_logits','expert_weights','expert_ids',
                       'decode_steps','input_token_ids','next_token_ids')
                if not set(names)<=set(handle.keys()):raise ValueError('Smoke native reference is incomplete')
                smoke_reference={name:handle.get_tensor(name)[:3].contiguous() for name in names}
            if (smoke_reference['decode_steps'].tolist()!=[0,1,2]
                    or smoke_reference['input_token_ids'].tolist()!=metas[ids[0]]['generated_token_ids'][:3]
                    or smoke_reference['next_token_ids'].tolist()!=metas[ids[0]]['generated_token_ids'][1:4]):
                raise ValueError('Smoke native reference coordinates differ')
        setup={'identity':job['identity'],'setup_ns':time.perf_counter_ns()-setup_start,'model_proof':proof,
            'cuda_nvml_device_binding':binding,'allocator_cap':vars(cap),'memory_plan':vars(plan),
            'segmented_smoke_prior':segmented_prior,
            'smoke_prediction_prior':prediction_prior,
            'gatebank_audit':gate_audit,'runtime_precision':runtime_precision(),'policies':policies,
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
        completed=[];trial_results=[];stage_start=time.perf_counter_ns()
        for trial in jobs:
            guard();check_lease(job['lease_path']);budget(4<<20,execution=execution)
            folder=ROOT/stage/'trials'/trial_key(trial)
            prior=checked_trial(folder,job['identity'],trial)
            if prior is None:
                interval_start=time.monotonic_ns();device_index=len(device_samples.samples);process_index=len(process_samples.samples)
                comparison=(_prediction_reference(SOURCE,ids[0],'local_first',maximum=3)
                            if stage==SMOKE_STAGE and POLICIES[trial['policy']] else None)
                result=_measure_one(trial,model,tokenizer,layout,plan,cap,move,index,history_by_id,
                    rows,metas,guard,identity=job['identity'],execution=execution,warmup=(stage==SMOKE_STAGE),
                    smoke_reference=smoke_reference,smoke_prediction_reference=comparison)
                interval_end=time.monotonic_ns()
                samples={'job':trial,'trial_monotonic_start_ns':interval_start,'trial_monotonic_end_ns':interval_end,
                    'scope':'NVML device and all visible compute PID samples; host/container PID mapping not assumed',
                    'device_samples':[x for x in device_samples.samples[device_index:]
                                      if interval_start<=x['sample_monotonic_ns']<=interval_end],
                    'process_samples':[x for x in process_samples.samples[process_index:]
                                       if interval_start<=x['sample_monotonic_ns']<=interval_end]}
                check_memory_samples(samples,trial)
                check_lease(job['lease_path']);budget(2<<20,execution=execution)
                atomic_json(folder/'memory_samples.json',samples)
                atomic_json(folder/'trial.json',result)
                atomic_json(folder/'complete.json',{'passed':True,'identity':job['identity'],'job':trial,
                    'trial_sha256':sha_file(folder/'trial.json'),
                    'memory_sha256':sha_file(folder/'memory_samples.json'),'completed_at':now()})
                prior=result
            trial_results.append(prior)
            completed.append({'job':trial,'receipt':str((folder/'complete.json').relative_to(ROOT)),
                              'receipt_sha256':sha_file(folder/'complete.json')})
        sampled=guard.stop();summary=ROOT/stage/'summary.json'
        process_path=ROOT/stage/'nvml_process_samples.json'
        atomic_json(process_path,{'scope':'current worker attempt only; NVML compute process and device lists; '
                                   'PID namespace mapping not assumed; every completed trial has its own sample file',
                                  'process_samples':process_samples.samples,'device_samples':device_samples.samples})
        table=ROOT/stage/'timing_trials.csv';table_rows=trial_table_rows(trial_results)
        if not table_rows:raise RuntimeError('No complete timing trials')
        atomic_csv(table,list(table_rows[0]),table_rows)
        atomic_json(summary,{'passed':True,'identity':job['identity'],'trial_count':len(completed),
            'trials':completed,'warmup_ns':warm_ns,'stage_run_ns':time.perf_counter_ns()-stage_start,
            'scope_tag':'short_smoke_not_benchmark' if stage==SMOKE_STAGE else 'formal_full_requests',
            'warmup_scope':('three decode forwards per policy; not proof of timing stability' if stage==STAGE
                            else 'no separate warmup; short smoke has three decode forwards'),
            'per_trial_memory_coverage':{'verified_trials':len(completed),
                'device_and_process_samples_sha_verified':True,
                'resume_policy':'each completed trial owns a separate immutable memory sample file'},
            'sampled_memory':sampled,'scope':'same model; cold expert cache before each prefill; prefill-warmed cache for decode',
            'latency_scope':'tokenization through decoded text after cache/forward work; includes cache allocation, '
                'per-request history view, hooks, safety guard checks, event accounting, saved-token validation '
                'and required synchronization',
            'cache_policy_scope':'Both arms use segmented192 and LocalFirst1; on additionally schedules next actual demand',
            'cross_experiment_note':'Fresh paired timing; previous four-arm runs are not pooled with this experiment'})
        check_lease(job['lease_path']);budget(16<<20,execution=execution)
        outputs={str(summary.relative_to(ROOT)):sha_file(summary),str((ROOT/stage/'setup.json').relative_to(ROOT)):sha_file(ROOT/stage/'setup.json')}
        outputs[str(process_path.relative_to(ROOT))]=sha_file(process_path);outputs[str(table.relative_to(ROOT))]=sha_file(table)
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
