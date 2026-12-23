"""Guarded 13e9-byte-target five-arm gamma comparison on a demand-only LRU.

This is a new experiment, independent of the frozen full-GPU five-arm run.
CPU BF16 routed expert weights are paged into an exact 256-slot GPU LRU using
native Gate IDs. Prediction never modifies the real experts or prefetches.
The allocator cap plus a two-GB external reservation and fail-closed sampled
NVML monitoring are an *operational target*, not an instantaneous hard bound.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import time
import uuid

from .common import atomic_json,check_lease,now,read_json,sha_file
from .gamma_async_report import METHODS,REQUEST_IDS,frozen_schedule,_trial_index

REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
ROOT=Path('/opt/moe/data/results/deepseek_gamma_13g_system_v2')
EXECUTION=Path('/opt/moe/data/execution/deepseek_gamma_13g_system_v2')
PRIOR=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
LIMIT=13_000_000_000
ALLOCATOR_LIMIT=11_000_000_000
SLOTS=256
EXPERT_BYTES=17_301_504
LAYERS=tuple(range(2,27))


def validate_job(job):
    if (not isinstance(job,dict) or job.get('stage') not in ('smoke','request','micro','profile')
            or job.get('gpu') is not True or job.get('model_revision')!=REVISION
            or not job.get('identity') or not job.get('lease_path') or not job.get('model_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()
            or Path(job.get('execution_dir','')).resolve()!=EXECUTION.resolve()
            or ROOT.is_symlink() or EXECUTION.is_symlink()):
        raise ValueError('Expected a dedicated guarded 13 GB gamma job')
    return True


def memory_plan():
    from .deepseek_13gb_assembly_v2 import MemoryPlan
    return MemoryPlan(fixed_nonrouted_bytes=3_000_000_000,per_expert_bytes=EXPERT_BYTES,
        expert_slots=SLOTS,pinned_staging_slots=2,external_context_reserve=2_000_000_000,
        kv_reserve=900_000_000,workspace_reserve=800_000_000,prediction_reserve=1_400_000_000,
        allocator_slack=400_000_000,total_gpu_limit=LIMIT)


def validate_plan(plan):
    if (plan.total_gpu_limit!=LIMIT or plan.allocator_limit!=ALLOCATOR_LIMIT or plan.expert_slots!=SLOTS
            or plan.per_expert_bytes!=EXPERT_BYTES or plan.prediction_reserve!=1_400_000_000
            or plan.planned_allocator_bytes!=10_929_185_024
            or plan.planned_allocator_bytes>plan.allocator_limit):
        raise ValueError('Unexpected experiment memory plan')
    return True


def _prior(job):
    from .gamma_async_full_accuracy import _completed_stage
    marker=PRIOR/'accuracy'/'full_devices'/'complete.json'
    if marker.is_symlink() or not marker.is_file():raise ValueError('Missing completed full-device reference')
    identity=read_json(marker).get('identity')
    if not identity or _completed_stage(marker.parent,identity) is None:
        raise ValueError('Prior 50-request CPU/GPU event audit is not valid')
    # Exact official checkpoint path and all 50 trace SHA are checked by the
    # frozen loader; the new experiment has its own independent identity.
    from .gamma_async_experiment import _load_inputs
    records,prepared,binding,precision=_load_inputs({**job,'identity':identity})
    return records,prepared,binding,precision,{'identity':identity,'full_devices_complete_sha256':sha_file(marker)}


def _probe():
    from .deepseek_13gb_native_smoke_v5 import PROBE_ROOT,PROBE_STAGE,validate_cap_probe_prior
    paths=[PROBE_ROOT/'run_config.json',PROBE_ROOT/'receipts'/(PROBE_STAGE+'.json'),
           PROBE_ROOT/PROBE_STAGE/'summary.json']
    if any(p.is_symlink() or not p.is_file() for p in paths):raise ValueError('Missing prior allocator probe')
    return validate_cap_probe_prior({'inputs':{str(p):sha_file(p) for p in paths}})


def _build(job,guard):
    import torch
    from .deepseek_13gb_assembly_v2 import configure_allocator_cap,load_fixed_deepseek_cpu,move_nonrouted_to_cuda
    from .cuda_driver_uuid import verify_current_cuda_uuid
    from .joint_adapters import decoder_spec
    from .history_capture_v2 import GateBank,validate_architecture
    from .local_first_rms_gate_proxy_v1 import PredictionGateBank
    from .local_single_final_adapter import FinalHistory
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate,SharedCpuGammaHistory
    from .gamma_async_lifecycle import (PinnedAsyncGraph,PinnedGraphDelivery,fork_gamma_graph,
                                         StableGpuArena,FullRequestPinnedPool)
    from .gamma_13g_trial_v2 import SharedTrialContext
    from .deepseek_13gb_local_prefetch import verify_gatebank_against_native
    from . import five_core_live
    if torch.__version__!='2.11.0+cu130' or torch.version.cuda!='13.0' or torch.get_num_threads()!=4:
        raise ValueError('Pinned CUDA runtime and four CPU threads required')
    plan=memory_plan();validate_plan(plan);prior=_probe()
    start=time.perf_counter_ns()
    cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,expected_torch_git=prior['torch_git_commit'])
    torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize('cuda:0')
    binding=verify_current_cuda_uuid(torch,guard.latest['uuid'])
    if cap.physical_bytes!=prior['device_total_bytes'] or binding['cuda_uuid']!=prior['cuda_uuid']:
        raise ValueError('Allocator-probed GPU differs from active CUDA/NVML identity')
    torch.manual_seed(17)
    model,tokenizer,layout,proof=load_fixed_deepseek_cpu(job['model_path'],revision=REVISION,
                                                plan=plan,allocator_receipt=cap)
    move=move_nonrouted_to_cuda(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,observe=guard)
    model_ms=(time.perf_counter_ns()-start)/1e6
    records,prepared,source,precision,reference=_prior(job)
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    t=time.perf_counter_ns();gate=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    gate_audit=verify_gatebank_against_native(model,gate,observe=guard)
    gamma=PredictionGateBank(gate,'gamma_only',model=model)
    M=torch.cuda.current_stream(device=gate.device);P=torch.cuda.Stream(device=gate.device);C=torch.cuda.Stream(device=gate.device)
    gpu=FinalHistory(records,gate,layers=LAYERS,capacity=64,lease_path=job['lease_path'],backend='triton')
    cpu=SharedCpuGammaHistory(records,CpuGammaGate(CpuGateBank.from_checkpoint(job['model_path'])),
                              layers=LAYERS,capacity=64,lease_path=job['lease_path'])
    index_ms=(time.perf_counter_ns()-t)/1e6;guard()
    t=time.perf_counter_ns();ready=torch.cuda.Event();ready.record(M);P.wait_event(ready);P.synchronize()
    delivery=PinnedGraphDelivery(P,'setup',consumer=lambda *_:None);ga={};gb={};first=records[0]
    for l in LAYERS:
        check_lease(job['lease_path']);guard()
        a=PinnedAsyncGraph(gpu.index,gate,l,stream=P,setup_ready=ready,delivery=delivery)
        a.reset_request(first['id'],first['document_group']);a.capture();P.synchronize()
        b=fork_gamma_graph(a,gamma,delivery=delivery)
        b.reset_request(first['id'],first['document_group']);b.capture();P.synchronize()
        ga[l]=a;gb[l]=b
    arena=StableGpuArena(M);pool=FullRequestPinnedPool(transfer_stream=C,observer_token=object())
    ctx=SharedTrialContext(torch=torch,model=model,tokenizer=tokenizer,spec=spec,modules=modules,
        gpu_history=gpu,cpu_history=cpu,graphs_a=ga,graphs_b=gb,arena=arena,delivery=delivery,
        cpu_pool=pool,model_stream=M,prediction_stream=P,copy_stream=C,lease_path=job['lease_path'],
        revision=REVISION,diagnostic_source_sha256=sha_file(five_core_live.__file__))
    from .local_single_no_clone_v2 import audit_model_v2
    dispatch_source,ctx.dispatch_proof=audit_model_v2(model,spec,modules,revision=REVISION,torch=torch)
    setup={'model_load_ms':model_ms,'history_build_ms':index_ms,
      'graph_capture_ms':(time.perf_counter_ns()-t)/1e6,'proof':proof,'gate_audit':gate_audit,
      'prior_full_devices':reference,'binding':source,'precision':precision,'torch_threads':torch.get_num_threads(),
      'native_dispatch_source_audit':dispatch_source,
      'model_device_distribution':{str(d):sum(p.numel()*p.element_size() for p in model.parameters() if str(p.device)==str(d))
                                   for d in {p.device for p in model.parameters()}},
      'cuda_nvml_device_binding':binding,'allocator_cap':vars(cap),'memory_plan':vars(plan),
      'gpu_history_index_bytes':gpu.offline_bytes,'gpu_snapshot_arena_bytes':arena.storage_bytes,
      'pinned_input_arena_bytes':pool.storage.untyped_storage().nbytes(),'pinned_id_arena_bytes':delivery.storage_bytes,
      'gpu_allocated_bytes':torch.cuda.memory_allocated(),'gpu_reserved_bytes':torch.cuda.memory_reserved(),
      'scope':'one CPU expert copy, one 256-slot demand-only LRU per request, same GPU/CPU history and separate A/B Graphs in every arm'}
    return ctx,layout,plan,cap,move,records,prepared,setup


@contextmanager
def install_demand_lru(model,layout,plan,cap,move,guard):
    """Install only around generate, after NoCloneObserver's native audit.

    The source-audited observer and Gate hooks enter first. The instance-local
    generation wrapper then allocates an empty cache and installs the reviewed
    expert runner solely around the native generation. It closes and restores
    experts before returning; no other request can observe a warm cache.
    """
    from .deepseek_13gb_assembly_v2 import allocate_expert_cache,CachedExpertForwardContext
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    if 'generate' in vars(model):raise ValueError('Unexpected instance generation override')
    native=model.generate;state={'calls':0,'cold':False,'cache_stats':None,'allocation':None}
    def wrapped(*args,**kwargs):
        state['calls']+=1
        if state['calls']!=1:raise RuntimeError('Exactly one generate call is allowed per trial')
        guard();cache,allocation=allocate_expert_cache(model,layout,'cuda:0',plan=plan,
                        allocator_receipt=cap,move_receipt=move,observe=guard)
        if cache._by_key:raise RuntimeError('Expert cache must be cold at prefill')
        state['cold']=True;state['allocation']=allocation
        try:
            with CachedExpertForwardContext(model,cache,layout=layout,runner=grouped_cached_experts_forward) as dispatch:
                from .gamma_13g_dispatch_v2 import LruDispatchHooks
                audit=vars(model).get('_gamma_13g_dispatch_hooks')
                if type(audit) is not LruDispatchHooks or '_gamma_13g_lru_context' in vars(model):
                    raise RuntimeError('A unique reviewed dispatch audit is required')
                model._gamma_13g_lru_context=dispatch
                try:
                    out=native(*args,**kwargs)
                finally:
                    try:
                        if audit.removed or audit.active is not None:audit.recover()
                    finally:
                        if vars(model).get('_gamma_13g_lru_context') is not dispatch:
                            model._expert_cache_poisoned=True
                            raise RuntimeError('Active LRU dispatch context changed')
                        delattr(model,'_gamma_13g_lru_context')
            stats=dict(cache.stats)
            if stats.get('prefetch_started')!=0 or stats.get('prefetch_skipped')!=0:
                raise ValueError('This experiment does not prefetch or alter model routing')
            state['cache_stats']=stats
            return out
        finally:
            # The context itself handles fence draining and poisoning on error.
            del cache
    model.generate=wrapped
    try:
        yield state
    finally:
        if vars(model).get('generate') is not wrapped:
            raise RuntimeError('Generation wrapper changed unexpectedly')
        delattr(model,'generate')


def _commit(attempt,trial,events,identity):
    from .gamma_async_experiment import _commit_trial
    return _commit_trial(attempt,trial,events,identity)


def _source_hashes():
    names=('gamma_13g_experiment_v2.py','gamma_13g_trial_v2.py','gamma_13g_dispatch_v2.py',
           'gamma_async_trial.py','gamma_async_lifecycle.py',
           'gamma_async_experiment.py','gamma_async_cpu_index.py','gamma_async_report.py',
           'deepseek_13gb_assembly_v2.py','deepseek_13gb_native_smoke_v5.py',
           'deepseek_segmented_cache_adapter.py','deepseek_expert_cache_adapter.py',
           'expert_cache_runtime.py','cache_transfer_probe.py','gamma_13g_guard_v2.py',
           'joint_adapters.py','joint_collector.py','gamma_profile_supplement.py')
    base=Path(__file__).parent
    return {name:sha_file(base/name) for name in names}


def _previous(stage,identity):
    from .gamma_async_experiment import _verified_previous
    return _verified_previous(ROOT,stage,identity)


def _check_memory(samples, *, start,end):
    if not samples or any(type(x.get('sample_monotonic_ns')) is not int or
          not start<=x['sample_monotonic_ns']<=end for x in samples):
        raise ValueError('No valid per-request NVML samples')
    if any(type(x.get('used_bytes')) is not int or x['used_bytes']+(1<<20)>LIMIT for x in samples):
        raise ValueError('Sampled device memory reached the 13 GB target')
    return True


def _check_replay_receipt(receipt, *, rid, identity, hashes, trace_sha, reference_sha, steps):
    if (receipt.get('passed') is not True or receipt.get('request_id')!=rid
            or receipt.get('identity')!=identity or receipt.get('source_sha256')!=hashes
            or receipt.get('trace_sha256')!=trace_sha or receipt.get('reference_sha256')!=reference_sha
            or receipt.get('real_model_forward_executed') is not False):
        raise ValueError('Saved causal replay identity differs')
    results=receipt.get('results')
    if not isinstance(results,list) or len(results)!=2 or {r.get('method') for r in results}!={'B-A','B-C'}:
        raise ValueError('Saved causal replay method coverage differs')
    for r in results:
        if (r.get('passed') is not True or r.get('request_id')!=rid or r.get('decode_steps')!=steps
                or r.get('prediction_events')!=steps*len(LAYERS) or r.get('candidate_state_and_top6_match') is not True
                or r.get('actor_drained') is not True or r.get('consumer_drained') is not True
                or r.get('real_model_forward_executed') is not False):
            raise ValueError('Saved causal replay result is incomplete')
    return True


def _analyze_profile(trace,method):
    """Classify trace activity only when markers and clock identity prove it."""
    if method not in ('B-A','B-C'):
        return {'method':method,'gpu_overlap':None,'cpu_gpu_core_overlap':None,
                'reason':'physical_overlap_not_applicable_to_this_arm'}
    from .gamma_profile_supplement import analyze,overlap,intervals
    try:
        result=analyze(trace,method)
    except (ValueError,KeyError,TypeError) as exc:
        return {'method':method,'gpu_overlap':None,'cpu_gpu_core_overlap':None,
                'reason':'unverified_trace_markers: '+str(exc)}
    result['scope']='single 13G profiler request; 8 decode plus prefill; LRU transfer and model/predictor activity included; not formal latency'
    if method=='B-C':
        # Supplement's conservative default is NA; upgrade only if all
        # expected worker annotations are captured on one non-model thread.
        events=trace.get('traceEvents',[])
        windows=[e for e in events if e.get('name')=='GAMMA_MEASURE_REQUEST'
                 and e.get('cat')=='user_annotation' and e.get('ph')=='X']
        if len(windows)!=1:return result
        w=windows[0];lo=w['ts'];hi=lo+w['dur']
        def inside(e):
            return (e.get('ph')=='X' and isinstance(e.get('ts'),(int,float))
                and isinstance(e.get('dur'),(int,float)) and e['dur']>0
                and lo<=e['ts'] and e['ts']+e['dur']<=hi)
        marks=[e for e in events if e.get('cat')=='user_annotation'
               and e.get('name')=='GAMMA_CPU_PREDICTOR_CORE' and inside(e)]
        threads={(e.get('pid'),e.get('tid')) for e in marks}
        model=result['model_stream'];owner=(model['host_pid'],model['host_tid'])
        if len(marks)==200 and len(threads)==1 and owner not in threads and all(None not in x for x in threads):
            kernels=[e for e in events if e.get('cat')=='kernel' and inside(e)
                    and e.get('args',{}).get('stream')==model['stream']
                    and e.get('args',{}).get('device')==model['device']]
            if kernels:
                result['cpu_gpu_core_overlap']=overlap(intervals(kernels),intervals(marks))
                result['cpu_gpu_reason']=None
    return result


def check_profile_protocol(config,identity):
    expected={'request_id':'gsm8k:test:642','max_new_tokens':9,
       'arms':['Pure','A-S','B-S','B-A','B-C'],
       'scope':'independent cold-LRU run, profiling only; no reuse of prior 32G overlap'}
    if (not isinstance(config,dict) or config.get('identity')!=identity
            or config.get('profile_protocol')!=expected):
        raise ValueError('The frozen independent 13G profiling protocol differs')
    return True


def _run_profile(attempt,context,do,job):
    """Five independent short trace runs, each with a new cold demand LRU."""
    import torch
    from .gamma_13g_guard_v2 import run_budget
    from .gamma_async_experiment import _profile_cpu_core
    import shutil
    rid=REQUEST_IDS[0];outputs={};trials=[];analyses=[]
    for method in METHODS:
        check_lease(job['lease_path']);run_budget(additional=512<<20)
        do(rid,method,0,9)  # independent warmup, not timed data
        raw=attempt/('kineto_'+method+'.json')
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                  torch.profiler.ProfilerActivity.CUDA],record_shapes=False,
                                  profile_memory=False,with_stack=False) as profiler:
            with torch.profiler.record_function('GAMMA_MODEL_STREAM_MARKER'):
                with torch.cuda.stream(context.model_stream):
                    x=torch.empty((1024,),device=context.model_stream.device);x.fill_(1)
                context.model_stream.synchronize()
            with torch.profiler.record_function('GAMMA_PREDICTION_STREAM_MARKER'):
                with torch.cuda.stream(context.prediction_stream):
                    x=torch.empty((1024,),device=context.prediction_stream.device);x.fill_(2)
                context.prediction_stream.synchronize()
            with _profile_cpu_core(torch,method):
                with torch.profiler.record_function('GAMMA_MEASURE_REQUEST'):
                    trial,events=do(rid,method,0,9)
        run_budget(additional=512<<20);profiler.export_chrome_trace(str(raw))
        run_budget(additional=64<<20)
        with raw.open('r',encoding='utf-8') as stream:trace=json.load(stream)
        result=_analyze_profile(trace,method);result.update(request_id=rid,decode_forwards=trial['decode_forwards'])
        del trace;analyses.append(result);trials.append(trial)
        compressed=raw.with_suffix('.json.gz')
        with raw.open('rb') as source,compressed.open('wb') as dest:
            with gzip.GzipFile(fileobj=dest,mode='wb',mtime=0) as gz:shutil.copyfileobj(source,gz,1024*1024)
            dest.flush();os.fsync(dest.fileno())
        raw.unlink();outputs[str(compressed.relative_to(ROOT))]=sha_file(compressed)
        marker=_commit(attempt,trial,events,job['identity'])
        for p in (marker,marker.parent/'trial.json',marker.parent/'events.jsonl.gz'):
            outputs[str(p.relative_to(ROOT))]=sha_file(p)
    path=attempt/'profile_analysis.json';atomic_json(path,{'profiles':analyses,
        'scope':'five separate short traces, each one real 13G request with cold demand-only LRU',
        'not_measured_policy':'NA when stream identity, worker markers or common clock are unverifiable'})
    outputs[str(path.relative_to(ROOT))]=sha_file(path)
    return trials,outputs


def run(job):
    validate_job(job);check_lease(job['lease_path'])
    from .gamma_13g_guard_v2 import run_budget
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples,ProcessSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import nvml_snapshot,enforce_device_limit
    from .gamma_async_experiment import _full_reference
    from .five_core_evaluation import load_request_record
    from .local_single_benchmark import _reference
    from .gamma_13g_trial_v2 import run_trial
    from safetensors import safe_open
    stage=job['stage']
    if stage=='micro':return run_micro(job)
    if stage=='request' and _previous('smoke',job['identity']) is None:
        raise ValueError('Real-model 13G smoke must pass first')
    if stage=='profile':
        if _previous('request',job['identity']) is None:
            raise ValueError('13G formal request timing must finish before profiling')
        config_path=Path(job.get('run_config_path',''))
        if config_path.is_symlink() or config_path.resolve()!=(ROOT/'system_config.json').resolve() or not config_path.is_file():
            raise ValueError('Missing frozen 13G profile configuration')
        check_profile_protocol(read_json(config_path),job['identity'])
    prior=_previous(stage,job['identity'])
    if prior:return prior
    run_budget(additional=128<<20)
    attempt=ROOT/stage/'attempts'/uuid.uuid4().hex;attempt.mkdir(parents=True,exist_ok=False)
    hashes=_source_hashes();atomic_json(attempt/'attempt.json',{'stage':stage,'identity':job['identity'],
        'source_sha256':hashes,'pid':os.getpid(),'started_at':now(),
        'resume_policy':'one worker owns all five arms; interrupted request timing attempt is not combined'})
    device_samples=DeviceSamples(nvml_snapshot);process_samples=ProcessSamples()
    guard=SampledMemoryGuard(device_samples,enforce_device_limit,job['lease_path'],
        process_snapshot=process_samples,fault_path=ROOT/(stage+'_fatal.json')).start()
    stopped=False
    try:
        ctx,layout,plan,cap,move,records,prepared,setup=_build(job,guard)
        atomic_json(attempt/'setup.json',setup)
        ids=REQUEST_IDS[:2] if stage=='smoke' else (REQUEST_IDS[:1] if stage=='profile' else REQUEST_IDS)
        oldrefs={};refs={};native_ids={}
        for rid in ids:
            rec,meta=prepared[rid]
            with safe_open(rec['trace_file'],framework='pt',device='cpu') as fp:native_ids[rid]=fp.get_tensor('expert_ids')
            oldrefs[rid]=_reference(rid)[0];refs[rid]=_full_reference(PRIOR,rid)
        outputs={};samples_all=[];trials=[];warm=[]
        def do(rid,method,rnd,maximum,diagnostic=False,write=True,return_events=False):
            check_lease(job['lease_path']);guard();run_budget(additional=8<<20)
            rec,metadata=prepared[rid]
            expected=None if method=='Pure' else (oldrefs[rid] if method=='A-S' else refs[rid]['cpu' if method=='B-C' else 'gpu'])
            trace=load_request_record(rec) if diagnostic else None
            di=len(device_samples.samples);pi=len(process_samples.samples);start=time.monotonic_ns()
            # Boundary samples are outside run_trial's measured request and
            # complement (rather than replace) the independent watchdog.
            guard._sample()
            wrapper_started=time.perf_counter_ns()
            with install_demand_lru(ctx.model,layout,plan,cap,move,guard) as cache_state:
                trial,events=run_trial(ctx,method=method,round_index=rnd,record=rec,prompt=rec['prompt'],
                    metadata=metadata,native_reference=native_ids[rid],maximum=maximum,
                    diagnostic_trace=trace,reference_predictions=expected)
            wrapper_completed=time.perf_counter_ns()
            guard._sample();end=time.monotonic_ns();guard()
            ds=[x for x in device_samples.samples[di:] if start<=x['sample_monotonic_ns']<=end]
            ps=[x for x in process_samples.samples[pi:] if start<=x['sample_monotonic_ns']<=end]
            _check_memory(ds,start=start,end=end)
            if not ps:raise ValueError('No per-request NVML process samples')
            if cache_state['calls']!=1 or cache_state['cold'] is not True or cache_state['cache_stats'] is None:
                raise RuntimeError('Demand-only cold LRU was not fully executed')
            trial['cache']={'cold_at_prefill':True,'slots':SLOTS,'policy':'demand_only_lru',
                            'allocation':cache_state['allocation'],'stats':cache_state['cache_stats']}
            # Includes the tiny Python generation-wrapper setup/cleanup around
            # run_trial, in addition to allocation/transfer/drain which occur
            # inside the underlying request timer. Keep the original boundary
            # intact for validation and provide the outer wall separately.
            trial['request_complete_with_cache_ms']=(wrapper_completed-wrapper_started)/1e6
            trial['request_complete_with_cache_scope']='wrapper setup through restore; includes measured request plus post-timing validation and event construction; not an online latency'
            if trial['request_complete_with_cache_ms'] < trial['request_complete_ms']:
                raise ValueError('Outer request wall is shorter than the inner boundary')
            trial['sampled_memory']={'device_samples':len(ds),'process_samples':len(ps),
                'max_device_used_bytes':max(x['used_bytes'] for x in ds),
                'max_compute_process_sum_bytes':max(sum(v['used_bytes'] for v in x['processes']) for x in ps),
                'scope':'finite-rate device-wide and compute-process NVML samples; not a hard instantaneous bound'}
            if write:
                marker=_commit(attempt,trial,events,job['identity'])
                sample=marker.parent/'memory_samples.json'
                atomic_json(sample,{'start_ns':start,'end_ns':end,'device_samples':ds,'process_samples':ps})
                outputs[str(sample.relative_to(ROOT))]=sha_file(sample)
                for p in (marker,marker.parent/'trial.json',marker.parent/'events.jsonl.gz'):
                    outputs[str(p.relative_to(ROOT))]=sha_file(p)
            return (trial,events) if return_events else trial
        if stage=='smoke':
            for rid in ids:
                for method in METHODS:trials.append(do(rid,method,0,9,diagnostic=True))
            if len(trials)!=10:raise ValueError('Two-request five-arm smoke incomplete')
            # One shared empty 256-slot cache stays resident while synthetic
            # actor replay validates the complete 50-request event panel. This
            # is not another 50 model forwards and is never used for timing.
            from .deepseek_13gb_assembly_v2 import allocate_expert_cache
            from .gamma_13g_trial_v2 import replay_one
            from .gamma_async_accuracy import request_key
            guard();cache,_=allocate_expert_cache(ctx.model,layout,'cuda:0',plan=plan,
                                  allocator_receipt=cap,move_receipt=move,observe=guard)
            if cache._by_key:raise ValueError('Synthetic replay cache must be empty')
            try:
                replay_dir=ROOT/'smoke'/'synthetic_async_replay'/'requests';replay_dir.mkdir(parents=True,exist_ok=True)
                for record in records:
                    guard();run_budget(additional=8<<20)
                    rid=record['id'];ref_path=PRIOR/'accuracy'/'full_devices'/'requests'/request_key(rid)/'events.jsonl.gz'
                    reference_sha=sha_file(ref_path);p=replay_dir/(request_key(rid)+'.json')
                    if p.exists():
                        if p.is_symlink():raise ValueError('Unsafe saved replay receipt')
                        receipt=read_json(p)
                    else:
                        references=_full_reference(PRIOR,rid);trace=load_request_record(record);results=[]
                        for method,device in (('B-A','gpu'),('B-C','cpu')):
                            result,_=replay_one(ctx,method=method,record=record,trace=trace,references=references[device])
                            results.append(result)
                        del trace,references
                        receipt={'passed':True,'identity':job['identity'],'source_sha256':hashes,'request_id':rid,
                            'trace_sha256':record['trace_sha256'],'reference_sha256':reference_sha,'results':results,
                            'real_model_forward_executed':False,'scope':'synthetic causal trace, 256 empty LRU slots resident'}
                        _check_replay_receipt(receipt,rid=rid,identity=job['identity'],hashes=hashes,
                          trace_sha=record['trace_sha256'],reference_sha=reference_sha,steps=record['n_decode'])
                        check_lease(job['lease_path']);run_budget(additional=1<<20);atomic_json(p,receipt)
                    _check_replay_receipt(receipt,rid=rid,identity=job['identity'],hashes=hashes,
                      trace_sha=record['trace_sha256'],reference_sha=reference_sha,steps=record['n_decode'])
                    outputs[str(p.relative_to(ROOT))]=sha_file(p)
                if len(records)!=50:raise ValueError('Expected 50 synthetic async replay requests')
            finally:
                cache.close();del cache
        elif stage=='profile':
            def profile_do(rid,method,rnd,maximum):
                return do(rid,method,rnd,maximum,write=False,return_events=True)
            trials,outputs=_run_profile(attempt,ctx,profile_do,job)
            if len(trials)!=len(METHODS) or any(t['decode_forwards']!=8 for t in trials):
                raise ValueError('Five-arm eight-decode profiler coverage incomplete')
        else:
            for rid in REQUEST_IDS:
                for method in METHODS:
                    x=do(rid,method,0,9,write=False);warm.append({'request_id':rid,'method':method,'decode_forwards':x['decode_forwards']})
            atomic_json(attempt/'warmup.json',{'passed':True,'trials':warm})
            outputs[str((attempt/'warmup.json').relative_to(ROOT))]=sha_file(attempt/'warmup.json')
            for batch in frozen_schedule():
                for method in batch['order']:
                    trials.append(do(batch['request_id'],method,batch['round'],65))
            _trial_index(trials)
        if _source_hashes()!=hashes:raise ValueError('13G worker source changed during execution')
        sampled=guard.stop();stopped=True
        if (sampled['samples']<1 or sampled['max_sampled_device_used_bytes']+(1<<20)>LIMIT
                or sampled['max_sampled_compute_process_sum_bytes']>LIMIT):
            raise ValueError('13G sampled operational target failed')
        policy={'sampled_target_bytes':LIMIT,'allocator_limit_bytes':ALLOCATOR_LIMIT,
                'external_context_reserve_bytes':2_000_000_000,'hard_process_limit':False,
                'sample_count':sampled['samples'],'max_sampled_device_used_bytes':sampled['max_sampled_device_used_bytes'],
                'max_sampled_compute_process_sum_bytes':sampled['max_sampled_compute_process_sum_bytes'],
                'sampling_scope':'device-wide NVML + compute processes, finite-rate; instantaneous peak is not proven'}
        atomic_json(attempt/'trials.json',trials);atomic_json(attempt/'memory_guard.json',sampled)
        atomic_json(attempt/'attempt_complete.json',{'passed':True,'identity':job['identity'],'stage':stage,
            'trial_count':len(trials),'single_worker_pid':os.getpid(),'memory_policy':policy})
        for p in (attempt/'setup.json',attempt/'trials.json',attempt/'memory_guard.json',attempt/'attempt_complete.json'):
            outputs[str(p.relative_to(ROOT))]=sha_file(p)
        result={'passed':True,'stage':stage,'identity':job['identity'],'attempt':str(attempt.relative_to(ROOT)),
                'single_worker_pid':os.getpid(),'memory_policy':policy,'outputs':outputs}
        check_lease(job['lease_path']);run_budget(additional=1<<20)
        atomic_json(ROOT/stage/'complete.json',result);return result
    finally:
        if not stopped:guard.stop()


def run_micro(job):
    from .gamma_13g_micro_v2 import run as micro_run
    return micro_run(job)


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args()
    print(json.dumps(run(read_json(a.job)),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
