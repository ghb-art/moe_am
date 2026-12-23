"""Explicit diagnostic for request203's hot-cache main-thread overhead.

Prepared only until explicitly invoked. Two64-decode runs, never formal timing.
CPU/CUDA capture is fixed to actual decode48..55 before reading its output.
"""
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from pathlib import Path
import argparse
import csv
import gc
import json
import shutil
import unittest

from .common import atomic_json, check_lease, digest, now, read_json, sha_file

BASE=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/deepseek_hot_cache_profile_v1')
EX=Path('/opt/moe/data/execution/deepseek_hot_cache_profile_v1')
STABLE=ROOT.parent/'deepseek_prefetch_stable_v1'
STABLE_EX=EX.parent/'deepseek_prefetch_stable_v1'
MODEL=BASE/'models/DeepSeek-V2-Lite-604d5664'
RID='gsm8k:test:203'
CAP=32<<20
TRACE_LIMIT=8<<20
ACTIVE=tuple(range(48,56))
FILES=('moe_am/prefetch_hot_cache_profile.py','tests/test_prefetch_hot_cache_profile.py')


def require(ok,why):
    if not ok:raise ValueError(why)


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    new=tree_bytes(ROOT)+tree_bytes(EX);total=tree_bytes(ROOT.parent)+tree_bytes(EX.parent)
    free=shutil.disk_usage('/opt/moe/data').free
    require(new+additional<=CAP and total+additional<=36<<30 and free-additional>=20<<30,
            'Hot-cache32MiB/global36GiB/free20GiB budget reached')
    return dict(new_bytes=new,global_bytes=total,free_bytes=free)


def config():
    prior=read_json(STABLE/'config.json')
    retained={**prior['sources'],**prior['retained'],**prior['cpu_sources']}
    for path,wanted in retained.items():require(sha_file(path)==wanted,'Retained source changed: '+path)
    path=Path(prior['confirmation_manifest']);manifest=read_json(path)
    require(sha_file(path)==prior['confirmation_manifest_sha256'],'Frozen source manifest changed')
    selected=[r for r in manifest['requests'] if r['id']==RID]
    require(len(selected)==1,'Original request203 missing; do not substitute another request')
    inputs=dict(request_ids=[RID],requests=selected,source_manifest=str(path),source_sha256=sha_file(path))
    target=ROOT/'inputs.json'
    if target.exists():require(read_json(target)==inputs,'Hot-cache input identity changed')
    else:budget(64<<10);atomic_json(target,inputs)
    value=dict(sources={str(BASE/name):sha_file(BASE/name) for name in FILES},retained=retained,
        prior_config_sha256=sha_file(STABLE/'config.json'),input_manifest=str(target),input_sha256=sha_file(target),
        revision=prior['revision'],request_id=RID,seed=17,threads=1,depth=1,slots=310,
        GPU_sample_target=13000000000,allocator_limit=11000000000,
        methods=[dict(name='demand',lead=0,k=0,candidate=False),dict(name='base',lead=1,k=4,candidate=True)],
        scope='Independent diagnostic only: genuine default-GC LRU versus managed-GC exact compact+finite CPU full-match prefetch; no formal performance comparison',
        capture=dict(wait=48,warmup=1,active=8,repeat=1,actual_decode_steps=list(ACTIVE),
            prefill_profiler_step=True,record_shapes=False,profile_memory=False,with_stack=False),
        export='Stream original Kineto intervals directly to capped gzip; no full Chrome temporary; CPU operator details aggregated by thread',
        GPU_classification='Exclude GPU user annotations using installed is_user_annotation/scope metadata plus known profiler/model-marker names. Unknown device activity remains explicit and is not assumed compute.',
        trace_limit_each=TRACE_LIMIT,new_limit=CAP,global_limit=36<<30,disk_reserve=20<<30)
    value['identity']=digest(value);dest=ROOT/'config.json'
    if dest.exists():require(read_json(dest)==value,'Hot-cache frozen configuration changed')
    else:
        budget(128<<10);atomic_json(dest,value)
        for name in FILES:
            p=EX/'source'/value['identity']/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(BASE/name,p)
    return value


def action_at(index):
    """Matches schedule(wait48,warmup1,active8), including prefill's step."""
    return 'WAIT' if index<48 else 'WARMUP' if index==48 else 'RECORD' if index<=56 else 'NONE'


class WindowCounter:
    def __init__(self):self.calls=0;self.step=None;self.captured=[];self.profiler_steps=0
    def before(self,length):
        self.calls+=1
        if self.calls==1:
            require(type(length) is int and length>0,'Missing native prefill input')
            self.step=None
        else:
            require(length==1,'Capture requires a real single-token cached decode forward')
            self.step=self.calls-2
            if self.step in ACTIVE:
                require(action_at(self.profiler_steps)=='RECORD','Profiler schedule/decode alignment differs')
                self.captured.append(self.step)
        return self.step
    def after(self):self.profiler_steps+=1
    def finish(self):
        require(self.calls==65 and self.profiler_steps==65 and tuple(self.captured)==ACTIVE,
            'Profile did not cover actual64decode and exactly48..55')


def _value(event,name,default=None):
    value=getattr(event,name,default)
    return value() if callable(value) else value


def _scope_scalar(value):
    if value is None:return None
    if isinstance(value,int) and not isinstance(value,bool):return int(value)
    return str(value)


def annotation_reason(event,contract=None):
    """CPU annotations remain exported; this predicate is device-independent."""
    name=str(_value(event,'name',''))
    if _value(event,'is_user_annotation',None) is True:return 'Kineto.is_user_annotation'
    for field in ('activity_type','activityType','category'):
        value=_value(event,field,None)
        if value is not None and any(token in str(value).lower() for token in ('user_annotation','userannotation')):
            return 'Kineto.'+field
    scope=_scope_scalar(_value(event,'scope',None))
    if scope is not None and ('USER_SCOPE' in str(scope).upper() or 'ANNOTATION' in str(scope).upper()
            or scope in (contract or {}).get('user_scope_values',())):
        return 'Kineto.scope'
    if name.startswith(('hot_cache.model_decode_','ProfilerStep')):
        return 'known_profiler_model_marker_name'
    return None


def GPU_kind(event,contract=None):
    """Unknown activity types are retained separately, never silently kernels."""
    from .cpu_dma_trace import _direction
    if annotation_reason(event,contract):return 'user_annotation'
    name=str(_value(event,'name',''));metadata=[]
    for field in ('activity_type','activityType','category'):
        value=_value(event,field,None)
        if value is not None:metadata.append(str(value).lower())
    if metadata:
        text=' '.join(metadata)
        if 'kernel' in text:return 'kernel'
        if 'memcpy' in text:return _direction(name) or 'unknown_copy'
        if 'memset' in text:return 'Memset'
        return 'unknown_activity'
    if 'memcpy' in name.lower():return _direction(name) or 'unknown_copy'
    if 'memset' in name.lower():return 'Memset'
    # Installed Kineto's explicit false annotation flag distinguishes CUDA
    # kernels after actual memcpy/memset activities were removed. Without an
    # explicit flag/type, do not turn an arbitrary CUDA name into compute.
    if _value(event,'is_user_annotation',None) is False:return 'kernel'
    scope=_scope_scalar(_value(event,'scope',None))
    if scope is not None and (contract or {}).get('user_scope_values'):
        return 'kernel'  # Installed CPU contract distinguishes USER_SCOPE.
    return 'unknown_activity'


def filter_device_annotations(events,contract=None):
    kept=[];excluded=Counter()
    for event in events:
        reason=annotation_reason(event,contract)
        if str(_value(event,'device_type','')).endswith('CUDA') and reason:
            excluded[reason]+=1
        else:kept.append(event)
    return kept,dict(excluded)


def CPU_annotation_contract(torch):
    """Actual installed CPU Kineto API contract, with CUDA never initialized."""
    require(not torch.cuda.is_initialized(),'CPU annotation contract must not initialize CUDA')
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=False,
            profile_memory=False,with_stack=False) as prof:
        with torch.profiler.record_function('hot_cache.annotation_contract'):
            value=torch.ones(4)+1
    events=prof.profiler.kineto_results.events()
    marked=[e for e in events if str(_value(e,'name',''))=='hot_cache.annotation_contract']
    require(len(marked)==1,'Installed profiler omitted the CPU record_function marker')
    marker=marked[0];flag=_value(marker,'is_user_annotation',None)
    scope=_scope_scalar(_value(marker,'scope',None))
    require(flag is True or scope is not None,'Installed profiler exposes neither usable annotation flag nor scope')
    contract=dict(passed=True,torch=torch.__version__,cuda_initialized=False,
        annotation_flag_exposed=flag is not None,record_function_is_user_annotation=flag,
        user_scope_values=[] if scope is None else [scope],
        event_API_fields=sorted(name for name in dir(marker) if any(part in name.lower()
            for part in ('annotation','scope','activity_type','device_type'))),
        scope='Actual CPU record_function metadata; this does not claim a CUDA annotation capture')
    require(annotation_reason(marker,contract) is not None,'Actual CPU marker classifier failed')
    operators=[e for e in events if str(_value(e,'name','')).startswith('aten::')]
    require(operators and all(annotation_reason(e,contract) is None for e in operators),
        'Annotation metadata also classified actual CPU operators as markers')
    require(not torch.cuda.is_initialized(),'CPU annotation contract initialized CUDA')
    return contract


def interval_union(rows):
    result=[]
    for start,end in sorted(rows):
        if end<=start:continue
        if result and start<=result[-1][1]:result[-1]=(result[-1][0],max(end,result[-1][1]))
        else:result.append((start,end))
    return result


def summarize_events(events,annotation_contract=None):
    """Only intervals from this one Kineto clock; no CPU/GPU wall subtraction."""
    cpu=defaultdict(lambda:dict(calls=0,inclusive_ns=0,max_ns=0,intervals=[]))
    gpu=defaultdict(lambda:defaultdict(list));annotations=[];runtimes=defaultdict(list)
    excluded=Counter();unknown=Counter()
    for event in events:
        name=str(_value(event,'name',''));start=int(_value(event,'start_ns'));duration=int(_value(event,'duration_ns'))
        require(start>=0 and duration>=0,'Invalid original Kineto interval')
        if str(_value(event,'device_type','')).endswith('CUDA'):
            reason=annotation_reason(event,annotation_contract)
            if reason:
                excluded[reason]+=1;continue
            device=int(_value(event,'device_index',-1))
            kind=GPU_kind(event,annotation_contract)
            gpu[device][kind].append((start,start+duration))
            if kind.startswith('unknown'):unknown[name]+=1
        else:
            thread=int(_value(event,'start_thread_id',_value(event,'device_resource_id',-1)))
            part=cpu[thread,name];part['calls']+=1;part['inclusive_ns']+=duration
            part['max_ns']=max(part['max_ns'],duration);part['intervals'].append((start,start+duration))
            if name.startswith('hot_cache.model_decode_'):
                annotations.append(dict(step=int(name.rsplit('_',1)[1]),thread=thread,started_ns=start,ended_ns=start+duration))
            if name.startswith(('cuda','cuLaunch')):runtimes[thread].append((start,start+duration))
    require(len(annotations)==8 and {r['step'] for r in annotations}==set(ACTIVE)
        and len({r['thread'] for r in annotations})==1,'Kineto did not record all eight real model annotations')
    main_thread=annotations[0]['thread'];cpu_rows=[]
    for (thread,name),part in sorted(cpu.items()):
        cpu_rows.append(dict(thread=thread,main_model_thread=thread==main_thread,operator=name,
            calls=part['calls'],inclusive_ms=part['inclusive_ns']/1e6,
            interval_union_ms=sum(b-a for a,b in interval_union(part['intervals']))/1e6,max_ms=part['max_ns']/1e6))
    devices=[]
    for device,kinds in sorted(gpu.items()):
        intervals=[x for kind,values in kinds.items() if not kind.startswith('unknown') for x in values]
        if not intervals:continue
        begin=min(x[0] for x in intervals);end=max(x[1] for x in intervals)
        all_busy=interval_union(intervals);kernels=interval_union(kinds.get('kernel',[]))
        gaps=[(b[0]-a[1])/1e6 for a,b in zip(kernels,kernels[1:])]
        complete=not any(k.startswith('unknown') for k in kinds)
        devices.append(dict(device=device,activity_span_ms=(end-begin)/1e6 if complete else None,
            confirmed_activity_span_ms=(end-begin)/1e6,
            GPU_all_activity_busy_union_ms=sum(b-a for a,b in all_busy)/1e6 if complete else None,
            GPU_confirmed_activity_busy_union_ms=sum(b-a for a,b in all_busy)/1e6,
            GPU_activity_classification_complete=complete,
            GPU_no_recorded_activity_ms=((end-begin)-sum(b-a for a,b in all_busy))/1e6 if complete else None,
            GPU_no_confirmed_activity_ms=((end-begin)-sum(b-a for a,b in all_busy))/1e6,
            GPU_compute_busy_union_ms=sum(b-a for a,b in kernels)/1e6 if complete else None,
            GPU_confirmed_compute_busy_union_ms=sum(b-a for a,b in kernels)/1e6,
            inter_kernel_gap_ms_sum=sum(gaps) if complete else None,
            max_inter_kernel_gap_ms=max(gaps,default=None) if complete else None,
            kinds={kind:dict(events=len(values),inclusive_ms=sum(b-a for a,b in values)/1e6,
                union_ms=sum(b-a for a,b in interval_union(values))/1e6) for kind,values in kinds.items()}))
    return dict(passed=bool(devices),CPU_operator_by_thread=cpu_rows,main_model_thread=main_thread,
        model_forward_annotations=annotations,GPU_devices=devices,
        excluded_GPU_user_annotations=dict(excluded),unknown_GPU_activity_names=dict(unknown),
        GPU_activity_classification_complete=not bool(unknown),
        annotation_API_contract=annotation_contract,
        main_CPU_runtime_recorded_union_ms=sum(b-a for a,b in interval_union(runtimes[main_thread]))/1e6,
        GIL_contention_directly_measured=False,
        clock='Original Kineto ns within a single trace; no subtraction from perf_counter_ns or CUDA Event brackets',
        interpretation='Recorded CPU operators are inclusive and nested. Kernel gaps/idle are descriptive, not proof of GIL ownership, a particular wait cause, or recoverable wall-clock overhead.')


@contextmanager
def profile_scope(ctx,method):
    import torch
    from .cpu_background_profile_recovery import write_trace
    from .prefetch_stable_gc import RequestGC
    from .prefetch_fused_grid_profile import NumericProfile,patched
    from . import prefetch_direct_inputs as direct
    from .local_single_packet import PacketActor
    from .local_prefetch_13g_runtime_v2 import EngineBridgeSink
    require(not ctx.active and not ctx.background_pool.active,'Install profile between drained requests')
    budget(TRACE_LIMIT+(2<<20));folder=ROOT/'capture'/method['name'];folder.mkdir(parents=True,exist_ok=True)
    counter=WindowCounter();numeric=NumericProfile(capacity=6000);result={};exports=[];active_annotation=None
    require(gc.isenabled(),'Genuine demand must begin from the normal restored automatic GC state')
    def ready(profiler):
        require(not exports,'Expected one fixed Kineto shard')
        kineto=profiler.profiler.kineto_results
        require(kineto is not None,'Installed profiler did not expose original Kineto intervals')
        events=kineto.events()
        contract=read_json(ROOT/'phases/audit.json')['result']['annotation_contract']
        require(contract['passed'] and contract['cuda_initialized'] is False,'Installed CPU annotation contract missing')
        filtered,excluded=filter_device_annotations(events,contract)
        export=write_trace(filtered,folder/'trace.json.gz',limit=TRACE_LIMIT)
        export.update(excluded_device_annotation_counts=excluded,original_events=len(events),
            exported_input_events=len(filtered),CPU_annotations_removed=False,
            legacy_category_note='Legacy gpu_kernel export category is transport metadata only. Confirmed kernels and any unknown GPU activity are independently classified in events_summary.json.')
        summary=summarize_events(events,contract)
        require(summary['passed'],'No actual GPU intervals captured')
        atomic_json(folder/'events_summary.json',summary)
        rows=summary['CPU_operator_by_thread']
        with (folder/'CPU_operator_by_thread.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,list(rows[0]));writer.writeheader();writer.writerows(rows)
        exports.append(dict(export=export,summary_sha256=sha_file(folder/'events_summary.json')))
    profile=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=48,warmup=1,active=8,repeat=1),on_trace_ready=ready,
        record_shapes=False,profile_memory=False,with_stack=False)
    def before(module,args,kwargs):
        nonlocal active_annotation
        ids=kwargs.get('input_ids',args[0] if args else None)
        require(ids is not None,'Expected text-only native input IDs')
        step=counter.before(int(ids.shape[-1]))
        if step in ACTIVE:
            active_annotation=torch.profiler.record_function('hot_cache.model_decode_'+str(step))
            active_annotation.__enter__()
    def after(module,args,kwargs,output):
        nonlocal active_annotation
        if active_annotation is not None:active_annotation.__exit__(None,None,None);active_annotation=None
        counter.after();profile.step()
    def wrap_packet(function,label,packet_index):
        def measured(*args,**kwargs):
            packet=args[packet_index]
            if packet.step not in ACTIVE:return function(*args,**kwargs)
            return numeric.wrap(label,function,coordinates=lambda a,k:dict(step=packet.step,layer=packet.layer))(*args,**kwargs)
        return measured
    def wrap_sink(function):
        def measured(this,metadata,*args,**kwargs):
            if metadata['decode_step'] not in ACTIVE:return function(this,metadata,*args,**kwargs)
            return numeric.wrap('prediction_CPU_ID_to_cache_entry',function,
                coordinates=lambda a,k:dict(step=metadata['decode_step'],layer=metadata['target_layer']))(this,metadata,*args,**kwargs)
        return measured
    controller=RequestGC(managed=bool(method['lead']),trace=True,capture_stacks=False,trace_capacity=8192)
    try:
        with controller,controller.request_scope(method=method['name'],request_id=RID),ExitStack() as scopes:
            scopes.enter_context(patched(PacketActor,'submit',wrap_packet(PacketActor.submit,'main_producer_packet_publish',1)))
            scopes.enter_context(patched(direct,'prepare',wrap_packet(direct.prepare,'worker_input_D2H_prepare',1)))
            scopes.enter_context(patched(EngineBridgeSink,'__call__',wrap_sink(EngineBridgeSink.__call__)))
            handles=[ctx.model.register_forward_pre_hook(before,with_kwargs=True),
                     ctx.model.register_forward_hook(after,with_kwargs=True)]
            for handle in handles:scopes.callback(handle.remove)
            with profile:yield result
        counter.finish();require(len(exports)==1,'Missing bounded profiler export')
        result.update(passed=True,diagnostic_only=True,formal_performance=False,
            capture_decode_steps=list(counter.captured),actual_decode_steps=counter.calls-1,
            profiler_steps=counter.profiler_steps,export=exports[0],numeric_operations=numeric.rows,
            numeric_summary=numeric.summary(),gc=controller.summary(),
            manual_CPU_interval_clock='perf_counter_ns; separate from Kineto clock',
            GIL_contention_directly_measured=False,
            interpretation='Profiled request/service walls are diagnostic. CPU numeric windows include tagged delayed worker work; only recorded Kineto device activities support GPU busy/idle descriptions. No addition of overlapping work totals as causal overhead.')
    finally:
        if active_annotation is not None:active_annotation.__exit__(None,None,None)


def request_plan(plan,items):
    require(len(items)==1 and items[0]['id']==RID,'Only the frozen original request203 is permitted')
    return [dict(kind='profile',item=items[0],method=dict(method),maximum=65,audit=False,repeat=0) for method in plan['methods']]


def prediction_reference(depth,rid):
    from .prefetch_stable import prediction_reference as old
    require(depth==1 and rid==RID,'Unexpected diagnostic target/request');return old(depth,rid)


def measure(lease):
    import torch
    from . import prefetch_fused_grid as old,prefetch_fused_grid_gpu as runner
    from .prefetch_stable_runtime import Bindings,optimizations
    from .cpu_projection_compact import load as compact_load
    from .cpu_finite_commit import load as finite_load
    cfg=config();compact=compact_load();finite=finite_load(STABLE_EX/'cpu_finite/native');bindings=Bindings()
    def optimized(ctx,lead):
        return optimizations(ctx,lead,execution=STABLE_EX,enabled=True,audit=False,
            compact_module=compact,finite_module=finite)
    for name,value in (('ROOT',ROOT),('EX',EX),('MODEL',MODEL),('CONFIRMATION',Path(cfg['input_manifest'])),
        ('CONFIRMATION_SHA256',cfg['input_sha256']),('config',config),('budget',budget),
        ('prediction_reference',prediction_reference)):
        bindings.set(old,name,value)
    bindings.set(runner,'FRESH_IDS',(RID,));bindings.set(runner,'request_plan',request_plan)
    try:
        result=runner.run('profile',lease,plan=dict(depth=1,methods=cfg['methods'],rounds=1,
            smokes=False,warmups=False,profile=True,diagnose=False),
            optimization_scopes=optimized,profile_scopes=profile_scope)
        require(result['requests']==2 and result['formal_requests']==0,'Diagnostic scope expanded')
        for proof in result['outputs']:
            import gzip
            with gzip.open(proof['path'],'rt') as stream:raw=json.load(stream)
            require(raw['decode_steps']==64 and raw['profiling']['passed']
                and raw['profiling']['capture_decode_steps']==list(ACTIVE),'Incomplete actual profile')
            require(raw['performance_comparison'] is False,'Diagnostic entered a formal table')
            from .prefetch_fused_grid_report import validate_request
            from .prefetch_multihop_report import _truth,quantile
            manifest=read_json(cfg['input_manifest']);item=manifest['requests'][0]
            method=next(m for m in cfg['methods'] if m['name']==raw['method'])
            checks=validate_request(raw,steps=64,method=method,depth=1,
                reference=prediction_reference(1,RID) if method['lead'] else {},
                truth=_truth(item,{}),audit=False)
            predictions=[r for r in raw['prediction_events'] if r['step'] in ACTIVE]
            copies=[r for r in raw['transfers'] if r['phase']=='decode' and r['step'] in ACTIVE]
            ready=[(r['cpu_result_ready_ns']-r['enqueued_ns'])/1e6 for r in predictions]
            queued=[r['queue_wait_ns']/1e6 for r in predictions]
            window=dict(diagnostic_only=True,formal_performance=False,decode_steps=list(ACTIVE),
                reference_forecasts_checked=checks,prediction_events=len(predictions),
                CPU_ID_ready_mean_ms=sum(ready)/len(ready) if ready else None,
                CPU_ID_ready_p95_ms=quantile(ready,.95),CPU_queue_mean_ms=sum(queued)/len(queued) if queued else None,
                physical_copy_counts=dict(Counter(r['kind'] for r in copies)),
                physical_expert_bytes=len(copies)*17301504,
                actual_native_expert_SHA=raw['native_expert_sha256'],generation_and_stop_verified=True,
                full_request_queue_counters=raw['queue'],
                note='Window copy/prediction rows are filtered by actual decode coordinates. Cumulative queue counters cover the full request; they are not subtracted into this eight-step window. All reported profile walls include instrumentation and are not formal latency.')
            atomic_json(ROOT/'capture'/raw['method']/'request_window.json',window)
        result.update(diagnostic_only=True,formal_performance=False,request_id=RID,
            exact_old_reference_checked=True,CPU_ID_consumer=True,automatic_followup=False)
        return result
    finally:bindings.close()


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as shared
    previous=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,budget
    try:
        with shared.guarded() as guard:guard.RUN_LIMIT=CAP;yield guard
    finally:shared.ROOT,shared.EXECUTION,shared.space=previous


def worker(phase,lease):
    import torch
    torch.set_num_threads(1);check_lease(lease);cfg=config()
    if phase=='audit':
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_prefetch_hot_cache_profile'))
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),'Profile contracts failed')
        result=dict(passed=True,tests=tests.testsRun,cuda_initialized=False,
                    annotation_contract=CPU_annotation_contract(torch))
    else:result=measure(lease)
    require(config()==cfg,'Frozen profile source changed');budget()
    atomic_json(ROOT/'phases'/(phase+'.json'),dict(passed=True,identity=cfg['identity'],result=result,at=now()))


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    cfg=config();gpu=phase=='profile';out=ROOT/'phases'/(phase+'.json');seal=ROOT/'receipts'/(phase+'.json')
    if seal.exists():
        receipt=read_json(seal);require(receipt['identity']==cfg['identity'] and receipt['output_sha256']==sha_file(out),'Changed completed profile receipt');return
    with installed(evidence_path=EX/(phase+'_ownership.json')),guarded() as guard:
        cls=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.prefetch_hot_cache_profile','run' if gpu else 'audit','--worker','--lease-path',str(monitor.path)]
            if gpu:
                with exit_control(guard,EX/(phase+'_exit.json'),lambda:check_lease(monitor.path) or True):
                    attempt=guard.run_gpu_container(monitor,argv,label='hot-cache-'+phase)
            else:attempt=run_cpu_container(monitor,argv,label='hot-cache-'+phase)
    require(usable(attempt,gpu),'Profile worker normal exit/release unverified')
    atomic_json(seal,dict(passed=True,identity=cfg['identity'],attempt=str(attempt),gpu=gpu,
        output_sha256=sha_file(out),terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('audit','run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:return worker('profile' if args.command=='run' else 'audit',args.lease_path)
    if args.command=='status':
        print(json.dumps(read_json(ROOT/'progress.json') if (ROOT/'progress.json').exists() else dict(stage='prepared_not_started')));return
    launch('audit')
    if args.command=='run':launch('profile')


if __name__=='__main__':main()
