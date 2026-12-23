"""Small explicit CPU contract for a profiler's pre-existing worker support.

No build, Torch import, controller, profiler or thread starts on import.
The caller admits a CPU2/4GiB CUDA-hidden worker. An unsupported optional
all-thread setting is a measured capability result, not fabricated coverage.
"""
from pathlib import Path
import hashlib,inspect,os,threading,time

from .common import atomic_json,check_lease,now,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_postcopy_profile_v1/cpu')
EX=Path('/opt/moe/data/execution/deepseek_postcopy_profile_v1/cpu')
FILES=('moe_am/postcopy_profile_contract.py','tests/test_postcopy_profile_contract.py')
PREFIX='postcopy.contract.'


def require(ok,message):
    if not ok:raise RuntimeError(message)


def _value(event,name,default=None):
    value=getattr(event,name,default)
    return value() if callable(value) else value


def _scope_scalar(value):
    if value is None:return None
    if isinstance(value,int) and not isinstance(value,bool):return int(value)
    return str(value)


def event_row(event):
    return dict(name=str(_value(event,'name','')),device=str(_value(event,'device_type','')),
        thread=int(_value(event,'start_thread_id',_value(event,'device_resource_id',-1))),
        started_ns=int(_value(event,'start_ns',0)),duration_ns=int(_value(event,'duration_ns',0)),
        is_user_annotation=_value(event,'is_user_annotation',None),scope=_scope_scalar(_value(event,'scope',None)))


def coverage(rows,*,main_native_tid,worker_native_tid):
    """Map Kineto logical IDs by unique native-tid markers, not by guessing."""
    names={role:PREFIX+role+'.os_tid='+str(tid) for role,tid in
           (('main',main_native_tid),('worker',worker_native_tid))}
    markers={role:[row for row in rows if row['name']==name] for role,name in names.items()}
    result={}
    for role in ('main','worker'):
        own=markers[role];marker=own[0] if len(own)==1 else None
        operators=[] if marker is None else [row for row in rows if row['name'].startswith('aten::')
            and row['thread']==marker['thread'] and marker['started_ns']<=row['started_ns']
            and row['started_ns']+row['duration_ns']<=marker['started_ns']+marker['duration_ns']]
        result[role]=dict(marker_recorded=marker is not None,marker_count=len(own),ATen_recorded=bool(operators),
            ATen_calls=len(operators),ATen_names=sorted({row['name'] for row in operators}),
            native_tid=main_native_tid if role=='main' else worker_native_tid,
            kineto_logical_thread=None if marker is None else marker['thread'],marker=marker)
    result['worker_mapping_distinct']=bool(result['worker']['marker_recorded'] and result['main']['marker_recorded']
        and result['worker']['kineto_logical_thread']!=result['main']['kineto_logical_thread'])
    return result


def experimental_option(torch):
    """Try only the named option; constructor acceptance alone proves no data."""
    experimental=getattr(torch.profiler,'_ExperimentalConfig',None);where='torch.profiler._ExperimentalConfig'
    if experimental is None:
        experimental=getattr(getattr(torch._C,'_profiler',None),'_ExperimentalConfig',None)
        where='torch._C._profiler._ExperimentalConfig'
    doc='' if experimental is None else str(getattr(experimental.__init__,'__doc__',''))
    proof=dict(namespace=where,available=experimental is not None,constructor_accepted=False,
        requested_kwargs={'profile_all_threads':True},constructor_doc=doc[:12000],error=None)
    if experimental is None:proof['error']='Installed namespace has no _ExperimentalConfig';return None,proof
    try:value=experimental(profile_all_threads=True)
    except (TypeError,ValueError,RuntimeError) as error:
        proof['error']=repr(error)[:4096];return None,proof
    proof['constructor_accepted']=True;return value,proof


def _probe(torch,native,*,experimental=None):
    """The worker exists before WAIT; both roles execute one accepted native op."""
    ready,go,done,cancel=(threading.Event() for _ in range(4));state={};snapshots=[]
    operands={role:tuple(torch.full((2048,),v,dtype=torch.bfloat16) for v in (1,2,3,0))
              for role in ('main','worker')}
    def operate(role):
        m,a,z,out=operands[role]
        with torch.profiler.record_function(PREFIX+role+'.os_tid='+str(threading.get_native_id())):
            actual=native.accept(3,m,a,z,None,out)
        state[role+'_data_ptr']=actual.data_ptr()
    def worker():
        try:
            with torch.inference_mode():
                state['worker_native_tid']=threading.get_native_id();ready.set()
                if not go.wait(10):raise RuntimeError('CPU profiler contract signal timed out')
                if not cancel.is_set():operate('worker')
        except BaseException as error:state['error']=repr(error)
        finally:done.set()
    thread=threading.Thread(target=worker,name='profiler-preexisting-native-worker',daemon=True)
    thread.start();require(ready.wait(10),'CPU profiler contract worker did not start')
    state['main_native_tid']=threading.get_native_id();state['worker_started_before_profiler']=thread.is_alive()
    def collect(profiler):
        require(not snapshots,'CPU contract expected one active shard')
        kineto=getattr(getattr(profiler,'profiler',None),'kineto_results',None)
        require(kineto is not None,'Installed profiler did not expose Kineto intervals')
        snapshots.append([event_row(e) for e in kineto.events()])
    kwargs=dict(activities=[torch.profiler.ProfilerActivity.CPU],
        schedule=torch.profiler.schedule(wait=1,warmup=1,active=1,repeat=1),on_trace_ready=collect,
        record_shapes=False,profile_memory=False,with_stack=False)
    if experimental is not None:kwargs['experimental_config']=experimental
    started=time.perf_counter_ns()
    try:
        with torch.profiler.profile(**kwargs) as profiler:
            # WAIT(0), then WARMUP(1), then RECORD_AND_SAVE(2). The worker
            # was created even before profiler.__enter__, mirroring live D48.
            profiler.step();profiler.step()
            require(thread.is_alive(),'Contract worker ended before RECORD')
            go.set();operate('main')
            require(done.wait(10),'CPU native probe did not complete')
            if 'error' in state:raise RuntimeError(state['error'])
            profiler.step()
    finally:
        cancel.set();go.set();thread.join(timeout=10)
        require(not thread.is_alive(),'CPU profiler contract worker survived cleanup')
    require(len(snapshots)==1,'CPU profiler contract did not save its active shard')
    for role in ('main','worker'):
        m,a,z,out=operands[role]
        require(state[role+'_data_ptr']==out.data_ptr() and torch.equal(out.view(torch.int16),((z+m)+a).view(torch.int16)),
            'Accepted native residual no longer gives the same BF16 result/output storage')
    seen=coverage(snapshots[0],main_native_tid=state['main_native_tid'],worker_native_tid=state['worker_native_tid'])
    require(seen['main']['marker_recorded'] and seen['main']['ATen_recorded'],'Installed CPU profiler omitted the main active native operation')
    return dict(passed=True,worker_started_before_WAIT=state['worker_started_before_profiler'],
        worker_finished_and_joined=True,native_calls={'main':1,'worker':1},coverage=seen,
        events=snapshots[0],wall_ms=(time.perf_counter_ns()-started)/1e6,
        scope='Profiler capability test only; not a prediction/model performance measurement')


def annotation_contract(case,torch_version):
    marker=case['coverage']['main']['marker'];flag=marker['is_user_annotation'];scope=marker['scope']
    require(flag is True or scope is not None,'Installed CPU profiler exposes no usable annotation metadata')
    return dict(passed=True,torch=torch_version,cuda_initialized=False,annotation_flag_exposed=flag is not None,
        record_function_is_user_annotation=flag,user_scope_values=[] if scope is None else [scope],
        event_API_fields=['device_type','is_user_annotation','scope','start_thread_id','start_ns','duration_ns'],
        scope='Actual main native-operation record_function metadata from this CPU-only contract')


def _installed_sources(torch):
    result={}
    for name,obj in (('profile',torch.profiler.profile),('schedule',torch.profiler.schedule)):
        path=inspect.getsourcefile(obj)
        result[name]=dict(source_path=path,source_sha256=sha_file(path) if path else None)
    result['profile_signature']=str(inspect.signature(torch.profiler.profile))
    return result


def run_cpu_contract(lease,*,root=ROOT,execution=EX,budget):
    """Explicitly called by the existing fixed-image CPU-only guard."""
    import torch
    from .prefetch_residual_native import load,DEFAULT_BUILD
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1 and not torch.cuda.is_initialized(),
        'Fixed one-thread CPU-only2CPU4GiB runtime required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CUDA must remain hidden')
    check_lease(lease);budget(512<<10);root=Path(root);root.mkdir(parents=True,exist_ok=True)
    sources={str(Path(__file__).resolve()):sha_file(__file__)};native=load();cases={}
    option,option_proof=experimental_option(torch)
    with torch.inference_mode():
        cases['default']=_probe(torch,native)
        check_lease(lease)
        if option_proof['constructor_accepted']:
            try:cases['profile_all_threads']=_probe(torch,native,experimental=option)
            except (TypeError,ValueError,RuntimeError) as error:
                cases['profile_all_threads']=dict(passed=False,error=repr(error),worker_capture_supported=False)
    recommended={};chosen=cases['default']
    alternate=cases.get('profile_all_threads',{})
    def captured(case):
        seen=case.get('coverage',{})
        return bool(case.get('passed') and seen.get('worker',{}).get('marker_recorded')
            and seen.get('worker',{}).get('ATen_recorded') and seen.get('worker_mapping_distinct'))
    option_supported=option_proof['constructor_accepted'] and captured(alternate)
    if option_supported:recommended={'profile_all_threads':True};chosen=alternate
    supported=captured(chosen)
    result=dict(passed=True,contract_completed=True,torch=torch.__version__,cuda_initialized=False,
        installed_profiler_sources=_installed_sources(torch),all_threads_supported=bool(option_supported),
        experimental_config_kwargs=recommended,worker_capture_supported=supported,
        worker_ATen_recorded=bool(chosen['coverage']['worker']['ATen_recorded']),
        worker_marker_recorded=bool(chosen['coverage']['worker']['marker_recorded']),
        annotation_contract=annotation_contract(chosen,torch.__version__),cases=cases,option=option_proof,
        thread_mapping=chosen['coverage'],native_build_sha256=sha_file(DEFAULT_BUILD/'build.json'),
        worker_operator_unmeasured_reason=None if supported else 'Existing worker marker/ATen not captured by an accepted installed setting; manual wall scopes remain separate.',
        GIL_ownership_measured=False,scope='CPU installed-profiler contract only; no CUDA/pinned/DMA/model/profile performance claim',
        sources=sources,at=now())
    require(not torch.cuda.is_initialized() and all(sha_file(p)==v for p,v in sources.items()),'CPU profiler contract source/noCUDA identity changed')
    atomic_json(root/'complete.json',result);budget();return result
