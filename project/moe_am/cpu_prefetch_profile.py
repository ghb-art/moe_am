"""Separate short real-decode CPU operator and GPU activity audit."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import resource
import shutil
import sys
import time
import uuid

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from .cpu_prefetch_accuracy import ROOT, space
from .cpu_prefetch import EXECUTION, guard_namespace


def worker(job):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten
    from .cache_transfer_probe import enforce_device_limit
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .five_core_evaluation import load_request_record
    from .gamma_async_report import REQUEST_IDS
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .rolling_shared_observation import gpu_snapshot
    from .cpu_prefetch_core import CpuRequest
    from .cpu_prefetch_live import run as trial
    from .cpu_prefetch_model import build
    from .gamma_async_cpu_index import SharedCpuGammaRequest

    space(256<<20)
    ds=DeviceSamples(lambda:gpu_snapshot(job['lease_path']),maximum=500000)
    guard=SampledMemoryGuard(ds,enforce_device_limit,job['lease_path']).start()
    counters=Counter();line_ns=Counter();calls=[];markers=[];original=CpuRequest.first;ctx=None;primary=None
    target_code=SharedCpuGammaRequest.first.__code__
    class DeviceAudit(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs=kwargs or {}
            for obj in tree_flatten((args,kwargs))[0]:
                if isinstance(obj,torch.Tensor) and obj.device.type!='cpu':
                    raise RuntimeError('A predictor operation received a non-CPU tensor')
            result=func(*args,**kwargs)
            for obj in tree_flatten(result)[0]:
                if isinstance(obj,torch.Tensor) and obj.device.type!='cpu':
                    raise RuntimeError('A predictor operation produced a non-CPU tensor')
            counters[str(func)]+=1
            return result
    def instrumented(self,target,z):
        previous=sys.gettrace();last=[None,None]
        def trace(frame,event,arg):
            if frame.f_code is not target_code:return None
            tick=time.perf_counter_ns()
            if last[0] is not None:line_ns[last[0]]+=tick-last[1]
            last[0]=frame.f_lineno if event=='line' else None;last[1]=tick
            return trace
        start=time.perf_counter_ns()
        try:
            with torch.profiler.record_function('cpu_prefetch_predictor'),DeviceAudit():
                sys.settrace(trace)
                try:return original(self,target,z)
                finally:sys.settrace(previous)
        finally:calls.append(time.perf_counter_ns()-start)
    CpuRequest.first=instrumented
    try:
        ctx,layout,plan,cap,move,records,prepared,setup=build(job,guard)
        record,meta=prepared[REQUEST_IDS[0]];record=load_request_record(record)
        original_wait=ctx.cpu_pool.wait_marker
        def measured_wait(packet,target):
            started=time.perf_counter_ns()
            try:return original_wait(packet,target)
            finally:
                markers.append({'kind':packet.kind,'step':packet.step,'target':target,
                                'wait_started_ns':started,'ready_ns':time.perf_counter_ns()})
        ctx.cpu_pool.wait_marker=measured_wait
        # This independent profiling run is never mixed into timing trials.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profile:
            result=trial(ctx,layout,plan,cap,move,guard,record,meta,mode='cpu',maximum=9)
        if result['decode_steps']!=8 or len(calls)!=200:
            raise ValueError('Short profiler did not cover 200 one-layer predictions')
        from .cpu_prefetch_worker import cpu_reference
        expected=cpu_reference(record['id'])
        for row in result['prediction_events']:
            ref=expected[row['step'],row['layer']]
            if (set(row['ids'])!=set(ref['predicted_experts']) or row['candidate']!=ref['candidate']
                    or row['fallback_reason']!=ref['fallback_reason']):
                raise ValueError('Profiler changed same-device predictions')
        out=ROOT/'profile';out.mkdir(parents=True,exist_ok=True)
        # Bound transient and final trace storage, even if the profiler grows.
        hard=resource.getrlimit(resource.RLIMIT_FSIZE)[1]
        resource.setrlimit(resource.RLIMIT_FSIZE,(128<<20,hard))
        trace_path=out/'trace.json.partial';profile.export_chrome_trace(str(trace_path))
        with trace_path.open('rb') as source,gzip.open(out/'trace.json.gz.partial','wb',compresslevel=3) as dest:
            shutil.copyfileobj(source,dest)
        (out/'trace.json.gz.partial').replace(out/'trace.json.gz');trace_path.unlink()
        scope=[x for x in profile.events() if x.name=='cpu_prefetch_predictor']
        groups={'query_projection_and_normalization':sum(v for k,v in line_ns.items() if k in (116,117)),
                'match_and_mask':sum(v for k,v in line_ns.items() if 118<=k<=142),
                'value_and_bf16_composition':sum(v for k,v in line_ns.items() if 143<=k<=152),
                'cpu_gamma_gate_and_top6':line_ns.get(153,0)}
        ready={(v['step'],v['target']):v for v in markers if v['kind']=='predict'}
        input_to_id=[(row['cpu_result_ready_ns']-ready[row['step'],row['layer']]['ready_ns'])/1e6
                     for row in result['prediction_events']]
        maintenance=ctx.last_gpu_actor.maintenance
        finishes=[(m['completed_ns']-m['worker_started_ns'])/1e6
                  for m in maintenance if m['kind']=='finish']
        result_report={'passed':True,'identity':job['identity'],'request_id':record['id'],
          'decode_steps':8,'prediction_events':len(calls),'cpu_dispatch_operations':sum(counters.values()),
          'cpu_dispatch_device_check_passed':True,'operation_counts':dict(counters),
          'instrumented_wall_ms_mean':sum(calls)/len(calls)/1e6,
          'cpu_input_ready_to_id_ms_mean':sum(input_to_id)/len(input_to_id),
          'mean_d2h_completion_wait_ms':sum((v['ready_ns']-v['wait_started_ns'])/1e6 for v in markers)/len(markers),
          'mean_token_finish_including_commit_ms':sum(finishes)/len(finishes),
          'line_group_ms_per_prediction':{k:v/len(calls)/1e6 for k,v in groups.items()},
          'profile_scope_events':len(scope),
          'gpu_kernel_scope_status':('profiler CPU scope present; inspect trace flows for GPU correlation'
                                     if scope else 'scope not captured; GPU correlation unmeasured'),
          'limitations':['Profiler and line tracing are separate from formal timing and perturb execution.',
                         'D2H and H2D remain CUDA transfers, not predictor arithmetic.'],
          'trace_sha256':sha_file(out/'trace.json.gz'),'at':now()}
        atomic_json(out/'summary.json',result_report)
        torch.cuda.synchronize();close_persistent_slots(ctx);guard();ctx=None
        atomic_json(job['completion_hint'],{'nonce':job['attempt_nonce'],'identity':job['identity'],
          'stage':'profile','resources_closed':True,'at':now()})
        return result_report
    except BaseException as error:primary=error;raise
    finally:
        CpuRequest.first=original
        if ctx is not None:
            try:torch.cuda.synchronize();close_persistent_slots(ctx)
            except BaseException as error:
                if primary is not None:primary.add_note('Profile cleanup failed: '+repr(error))
                else:raise
        guard.stop()


def launch():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .rolling_exit import installed
    config=read_json(ROOT/'run_config.json');ident=digest({'run':config['identity'],
        'profile_source':sha_file(__file__),'stage':'profile'})
    path=ROOT/'profile/release_complete.json'
    if path.exists():
        old=read_json(path)
        if old.get('identity')!=ident or old.get('passed') is not True:raise ValueError('Profile identity differs')
        return old
    with guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            nonce=uuid.uuid4().hex;hint=EXECUTION/'tmp'/('profile_'+nonce+'.json')
            job={'stage':'profile','mode':'cpu','identity':ident,'lease_path':str(monitor.path),
                 'model_path':str(MODEL),'attempt_nonce':nonce,'completion_hint':str(hint)}
            job_path=EXECUTION/'tmp'/('profile_job_'+nonce+'.json');atomic_json(job_path,job)
            try:
                with installed(guard,EXECUTION/('profile_exit_'+nonce+'.json'),
                    lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                    nonce=nonce,identity=ident,stage='profile'):
                    attempt=guard.run_gpu_container(monitor,
                        ['python3','-m','moe_am.cpu_prefetch_profile','--job',str(job_path)],
                        label='cpu-prefetch-profile')
                release=read_json(attempt/'release.json');done=read_json(attempt/'complete.json')
                if (not release.get('released') or not release.get('gpu_release',{}).get('verified')
                        or not done.get('passed') or not read_json(ROOT/'profile/summary.json').get('passed')):
                    raise RuntimeError('Profile or GPU release incomplete')
                result={'passed':True,'identity':ident,'attempt':str(attempt),
                        'summary_sha256':sha_file(ROOT/'profile/summary.json'),'at':now()}
                atomic_json(path,result);return result
            except BusinessBusy:monitor.rearm()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    worker(read_json(parser.parse_args().job))
