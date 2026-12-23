"""Separate intrusive operator/timeline profiling for five-core serial decode.

Nothing here contributes to the primary latency estimates.  Profiling uses
only the first fixed request, records the first/last eight real decode steps,
and keeps all intervening forwards causal.  No platform service is controlled.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import gc
import gzip
import json
import os
from pathlib import Path
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import five_core_live as live


def cpu_runtime(*, torch_module=None, numpy_module=None, pool_reader=None, maps_text=None):
    """Observe loaded runtimes; environment requests are not measurements."""
    if torch_module is None:
        import torch as torch_module
    info={'torch_num_threads':torch_module.get_num_threads(),
          'torch_num_interop_threads':torch_module.get_num_interop_threads(),
          'thread_environment':{k:os.environ.get(k) for k in
              ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
               'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS')},
          'numpy_version':None,'blas_observation':'unknown','blas_pools':None,
          'blas_unknown_reason':None,'loaded_blas_library_paths':[]}
    if numpy_module is None:
        try:
            import numpy as numpy_module
        except ImportError:
            info['numpy_version']='unavailable'
    if numpy_module is not None:
        info['numpy_version']=str(numpy_module.__version__)
    try:
        if pool_reader is None:
            from threadpoolctl import threadpool_info
            pool_reader=threadpool_info
        pools=pool_reader()
        if not isinstance(pools,list):raise TypeError('threadpool_info did not return a list')
        info.update(blas_pools=pools,blas_observation='threadpoolctl_actual_loaded_pools')
    except (ImportError,OSError,RuntimeError,TypeError) as exc:
        info['blas_unknown_reason']=type(exc).__name__+': dynamic pool introspection unavailable'
    try:
        content=Path('/proc/self/maps').read_text() if maps_text is None else maps_text
        paths={line.split()[-1] for line in content.splitlines() if line.split()
               and any(name in line.lower() for name in ('openblas','libblas','libmkl','libgomp','libiomp','libomp','libblis'))
               and '.so' in line}
        info['loaded_blas_library_paths']=sorted(paths)
    except OSError as exc:
        info['loaded_library_maps_reason']=type(exc).__name__
    return info


def selected_step(step, steps=64):
    return type(step) is int and 0<=step<steps and (step<8 or step>=max(8,steps-8))


def schedule_name(index, steps=64):
    """Profiler index 0 is prefill; indices 1..D are real decode forwards."""
    if type(index) is not int or index<0:raise ValueError('Invalid profiler forward index')
    step=index-1
    if not selected_step(step,steps):return 'NONE'
    if step==7 or step==steps-1:return 'RECORD_AND_SAVE'
    return 'RECORD'


def operator_kind(name):
    text=str(name).lower()
    if 'synchroniz' in text or '_local_scalar_dense' in text or 'aten::item' in text:
        return 'synchronization_or_scalar_read'
    if text=='aten::to' or any(s in text for s in ('memcpy','aten::copy_','aten::_to_copy')):
        return 'copy_or_conversion'
    if any(s in text for s in ('aten::empty','aten::zeros','aten::clone','aten::contiguous',
                               'aten::cat','aten::stack','aten::repeat')):
        return 'allocation_or_materialization'
    if any(s in text for s in ('aten::linear','aten::mm','aten::matmul','aten::addmm')):
        return 'projection_or_matmul'
    if any(s in text for s in ('softmax','topk','argmax','sort')):
        return 'routing_or_selection'
    return 'other'


def _late_identity(root, job):
    marker=Path(root)/'late_source'/'profile'/'manifest.json'
    if sha_file(marker)!=job.get('late_source_manifest_sha256'):
        raise ValueError('Profile late-source manifest differs')
    data=read_json(marker)
    # Support the controller's explicit absolute-file manifest and its grouped
    # source/test inventory, without accepting unbound local source files.
    checked=set()
    if data.get('schema')=='five-core-late-source-v1':
        if (data.get('component')!='profile' or
                data.get('core_config_sha256')!=sha_file(Path(root)/'run_config.json')):
            raise ValueError('Profile late-source core configuration differs')
        for kind,folder in (('source','moe_am'),('test','tests')):
            name,wanted=data.get(kind+'_name'),data.get(kind+'_sha256')
            if not isinstance(name,str) or Path(name).name!=name:
                raise ValueError('Invalid profile late-source filename')
            p=Path('/opt/moe/project')/folder/name
            if sha_file(p)!=wanted or sha_file(marker.parent/name)!=wanted:
                raise ValueError('Profile late-source or snapshot changed: '+name)
            checked.add(name)
    if isinstance(data.get('files'),dict):
        for path,wanted in data['files'].items():
            p=Path(path)
            if not p.is_absolute():p=Path('/opt/moe/project')/p
            if sha_file(p)!=wanted:raise ValueError('Late profile source changed: '+str(p))
            checked.add(p.name)
    for kind,folder in (('sources','moe_am'),('tests','tests')):
        for name,wanted in data.get(kind,{}).items():
            p=Path('/opt/moe/project')/folder/name
            if sha_file(p)!=wanted:raise ValueError('Late profile source changed: '+name)
            checked.add(p.name)
    if not {'five_core_profile.py','test_five_core_profile.py'}.issubset(checked):
        raise ValueError('Late profile manifest does not bind both code and tests')
    return data


class SegmentProbe:
    """Temporary diagnostic wrappers, restored at exit; no prediction changes.

    CPU spans can be nested. CUDA stream intervals include launch gaps and
    waits; they are explicitly not labelled pure kernel compute time. Actual
    kernel/operator durations come from the separate torch.profiler trace.
    """
    def __init__(self, request, *, method, steps=64):
        self.request,self.method,self.steps=request,method,steps
        self.saved=[];self.rows=[];self.pending=[]

    def _wrap(self,obj,name,label):
        import torch
        original=getattr(obj,name)
        @functools.wraps(original)
        def measured(*args,**kwargs):
            step=(args[0] if name=='begin_token' else self.request.step)
            if not selected_step(step,self.steps):return original(*args,**kwargs)
            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            started=time.perf_counter_ns();begin.record()
            with torch.profiler.record_function('five_core.'+label):
                result=original(*args,**kwargs)
            end.record();finished=time.perf_counter_ns()
            row={'method':self.method,'decode_step':step,'section':label,
                 'cpu_wall_ms':(finished-started)/1e6,'cuda_stream_interval_ms':None,
                 'cuda_interval_interpretation':'current stream interval includes CPU launch gaps, not pure GPU kernel time',
                 'nested_spans':True,'diagnostic_only':True}
            if name in ('first','correct') and args:
                row.update(target_layer=args[0],stage='first' if name=='first' else 'corrected')
                if isinstance(result,dict) and isinstance(result.get('profile'),dict):
                    row['local_cpu_subsections_ms']=dict(result['profile'])
            self.rows.append(row);self.pending.append((begin,end,row))
            return result
        self.saved.append((obj,name,original));setattr(obj,name,measured)

    def __enter__(self):
        from . import five_core_methods as methods
        from . import history_evaluation
        self.old_profile=self.request.profile
        self.request.profile=True
        for name in ('begin_token','reveal','observe_embedding','observe_gate','first','correct','finish_token'):
            self._wrap(self.request,name,name)
        for name,label in (('_cpu_fp32','query_or_probability_D2H_conversion'),
                           ('_score_cosine','whole_vector_cosine'),
                           ('_select_scores','CPU_topk_selection')):
            self._wrap(methods,name,label)
        self._wrap(history_evaluation,'_normalized_projected','projection_D2H_CPU_center_norm')
        self._wrap(history_evaluation,'_native_ids','native_norm_gate_CPU_ID_delivery')
        self._wrap(self.request.bank.gate,'project','GPU_gate_projection')
        self._wrap(self.request.bank.gate,'native_details','native_norm_and_gate')
        self._wrap(self.request,'_choose','CPU_mask_match_argmax')
        return self

    def __exit__(self,*exc):
        for obj,name,value in reversed(self.saved):setattr(obj,name,value)
        self.saved=[];self.request.profile=self.old_profile
        if exc[0] is None:
            import torch
            torch.cuda.current_stream().synchronize()
            for begin,end,row in self.pending:row['cuda_stream_interval_ms']=begin.elapsed_time(end)
        self.pending=[]


class OperatorTrace:
    """Record only decode windows 0..7 and D-8..D-1, preserving all forwards."""
    def __init__(self,model,folder,method,steps,*,activities=None):
        self.model,self.folder,self.method,self.steps=model,Path(folder),method,steps
        self.observer=None;self.handles=[];self.windows=[];self.operators=[]
        self.activities=activities

    def __enter__(self):
        import torch
        self.folder.mkdir(parents=True,exist_ok=True)
        def schedule(index):return getattr(torch.profiler.ProfilerAction,schedule_name(index,self.steps))
        def ready(profile):
            index=len(self.windows)
            plain=self.folder/f'window_{index}.json'
            profile.export_chrome_trace(str(plain))
            compressed=plain.with_suffix('.json.gz')
            with plain.open('rb') as src,gzip.open(compressed,'wb',compresslevel=3) as dst:
                while True:
                    chunk=src.read(1<<20)
                    if not chunk:break
                    dst.write(chunk)
            plain.unlink()
            self.windows.append({'path':str(compressed),'sha256':sha_file(compressed),
                                 'bytes':compressed.stat().st_size,'window_index':index})
            for item in profile.key_averages():
                row={'method':self.method,'window_index':index,'operator':item.key,
                     'kind':operator_kind(item.key),'count':item.count,'diagnostic_only':True}
                for name in ('cpu_time_total','self_cpu_time_total','device_time_total',
                             'self_device_time_total','cpu_memory_usage','self_cpu_memory_usage',
                             'device_memory_usage','self_device_memory_usage'):
                    row[name]=getattr(item,name,None)
                self.operators.append(row)
        self.profiler=torch.profiler.profile(activities=self.activities or [torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA],schedule=schedule,on_trace_ready=ready,
            record_shapes=True,profile_memory=True,with_stack=False)
        self.profiler.__enter__()
        # Installed after the observer: step after its commit, so native
        # probability capture and online maintenance remain in the same window.
        self.handles.append(self.model.register_forward_hook(
            lambda module,args,kwargs,output:self.profiler.step(),with_kwargs=True))
        return self

    def __exit__(self,*exc):
        for handle in self.handles:handle.remove()
        self.handles=[]
        return self.profiler.__exit__(*exc)


def run(job):
    import torch
    from .five_core_prepare import ROOT,TIMING_IDS,REVISION,budget
    from .five_core_protocol import verify
    from .five_core_methods import FiveCoreHistory
    from .history_capture_v2 import GateBank,validate_architecture,runtime_precision
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    check_lease(job['lease_path'])
    root=Path(job['output_dir']).resolve();config=verify()
    if (root!=ROOT.resolve() or job.get('mode')!='profile' or job.get('revision')!=REVISION
            or job.get('seed')!=17 or job.get('result_limit_bytes')!=24<<30
            or job.get('run_config_sha256')!=sha_file(root/'run_config.json')
            or job.get('source_manifest_sha256')!=sha_file(root/'source_manifest.json')
            or job.get('sidecars_sha256')!=sha_file(root/'sidecars.complete.json')):
        raise ValueError('Profile scientific identity differs')
    _late_identity(root,job)
    if read_json(root/'smoke'/'complete.json').get('passed') is not True:
        raise ValueError('Native smoke required before operator profiling')
    base=root/'timing'/'profile';base.mkdir(parents=True,exist_ok=True)
    identity=digest({k:v for k,v in job.items() if k!='lease_path'})
    complete=live._receipt(base,identity)
    if complete:return complete
    started=time.perf_counter_ns();budget(512<<20)
    manifest=read_json(root/'source_manifest.json')
    prompts={str(x['id']):x for x in (json.loads(line) for line in Path(manifest['prompt_path']).read_text().splitlines() if line.strip())}
    rid=TIMING_IDS[0];item=next(x for x in manifest['traces'] if x['id']==rid)
    steps=item['n_decode'];meta=read_json(item['metadata_path'])
    row=live.assemble_input(prompts[rid],item,meta)
    before=time.perf_counter_ns();model,tokenizer,loading,proof=load_native(job)
    if proof!=manifest['model_proof']:raise ValueError('Profile native model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gate=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    setup={'identity':identity,'model_load_seconds':(time.perf_counter_ns()-before)/1e9,
           'runtime_precision':runtime_precision(),'selected_decode_steps':[d for d in range(steps) if selected_step(d,steps)],
           'cpu_runtime':cpu_runtime(),
           'profiling_not_main_latency':True,'methods':[]}
    summaries=[];segments=[];operators=[];commits={};traces=[]
    for method in live.METHODS:
        check_lease(job['lease_path']);budget(128<<20)
        folder=base/method;trial_identity=digest({'identity':identity,'method':method})
        prior=live._receipt(folder,trial_identity)
        if prior:
            summaries.append(read_json(folder/'request.json'))
            import csv
            for name,dest in (('profiling_breakdown.csv',segments),('operator_counts.csv',operators)):
                with (folder/name).open() as stream:dest.extend(csv.DictReader(stream))
            for trace in prior.get('traces',[]):
                if sha_file(trace['path'])!=trace['sha256']:raise ValueError('Profile timeline changed')
                traces.append(trace)
            commits[method]=sha_file(folder/'complete.json');continue
        before=time.perf_counter_ns()
        records=live._records(manifest,method,root) if method!='pure' else []
        history=FiveCoreHistory(records,gate,method,capacity=64,layers=live.LAYERS,lease_path=job['lease_path']) if method!='pure' else None
        if method in ('finemoe','moe_infinity'):
            for record in records:
                for name in ('probabilities','embeddings','expert_ids'):record.pop(name,None)
        record=next((x for x in records if x['id']==rid),row)
        setup_row={'method':method,'load_and_build_seconds':(time.perf_counter_ns()-before)/1e9,
                   'history':history.memory_manifest() if history is not None else None,
                   'cpu_runtime':cpu_runtime()}
        before=time.perf_counter_ns();request=history.for_request(record) if history is not None else None
        live.run_trial(model,tokenizer,spec,modules,request,row,row['prompt'],meta,method,
                       job['lease_path'],maximum=9)
        request=None;setup_row['warmup_seconds']=(time.perf_counter_ns()-before)/1e9
        request=history.for_request(record) if history is not None else None
        probe=SegmentProbe(request,method=method,steps=steps) if request is not None else contextlib.nullcontext()
        trace=OperatorTrace(model,folder/'traces',method,steps)
        torch.cuda.reset_peak_memory_stats()
        with probe as measured:
            summary,event_rows,token_rows=live.run_trial(model,tokenizer,spec,modules,request,row,row['prompt'],meta,
                method,job['lease_path'],maximum=65,native_timer=trace)
        if len(trace.windows)!=2:
            raise RuntimeError('Profiler did not record exactly the two predeclared decode windows')
        summary.update(profiling_only=True,selected_steps=setup['selected_decode_steps'],
            memory=dict(live._rss(),gpu_allocated=torch.cuda.memory_allocated(),gpu_reserved=torch.cuda.memory_reserved(),
                gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_peak_reserved=torch.cuda.max_memory_reserved()))
        rows=measured.rows if request is not None else []
        for r in rows:r['request_id']=rid
        folder.mkdir(parents=True,exist_ok=True)
        atomic_json(folder/'request.json',summary)
        live._csv(folder/'profiling_breakdown.csv',rows);live._csv(folder/'operator_counts.csv',trace.operators)
        live._csv(folder/'predictor_latency.csv',event_rows);live._csv(folder/'token_predictor_cost.csv',token_rows)
        names=('request.json','profiling_breakdown.csv','operator_counts.csv','predictor_latency.csv','token_predictor_cost.csv')
        done={'passed':True,'identity':trial_identity,'method':method,'request_id':rid,
              'profiling_only':True,'traces':trace.windows,'outputs':{n:sha_file(folder/n) for n in names}}
        check_lease(job['lease_path']);budget(64<<20);atomic_json(folder/'complete.json',done)
        summaries.append(summary);segments.extend(rows);operators.extend(trace.operators);traces.extend(trace.windows)
        commits[method]=sha_file(folder/'complete.json');setup['methods'].append(setup_row)
        request=None;history=None;records=None;record=None;probe=None;trace=None;measured=None;gc.collect()
    live._csv(base/'profiling_breakdown.csv',segments);live._csv(base/'operator_counts.csv',operators)
    live._csv(base/'request_profile_only.csv',summaries)
    setup['worker_wall_seconds']=(time.perf_counter_ns()-started)/1e9
    setup['limitations']=['nested diagnostic CPU and CUDA stream intervals cannot be summed',
        'CUDA stream intervals include launch gaps; kernel compute uses profiler operator times',
        'profile_memory records PyTorch allocator events; NumPy/OpenBLAS allocator pools remain outside its scope',
        'intrusive profiler/memory/trace export trials are excluded from main latency and memory promotion']
    atomic_json(base/'setup_and_memory.json',setup)
    names=('profiling_breakdown.csv','operator_counts.csv','request_profile_only.csv','setup_and_memory.json')
    result={'passed':True,'identity':identity,'mode':'profile','methods':list(live.METHODS),
        'request_id':rid,'requests':1,'decode_steps':steps,'selected_steps':setup['selected_decode_steps'],
        'diagnostic_only':True,'trial_receipts':commits,'traces':traces,
        'source_manifest_sha256':job['source_manifest_sha256'],'sidecars_sha256':job['sidecars_sha256'],
        'run_config_sha256':job['run_config_sha256'],
        'late_source_manifest_sha256':job['late_source_manifest_sha256'],
        'outputs':{n:sha_file(base/n) for n in names},'completed_at':now()}
    check_lease(job['lease_path']);budget(64<<20);atomic_json(base/'complete.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    args=parser.parse_args();result=run(read_json(args.job))
    print(json.dumps({'passed':result['passed'],'mode':'profile','requests':1}),flush=True)


if __name__=='__main__':main()
