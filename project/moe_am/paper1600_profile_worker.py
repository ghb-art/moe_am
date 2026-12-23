"""Separate one-request CPU/CUDA profiler; never a formal timing result.

Each arm uses the first nonempty request from the already accepted native
smoke, one real cold request, and at most eight decode forwards on the same
895-slot model path. No implicit admission or GPU access occurs on import.
"""
from __future__ import annotations
from contextlib import contextmanager
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import tempfile
import time
from unittest.mock import patch

from .common import atomic_json,check_lease,read_json,sha_file
from .paper_wildchat_supervisor import ROOT,budget

TRACE_LIMIT=128<<20
RESERVATION=256<<20


def _need(ok,message):
    if not ok:raise ValueError(message)


def _union(intervals):
    """Microsecond span/union of real trace intervals, not a causal speedup."""
    items=sorted((float(a),float(b)) for a,b in intervals if b>=a)
    if not items:return {'events':0,'span_us':None,'union_us':None}
    start,end=items[0];total=0.
    for a,b in items[1:]:
        if a>end:total+=end-start;start,end=a,b
        else:end=max(end,b)
    total+=end-start
    return {'events':len(items),'span_us':max(b for _,b in items)-items[0][0],'union_us':total}


def summarize_events(events):
    """Keep only trace-proven categories and explicitly retain absent markers."""
    _need(isinstance(events,list),'Profiler trace has no event list')
    groups={'gpu_kernel':[],'gpu_memcpy':[],'cpu_predictor_marker':[],
            'cpu_scheduler_submit_marker':[],'cpu_prefetch_submit_marker':[]}
    names={'paper1600::predictor_core':'cpu_predictor_marker',
           'paper1600::scheduler_submit':'cpu_scheduler_submit_marker',
           'paper1600::prefetch_submit':'cpu_prefetch_submit_marker'}
    for event in events:
        if not isinstance(event,dict) or event.get('ph')!='X':continue
        ts,dur=event.get('ts'),event.get('dur')
        if (type(ts) not in (int,float) or type(dur) not in (int,float)
                or not math.isfinite(ts) or not math.isfinite(dur) or dur<0):continue
        name=str(event.get('name',''));cat=str(event.get('cat','')).lower();key=names.get(name)
        if key is None and cat in ('kernel','gpu_kernel'):key='gpu_kernel'
        if key is None and (cat in ('gpu_memcpy','memcpy') or (cat.startswith('gpu') and 'memcpy' in name.lower())):
            key='gpu_memcpy'
        if key is not None:groups[key].append((ts,ts+dur))
    out={k:_union(v) for k,v in groups.items()}
    for item in out.values():
        item['availability']='trace_observed' if item['events'] else 'unmeasured_or_not_emitted'
    return out


@contextmanager
def _markers(torch,arm):
    """Diagnostic markers only: no scheduler, prediction or math changes."""
    from .coarse1000_layer1_eval import Request26
    from .paper1600_fate import FateRequest26
    from .cpu_background_runtime import BackgroundArbiter
    from .cpu_background_cache import ConcurrentExpertSlotCache
    cls=Request26 if arm=='local' else FateRequest26
    measurements={'predictor_core_ns':[]}
    def wrap(original,label):
        def traced(*args,**kwargs):
            start=time.perf_counter_ns()
            try:
                with torch.profiler.record_function(label):return original(*args,**kwargs)
            finally:
                if label=='paper1600::predictor_core':
                    measurements['predictor_core_ns'].append(time.perf_counter_ns()-start)
        return traced
    with ExitStack() as stack:
        if arm!='demand':
            stack.enter_context(patch.object(cls,'first',wrap(cls.first,'paper1600::predictor_core')))
            stack.enter_context(patch.object(BackgroundArbiter,'submit',
                wrap(BackgroundArbiter.submit,'paper1600::scheduler_submit')))
            stack.enter_context(patch.object(ConcurrentExpertSlotCache,'prefetch',
                wrap(ConcurrentExpertSlotCache.prefetch,'paper1600::prefetch_submit')))
        yield measurements


def _cpu_spans(result,markers):
    """Existing monotonic CPU timestamps; never mix them with GPU clocks."""
    core=markers['predictor_core_ns'];events=result.get('prediction_events') or []
    elapsed=[x['cpu_result_ready_ns']-x['enqueued_ns'] for x in events
             if type(x.get('cpu_result_ready_ns')) is int and type(x.get('enqueued_ns')) is int
             and x['cpu_result_ready_ns']>=x['enqueued_ns']]
    scheduler=[]
    for row in result.get('gate_events') or []:
        ready,ingest=row.get('cpu_ready_ns'),row.get('owner_ingest_ns')
        if type(ready) is int and type(ingest) is int and ingest>=ready:scheduler.append(ingest-ready)
    def stats(values):
        if not values:return {'count':0,'mean_ms':None,'max_ms':None,'availability':'unmeasured_or_no_events'}
        return {'count':len(values),'mean_ms':sum(values)/len(values)/1e6,'max_ms':max(values)/1e6,
                'availability':'measured'}
    gate_events=result.get('gate_events') or []
    return {'predictor_core_wall':stats(core),'enqueue_to_cpu_id_wall':stats(elapsed),
            'cpu_id_to_scheduler_owner_ingest_wall':stats(scheduler),'prediction_events':len(events),
            'scheduler_events':len(gate_events),'scheduler_ingest_timestamp_missing':len(gate_events)-len(scheduler),
            'semantics':'CPU monotonic intervals overlap; owner-ingest includes queueing and is not pure scheduler compute'}


class LayerCudaTimer:
    """Outer diagnostic events on the model stream; no per-layer sync."""
    def __init__(self,torch,ctx):
        self.torch,self.ctx=torch,ctx
        self.calls=0;self.step=None;self.events={};self.handles=[]
    def _root(self,_module,args,kwargs):
        ids=kwargs.get('input_ids',args[0] if args else None)
        if ids is None or ids.ndim!=2 or ids.shape[0]!=1:
            raise RuntimeError('Profiler requires a real batch-one input')
        if self.calls==0:self.step=None
        else:
            if ids.shape[1]!=1 or self.calls>8:raise RuntimeError('Profiler decode is out of bounds')
            self.step=self.calls-1
        self.calls+=1
    def _mark(self,layer,which):
        def hook(*_args):
            if self.step is None:return
            stream=self.torch.cuda.current_stream(device=self.ctx.model_stream.device)
            if stream!=self.ctx.model_stream:raise RuntimeError('Layer event is not on the model stream')
            pair=self.events.setdefault((self.step,layer),{})
            if which in pair:raise RuntimeError('Duplicate physical layer event')
            event=self.torch.cuda.Event(enable_timing=True);event.record(stream);pair[which]=event
        return hook
    def __enter__(self):
        try:
            self.handles.append(self.ctx.model.register_forward_pre_hook(self._root,with_kwargs=True))
            for layer in range(27):
                block=self.ctx.modules[layer][0]
                self.handles.append(block.register_forward_pre_hook(self._mark(layer,'start')))
                self.handles.append(block.register_forward_hook(self._mark(layer,'end')))
            return self
        except BaseException:
            self.__exit__(None,None,None);raise
    def __exit__(self,*_):
        for handle in self.handles:handle.remove()
        self.handles.clear()
    def read(self,steps):
        expected={(step,layer) for step in range(steps) for layer in range(27)}
        if set(self.events)!=expected or any(set(v)!={'start','end'} for v in self.events.values()):
            raise RuntimeError('Physical layer GPU event coverage differs')
        rows=[]
        for (step,layer),pair in sorted(self.events.items()):
            value=float(pair['start'].elapsed_time(pair['end']))
            if not math.isfinite(value) or value<0:raise RuntimeError('Invalid layer CUDA event interval')
            rows.append(dict(decode_step=step,physical_layer=layer,gpu_elapsed_ms=value))
        return rows


# Imported lazily by run, to keep module import free of Torch/CUDA.
from contextlib import ExitStack


def _save_trace(profiler, directory):
    """Limit each raw/gzip file and reserve both simultaneously before export."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    final=directory/'trace.json.gz'
    _need(not final.exists() and not final.is_symlink(),'Profile trace already exists')
    budget(RESERVATION+(1<<20))
    fd,raw_name=tempfile.mkstemp(prefix='.raw-trace-',suffix='.json',dir=directory);os.close(fd)
    raw=Path(raw_name);tmp=directory/'.trace.json.gz.partial'
    _need(not tmp.exists() and not tmp.is_symlink(),'Unowned temporary profile trace exists')
    soft,hard=resource.getrlimit(resource.RLIMIT_FSIZE)
    cap=min([TRACE_LIMIT]+[v for v in (soft,hard) if v!=resource.RLIM_INFINITY])
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE,(cap,hard))
        try:profiler.export_chrome_trace(str(raw))
        finally:resource.setrlimit(resource.RLIMIT_FSIZE,(soft,hard))
        size=raw.stat().st_size
        _need(0<size<=TRACE_LIMIT,'Raw profiler trace exceeds its bound')
        with raw.open('r',encoding='utf8') as source:data=json.load(source)
        summary=summarize_events(data.get('traceEvents'))
        del data
        with raw.open('rb') as source,tmp.open('xb') as dest:
            with gzip.GzipFile(fileobj=dest,mode='wb',mtime=0) as compressed:
                while True:
                    chunk=source.read(1<<20)
                    if not chunk:break
                    compressed.write(chunk)
            dest.flush();os.fsync(dest.fileno())
        _need(tmp.stat().st_size<=TRACE_LIMIT,'Compressed profiler trace exceeds its bound')
        os.replace(tmp,final)
        return {'path':str(final),'sha256':sha_file(final),'bytes':final.stat().st_size,
                'raw_bytes':size,'events':summary}
    finally:
        if raw.exists():raw.unlink()
        if tmp.exists():tmp.unlink()


def _first_nonempty(rows,smoke_rows):
    _need(isinstance(rows,list) and isinstance(smoke_rows,list) and len(smoke_rows)<=len(rows),
          'Accepted smoke input set differs')
    for row,smoke in zip(rows,smoke_rows):
        _need(row.get('id')==smoke.get('id'),'Accepted smoke order differs')
        if type(smoke.get('decode_steps')) is int and smoke['decode_steps']>0:return row,smoke
    raise ValueError('No previously accepted request has real decode')


def _native_runner(native,arm,accepted):
    from .paper1600_diagnostic_worker import _function
    edits=[("rows,evaluation,old80,source_identity=preflight(job)",
        "rows,evaluation,old80,source_identity=preflight(job)\n    chosen,_=_paper_first_nonempty(rows,_paper_accepted);rows=[chosen]",1),
        ("output=ROOT/'smoke'/'complete.json'", "output=ROOT/'profile'/_paper_arm/'source_request.json'",1),
        ("if len(records)>=2 and meaningful>=2:break", "if len(records)>=1 and meaningful>=1:break",1),
        ("len(records)>=2 and meaningful>=2", "_paper_one_ok(records,meaningful)",1)]
    return _function(native.run,edits,{'_paper_first_nonempty':_first_nonempty,'_paper_accepted':accepted,
                                      '_paper_arm':arm,'_paper_one_ok':lambda records,n:len(records)>=1 and n>=1})


def _predictor_runner(predictor):
    from .paper1600_diagnostic_worker import _function
    edits=[("rows,native_smokes,evaluation,old80,source_identity=preflight(job)",
        "rows,native_smokes,evaluation,old80,source_identity=preflight(job)\n    chosen,chosen_smoke=_paper_first_nonempty(rows,native_smokes);rows,native_smokes=[chosen],[chosen_smoke]",1),
        ("output=ROOT/'smoke_predictor'/arm/'complete.json'", "output=ROOT/'profile'/arm/'source_request.json'",1),
        ("len(summaries)>=2 and sum(r['decode_steps']>0 for r in summaries)>=2",
         "len(summaries)>=1 and sum(r['decode_steps']>0 for r in summaries)>=1",1)]
    return _function(predictor.run,edits,{'_paper_first_nonempty':_first_nonempty})


def run(job,guard):
    """Run one fully guarded profile worker; caller owns GPU admission."""
    _need(callable(guard) and bool(job.get('lease_path')),'An admitted lease is required')
    arm=job.get('arm');_need(arm in ('demand','local','fate'),'Unknown profiler arm')
    guard();check_lease(job['lease_path']);budget(RESERVATION+(1<<20))
    from .paper1600_smoke_control import verify_owner as native_owner
    from .paper1600_predictor_smoke_control import verify_owner as predictor_owner
    from .paper1600_source_manifest import verify
    config=read_json(job['config_path']);source=verify(config)
    _need(sha_file(job['config_path'])==job.get('config_sha256'),'Frozen profile config changed')
    native_owner(job['config_sha256'],source)
    for method in ('local','fate'):predictor_owner(method,job['config_sha256'],source)
    import torch
    _need(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1,'Profiler environment differs')
    from . import paper1600_predictor_smoke as predictor,paper1600_smoke_worker as native,paper1600_live as live
    output=ROOT/'profile'/arm;output.mkdir(parents=True,exist_ok=True)
    source_report=output/'source_request.json';summary_path=output/'complete.json'
    _need(not any(p.exists() or p.is_symlink() for p in (source_report,summary_path,output/'trace.json.gz')),
          'Prior profile requires review; no automatic overwrite')
    accepted=read_json(ROOT/'smoke'/'complete.json')['requests']
    captured=[]
    def profile_call(original,*args,**kwargs):
        _need(not captured,'Profiler may wrap only one real request')
        ctx=args[0]
        with _markers(torch,arm) as markers,LayerCudaTimer(torch,ctx) as layers,torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True,profile_memory=True,with_stack=False) as prof:
            result=original(*args,**kwargs)
            # One outer diagnostic synchronization, never one per layer.
            torch.cuda.synchronize()
            layer_rows=layers.read(result['decode_steps'])
        trace=_save_trace(prof,output);trace['cpu_intervals']=_cpu_spans(result,markers)
        trace['layer_gpu_events']=layer_rows
        trace['layer_gpu_event_scope']=('CUDA elapsed time from physical layer entry to exit on the model stream; '
            'may include stream waits or GPU idle time, excludes independent CPU wall time; profiling only')
        captured.append(trace)
        return result
    if arm=='demand':
        original=native._baseline
        def wrapped(*args,**kwargs):return profile_call(original,*args,**kwargs)
        with patch.object(native,'_baseline',wrapped):
            inner=_native_runner(native,arm,accepted)
            inner(job,guard)
    else:
        original=live.run
        def wrapped(*args,**kwargs):return profile_call(original,*args,**kwargs)
        with patch.object(live,'run',wrapped):
            inner=_predictor_runner(predictor)
            inner(job,guard)
    _need(len(captured)==1 and source_report.is_file(),'Real profiler path did not complete')
    source_result=read_json(source_report);records=source_result.get('requests')
    _need(isinstance(records,list) and len(records)==1 and 1<=records[0].get('decode_steps',0)<=8,
          'Profile source lacks a real bounded decode request')
    _need(verify(read_json(job['config_path']))==source,'Profile source code changed')
    result=dict(schema='paper1600-short-profile-v1',passed=True,arm=arm,config_sha256=job['config_sha256'],
        source_identity=source,input_id=records[0]['id'],decode_steps=records[0]['decode_steps'],
        tracing_scope='one cold full prefill and up to eight actual decode steps; instrumentation perturbs timing',
        cpu_markers='reported only if emitted by the profiler on the worker threads',
        intervals='trace-relative microseconds; union/span are not additive and do not establish causal speedup',
        trace=captured[0],source_request_sha256=sha_file(source_report),
        predictor_and_gpu_kernel_attribution='not inferred from categories alone',
        formal_timing=False,container_exit_and_gpu_release='supervisor must verify')
    budget(1<<16);atomic_json(summary_path,result)
    return result
