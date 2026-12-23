"""Independent short CUDA-activity diagnostic; never a timing campaign.

API reference checked against PyTorch v2.11.0 torch/profiler/profiler.py:
https://github.com/pytorch/pytorch/blob/v2.11.0/torch/profiler/profiler.py
Kineto gpu_memcpy/kernel timestamps share one trace's mapped microsecond clock.
Only those device activities are parsed: CUDA runtime and CPU brackets cannot
stand in for DMA. Separate trace files are not combined into one clock domain.

This module imports no Torch until Context is entered, loads no model, selects
no arm and owns no GPU guard. A caller must use it only for separate profiling.
"""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import re

MAX_BYTES=64<<20
DIRECTIONS=('HtoD','DtoH','DtoD')


class TraceBudgetExceeded(RuntimeError):pass


def _number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def union(intervals):
    merged=[]
    for start,end in sorted(intervals):
        if end<=start:continue
        if merged and start<=merged[-1][1]:merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
        else:merged.append((start,end))
    return merged


def _length(intervals):return sum(end-start for start,end in intervals)


def intersection(left,right):
    left,right=union(left),union(right);result=[];i=j=0
    while i<len(left) and j<len(right):
        start=max(left[i][0],right[j][0]);end=min(left[i][1],right[j][1])
        if start<end:result.append((start,end))
        if left[i][1]<=right[j][1]:i+=1
        else:j+=1
    return result


def _direction(name):
    name=re.sub('[^a-z0-9]','',str(name).lower())
    matches=[direction for direction,aliases in (
        ('HtoD',('htod','h2d','hosttodevice')),('DtoH',('dtoh','d2h','devicetohost')),
        ('DtoD',('dtod','d2d','devicetodevice'))) if any(alias in name for alias in aliases)]
    return matches[0] if len(matches)==1 else None


def _identity(value):
    return str(value) if isinstance(value,(int,str)) and not isinstance(value,bool) else None


def _stats(rows,*,bytes_expected=True):
    intervals=[row['interval'] for row in rows];merged=union(intervals)
    known=[row['bytes'] for row in rows if row['bytes'] is not None]
    missing=sum(row['bytes'] is None for row in rows)
    return {'events':len(rows),'interval_sum_ms':_length(intervals)/1000,
            'interval_union_ms':_length(merged)/1000,
            'known_bytes':sum(known) if bytes_expected else None,
            'missing_bytes_events':missing if bytes_expected else None,
            'bytes':sum(known) if bytes_expected and not missing else None}


def parse_trace(path,*,model_streams=None,max_bytes=MAX_BYTES):
    """Parse one Kineto trace without writing it or mixing external clocks.

    model_streams, if provided, contains (device, Kineto stream ID) pairs, not
    torch.cuda.Stream.cuda_stream pointers. Otherwise all captured CUDA kernels
    form the comparison; assigning those kernels to the model is caller-owned.
    """
    path=Path(path)
    if path.stat().st_size>max_bytes:raise TraceBudgetExceeded('Trace exceeds parser byte budget')
    document=json.loads(path.read_text())
    if not isinstance(document,dict) or not isinstance(document.get('traceEvents'),list):
        raise ValueError('Expected one Kineto Chrome trace object with traceEvents')
    selected=None if model_streams is None else {(str(device),str(stream)) for device,stream in model_streams}
    counts=Counter();rows=[]
    for event in document['traceEvents']:
        if not isinstance(event,dict):counts['malformed_events']+=1;continue
        category=str(event.get('cat','')).lower()
        if category not in ('gpu_memcpy','kernel'):
            counts['excluded_non_device_activities']+=1;continue
        if event.get('ph')!='X':counts['unsupported_device_phases']+=1;continue
        start,duration=event.get('ts'),event.get('dur')
        if not _number(start) or not _number(duration) or duration<0 or not math.isfinite(start+duration):
            counts['invalid_device_intervals']+=1;continue
        args=event.get('args',{})
        if not isinstance(args,dict):counts['malformed_device_args']+=1;continue
        device=_identity(args.get('device',event.get('pid')))
        stream=_identity(args.get('stream',event.get('tid')))
        if device is None or stream is None:counts['missing_device_or_stream']+=1;continue
        kind='kernel' if category=='kernel' else _direction(event.get('name',''))
        if kind is None:counts['unknown_memcpy_direction']+=1;continue
        size=args.get('bytes')
        size=int(size) if _number(size) and size>=0 and int(size)==size else None
        rows.append({'device':device,'stream':stream,'kind':kind,
            'interval':(float(start),float(start+duration)),'bytes':size})
    devices=[]
    for device in sorted({row['device'] for row in rows}):
        part=[row for row in rows if row['device']==device]
        by_kind={kind:[row for row in part if row['kind']==kind] for kind in (*DIRECTIONS,'kernel')}
        kernels=[row for row in by_kind['kernel'] if selected is None or (device,row['stream']) in selected]
        kernel_intervals=[row['interval'] for row in kernels]
        htod_intervals=[row['interval'] for row in by_kind['HtoD']]
        overlap_us=_length(intersection(htod_intervals,kernel_intervals))
        htod_us=_length(union(htod_intervals));kernel_us=_length(union(kernel_intervals))
        span_us=max(row['interval'][1] for row in part)-min(row['interval'][0] for row in part)
        streams=[]
        for stream,kind in sorted({(row['stream'],row['kind']) for row in part}):
            streams.append({'stream':stream,'kind':kind,
                **_stats([row for row in part if row['stream']==stream and row['kind']==kind],
                         bytes_expected=kind!='kernel')})
        devices.append({'device':device,'activity_span_ms':span_us/1000,
            'all_activity_union_ms':_length(union([row['interval'] for row in part]))/1000,
            'directions':{kind:_stats(by_kind[kind]) for kind in DIRECTIONS},
            'all_cuda_kernels':_stats(by_kind['kernel'],bytes_expected=False),
            'selected_kernels':_stats(kernels,bytes_expected=False),
            'htod_selected_kernel_overlap_ms':overlap_us/1000,
            'htod_without_selected_kernel_ms':(htod_us-overlap_us)/1000,
            'htod_fraction_overlapped':overlap_us/htod_us if htod_us else None,
            'selected_kernel_fraction_overlapped':overlap_us/kernel_us if kernel_us else None,
            'htod_fraction_of_activity_span':htod_us/span_us if span_us else None,
            'dma_streams':sorted({row['stream'] for row in part if row['kind']!='kernel'}),
            'kernel_streams':sorted({row['stream'] for row in by_kind['kernel']}),
            'streams':streams})
    return {'passed':bool(rows),'trace':str(path.resolve()),'trace_bytes':path.stat().st_size,
        'device_activity_events':len(rows),'counts':dict(counts),'devices':devices,
        'kernel_scope':'all captured CUDA kernels' if selected is None else 'explicit Kineto (device,stream) selection',
        'clock_scope':'One Kineto mapped Chrome ts/dur domain in microseconds; no perf_counter/CUDA-event clock subtraction.',
        'coverage_scope':'Only CUDA activity present in this trace; no extrapolation to full requests or other trace shards.',
        'interpretation':'Interval sums are diagnostic work totals, not request wall time. Overlap is interval-union intersection on the same device. Model ownership needs stream provenance. Missing bytes remain unknown.'}


class Context:
    """Skip one prefill forward, capture the next eight forwards as decode.

    The caller must already have initialized its model/CUDA and independently
    ensure those subsequent forwards really consume one decode token each.
    The sole post-forward hook calls prof.step(); it inspects no model tensors.
    A short/EOS trace is labelled with its actual forward coverage.
    """
    def __init__(self,model,output,*,max_bytes=MAX_BYTES):
        if not 8192<=max_bytes<=MAX_BYTES:raise ValueError('Trace output budget must be 8 KiB to 64 MiB')
        self._model=model;self.output=Path(output);self.max_bytes=max_bytes
        self._profile=self._handle=None;self._exports=0;self._trace_bytes=0;self.result=None
        self._prefill_drained=False

    def _ready(self,profile):
        self._exports+=1
        if self._exports!=1:raise RuntimeError('Expected exactly one CUDA trace shard')
        partial=self.output/'trace.json.partial'
        try:
            # PyTorch's public exporter accepts a path, not a capped writer.
            # Enforce retained-product size after the complete export; this
            # cannot promise an instantaneous bound on its temporary file.
            profile.export_chrome_trace(str(partial))
            self._trace_bytes=partial.stat().st_size
            if self._trace_bytes>self.max_bytes-4096:
                raise TraceBudgetExceeded('Full trace export exceeds budget; no truncated trace is accepted')
            partial.replace(self.output/'trace.json')
        except BaseException:
            partial.unlink(missing_ok=True)
            Path(str(partial)+'.tmp').unlink(missing_ok=True)
            raise

    def __enter__(self):
        import torch
        if not torch.cuda.is_initialized():raise RuntimeError('An already initialized GPU model is required')
        if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            raise RuntimeError('CUDA profiler activity is unavailable')
        self.output.mkdir(parents=True,exist_ok=True)
        if any(self.output.iterdir()):raise FileExistsError('Independent profiling output directory must be empty')
        self._version=str(torch.__version__)
        scheduled=torch.profiler.schedule(wait=1,warmup=0,active=8,repeat=1)
        def schedule(step):
            if step==1 and not self._prefill_drained:
                # CPU-forward completion does not prove physical prefill GPU
                # work is finished. Drain before the profiler's first active
                # transition, not inside the formal inference/timing path.
                torch.cuda.synchronize()
                self._prefill_drained=True
            return scheduled(step)
        self._profile=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA],
            schedule=schedule,on_trace_ready=self._ready,
            record_shapes=False,with_stack=False,profile_memory=False)
        try:
            self._profile.__enter__()
            profile=self._profile
            def advance(_module,_args,_output):profile.step()
            self._handle=self._model.register_forward_hook(advance)
        except BaseException as error:
            if self._profile is not None:
                try:self._profile.__exit__(*sys_exc_info())
                except BaseException as cleanup_error:error.add_note('Profiler startup cleanup failed: '+repr(cleanup_error))
                finally:self._profile.on_trace_ready=None
            self._profile=self._model=None
            raise
        return self

    def __exit__(self,kind,error,traceback):
        profile=self._profile;failure=error
        try:
            if self._handle is not None:self._handle.remove()
            self._handle=None
        except BaseException as cleanup_error:
            if failure is not None:failure.add_note('CUDA trace cleanup failed: '+repr(cleanup_error))
            else:failure=cleanup_error
        try:
            profile.__exit__(kind,error,traceback)
        except BaseException as cleanup_error:
            if failure is not None:failure.add_note('CUDA profiler stop failed: '+repr(cleanup_error))
            else:failure=cleanup_error
        finally:
            forwards=int(profile.step_num)
            self.result={'passed':failure is None and forwards>1 and (self.output/'trace.json').is_file(),
                'torch_version':self._version,'profile_only':True,'activities':['CUDA'],
                'record_shapes':False,'with_stack':False,'profile_memory':False,
                'completed_model_forwards':forwards,'decode_forwards_covered':min(8,max(0,forwards-1)),
                'requested_decode_forwards':8,'prefill_forwards_skipped':min(1,forwards),
                'shape_coverage_verified_by_context':False,
                'activity_validation_required':True,
                'prefill_gpu_drain_completed':self._prefill_drained,
                'profiling_perturbation':'One full-device synchronize after prefill before active capture; never formal timing.',
                'coverage_assumption':'First forward is prefill; subsequent forwards are true single-token decode. Caller must verify.',
                'warmup_note':'No profiler warmup; caller owns model/operator warmup. Separate diagnostic, never formal timing.',
                'trace_bytes':self._trace_bytes,'max_output_bytes':self.max_bytes,
                'budget_scope':'Retained trace plus capture receipt; full temporary export is checked afterwards.',
                'error':None if failure is None else (type(failure).__name__+': '+str(failure))[:1000]}
            profile.on_trace_ready=None
            self._profile=self._model=None
            payload=json.dumps(self.result,ensure_ascii=False,indent=2).encode()
            trace_size=(self.output/'trace.json').stat().st_size if (self.output/'trace.json').exists() else 0
            if len(payload)+trace_size>self.max_bytes:
                # The fixed reserve above normally makes this unreachable.
                if failure is None:failure=TraceBudgetExceeded('Trace plus capture receipt exceeds output budget')
                (self.output/'trace.json').unlink(missing_ok=True)
                self.result['passed']=False;self.result['error']=str(failure)
                payload=json.dumps(self.result,ensure_ascii=False,indent=2).encode()
            (self.output/'capture.json').write_bytes(payload)
        if error is None and failure is not None:raise failure
        return False


def sys_exc_info():
    # Lazy helper avoids retaining traceback/frame references on a context.
    import sys
    return sys.exc_info()
