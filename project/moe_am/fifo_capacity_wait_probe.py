"""Independent GPU stream-dependency diagnostic, never a formal timing rerun.

The original wait_event call executes exactly once. Timing markers A/B surround
that submission on the model stream; an already-completed request anchor O
allows forward O->A/B/copy-end measurements on the same GPU. A->B includes
marker/host submission gaps. Copy-end minus A is remaining readiness at A,
not a measurement of the driver's exact semaphore stall or pure DMA time.
"""
from contextlib import contextmanager
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import threading
import time
import weakref

from .common import atomic_json,check_lease,now,read_json,sha_file

PARENT=Path('/opt/moe/data/results/deepseek_fifo_capacity_v1')
OUT=PARENT/'wait_probe'
FIELDS=('request_id','arm','phase','decode_step','layer','expert','transfer_kind',
        'copy_submit_phase','copy_submit_step','status','anchor_to_A_ms','anchor_to_B_ms',
        'anchor_to_copy_end_ms','signed_copy_minus_A_ms','remaining_copy_at_before_marker_ms',
        'gpu_wait_envelope_ms','host_A_enqueue_us','host_wait_enqueue_us','host_B_enqueue_us',
        'host_probe_submit_us','float32_tail_rounding_bound_ms','actual_semaphore_stall_ms')


def _stream_id(stream):return str(stream.device),int(stream.cuda_stream)


def _f32(value):return struct.unpack('f',struct.pack('f',float(value)))[0]


def _f32_ulp(value):
    value=abs(_f32(value));bits=struct.unpack('I',struct.pack('f',value))[0]
    if bits>=0x7f7fffff:return math.inf
    return struct.unpack('f',struct.pack('I',bits+1))[0]-value


def dependency_times(t_a,t_b,t_copy):
    """Arithmetic only; all three inputs are forward elapsed from common O."""
    if any(not math.isfinite(x) or x<0 for x in (t_a,t_b,t_copy)) or t_b<t_a:
        raise ValueError('Invalid completed forward CUDA event timestamps')
    signed=t_copy-t_a
    return dict(anchor_to_A_ms=t_a,anchor_to_B_ms=t_b,anchor_to_copy_end_ms=t_copy,
        signed_copy_minus_A_ms=signed,remaining_copy_at_before_marker_ms=max(0.,signed),
        gpu_wait_envelope_ms=t_b-t_a,
        float32_tail_rounding_bound_ms=(_f32_ulp(t_a)+_f32_ulp(t_copy))/2,
        actual_semaphore_stall_ms=None)


def _consumer_metadata(cache,token,request_id,arm):
    callback=vars(cache).get('acquire')
    requests=[]
    for value in getattr(callback,'args',()):
        obj=value() if isinstance(value,weakref.ReferenceType) else None
        if obj is not None and hasattr(obj,'observer') and hasattr(obj,'request_id'):
            requests.append(obj)
    if len(requests)!=1 or requests[0].request_id!=request_id:
        raise RuntimeError('Cannot bind this actual cache acquire to its request observer')
    request=requests[0]
    if request.owner!=threading.get_ident():raise RuntimeError('Expert handoff left model owner')
    from .local_prefetch_13g_runtime import _step
    step=_step(request.observer);record=token.record
    return dict(request_id=request_id,arm=arm,phase='prefill' if step is None else 'decode',
        decode_step=step,layer=int(record['layer']),expert=int(record['expert']),
        transfer_kind=record['kind'],copy_submit_phase=record.get('phase'),
        copy_submit_step=record.get('step'))


class WaitProbe:
    """One request, bounded by actual expert handoffs; release after drain."""
    def __init__(self,torch,model_stream,request_id,arm,*,metadata=_consumer_metadata):
        self.torch,self.model_stream,self.request_id,self.arm=torch,model_stream,request_id,arm
        self.owner,self.metadata=threading.get_ident(),metadata
        self.origin=torch.cuda.Event(enable_timing=True)
        self.origin.record(model_stream);self.origin.synchronize()
        self.events=[];self.local=threading.local();self.installed=False

    @contextmanager
    def installed_scope(self,*,handoff_class=None,stream_class=None):
        if handoff_class is None:
            from .cpu_stream_cache import _StreamDemandHandoff
            handoff_class=_StreamDemandHandoff
        stream_class=stream_class or self.torch.cuda.Stream
        old_handoff=handoff_class._retain_or_finish_transfer;old_wait=stream_class.wait_event
        if self.installed:raise RuntimeError('A request probe cannot be nested')
        self.installed=True
        def handoff(cache,token):
            if threading.get_ident()!=self.owner:raise RuntimeError('Non-model handoff in wait probe')
            if _stream_id(cache.consumer_stream)!=_stream_id(self.model_stream):
                raise RuntimeError('The actual consumer is not the model stream')
            row=self.metadata(cache,token,self.request_id,self.arm)
            state={'row':row,'token':token,'waits':0}
            previous=getattr(self.local,'active',None);self.local.active=state
            try:
                result=old_handoff(cache,token)
            finally:self.local.active=previous
            if result is True and state['waits']!=1:
                raise RuntimeError('An actual GPU demand dependency escaped the probe')
            if result is False and state['waits']:
                raise RuntimeError('A handoff reported no dependency after queuing one')
            if not state['waits']:
                self.events.append((dict(row,status='no_gpu_dependency'),None,None,None))
            return result
        def wait(stream,event):
            active=getattr(self.local,'active',None)
            if active is None:return old_wait(stream,event)
            if (threading.get_ident()!=self.owner or _stream_id(stream)!=_stream_id(self.model_stream)
                    or event is not active['token'].end or active['waits']):
                raise RuntimeError('Unexpected stream/event in actual expert demand handoff')
            start=time.perf_counter_ns()
            a=self.torch.cuda.Event(enable_timing=True);a.record(stream)
            after_a=time.perf_counter_ns()
            result=old_wait(stream,event)
            after_wait=time.perf_counter_ns()
            b=self.torch.cuda.Event(enable_timing=True);b.record(stream)
            after_b=time.perf_counter_ns()
            row=dict(active['row'],status='gpu_dependency',host_A_enqueue_us=(after_a-start)/1e3,
                host_wait_enqueue_us=(after_wait-after_a)/1e3,host_B_enqueue_us=(after_b-after_wait)/1e3,
                host_probe_submit_us=(after_b-start)/1e3)
            self.events.append((row,a,b,event));active['waits']+=1
            return result
        handoff_class._retain_or_finish_transfer=handoff;stream_class.wait_event=wait
        try:yield self
        finally:
            handoff_class._retain_or_finish_transfer=old_handoff;stream_class.wait_event=old_wait
            self.installed=False

    def finish(self,*,expected_wait_events):
        if self.installed:raise RuntimeError('Finish only after removing diagnostic wrappers')
        rows=[];count=0
        for metadata,a,b,end in self.events:
            row=dict(metadata)
            if a is None:
                row.update(gpu_wait_envelope_ms=0.,remaining_copy_at_before_marker_ms=0.,
                    host_probe_submit_us=0.,actual_semaphore_stall_ms=None)
            else:
                if not all(event.query() for event in (self.origin,a,b,end)):
                    raise RuntimeError('Request drain did not complete captured timing events')
                row.update(dependency_times(self.origin.elapsed_time(a),self.origin.elapsed_time(b),
                                            self.origin.elapsed_time(end)))
                count+=1
            rows.append(row)
        if count!=expected_wait_events:
            raise RuntimeError(f'Captured {count} GPU dependencies but native cache counted {expected_wait_events}')
        self.events.clear()
        return rows


def summarize(rows,trial):
    decode=[r for r in rows if r['phase']=='decode'];steps=trial['decode_steps']
    envelope=sum(r['gpu_wait_envelope_ms'] for r in decode)
    tail=sum(r['remaining_copy_at_before_marker_ms'] for r in decode)
    return dict(request_id=trial['request_id'],arm=trial['arm'],decode_steps=steps,
        decode_wait_events=sum(r['status']=='gpu_dependency' for r in decode),
        decode_no_wait_calls=sum(r['status']=='no_gpu_dependency' for r in decode),
        prefill_wait_events=sum(r['status']=='gpu_dependency' and r['phase']=='prefill' for r in rows),
        decode_gpu_wait_envelope_ms=envelope,decode_remaining_copy_at_before_marker_ms=tail,
        decode_gpu_wait_envelope_ms_per_token=envelope/steps if steps else None,
        decode_remaining_copy_at_before_marker_ms_per_token=tail/steps if steps else None,
        decode_host_probe_submit_us=sum(r.get('host_probe_submit_us',0.) for r in decode),
        diag_decode_ms=trial['decode_ms'],diag_request_ms=trial['request_ms'],
        actual_semaphore_stall_ms=None,
        actual_semaphore_stall_reason='Not directly measured. A/B GPU envelope includes marker/host enqueue gaps; copy-end minus A is remaining readiness at A, not exact driver semaphore stall or pure DMA.')


def _csv(path,rows,fields=None):
    fields=list(fields or rows[0])
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'wt',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fields,extrasaction='raise');writer.writeheader()
        writer.writerows({key:row.get(key) for key in fields} for row in rows)


def calibrate(torch,model,copy,guard):
    """Isolated known-order checks; synchronization never enters real events."""
    guard();origin=torch.cuda.Event(enable_timing=True);origin.record(model);origin.synchronize()
    cpu=torch.empty(1<<18,dtype=torch.uint8,device='cpu',pin_memory=True)
    gpu=torch.empty_like(cpu,device=model.device)
    rows=[]
    for number in range(8):
        # Ready copy is guaranteed to precede A, with no reverse elapsed call.
        end=torch.cuda.Event(enable_timing=True);end.record(copy);end.synchronize()
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        a.record(model);host=time.perf_counter_ns();model.wait_event(end)
        submit=(time.perf_counter_ns()-host)/1e3;b.record(model);model.synchronize()
        ready=dependency_times(origin.elapsed_time(a),origin.elapsed_time(b),origin.elapsed_time(end))
        if ready['signed_copy_minus_A_ms']>0:raise RuntimeError('Known-ready calibration order violated')
        # Force a positive readiness interval through a real copy after A.
        a2=torch.cuda.Event(enable_timing=True);b2=torch.cuda.Event(enable_timing=True)
        end2=torch.cuda.Event(enable_timing=True);a2.record(model)
        copy.wait_event(a2)
        with torch.cuda.stream(copy):gpu.copy_(cpu,non_blocking=True);end2.record(copy)
        model.wait_event(end2);b2.record(model);model.synchronize()
        positive=dependency_times(origin.elapsed_time(a2),origin.elapsed_time(b2),origin.elapsed_time(end2))
        if positive['signed_copy_minus_A_ms']<0:raise RuntimeError('Known-positive calibration order violated')
        # Independent CPU marker-submission overhead; same ready-end and no
        # per-wait diagnostic synchronizations inside measured CPU intervals.
        start=time.perf_counter_ns();model.wait_event(end)
        plain=(time.perf_counter_ns()-start)/1e3
        start=time.perf_counter_ns();extra=torch.cuda.Event(enable_timing=True);extra.record(model)
        model.wait_event(end);extra_b=torch.cuda.Event(enable_timing=True);extra_b.record(model)
        markers=(time.perf_counter_ns()-start)/1e3;model.synchronize()
        if number>=3:
            rows.append(dict(repeat=number-3,kind='known_ready',cpu_wait_submit_us=submit,
                plain_ready_wait_submit_us=plain,with_A_B_ready_wait_submit_us=markers,**ready))
            rows.append(dict(repeat=number-3,kind='known_positive_copy',**positive))
    numeric=[]
    for elapsed in (1000.,10000.,100000.):
        for interval in (.001,.01,.1):
            got=_f32(elapsed+interval)-_f32(elapsed)
            numeric.append(dict(anchor_elapsed_ms=elapsed,true_interval_ms=interval,
                rounded_float32_difference_ms=got,error_ms=got-interval))
    guard()
    return dict(passed=True,prewarm_repeats=3,measured_repeats=5,rows=rows,
        common_anchor_forward_only=True,negative_elapsed_api_used=False,
        single_event_timer_hardware_resolution_ms=None,
        hardware_resolution_note='Not independently identified; calibration records observed event intervals and a separate FP32-format rounding bound.',
        long_float_difference_examples=numeric,long_float_examples_are_synthetic_arithmetic_not_GPU_measurements=True,
        extra_GPU_tensor_bytes=gpu.numel()*gpu.element_size(),extra_pinned_bytes=cpu.numel()*cpu.element_size(),
        scope='Independent diagnostic calibration, excluded from all request timers; not a correction subtracted from measured envelopes.')


def run(job,guard):
    """One model load and exactly5x3 diagnostic full requests; never launches."""
    import torch
    from .fifo_capacity_gpu import load_inputs,read_reference,input_scope,_write_trial
    from .fifo_capacity_core import FifoHistory
    from .fifo_capacity_live import ARMS,run_request,transfer_wait_scope
    from .fine_sim_lru_replay import load_fixed_bank,TraceRowResolver
    from .fine_lossless_store import decode_trace,replay_extension
    from .fifo_capacity_replay import load_prefix
    from .cpu_background_model import build
    from .layer_lru_13g import execution
    from .layer_lru_13g_cache import layout_metadata
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .five_core_live import _rss
    from .noextra_precision import settings
    out=Path(job.get('output_root',OUT)).resolve()
    if out!=OUT.resolve():raise ValueError('Independent wait diagnostic output path required')
    selection=read_json(PARENT/'selection.json');capacity=int(job['capacity'])
    formal=read_json(PARENT/'gpu/request/complete.json')
    if (not formal.get('passed') or formal.get('trials')!=45 or capacity!=selection['chosen_capacity']
            or capacity!=64 or torch.get_num_threads()!=1):
        raise ValueError('The completed formal45 and validation-selected64 reference are required')
    check_lease(job['lease_path']);guard();began=time.perf_counter();out.mkdir(parents=True,exist_ok=True)
    saved=read_json('/opt/moe/data/results/local_cross_layer_noextra_v1/precision_settings.json')['settings']
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=saved['bf16_reduced_precision_reduction']
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=saved['fp16_reduced_precision_reduction']
    if settings()!=saved:raise ValueError('Frozen arithmetic settings differ')
    ids,items,records,metadata=load_inputs();arrays,coords,_=load_fixed_bank(
        PARENT.parent/'deepseek_wildchat_coarse_v1/bank_1024')
    histories={}
    def factory(_records,gate,**_kwargs):
        from .history_bitwidth_native import load
        from .cpu_native_core import numpy_blas_provider
        module,provider=load(),numpy_blas_provider()
        for arm in ('coarse','fifo'):
            histories[arm]=FifoHistory(arrays,coords,gate,module,provider,capacity=capacity,
                mode=arm,bindings=None,guard=lambda:None)
        return histories['coarse']
    ctx=None;primary=None
    try:
        with execution('layer_prefetch',torch),input_scope(records,metadata,factory):
            ctx,layout,plan,cap,move,_,_,setup=build({**job,'mode':'background'},guard)
        setup['physical_layer_cache']=layout_metadata(ctx,'layer')
        atomic_json(out/'setup.json',setup)
        calibration=calibrate(torch,ctx.model_stream,ctx.copy_stream,guard)
        _csv(out/'calibration.csv',calibration['rows'],sorted({k for row in calibration['rows'] for k in row}))
        atomic_json(out/'calibration.json',calibration)
        evaluator={rid:dict(decode_trace(items[rid]),**records[rid]) for rid in ids}
        refs={(arm,rid):read_reference(arm,capacity,rid) for arm in ('coarse','fifo') for rid in ids}
        def prepare(arm,rid):
            if arm=='demand':return None,0.
            history=histories[arm];ctx.cpu_history=history;start=time.perf_counter()
            if arm=='fifo':
                with replay_extension():history.prepare_request(records[rid],
                    load_prefix(capacity,rid,root=PARENT)['fine_state'],loader=TraceRowResolver())
            else:history.prepare_request(records[rid],None)
            return history.for_request(records[rid]),time.perf_counter()-start
        warmups=[]
        for arm in ARMS:
            with execution('layer_demand' if arm=='demand' else 'layer_prefetch',torch),transfer_wait_scope():
                request,prefix_s=prepare(arm,ids[0])
                result=run_request(ctx,layout,plan,cap,move,guard,evaluator[ids[0]],metadata[ids[0]],
                    arm=arm,maximum=9,reference=refs.get((arm,ids[0])),prepared_request=request)
            warmups.append(dict(arm=arm,actual_decode_steps=result['decode_steps'],prefix_restore_s=prefix_s))
        trials=[];summaries=[]
        # Rotate the three methods by request, with one full run per arm.
        for position,rid in enumerate(ids):
            arms=list(ARMS[position%3:]+ARMS[:position%3])
            for arm in arms:
                guard();check_lease(job['lease_path'])
                with execution('layer_demand' if arm=='demand' else 'layer_prefetch',torch),transfer_wait_scope():
                    request,prefix_s=prepare(arm,rid)
                    probe=WaitProbe(torch,ctx.model_stream,rid,arm)
                    with probe.installed_scope():
                        result=run_request(ctx,layout,plan,cap,move,guard,evaluator[rid],metadata[rid],
                            arm=arm,maximum=65,reference=refs.get((arm,rid)),prepared_request=request)
                    rows=probe.finish(expected_wait_events=result['cache_stats']['demand_gpu_wait_events'])
                summary=summarize(rows,result);summaries.append(summary)
                directory=out/'requests'/arm/hashlib.sha256(rid.encode()).hexdigest()[:24]
                directory.mkdir(parents=True,exist_ok=True)
                _csv(directory/'wait_events.csv.gz',rows,FIELDS)
                result.update(wait_probe=summary,prefix_restore_s=prefix_s,cpu_memory=_rss(),
                    sampled_device_peak_since_worker_start_bytes=guard.max_device_used_bytes,
                    diagnostic_instrumented_not_formal_timing=True,
                    actual_semaphore_stall_ms=None)
                receipt=_write_trial(directory,result,job)
                trials.append(dict(arm=arm,request_id=rid,trial=str(directory/'trial.json'),
                    trial_sha256=receipt['trial_sha256'],events_sha256=receipt['events_sha256'],
                    wait_events=str(directory/'wait_events.csv.gz'),wait_events_sha256=sha_file(directory/'wait_events.csv.gz')))
                del rows,probe,result
                print(json.dumps(dict(phase='wait_probe',arm=arm,request_id=rid,trials=len(trials))),flush=True)
        _csv(out/'summary_by_request.csv',summaries)
        torch.cuda.synchronize();close_persistent_slots(ctx);guard()
        # The launcher owns mutable status/config/release records in the same
        # directory. Bind only the independently sealed scientific artifacts.
        scientific=[out/name for name in ('setup.json','calibration.json','calibration.csv','summary_by_request.csv')]
        for trial in trials:
            folder=Path(trial['trial']).parent
            scientific.extend(folder/name for name in ('trial.json','events.json.gz','complete.json','wait_events.csv.gz'))
        outputs={str(path.relative_to(out)):sha_file(path) for path in sorted(scientific)}
        value=dict(passed=True,schema='independent-model-stream-wait-diagnostic-v1',at=now(),
            identity=job['identity'],capacity=capacity,trial_count=len(trials),trials=trials,outputs=outputs,
            calibration='calibration.json',summary='summary_by_request.csv',warmups=warmups,
            formal45_sha256=sha_file(PARENT/'gpu/request/complete.json'),
            selection_sha256=sha_file(PARENT/'selection.json'),resources_closed=True,
            source_sha256=sha_file(__file__),actual_semaphore_stall_ms=None,
            wall_seconds=time.perf_counter()-began,
            scope='15 separate diagnostic requests; A/B GPU envelopes and readiness tails are not pure DMA/exact driver semaphore stalls and do not replace the sealed formal45 performance.',
            no_sealed_scientific_source_or_output_modified=True)
        atomic_json(out/'complete.json',value);return value
    except BaseException as error:primary=error;raise
    finally:
        if ctx is not None and not ctx.expert_slot_engine.closed:
            try:torch.cuda.synchronize();close_persistent_slots(ctx)
            except BaseException as cleanup:
                if primary is not None:primary.add_note('Probe slot cleanup: '+repr(cleanup))
                else:raise
