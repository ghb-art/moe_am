"""Independent smoke trial with failure-safe cleanup and unchanged measurement boundaries."""
from __future__ import annotations
import contextlib
import sys
import time
from .common import BusinessBusy, check_lease
from .history_live_b import PureDecodeObserver
from .local_single_inline_v3_probe import NativeAuditProbe as SerialMethodObserver
from .local_single_cpu_benchmark import (METHODS,LAYERS,_rss,CaptureCpuPrediction,_text_sha,
    _stop_reason,_rows,_summary,maintenance_summary)


def _cleanup_trial(model,probe,actor,work_stream,prediction_stream,original):
    errors=[];intermediate=None
    if original is not None and actor is not None and not actor.closed:
        try:
            with actor.lock:
                if actor.error is None:actor.error=original
            actor.finish()
        except BaseException as exc:errors.append(exc)
    if work_stream is not None and prediction_stream.busy:
        try:prediction_stream.release()
        except BaseException as exc:errors.append(exc)
    try:intermediate=probe.close()
    except BaseException as exc:errors.append(exc)
    if original is not None or errors:model._inline_observer_poisoned=True
    if original is not None:
        if errors and hasattr(original,'add_note'):
            original.add_note('Trial cleanup errors; model must be discarded: '+
                              '; '.join(type(x).__name__+': '+str(x) for x in errors))
        return intermediate
    if errors:
        priority=next((x for x in errors if isinstance(x,(BusinessBusy,KeyboardInterrupt))),None)
        if priority is not None:
            if len(errors)>1 and hasattr(priority,'add_note'):
                priority.add_note('Additional cleanup errors: '+str([x for x in errors if x is not priority]))
            raise priority
        raise RuntimeError('Trial cleanup failed; model must not be reused') from errors[0]
    return intermediate


def _trial(model,tokenizer,spec,modules,history,record,prompt,meta,*,method,maximum,
           lease,round_index,prediction_stream,diagnostic=False):
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    from .history_live_clock import GPUClockProbe,clock_origin_bounds,take_cuda_anchor
    from .local_single_async import SingleDecodeObserver
    from .local_single_cpu_actor import make_cpu_actor
    if method not in METHODS:raise ValueError('Unknown CPU asynchronous comparison method')
    check_lease(lease);prediction_stream.require_idle()
    rss_before=_rss(); alloc_before=torch.cuda.memory_allocated(0); reserved_before=torch.cuda.memory_reserved(0)
    torch.cuda.reset_peak_memory_stats(0)
    actor=work_stream=capture=None
    model_stream=torch.cuda.current_stream();first_anchor=take_cuda_anchor(torch,model_stream)
    probe=GPUClockProbe(torch,torch.device('cuda:0'),interval_seconds=.05 if diagnostic else .25)
    try:
        probe.start(); started=time.perf_counter_ns()
        ids=tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
        inputs=torch.tensor([ids],dtype=torch.long,device=input_device(model))
        reset_request_state(model);torch.manual_seed(17)
        if method=='cpu_async':
            predictor=history.for_request(record,capacity=64,audit=diagnostic)
            if diagnostic:
                capture=CaptureCpuPrediction(predictor);predictor=capture
            work_stream=prediction_stream.acquire()
            # Only D2H transfers use this stream; query projection, scoring and
            # Gate arithmetic remain on CPU.
            actor=make_cpu_actor(predictor,work_stream,lease_path=lease)
            observer=SingleDecodeObserver(model,spec,modules,actor,target_layers=LAYERS,lease_path=lease)
        else:observer=PureDecodeObserver(model,lease)
        native_audit=(SerialMethodObserver(model,spec,modules,'pure',None,lease,
                      expected_trace=record,verify_inputs=True) if diagnostic else None)
        with torch.inference_mode(),contextlib.ExitStack() as stack:
            stack.enter_context(observer)
            if native_audit is not None:stack.enter_context(native_audit)
            output=model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                  generation_config=generation_config(model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            torch.cuda.current_stream().synchronize();generation_end=time.perf_counter_ns()
        if actor is not None:
            results,queue_stats=actor.finish()
            if actor.worker.is_alive():raise RuntimeError('CPU actor did not exit')
            queue_stats['retained_snapshot_accounting_upper_bound_bytes']=queue_stats.pop('retained_snapshot_bytes')
            queue_stats['max_pending_and_retained_accounting_bound_bytes']=queue_stats.pop('max_pending_and_retained_bytes')
            prediction_stream.release()
        else:results,queue_stats=[],None
        drained=time.perf_counter_ns()
        text=tokenizer.decode(generated,skip_special_tokens=True);finished=time.perf_counter_ns()
    finally:
        intermediate=_cleanup_trial(model,probe,actor,work_stream,prediction_stream,sys.exc_info()[1])
    try:
        last_anchor=take_cuda_anchor(torch,model_stream)
        calibration=clock_origin_bounds(first_anchor,last_anchor,intermediate=intermediate)
        if ids!=record['input_ids'] or _text_sha(prompt)!=record['text_sha256']:
            raise ValueError('Actual prompt or encoded IDs differ')
        if generated!=meta['generated_token_ids'][:maximum] or observer.calls!=len(generated):
            raise RuntimeError('Native generated tokens or decode count differ')
        stop=_stop_reason(generated,model.generation_config.eos_token_id,maximum)
        if maximum==65 and stop!=meta['stop_reason']:raise RuntimeError('Natural stopping reason differs')
        steps=len(generated)-1
        if steps<0:raise RuntimeError('Generation returned no token')
        if actor is not None and (len(results)!=steps*len(LAYERS) or len(observer.boundaries)!=steps*len(LAYERS)):
            raise RuntimeError('CPU prediction/target event coverage incomplete')
        if native_audit is not None:
            wanted={k:steps*(27 if k in ('a','ffn') else 26) for k in native_audit.smoke_checks}
            if native_audit.smoke_checks!=wanted:raise RuntimeError('Native branch or Gate smoke checks incomplete')
            consumed=torch.cat(native_audit.input_ids).cpu().tolist() if native_audit.input_ids else []
            if consumed!=generated[:-1]:raise RuntimeError('Consumed decode IDs differ')
        events=[] if actor is None else _rows(record['id'],method,round_index,results,
            observer.boundaries,first_anchor,calibration,details_audited=diagnostic)
        for event in events:
            markers=observer.boundaries[(event['decode_step'],event['target_layer'])]
            event['native_gpu_trigger_to_gate_entry_ms']=float(
                markers['first_trigger'].elapsed_time(markers['target_gate_entry']))
            event['native_gpu_gate_interval_ms']=float(
                markers['target_gate_entry'].elapsed_time(markers['target_gate_ready']))
        first_ready=observer.first_ready_ns if actor else observer.decode_start_ns
        gpu_start=observer.prefill_start_event if actor else observer.prefill_gpu_start
        gpu_end=observer.prefill_end_event if actor else observer.prefill_gpu_end
        summary={'request_id':record['id'],'method':method,'round':round_index,'diagnostic':diagnostic,
            'generated_token_ids':generated,'token_ids_equal':True,'stop_reason':stop,
            'stop_reason_equal':(stop==meta['stop_reason']) if maximum==65 else None,
            'real_decode_forwards':steps,'request_wall_ms':(finished-started)/1e6,
            'prefill_first_token_ready_wall_ms':(first_ready-observer.prefill_start_ns)/1e6 if first_ready else None,
            'prefill_gpu_ms':gpu_start.elapsed_time(gpu_end),
            'decode_wall_ms':(generation_end-first_ready)/1e6 if first_ready else None,
            'decode_including_drain_ms':(drained-first_ready)/1e6 if first_ready else None,
            'decode_ms_per_token':(drained-first_ready)/1e6/steps if first_ready and steps else None,
            'post_model_drain_wall_ms':(drained-generation_end)/1e6,'queue':queue_stats,
            'deadline_main':_summary([x for x in events if x['scope']=='main']),
            'clock_calibrated':calibration['valid'],'clock_failure_reason':calibration['failure_reason'],
            'gpu_allocated_before_bytes':alloc_before,'gpu_reserved_before_bytes':reserved_before,
            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(0),
            'rss_before':rss_before,'rss_after':_rss(),'cpu_consumer':True,
            'execution':'CPU FIFO actor with GPU D2H transfer' if actor else 'pure',
            'prediction_compute_device':'cpu' if actor else None,
            'actor_maintenance':maintenance_summary(actor.maintenance) if actor else {},
            'native_checks':native_audit.smoke_checks if native_audit else None,
            'note':'smoke timings include diagnostic CPU snapshots and native hooks' if diagnostic else None,
            'timing_endpoint':'tokenization start through model completion, CPU actor drain, transfer stream completion and text ready'}
        anchors=[{'low_ns':a['low_ns'],'high_ns':a['high_ns'],
                  'gpu_ms_from_initial':float(first_anchor['event'].elapsed_time(a['event']))}
                 for a in [first_anchor,*intermediate,last_anchor]]
        return (summary,events,{'calibration':calibration,'anchors':anchors},
                capture.rows if capture else [], actor.maintenance if actor else [])
    except BaseException:
        model._inline_observer_poisoned=True
        raise
