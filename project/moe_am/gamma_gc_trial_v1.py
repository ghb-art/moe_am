"""Source-frozen serial-only request derivative; common safe timestamp/seal cleanup.

Numerical/model/prediction code comes from gamma_async_trial.run_trial.
Only the three authorized serial arms are accepted. Hook lifetime now extends
through drain, timestamp extraction and result sealing in every version.
"""
from __future__ import annotations
import contextlib
import time
from .common import check_lease
from .gamma_async_trial import (NativeGateCapture, RssSampler, _rss, _cpu_serial_observer_class,
    _event_offset, _gpu_candidate, LAYERS, MAX_STEPS)
from .gamma_async_lifecycle import rebind_graphs

def run_trial(context, *, method, round_index, record, prompt, metadata, native_reference,
              maximum=65, diagnostic_trace=None, reference_predictions=None, phases):
    """Run one real request and return (trial, events); no artifact is written.

    Exact a/m/z and Gate/weight bitwise checks require ``diagnostic_trace`` and
    are intentionally outside formal timing. ``reference_predictions`` should
    be the independently validated same-device stage's mapping (step, layer).
    """
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .five_core_live import SerialMethodObserver
    from .history_live_b import PureDecodeObserver
    from .history_live_clock import GPUClockProbe, clock_origin_bounds, take_cuda_anchor
    from .local_cross_layer_request import _stop_reason, _text_sha
    from .local_single_graph_serial import SerialGraphRequest, SerialOrigin
    from .local_single_graph_live_smoke import cleanup_failed_request

    phases.mark('request_anchor_and_sampler_setup')
    ctx=context;check_lease(ctx.lease_path);ctx.claim()
    if (method not in ('Pure','A-S','B-S') or type(round_index) is not int or round_index < 0
            or type(maximum) is not int or not 2 <= maximum <= 65
            or not isinstance(record.get('id'),str) or not isinstance(prompt,str)):
        ctx.release();raise ValueError('Invalid real-request trial configuration')
    if ctx.torch is not torch or torch.cuda.current_stream(device=ctx.model_stream.device) != ctx.model_stream:
        ctx.release();raise RuntimeError('Expected original model-owner CUDA stream')
    rid=record['id']; M,P,C=ctx.model_stream,ctx.prediction_stream,ctx.copy_stream
    actor=predictor=observer=ledger=native_audit=None;rows=[];queue_stats=None;error=None
    audited_predictions=set()
    def prediction_audit(step, layer, stage, result):
        from .five_core_evaluation import _tensor_sha
        key=(step,layer)
        if stage!='first' or key in audited_predictions or reference_predictions is None:
            raise ValueError('Invalid or unreferenced diagnostic prediction')
        expected=reference_predictions[key].get('predicted_state_sha256')
        if not expected or _tensor_sha(result['state']) != expected:
            raise ValueError('Diagnostic BF16 prediction residual differs from replay')
        audited_predictions.add(key)
    audit_callback=prediction_audit if diagnostic_trace is not None and method!='Pure' else None
    if audit_callback is not None and reference_predictions is None:
        ctx.release();raise ValueError('Diagnostic prediction requires audited state references')
    clock=sampler=None; stack=contextlib.ExitStack()
    try:
        first_anchor=take_cuda_anchor(torch,M)
        clock=GPUClockProbe(torch,M.device,interval_seconds=.25)
        sampler=RssSampler();clock.start();sampler.start()
        torch.cuda.reset_peak_memory_stats(M.device)
    except BaseException as setup_error:
        for helper, cleanup in ((clock, 'close'), (sampler, 'finish')):
            if helper is not None and helper.thread.is_alive():
                try:getattr(helper,cleanup)()
                except BaseException as cleanup_error:
                    setup_error.add_note('Setup cleanup failed: '+repr(cleanup_error))
        ctx.release()
        raise
    peak_rss=None;clock_samples=[]
    started=time.perf_counter_ns(); phases.mark('input_prepare')
    try:
        check_lease(ctx.lease_path);ctx.sink.reset(rid)
        ids=ctx.tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
        if ids != metadata['input_ids'] or (_text_sha(prompt) != record['text_sha256']):
            raise ValueError('Actual input text or prompt IDs differ from frozen request')
        inputs=torch.tensor([ids],dtype=torch.long,device=input_device(ctx.model))
        reset_request_state(ctx.model);torch.manual_seed(17)
        phases.mark('graph_rebind_and_observer_init')
        if method in ('A-S','B-S','B-A'):
            target_stream = P if method == 'B-A' else M
            rebind_graphs([*ctx.graphs_a.values(),*ctx.graphs_b.values()],ctx.delivery,target_stream,
                          request_id=rid,mode='async' if method=='B-A' else 'serial',
                          previous_actor=ctx.last_gpu_actor)
            graphs=ctx.graphs_a if method=='A-S' else ctx.graphs_b
            if method=='B-A':
                ctx.arena.begin_request(rid)
                P.wait_stream(M)
                predictor=PinnedGraphRequest(graphs,ctx.gpu_history.index.coordinates,rid,
                                              record['document_group'],execution_context=torch.inference_mode,
                                              audit_callback=audit_callback)
                ledger=PacketLedger(rid,int(M.cuda_stream))
                actor=make_graph_actor(predictor,P,ledger,lease_path=ctx.lease_path,
                                       max_pending_bytes=64<<20,max_messages=8192)
                Observer=stable_graph_observer_class()
                observer=Observer(ctx.model,ctx.spec,ctx.modules,actor,target_layers=LAYERS,
                    prediction_stream=P,revision=ctx.revision,lease_path=ctx.lease_path,
                    diagnostic_source_sha256=ctx.diagnostic_source_sha256,audit_snapshots=False,
                    ledger=ledger,arena=ctx.arena)
                ctx.last_gpu_actor=actor
            else:
                origin=SerialOrigin()
                predictor=SerialGraphRequest(graphs,ctx.gpu_history.index.coordinates,record,torch,M,origin,
                                             audit_callback=audit_callback)
                Observer=_cpu_serial_observer_class(origin,M)
                observer=Observer(ctx.model,ctx.spec,ctx.modules,'local_first',predictor,
                                  ctx.lease_path,trigger='E0')
                ctx.last_gpu_actor=None
        elif method=='B-C':
            ctx.arena.begin_request(rid)
            request=ctx.cpu_history.for_request(record,audit=False)
            predictor=CpuSinkRequest(request,ctx.sink,rid,audit_callback=audit_callback)
            actor=FullRequestCpuActor(predictor,C,lease_path=ctx.lease_path,pool=ctx.cpu_pool)
            observer=FullRequestCpuObserver(ctx.model,ctx.spec,ctx.modules,actor,
                        target_layers=LAYERS,lease_path=ctx.lease_path,arena=ctx.arena)
        else:
            observer=PureDecodeObserver(ctx.model,ctx.lease_path)

        if diagnostic_trace is not None:
            native_audit=SerialMethodObserver(ctx.model,ctx.spec,ctx.modules,'pure',None,
                             ctx.lease_path,expected_trace=diagnostic_trace,verify_inputs=True)
        with torch.inference_mode():
            phases.mark('hook_install')
            stack.enter_context(observer)
            if native_audit is not None:
                stack.enter_context(native_audit)
                if hasattr(observer,'authorize_readonly_diagnostic'):
                    observer.authorize_readonly_diagnostic(native_audit)
            native=stack.enter_context(NativeGateCapture(torch,ctx.model,ctx.modules,observer,
                                                         ctx.native_ids,M))
            phases.mark('prefill_generate')
            output=ctx.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                       generation_config=generation_config(ctx.model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            phases.mark('model_drain')
            M.synchronize();model_finished=time.perf_counter_ns()
            text=ctx.tokenizer.decode(generated,skip_special_tokens=True)
            text_ready=time.perf_counter_ns()
        phases.mark('ids_and_text_ready')
        steps=len(generated)-1
        if steps < 1 or steps > MAX_STEPS:raise ValueError('Unexpected real decode length')
        if actor is not None:
            rows,queue_stats=actor.finish()
            consumer=P if method=='B-A' else C
            consumer.synchronize()
            if ledger is not None:ledger.complete()
            ctx.arena.end_request(steps,actor=actor,consumer_streams=[consumer])
            cpu_markers=dict(ctx.cpu_pool.timing_markers) if method=='B-C' else {}
            if method=='B-C':ctx.cpu_pool.reset_after_drain(previous_actor=actor)
        else:
            cpu_markers={}
        completed=time.perf_counter_ns()
        # Sample at the end of the measured request, before native-ID reads,
        # reference comparison or constructing detailed event reports.
        peak_rss=sampler.finish();rss,pss=_rss()
        measured_memory={'cpu_rss_bytes':rss,'cpu_pss_bytes':pss,
                      'cpu_sampled_peak_rss_bytes':peak_rss['peak_rss_sampled_bytes'],
                      'cpu_rss_sample_interval_ms':peak_rss['interval_ms'],
                      'cpu_rss_sampler_error':peak_rss['error'],
                      'gpu_allocated_bytes':torch.cuda.memory_allocated(M.device),
                      'gpu_reserved_bytes':torch.cuda.memory_reserved(M.device),
                      'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(M.device),
                      'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(M.device)}
        prediction_count=0 if method=='Pure' else steps*len(LAYERS)
        ctx.sink.check_complete(steps,expected=prediction_count)
        if audit_callback is not None and len(audited_predictions)!=prediction_count:
            raise ValueError('Diagnostic predicted residual coverage is incomplete')
        if generated!=metadata['generated_token_ids'][:maximum] or observer.calls!=len(generated):
            raise ValueError('Generated token sequence or decode count differs from the frozen request')
        stop=_stop_reason(generated,ctx.model.generation_config.eos_token_id,maximum)
        if maximum==65 and stop!=metadata['stop_reason']:
            raise ValueError('Natural generation stop reason differs')
        native_sha=native.validate(native_reference,steps)
        if native_audit is not None:
            observed = torch.cat(native_audit.input_ids).cpu().tolist() if native_audit.input_ids else []
            if observed != generated[:-1]:
                raise ValueError('Observed decode input IDs differ from generated token sequence')
            wanted={k:steps*(27 if k in ('a','ffn') else 26) for k in native_audit.smoke_checks}
            if native_audit.smoke_checks!=wanted:
                raise ValueError('Diagnostic native branch/residual/Gate checks are incomplete')
        phases.mark('timestamps_and_result_seal')
        clock_samples=clock.close();last_anchor=take_cuda_anchor(torch,M)
        try:
            calibration=clock_origin_bounds(first_anchor,last_anchor,intermediate=clock_samples)
        except (ValueError,RuntimeError) as exc:
            calibration={'valid':False,'origin_low_ns':None,'origin_high_ns':None,
                         'failure_reason':type(exc).__name__+': '+str(exc)}
        if clock.error is not None:
            calibration={'valid':False,'origin_low_ns':None,'origin_high_ns':None,
                         'failure_reason':'clock_probe_failed: '+str(clock.error)}

        events=[];by_actor={(r['step'],r['layer']):r for r in rows}
        for step in range(steps):
            for layer in LAYERS:
                if method=='Pure':continue
                key=(step,layer);boundaries=observer.boundaries[key]
                if method in ('A-S','B-S','B-A'):
                    item=ctx.delivery.records[key]
                    predicted=item['ids'];candidate,fallback=_gpu_candidate(item,ctx.gpu_history.index.coordinates,rid)
                    ready=item['cpu_id_ready_ns'];queued=by_actor.get(key,{}).get('queue_wait_ns')
                    gpu_start=_event_offset(first_anchor,item['gpu_prediction_start'])
                    gpu_done=_event_offset(first_anchor,item['gpu_prediction_done'])
                    copy_done=_event_offset(first_anchor,item['gpu_id_copy_done'])
                    input_d2h=None;d2h_bytes=item['d2h_bytes']
                else:
                    item=by_actor[key];predicted=item['ids'];candidate=item['candidate']
                    fallback=item['fallback_reason'];ready=item['cpu_result_ready_ns'];queued=item['queue_wait_ns']
                    gpu_start=gpu_done=copy_done=None
                    input_d2h=_event_offset(first_anchor,cpu_markers.get(key));d2h_bytes=3*2048*2
                if predicted != ctx.sink.get(step,layer):raise ValueError('Delivered ID differs from common CPU sink')
                if reference_predictions is not None:
                    reference=reference_predictions[key]
                    if (set(predicted)!=set(reference['predicted_experts'])
                            or candidate!=reference.get('candidate')
                            or fallback!=reference.get('fallback_reason')):
                        raise ValueError('Live same-device candidate/fallback/Top6 differs from audited reference')
                events.append({'request_id':rid,'round':round_index,'method':method,
                    'decode_step':step,'target_layer':layer,'predicted_ids':predicted,
                    'candidate':candidate,'fallback_reason':fallback,
                    'cpu_e0_submit_ns':observer.cpu_e0_ns[key],'cpu_id_ready_ns':ready,
                    'gpu_e0_offset_ns':_event_offset(first_anchor,boundaries['first_trigger']),
                    'gpu_target_gate_offset_ns':_event_offset(first_anchor,native.entries[key]),
                    'gpu_prediction_start_offset_ns':gpu_start,'gpu_prediction_done_offset_ns':gpu_done,
                    'gpu_id_copy_done_offset_ns':copy_done,'gpu_input_d2h_done_offset_ns':input_d2h,
                    'd2h_bytes':d2h_bytes,'queue_wait_ns':queued,
                    # Includes packet preparation / any producer wait; this is
                    # worker occupation, not a claim of pure CPU compute time.
                    'cpu_worker_started_ns':by_actor.get(key,{}).get('worker_started_ns'),
                    'cpu_worker_finished_ns':by_actor.get(key,{}).get('cpu_result_ready_ns'),
                    'clock':{'valid':calibration.get('valid',False),
                             'origin_low_ns':calibration.get('origin_low_ns'),
                             'origin_high_ns':calibration.get('origin_high_ns')}})
        first_ready=getattr(observer,'first_ready_ns',None) or getattr(observer,'decode_start_ns',None)
        prefill_start=observer.prefill_start_ns
        if first_ready is None or prefill_start is None:raise ValueError('Prefill/decode boundary was not observed')
        trial={'request_id':rid,'round':round_index,'method':method,'passed':True,
            'generated_token_ids':generated,'stop_reason':stop,'native_expert_sha256':native_sha,
            'decode_forwards':steps,'request_complete_ms':(completed-started)/1e6,
            'text_ready_ms':(text_ready-started)/1e6,'tail_drain_ms':(completed-text_ready)/1e6,
            'prefill_ms':(first_ready-prefill_start)/1e6,'decode_ms':(model_finished-first_ready)/1e6,
            'prediction_submitted':prediction_count,'prediction_completed':ctx.sink.count,
            'prediction_failed':0,'prediction_pending':0,
            'peak_pending':(queue_stats or {}).get('max_messages',0) if actor is not None else 0,
            'memory':measured_memory,
            # Existing actor begin/finish occupation only; snapshot submission
            # and serial per-token maintenance are not individually timed.
            'clock':calibration,'queue':queue_stats,
            'actor_maintenance':list(actor.maintenance) if actor is not None else None,
            'serial_maintenance_reason':('Not independently instrumented; included in request wall'
                                         if method in ('A-S','B-S') else None),
            'model_text_sha256':_text_sha(text),
            'cpu_input_d2h_copies':((queue_stats or {}).get('early_d2h') or {}).get('copies'),
            'cpu_input_d2h_bytes':(None if method!='B-C' else
                ((queue_stats or {}).get('early_d2h') or {}).get('copies',0)*2048*2),
            'diagnostic_prediction_state_checks':len(audited_predictions) if audit_callback else None,
            'diagnostic_only':diagnostic_trace is not None}
        trial['request_started_ns']=started
        trial['text_ready_ns']=text_ready
        trial['results_sealed_ns']=time.perf_counter_ns()
        phases.mark('hook_remove_and_reference_cleanup')
        stack.close()
        return trial,events
    except BaseException as exc:
        error=exc
        if actor is not None or predictor is not None:
            cleanup_failed_request(actor,predictor if method=='B-A' else None,(M,P,C),exc)
        raise
    finally:
        stack.close()
        if clock.thread.is_alive():
            try:clock.close()
            except BaseException as exc:
                if error is None:raise
                error.add_note('Clock cleanup failed: '+repr(exc))
        if sampler.thread.is_alive():
            try:sampler.finish()
            except BaseException as exc:
                if error is None:raise
                error.add_note('RSS cleanup failed: '+repr(exc))
        ctx.release()

