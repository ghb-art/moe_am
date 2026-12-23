"""Single-layer CPU request with fused target gate callbacks.

Exact retained cpu_background_live.py module SHA256: 204d1c8d645f015eb6f9936d1e449e8dec6166826ff7db4923aa08e87f3bd268
The request body changes only the capture import/call and removes the25
independent early hooks. The public wrapper installs an observer that omits
its50 legacy Gate hooks. No other request arithmetic or lifecycle is changed.
"""
ORIGINAL_SOURCE_SHA256='204d1c8d645f015eb6f9936d1e449e8dec6166826ff7db4923aa08e87f3bd268'
import contextlib
import time


def _run(ctx,layout,plan,cap,move,guard,record,metadata,*,mode,maximum,reference=None,audit=False):
    if mode in ('demand','owner'):
        from .cpu_prefetch_live import run as original
        result=original(ctx,layout,plan,cap,move,guard,record,metadata,
                        mode='demand' if mode=='demand' else 'cpu',maximum=maximum,reference=reference,audit=audit)
        result['mode']=mode;return result
    if mode!='background':raise ValueError('Unknown background comparison method')
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    from .five_core_evaluation import _tensor_sha
    from .five_core_live import SerialMethodObserver
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .gamma_async_trial import CpuSinkRequest
    from .prefetch_fused_observer import FusedNativeGateCapture as NativeGateCapture
    from .local_cross_layer_request import _stop_reason
    from .local_prefetch_13g_runtime_v2 import install_persistent_lru
    from .cpu_background_actor import BackgroundActor,PublishObserver
    from .cpu_background_runtime import installed,checked_background_context

    rid=record['id'];M,C=ctx.model_stream,ctx.copy_stream
    ctx.claim();actor=None;cache_state=None;started=time.perf_counter_ns();audit_count=0
    try:
        ctx.sink.reset(rid)
        ids=ctx.tokenizer.encode(record['prompt'],add_special_tokens=True,truncation=False)
        if ids!=metadata['input_ids']:raise ValueError('Input token IDs changed')
        inputs=torch.tensor([ids],dtype=torch.long,device=input_device(ctx.model))
        reset_request_state(ctx.model);torch.manual_seed(17)
        def compare(step,layer,stage,value):
            nonlocal audit_count
            expected=reference[step,layer]
            if (stage!='first' or _tensor_sha(value['state'])!=expected['predicted_state_sha256']
                    or value['candidate']!=expected['candidate'] or value['fallback_reason']!=expected['fallback_reason']
                    or set(value['ids'])!=set(expected['predicted_experts'])):
                raise ValueError('Background prediction differs from the CPU reference')
            audit_count+=1
        ctx.arena.begin_request(rid);ctx.background_pool.begin_request()
        request=ctx.cpu_history.for_request(record)
        predictor=CpuSinkRequest(request,ctx.sink,rid,audit_callback=compare if audit else None)
        actor=BackgroundActor(predictor,ctx.background_pool,lease_path=ctx.lease_path)
        ctx.last_gpu_actor=actor
        observer=PublishObserver(ctx.model,ctx.spec,ctx.modules,actor,target_layers=tuple(range(2,27)),
                                 lease_path=ctx.lease_path,arena=ctx.arena,pool=ctx.background_pool)
        def actor_check(observed,method,owner):
            if observed.actor is not actor or actor.worker.ident in (None,owner) or not actor.worker.is_alive() or actor.closed:
                raise RuntimeError('Background predictor owner changed')
        with installed(execution_context=torch.inference_mode),torch.inference_mode(),contextlib.ExitStack() as stack:
            stack.enter_context(observer)
            if audit:
                native_audit=SerialMethodObserver(ctx.model,ctx.spec,ctx.modules,'pure',None,
                                  ctx.lease_path,expected_trace=record,verify_inputs=True)
                stack.enter_context(native_audit)
            native=stack.enter_context(NativeGateCapture(torch,ctx.model,ctx.modules,observer,ctx.native_ids,M,sink=ctx.sink))
            stack.enter_context(LruDispatchHooks(ctx.model,ctx.dispatch_proof,observer,'B-A',
                                context_check=checked_background_context,actor_check=actor_check))
            cache_state=stack.enter_context(install_persistent_lru(ctx,layout,plan,cap,move,guard,mode='prefetch',request_id=rid))
            output=ctx.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                      generation_config=generation_config(ctx.model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            M.synchronize();model_done=time.perf_counter_ns()
            ctx.tokenizer.decode(generated,skip_special_tokens=True);text_ready=time.perf_counter_ns()
            steps=len(generated)-1;rows,queue=actor.finish();C.synchronize()
            ctx.background_pool.end_request(actor)
            ctx.arena.end_request(steps,actor=actor,consumer_streams=[C])
            request.end_request();ctx.release();arb=ctx.sink.arbiter
            demand=list(arb.demand_events)
            gate_events=ctx.sink.release(expected_predictions=steps*25)
            stack.close();completed=time.perf_counter_ns()
            native_sha=native.validate(record['expert_ids'],steps)
            stop=_stop_reason(generated,ctx.model.generation_config.eos_token_id,maximum)
            if generated!=metadata['generated_token_ids'][:maximum] or (maximum==65 and stop!=metadata['stop_reason']):
                raise ValueError('Real generation changed')
            if audit:
                wanted={k:steps*(27 if k in ('a','ffn') else 26) for k in native_audit.smoke_checks}
                if native_audit.smoke_checks!=wanted or audit_count!=steps*25:
                    raise ValueError('Incomplete native/prediction smoke')
            start_decode=observer.first_ready_ns
            return {'request_id':rid,'mode':mode,'decode_steps':steps,'generated_token_ids':generated,
                'stop_reason':stop,'native_expert_sha256':native_sha,'audit_checks':audit_count,
                'decode_ms':(model_done-start_decode)/1e6,'prefill_ms':(start_decode-observer.prefill_start_ns)/1e6,
                'text_ready_ms':(text_ready-started)/1e6,'tail_drain_ms':(completed-text_ready)/1e6,
                'request_ms':(completed-started)/1e6,'queue':queue,'cache_stats':cache_state['cache_stats'],
                'transfers':cache_state['transfer_records'],'demand_events':demand,'gate_events':gate_events,
                'prediction_events':rows,'gpu_allocated_bytes':torch.cuda.memory_allocated(),
                'gpu_reserved_bytes':torch.cuda.memory_reserved(),'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved()}
    except BaseException as error:
        import traceback
        active=None if cache_state is None else cache_state.get('_request')
        coordinator=None if active is None else active.arbiter
        for label,original in (('CPU predictor',None if actor is None else actor.error),
                               ('Background prefetch',None if coordinator is None else coordinator.error)):
            if original is not None:
                error.add_note(label+' original exception:\n'+''.join(traceback.format_exception(original)))
        if actor is not None:
            try:actor.finish()
            except BaseException as cleanup:error.add_note('CPU worker shutdown: '+repr(cleanup))
        try:
            for stream in (ctx.model_stream,ctx.copy_stream,ctx.prediction_stream):stream.synchronize()
            if ctx.active:ctx.release()
            request=None if cache_state is None else cache_state.get('_request')
            if request is not None and not request.retired:request.abort()
        except BaseException as cleanup:error.add_note('Background cleanup failed; discard worker: '+repr(cleanup))
        raise
    finally:
        if ctx.active:ctx.release()


def run(ctx,layout,plan,cap,move,guard,record,metadata,*,mode,maximum,reference=None,audit=False):
    if mode!='background':raise ValueError('Fused observer supports the background CPU path only')
    from .prefetch_fused_observer import installed
    with installed():
        return _run(ctx,layout,plan,cap,move,guard,record,metadata,
            mode=mode,maximum=maximum,reference=reference,audit=audit)
