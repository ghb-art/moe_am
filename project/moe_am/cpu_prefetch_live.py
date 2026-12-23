"""Actual one-layer prefetch trials with CPU or GPU prediction."""
import contextlib
import time

from .common import check_lease


def run(ctx, layout, plan, cap, move, guard, record, metadata, *, mode, maximum, reference=None, audit=False):
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .five_core_evaluation import _tensor_sha
    from .five_core_live import SerialMethodObserver
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .gamma_async_lifecycle import (FullRequestCpuActor, FullRequestCpuObserver, PinnedGraphRequest,
                                         rebind_graphs, stable_graph_observer_class)
    from .gamma_async_trial import CpuSinkRequest, NativeGateCapture
    from .history_live_b import PureDecodeObserver
    from .local_cross_layer_request import _stop_reason
    from .local_prefetch_13g_runtime_v2 import install_persistent_lru
    from .local_single_graph_live import PacketLedger, make_graph_actor
    from .local_single_async import SingleDecodeObserver
    from .local_single_no_clone import _hook_snapshot
    from .rolling_live_trial import arbiter_policy

    if mode not in ('demand','gpu','cpu') or not 2 <= maximum <= 65:
        raise ValueError('Invalid CPU prefetch trial')
    rid=record['id'];M,P,C=ctx.model_stream,ctx.prediction_stream,ctx.copy_stream
    ctx.claim();actor=None;ledger=None;cache_state=None
    started=time.perf_counter_ns();audit_count=0
    try:
        ctx.sink.reset(rid)
        ids=ctx.tokenizer.encode(record['prompt'],add_special_tokens=True,truncation=False)
        if ids!=metadata['input_ids']:raise ValueError('Timed prompt token IDs differ')
        inputs=torch.tensor([ids],dtype=torch.long,device=input_device(ctx.model))
        reset_request_state(ctx.model);torch.manual_seed(17)
        def compare(step,layer,stage,value):
            nonlocal audit_count
            if stage!='first' or reference is None:raise ValueError('Missing prediction reference')
            expected=reference[step,layer]
            if (_tensor_sha(value['state']) != expected['predicted_state_sha256'] or
                value.get('candidate') != expected.get('candidate') or
                value.get('fallback_reason') != expected.get('fallback_reason') or
                set(value['ids']) != set(expected['predicted_experts'])):
                raise ValueError('Same-device live prediction differs from CPU/GPU replay')
            audit_count+=1
        callback=compare if audit and mode!='demand' else None
        if mode=='demand':observer=PureDecodeObserver(ctx.model,ctx.lease_path)
        elif mode=='cpu':
            ctx.arena.begin_request(rid);C.wait_stream(M)
            request=ctx.cpu_history.for_request(record)
            predictor=CpuSinkRequest(request,ctx.sink,rid,audit_callback=callback)
            actor=FullRequestCpuActor(predictor,C,lease_path=ctx.lease_path,pool=ctx.cpu_pool)
            observer=FullRequestCpuObserver(ctx.model,ctx.spec,ctx.modules,actor,
                target_layers=tuple(range(2,27)),lease_path=ctx.lease_path,arena=ctx.arena)
            ctx.last_gpu_actor=actor
        else:
            rebind_graphs(list(ctx.graphs_b.values()),ctx.delivery,P,request_id=rid,mode='async',
                          previous_actor=ctx.last_fixed_actor)
            ctx.arena.begin_request(rid);P.wait_stream(M)
            predictor=PinnedGraphRequest(ctx.graphs_b,ctx.gpu_history.index.coordinates,rid,
                record['document_group'],execution_context=torch.inference_mode,audit_callback=callback)
            ledger=PacketLedger(rid,int(M.cuda_stream))
            actor=make_graph_actor(predictor,P,ledger,lease_path=ctx.lease_path,
                                   max_pending_bytes=64<<20,max_messages=8192)
            base=stable_graph_observer_class()
            class FixedObserver(base):
                def __enter__(self):
                    self.source_receipt=ctx.dispatch_source;self._dispatch_proof=ctx.dispatch_proof
                    self._actor_check();SingleDecodeObserver.__enter__(self)
                    self._expected_hooks=_hook_snapshot(self.model);return self
            observer=FixedObserver(ctx.model,ctx.spec,ctx.modules,actor,
                target_layers=tuple(range(2,27)),prediction_stream=P,revision=ctx.revision,
                lease_path=ctx.lease_path,diagnostic_source_sha256=ctx.diagnostic_source_sha256,
                audit_snapshots=False,ledger=ledger,arena=ctx.arena)
            ctx.last_gpu_actor=ctx.last_fixed_actor=actor
        def actor_check(observed,method,owner):
            if mode!='demand' and (observed.actor is not actor or actor.worker.ident in (None,owner)
                                    or not actor.worker.is_alive() or actor.closed):
                raise RuntimeError('Prediction actor identity differs')
        with arbiter_policy('fixed'),torch.inference_mode(),contextlib.ExitStack() as stack:
            def early(layer):
                def hook(_module,_args):
                    if observer.phase!='decode':return
                    step=getattr(observer,'step',None)
                    if step is None:step=observer.calls-2
                    ctx.sink.arbiter.close_early(step,layer)
                return hook
            for layer in range(2,27):
                h=ctx.modules[layer][2].gate.register_forward_pre_hook(early(layer),prepend=True)
                stack.callback(h.remove)
            stack.enter_context(observer)
            if audit:
                native_audit=SerialMethodObserver(ctx.model,ctx.spec,ctx.modules,'pure',None,
                                ctx.lease_path,expected_trace=record,verify_inputs=True)
                stack.enter_context(native_audit)
                if hasattr(observer,'authorize_readonly_diagnostic'):
                    observer.authorize_readonly_diagnostic(native_audit)
            native=stack.enter_context(NativeGateCapture(torch,ctx.model,ctx.modules,observer,ctx.native_ids,M))
            stack.enter_context(LruDispatchHooks(ctx.model,ctx.dispatch_proof,observer,
                'Pure' if mode=='demand' else 'B-A',actor_check=actor_check))
            cache_state=stack.enter_context(install_persistent_lru(ctx,layout,plan,cap,move,guard,
                mode='demand' if mode=='demand' else 'prefetch',request_id=rid))
            output=ctx.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                      generation_config=generation_config(ctx.model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            M.synchronize();model_done=time.perf_counter_ns()
            text=ctx.tokenizer.decode(generated,skip_special_tokens=True);text_ready=time.perf_counter_ns()
            steps=len(generated)-1;rows=[];queue=None
            if actor is not None:
                rows,queue=actor.finish();consumer=P if mode=='gpu' else C;consumer.synchronize()
                if ledger is not None:ledger.complete()
                ctx.arena.end_request(steps,actor=actor,consumer_streams=[consumer])
                if mode=='cpu':ctx.cpu_pool.reset_after_drain(previous_actor=actor)
            ctx.release();arb=ctx.sink.arbiter
            demand=list(arb.demand_events);gate_events=list(arb.events.values())
            ctx.sink.release(expected_predictions=0 if mode=='demand' else steps*25)
            stack.close();completed=time.perf_counter_ns()
            native_sha=native.validate(record['expert_ids'],steps)
            stop=_stop_reason(generated,ctx.model.generation_config.eos_token_id,maximum)
            if generated!=metadata['generated_token_ids'][:maximum] or (maximum==65 and stop!=metadata['stop_reason']):
                raise ValueError('Generated token IDs or stop reason changed')
            if audit:
                wanted={k:steps*(27 if k in ('a','ffn') else 26) for k in native_audit.smoke_checks}
                if native_audit.smoke_checks!=wanted or (mode!='demand' and audit_count!=steps*25):
                    raise ValueError('Real branch or prediction audit coverage differs')
            start_decode=(getattr(observer,'first_ready_ns',None) or getattr(observer,'decode_start_ns',None))
            result={'request_id':rid,'mode':mode,'decode_steps':steps,'generated_token_ids':generated,
                'stop_reason':stop,'native_expert_sha256':native_sha,'audit_checks':audit_count,
                'decode_ms':None if start_decode is None else (model_done-start_decode)/1e6,
                'prefill_ms':None if start_decode is None else (start_decode-observer.prefill_start_ns)/1e6,
                'text_ready_ms':(text_ready-started)/1e6,'tail_drain_ms':(completed-text_ready)/1e6,
                'request_ms':(completed-started)/1e6,'queue':queue,'cache_stats':cache_state['cache_stats'],
                'transfers':cache_state['transfer_records'],'demand_events':demand,'gate_events':gate_events,
                'prediction_events':rows,'gpu_allocated_bytes':torch.cuda.memory_allocated(),
                'gpu_reserved_bytes':torch.cuda.memory_reserved(),'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved()}
            return result
    finally:
        if ctx.active:ctx.release()
