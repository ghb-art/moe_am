"""Small net-prefetch trial over retained native execution and bounded lifetimes.

Derived from frozen fifo_capacity_live.run_request; no old source is changed.
The only delivery extension is an explicit empty result for a disabled layer.
"""
from contextlib import ExitStack, nullcontext
import time
from .fifo_capacity_live import NativeAudit, transfer_counts
ARMS=('demand','fifo')

def run_request(ctx, layout, plan, cap, move, guard, record, metadata, *, arm,
                maximum=65, reference=None, prepared_request=None, audit=False):
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .gamma_async_trial import CpuSinkRequest, NativeGateCapture
    from .history_live_b import PureDecodeObserver
    from .local_cross_layer_request import _stop_reason
    from .local_prefetch_13g_runtime_v2 import install_persistent_lru
    from .cpu_background_runtime import installed, checked_background_context
    from .cpu_incremental_live_audit import installed as evaluator_installed
    from .cpu_background_actor import PublishObserver
    from .five_core_evaluation import _tensor_sha
    if arm not in ARMS or not 2 <= maximum <= 65:
        raise ValueError('Invalid real-inference arm/length')
    rid = record['id']; M, C = ctx.model_stream, ctx.copy_stream
    actor = request = observer = None; cache_state = None
    ctx.claim()
    audit_count = 0
    def compare(step, layer, stage, value):
        nonlocal audit_count
        expected = reference[step, layer]
        candidate = value.get('candidate')
        coord = lambda v: None if v is None else (str(v['request_id']), int(v['decode_step']))
        if (stage != 'first' or coord(candidate) != coord(expected.get('candidate'))
                or value.get('fallback_reason') != expected.get('fallback_reason')
                or set(value['ids']) != set(expected['predicted_ids'])
                or (value['state'] is not None and _tensor_sha(value['state']) != expected['predicted_state_sha256'])
                or (value['state'] is None and expected['predicted_state_sha256'] is not None)):
            raise ValueError(f'Live CPU prediction differs from its same-capacity reference at {step}/{layer}')
        audit_count += 1
    started = time.perf_counter_ns()
    try:
        ctx.sink.reset(rid)
        ids = ctx.tokenizer.encode(record['prompt'], add_special_tokens=True, truncation=False)
        if ids != metadata['input_ids']:
            raise ValueError('Prepared native prompt re-encoding differs')
        inputs = torch.tensor([ids], dtype=torch.long, device=input_device(ctx.model))
        reset_request_state(ctx.model); torch.manual_seed(17)
        if arm == 'demand':
            observer = PureDecodeObserver(ctx.model, ctx.lease_path)
        else:
            if prepared_request is None or reference is None:
                raise ValueError('A prefix-restored live request and independent reference are required')
            request = prepared_request
            ctx.arena.begin_request(rid); ctx.background_pool.begin_request()
            predictor = CpuSinkRequest(request, ctx.sink, rid, audit_callback=compare)
            # The evaluator wrapper checks the incrementally reconstructed
            # true residual without exposing current saved truth to the core.
            with evaluator_installed(record, enabled=audit):
                from .cpu_background_actor import BackgroundActor
                if not audit:
                    predictor.audit_callback = None
                actor = BackgroundActor(predictor, ctx.background_pool, lease_path=ctx.lease_path)
            ctx.last_gpu_actor = actor
            observer = PublishObserver(ctx.model, ctx.spec, ctx.modules, actor,
                target_layers=tuple(range(2,27)), lease_path=ctx.lease_path,
                arena=ctx.arena, pool=ctx.background_pool)
        def actor_check(observed, _method, owner):
            if arm != 'demand' and (observed.actor is not actor or actor.worker.ident in (None,owner)
                    or not actor.worker.is_alive() or actor.closed):
                raise RuntimeError('Background actor ownership changed')
        runtime = installed(execution_context=torch.inference_mode) if arm != 'demand' else nullcontext()
        with runtime, torch.inference_mode(), ExitStack() as stack:
            def early(layer):
                def hook(_module,_args):
                    if observer.phase=='decode':
                        step=getattr(observer,'step',None)
                        if step is None: step=observer.calls-2
                        ctx.sink.arbiter.close_early(step,layer)
                return hook
            if arm!='demand':
                for layer in range(2,27):
                    stack.callback(ctx.modules[layer][2].gate.register_forward_pre_hook(early(layer),prepend=True).remove)
            stack.enter_context(observer)
            native_audit = stack.enter_context(NativeAudit(ctx, observer, record)) if audit else None
            native = stack.enter_context(NativeGateCapture(torch,ctx.model,ctx.modules,observer,ctx.native_ids,M))
            stack.enter_context(LruDispatchHooks(ctx.model,ctx.dispatch_proof,observer,
                'Pure' if arm=='demand' else 'B-A', actor_check=actor_check,
                **({'context_check':checked_background_context} if arm!='demand' else {})))
            cache_state = stack.enter_context(install_persistent_lru(ctx,layout,plan,cap,move,guard,
                mode='demand' if arm=='demand' else 'prefetch',request_id=rid))
            output = ctx.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                       generation_config=generation_config(ctx.model,maximum))
            generated = output.sequences[0,len(ids):].detach().cpu().tolist()
            M.synchronize(); model_done = time.perf_counter_ns()
            ctx.tokenizer.decode(generated,skip_special_tokens=True); text_ready = time.perf_counter_ns()
            steps = len(generated)-1
            rows, queue = [], None
            if actor is not None:
                rows,queue = actor.finish(); C.synchronize()
                ctx.background_pool.end_request(actor)
                ctx.arena.end_request(steps,actor=actor,consumer_streams=[C])
                request.end_request()
            ctx.release(); arb = ctx.sink.arbiter
            demands = list(arb.demand_events)
            gates = ctx.sink.release(expected_predictions=0 if arm=='demand' else steps*25)
            stack.close(); completed = time.perf_counter_ns()
            # All correctness-only D2H/SHA/label checks follow the production
            # lifetime endpoint, in every arm. Required queue/copy/cache drain
            # and hook removal are complete before this timestamp.
            native_sha = native.validate(record['expert_ids'],steps)
            stop = _stop_reason(generated,ctx.model.generation_config.eos_token_id,maximum)
            expected_generated = metadata['generated_token_ids'][:maximum]
            if generated != expected_generated or (maximum==65 and stop != metadata['stop_reason']):
                raise ValueError('Native generation or stop reason changed')
            checks = None if native_audit is None else dict(native_audit.counts)
            if audit and checks != {'a':26*steps,'ffn':26*steps,'dense0':steps,'z':26*steps}:
                raise ValueError('Incomplete explicitly covered native smoke branches')
            # Formal IDs/candidates are checked after the measured lifecycle;
            # the independent smoke additionally verifies the actual BF16
            # state. No current saved truth enters the prediction core.
            if arm!='demand':
                for row in rows:
                    expected=reference[row['step'],row['layer']]
                    coord=lambda v:None if v is None else(str(v['request_id']),int(v['decode_step']))
                    if (set(row['ids'])!=set(expected['predicted_ids'])
                            or coord(row['candidate'])!=coord(expected['candidate'])
                            or row['fallback_reason']!=expected['fallback_reason']):
                        raise ValueError('Formal live candidate/IDs differ from frozen CPU replay')
            begin = getattr(observer,'first_ready_ns',None) or getattr(observer,'decode_start_ns',None)
            result={'request_id':rid,'arm':arm,'decode_steps':steps,'generated_token_ids':generated,
                'stop_reason':stop,'native_expert_sha256':native_sha,'native_smoke_checks':checks,
                'prediction_smoke_checks':audit_count,'decode_ms':(model_done-begin)/1e6,
                'decode_wall_scope':'First real decode boundary through existing generate wrapper return and model-stream completion; includes cache teardown performed inside that wrapper, not pure GPU kernel execution.',
                'prefill_ms':(begin-observer.prefill_start_ns)/1e6,'text_ready_ms':(text_ready-started)/1e6,
                'tail_drain_ms':(completed-text_ready)/1e6,'request_ms':(completed-started)/1e6,
                'post_timing_validation_ms':(time.perf_counter_ns()-completed)/1e6,
                'queue':queue,'cache_stats':cache_state['cache_stats'],'transfers':cache_state['transfer_records'],
                'demand_events':demands,'gate_events':gates,'prediction_events':rows,
                'gpu_allocated_bytes':torch.cuda.memory_allocated(),'gpu_reserved_bytes':torch.cuda.memory_reserved(),
                'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved()}
            result['counts']=transfer_counts(result)
            result['counts']['prediction_expert_plans']=sum(len(r.get('predicted_ids',())) for r in gates)
            result['counts']['policy_skipped_events']=sum(not r['ids'] for r in rows)
            result['native_checks_outside_timing']=True
            return result
    except BaseException as error:
        if actor is not None:
            try: actor.finish()
            except BaseException as extra: error.add_note('CPU predictor drain: '+repr(extra))
        try:
            for stream in (ctx.model_stream,ctx.copy_stream,ctx.prediction_stream): stream.synchronize()
            if ctx.active: ctx.release()
            active=None if cache_state is None else cache_state.get('_request')
            if active is not None and not active.retired: active.abort()
        except BaseException as extra:
            error.add_note('Discard GPU worker after cleanup failure: '+repr(extra))
        raise
    finally:
        if ctx.active: ctx.release()
