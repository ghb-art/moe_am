"""Real BF16 model with a source-post-Norm CPU predictor and unchanged LRU."""
import contextlib
import time


class FateInputPool:
    """Request-exclusive source snapshots: exactly one BF16 vector per target."""
    def __init__(self, torch, model_stream, copy_stream):
        from .local_single_packet import Packet
        self.torch, self.M, self.C = torch, model_stream, copy_stream
        self.gpu = torch.empty((64, 25, 2048), dtype=torch.bfloat16, device=model_stream.device)
        self.cpu = torch.empty((64, 25, 2048), dtype=torch.bfloat16, device='cpu', pin_memory=True)
        self.packets = [Packet('unused', -1) for _ in range(64*27)]
        self.producer = [torch.cuda.Event() for _ in range(64*25)]
        self.copied = [torch.cuda.Event() for _ in range(64*25)]
        self.active = False
        self.generation = 0

    def begin_request(self):
        if self.active or not self.C.query():raise RuntimeError('Fate input slots not drained')
        self.active = True; self.generation += 1; self.used = set()
        self.copy_submit_ns = self.copy_wait_ns = self.vectors = 0

    def publish(self, kind, step, *, layer=None, value=None):
        if (not self.active or type(step) is not int or not 0 <= step < 64
                or kind not in ('begin', 'predict', 'finish')
                or kind == 'predict' and layer not in range(2, 27)):
            raise ValueError('Invalid Fate packet step')
        offset = 0 if kind == 'begin' else 26 if kind == 'finish' else layer-1
        index = step*27+offset
        if index in self.used:raise ValueError('Fate input slot reused before drain')
        self.used.add(index); packet = self.packets[index]
        fields = dict(kind=kind, step=step, layer=layer, generation=self.generation,
                      enqueue_ns=time.perf_counter_ns(), z=None)
        if kind == 'predict':
            if (layer not in range(2, 27) or value.device != self.M.device
                    or value.dtype != self.torch.bfloat16 or tuple(value.shape) != (1, 1, 2048)):
                raise ValueError('Expected genuine source Norm BF16[1,1,2048]')
            slot = step*25+layer-2
            self.gpu[step, layer-2].copy_(value.detach().reshape(-1), non_blocking=True)
            self.producer[slot].record(self.M)
        for name, item in fields.items():object.__setattr__(packet, name, item)
        return packet

    def prepare(self, packet):
        if not self.active or packet.generation != self.generation:
            raise RuntimeError('Stale Fate input generation')
        slot = packet.step*25+packet.layer-2
        started = time.perf_counter_ns()
        with self.torch.cuda.stream(self.C):
            self.C.wait_event(self.producer[slot])
            self.cpu[packet.step, packet.layer-2].copy_(self.gpu[packet.step, packet.layer-2], non_blocking=True)
            self.copied[slot].record(self.C)
        self.copy_submit_ns += time.perf_counter_ns()-started
        started = time.perf_counter_ns(); self.copied[slot].synchronize()
        self.copy_wait_ns += time.perf_counter_ns()-started; self.vectors += 1
        return self.cpu[packet.step, packet.layer-2]

    def end_request(self, actor, steps):
        if not actor.closed or actor.worker.is_alive() or actor.error is not None or not self.C.query():
            raise RuntimeError('Fate request consumers have not drained')
        if len(self.used) != steps*27 or self.vectors != steps*25:
            raise RuntimeError('Incomplete Fate input protocol')
        self.active = False

    def stats(self):
        return dict(d2h_packets=self.vectors, d2h_copy_calls=self.vectors,
            d2h_logical_vectors=self.vectors, d2h_input_bytes=self.vectors*4096,
            d2h_fallback_packets=0, worker_d2h_submit_ns=self.copy_submit_ns,
            worker_d2h_wait_ns=self.copy_wait_ns, gpu_snapshot_bytes=self.gpu.numel()*2,
            pinned_bytes=self.cpu.numel()*2, generation=self.generation)


def observer_class():
    from .local_single_async import SingleDecodeObserver

    class FateObserver(SingleDecodeObserver):
        def __init__(self, *args, pool, tracker, **kwargs):
            super().__init__(*args, **kwargs); self.pool, self.tracker = pool, tracker

        def _submit(self, kind, **kwargs):
            self.actor.submit(self.pool.publish(kind, self.step))

        def _pre(self, module, args, kwargs):
            result = super()._pre(module, args, kwargs)
            self.tracker.begin(self)
            return result

        def norm_done(self, source):
            def hook(module, args, output):
                if self.phase != 'decode':return
                target = source+1
                if target in self._seen_first:raise ValueError('Duplicate Fate source Norm')
                self._seen_first.add(target)
                self.boundaries[self.step, target] = {'first_trigger_cpu_ns':time.perf_counter_ns()}
                self.actor.submit(self.pool.publish('predict', self.step, layer=target, value=output))
            return hook

        def __enter__(self):
            self.handles = [self.model.register_forward_pre_hook(self._pre, with_kwargs=True),
                            self.model.register_forward_hook(self._post, with_kwargs=True)]
            try:
                for source in range(1, 26):
                    self.handles.append(self.modules[source][3].register_forward_hook(self.norm_done(source)))
                for layer in range(2, 27):
                    self.handles.append(self.modules[layer][2].gate.register_forward_pre_hook(self._gate_pre(layer)))
                    self.handles.append(self.modules[layer][2].gate.register_forward_hook(self._gate(layer)))
                for layer in range(1, 27):
                    def after(module, args, output, physical=layer):self.tracker.after_layer(self, physical)
                    self.handles.append(self.modules[layer][2].register_forward_hook(after))
            except BaseException:
                self.__exit__(None, None, None); raise
            return self
    return FateObserver


def run_request(ctx, layout, plan, cap, move, guard, record, metadata, *, arm, maximum, reference, audit=False):
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .five_core_evaluation import _tensor_sha
    from .five_core_live import SerialMethodObserver
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .gamma_async_trial import CpuSinkRequest, NativeGateCapture
    from .local_cross_layer_request import _stop_reason
    from .local_prefetch_13g_runtime_v2 import install_persistent_lru
    from .cpu_background_runtime import installed, checked_background_context
    from .cache_ablation_live import BoundaryTracker, verify_prediction_events, verify_transfer_records
    from .fate_small_core import FateRequest, FateActor
    rid = record['id']; M, C = ctx.model_stream, ctx.copy_stream
    actor = cache_state = None; ctx.claim(); started = time.perf_counter_ns(); audit_count = 0
    pool = ctx.fate_pool
    try:
        ctx.sink.reset(rid)
        ids = ctx.tokenizer.encode(record['prompt'], add_special_tokens=True, truncation=False)
        if ids != metadata['input_ids']:raise ValueError('Fate input IDs changed')
        inputs = torch.tensor([ids], dtype=torch.long, device=input_device(ctx.model))
        reset_request_state(ctx.model); torch.manual_seed(17)
        def compare(step, layer, stage, value):
            nonlocal audit_count
            wanted = reference[step, layer]
            if (_tensor_sha(value['state']) != wanted['predicted_state_sha256']
                    or set(value['ids']) != set(wanted['predicted_experts'])):
                raise ValueError('Fate E1 input/CPU prediction differs from evaluator reference')
            audit_count += 1
        pool.begin_request(); request = FateRequest(ctx.fate_gate)
        predictor = CpuSinkRequest(request, ctx.sink, rid, audit_callback=compare if audit else None)
        actor = FateActor(predictor, pool, lease_path=ctx.lease_path)
        tracker = BoundaryTracker(ctx, no_reuse=False)
        observer = observer_class()(ctx.model, ctx.spec, ctx.modules, actor,
            target_layers=tuple(range(2, 27)), lease_path=ctx.lease_path, pool=pool, tracker=tracker)
        def actor_check(observed, method, owner):
            if observed.actor is not actor or actor.worker.ident in (None, owner) or not actor.worker.is_alive() or actor.closed:
                raise RuntimeError('Fate CPU worker owner changed')
        with installed(execution_context=torch.inference_mode), torch.inference_mode(), contextlib.ExitStack() as stack:
            def early(layer):
                def hook(module, args):
                    if observer.phase == 'decode':ctx.sink.arbiter.close_early(observer.step, layer)
                return hook
            for layer in range(2, 27):
                stack.callback(ctx.modules[layer][2].gate.register_forward_pre_hook(early(layer), prepend=True).remove)
            stack.enter_context(observer)
            if audit:
                native_audit = SerialMethodObserver(ctx.model, ctx.spec, ctx.modules, 'pure', None,
                    ctx.lease_path, expected_trace=record, verify_inputs=True)
                stack.enter_context(native_audit)
            native = stack.enter_context(NativeGateCapture(torch, ctx.model, ctx.modules, observer, ctx.native_ids, M))
            stack.enter_context(LruDispatchHooks(ctx.model, ctx.dispatch_proof, observer, 'B-A',
                context_check=checked_background_context, actor_check=actor_check))
            cache_state = stack.enter_context(install_persistent_lru(ctx, layout, plan, cap, move, guard,
                mode='prefetch', request_id=rid))
            output = ctx.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                       generation_config=generation_config(ctx.model, maximum))
            generated = output.sequences[0, len(ids):].detach().cpu().tolist()
            M.synchronize(); model_done = time.perf_counter_ns()
            ctx.tokenizer.decode(generated, skip_special_tokens=True); text_ready = time.perf_counter_ns()
            steps = len(generated)-1; rows, queue = actor.finish(); C.synchronize()
            pool.end_request(actor, steps); request.end_request(); ctx.release()
            arbiter = ctx.sink.arbiter; demand = list(arbiter.demand_events)
            gates = ctx.sink.release(expected_predictions=steps*25)
            stack.close(); completed = time.perf_counter_ns()
            native_sha = native.validate(record['expert_ids'], steps)
            stop = _stop_reason(generated, ctx.model.generation_config.eos_token_id, maximum)
            if generated != metadata['generated_token_ids'][:maximum] or maximum == 65 and stop != metadata['stop_reason']:
                raise ValueError('Fate changed real generation')
            if audit:
                wanted = {k:steps*(27 if k in ('a', 'ffn') else 26) for k in native_audit.smoke_checks}
                if native_audit.smoke_checks != wanted or audit_count != steps*25:
                    raise ValueError('Incomplete Fate native/source-input smoke')
            checks = verify_prediction_events(rows, reference, steps)
            return dict(request_id=rid, arm=arm, mode='background', prediction_method='Fate-CPU-E1-fixedTop6-BF16-LRU',
                decode_steps=steps, generated_token_ids=generated, stop_reason=stop, native_expert_sha256=native_sha,
                audit_checks=audit_count, decode_ms=(model_done-observer.first_ready_ns)/1e6,
                prefill_ms=(observer.first_ready_ns-observer.prefill_start_ns)/1e6,
                text_ready_ms=(text_ready-started)/1e6, tail_drain_ms=(completed-text_ready)/1e6,
                request_ms=(completed-started)/1e6, actual_trial_wall_ms=(completed-started)/1e6,
                queue=queue, cache_stats=cache_state['cache_stats'], transfers=cache_state['transfer_records'],
                demand_events=demand, gate_events=gates, prediction_events=rows,
                cache_reuse_audit=tracker.summary(steps), native_expert_ids=record['expert_ids'][:steps].tolist(),
                decode_physical_copies=verify_transfer_records(cache_state['transfer_records']),
                prediction_reference_checks=checks, prediction_reference_verified=True,
                native_generation_verified=True, native_routes_verified=True,
                gpu_allocated_bytes=torch.cuda.memory_allocated(), gpu_reserved_bytes=torch.cuda.memory_reserved(),
                gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(), gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except BaseException as error:
        if actor is not None:
            if actor.error is not None:error.add_note('Fate CPU original failure: '+repr(actor.error))
            try:actor.finish()
            except BaseException as cleanup:error.add_note('Fate actor drain: '+repr(cleanup))
        try:
            for stream in (M, C):stream.synchronize()
            if ctx.active:ctx.release()
            active = None if cache_state is None else cache_state.get('_request')
            if active is not None and not active.retired:active.abort()
        except BaseException as cleanup:error.add_note('Fate cleanup failed; discard worker: '+repr(cleanup))
        raise
    finally:
        if ctx.active:ctx.release()
