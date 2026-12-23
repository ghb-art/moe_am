"""Native-route comparison of paper predictors on the shared WildChat runtime.

Only completed producer snapshots enter the CPU worker. The worker publishes
prediction hints to the existing expert scheduler and never replaces the Gate.
The caller owns model assembly, the shared cache policy, and GPU admission.
"""
from dataclasses import dataclass
from contextlib import ExitStack
from pathlib import Path
import time

from .common import read_json, sha_file
from .fate_small_core import FateActor


METHODS = ('fate', 'dali', 'finemoe', 'moe_infinity', 'speculating')
DEFAULTS = Path('/opt/moe/data/results/deepseek_speculating_experts_v1/calibration/defaults.safetensors')
ROUTED = tuple(range(1, 27))
TARGETS = ROUTED[1:]
STEPS = 64


class SpeculatingGate:
    """Author's default-vector predictor with the DeepSeek CPU scoring path."""

    def __init__(self, matrices, norm, defaults):
        import torch
        self.matrices, self.norm, self.defaults = matrices, norm, defaults
        if (defaults.device.type != 'cpu' or defaults.dtype != torch.float32
                or tuple(defaults.shape) != (26, 64, 2048)
                or not bool(torch.isfinite(defaults).all())):
            raise ValueError('Expected finite calibrated Speculating Experts default vectors')

    @classmethod
    def from_model(cls, ctx, matrices, path):
        from safetensors.torch import load_file
        path = Path(path)
        receipt = read_json(path.parent / 'complete.json')
        if not receipt.get('passed') or receipt.get('files', {}).get(str(path)) != sha_file(path):
            raise ValueError('Speculating Experts calibration identity differs from seal')
        norm = {}
        for target in range(2, 27):
            layer_norm = ctx.modules[target][3]
            norm[target] = (layer_norm.weight.detach().cpu().contiguous(), float(layer_norm.variance_epsilon))
        return cls(matrices, norm, load_file(str(path), device='cpu')['defaults'])

    def predict(self, target, residual, ids, weights):
        import torch
        import torch.nn.functional as F
        from .speculating_core import quasi

        def rms_norm(state):
            gain, eps = self.norm[target]
            full = state.float()
            scaled = full * torch.rsqrt(full.pow(2).mean(dim=-1, keepdim=True) + eps)
            return gain * scaled.to(state.dtype)

        normalized = quasi(residual, self.defaults[target - 2], ids.reshape(1, 6),
                           weights.reshape(1, 6), rms_norm)
        scores = F.linear(normalized.float(), self.matrices[target]).softmax(dim=-1).reshape(64)
        return routed_prediction(scores, state=normalized)


def routed_prediction(scores, *, state=None, fallback=None):
    import torch
    from .wildchat_ready_cpu import scheduling_order
    if scores is None:
        return dict(ids=None, candidate=None, fallback_reason=fallback or 'history_unavailable', state=state)
    if (scores.device.type != 'cpu' or scores.dtype != torch.float32 or scores.shape != (64,)
            or not bool(torch.isfinite(scores).all())):
        raise ValueError('Expected 64 finite FP32 CPU expert probabilities')
    top = torch.topk(scores, 6, sorted=False)
    ids, values = top.indices.tolist(), top.values.tolist()
    return dict(ids=ids, candidate=None, fallback_reason=fallback, state=state,
                prediction_scores=values, schedule_ids=scheduling_order(ids, values),
                schedule_score_source='same_native_unsorted_topk_values')


@dataclass(frozen=True, slots=True)
class Packet:
    kind: str
    step: int
    layer: int | None
    enqueue_ns: int
    slot: tuple[int, int] | None = None


class SnapshotPool:
    """Fixed producer/consumer storage for a single admitted method."""

    def __init__(self, ctx, fields):
        self.torch, self.M, self.C = ctx.torch, ctx.model_stream, ctx.prediction_stream
        self.fields = tuple(fields)
        torch = self.torch
        self.slots = 27
        shape = (STEPS, self.slots)
        self.gpu = {name: torch.empty((*shape, width), device=self.M.device, dtype=dtype)
                    for name, width, dtype in fields}
        self.cpu = {name: torch.empty((*shape, width), device='cpu', pin_memory=True, dtype=dtype)
                    for name, width, dtype in fields}
        self.producer = [[torch.cuda.Event() for _ in range(self.slots)] for _ in range(STEPS)]
        self.copied = [[torch.cuda.Event() for _ in range(self.slots)] for _ in range(STEPS)]
        self.active = False

    def begin_request(self):
        if self.active or not self.C.query():
            raise RuntimeError('Baseline snapshots have not drained')
        self.active = True
        self.used, self.prepared = {}, set()
        self.submit_ns = self.wait_ns = self.copy_calls = self.copy_bytes = 0

    def publish(self, kind, step, layer=None, **tensors):
        if not self.active or type(step) is not int or not 0 <= step < STEPS:
            raise ValueError('Baseline snapshot outside the active decode')
        enqueued = time.perf_counter_ns()
        if not tensors:
            return Packet(kind, step, layer, enqueued)
        slot = step, layer
        if layer not in range(self.slots) or slot in self.used:
            raise ValueError('Baseline snapshot coordinate was reused')
        if self.torch.cuda.current_stream(device=self.M.device) != self.M:
            raise RuntimeError('Baseline snapshot producer is outside the model stream')
        for name, tensor in tensors.items():
            view = self.gpu[name][slot]
            if tensor.device != view.device or tensor.dtype != view.dtype or tensor.numel() != view.numel():
                raise ValueError('Baseline producer tensor layout changed: ' + name)
            view.copy_(tensor.detach().reshape(-1), non_blocking=True)
        self.used[slot] = tuple(tensors)
        self.producer[step][layer].record(self.M)
        return Packet(kind, step, layer, enqueued, slot)

    def prepare(self, packet):
        if packet.slot is None:
            return {}
        slot = packet.slot
        if not self.active or slot in self.prepared:
            raise ValueError('Baseline snapshot is stale or was consumed twice')
        step, layer = slot
        names = self.used[slot]
        started = time.perf_counter_ns()
        event = self.copied[step][layer]
        with self.torch.cuda.stream(self.C):
            self.C.wait_event(self.producer[step][layer])
            for name in names:
                self.cpu[name][slot].copy_(self.gpu[name][slot], non_blocking=True)
            event.record(self.C)
        self.submit_ns += time.perf_counter_ns() - started
        started = time.perf_counter_ns()
        event.synchronize()
        self.wait_ns += time.perf_counter_ns() - started
        self.prepared.add(slot)
        self.copy_calls += len(names)
        self.copy_bytes += sum(self.cpu[name][slot].numel() * self.cpu[name].element_size() for name in names)
        return {name: self.cpu[name][slot] for name in names}

    def end_request(self, actor):
        if (not actor.closed or actor.worker.is_alive() or actor.error is not None
                or not self.C.query() or self.used.keys() != self.prepared):
            raise RuntimeError('Baseline snapshot consumers have not drained')
        self.active = False

    def stats(self):
        return dict(d2h_packets=len(self.prepared), d2h_copy_calls=self.copy_calls,
                    d2h_input_bytes=self.copy_bytes, worker_d2h_submit_ns=self.submit_ns,
                    worker_d2h_wait_ns=self.wait_ns,
                    gpu_snapshot_bytes=sum(t.numel() * t.element_size() for t in self.gpu.values()),
                    pinned_bytes=sum(t.numel() * t.element_size() for t in self.cpu.values()))


@dataclass(frozen=True)
class Prepared:
    method: str
    predictor: object
    pool: SnapshotPool
    targets: tuple[int, ...]


def prepare(ctx, method, predictor=None, *, maps_path=None, defaults_path=None):
    if method not in METHODS:
        raise ValueError('Unknown paper comparison predictor')
    torch = ctx.torch
    matrices = ctx.fate_gate.matrices
    if method == 'fate':
        predictor = predictor or ctx.fate_gate
        fields = (('normalized', 2048, torch.bfloat16),)
    elif method == 'dali':
        if predictor is None:
            from .paper_baselines_dali import build_existing_dali
            predictor = build_existing_dali(matrices)
        fields = (('normalized', 2048, torch.bfloat16),)
    elif method == 'speculating':
        predictor = predictor or SpeculatingGate.from_model(ctx, matrices, defaults_path or DEFAULTS)
        fields = (('residual', 2048, torch.bfloat16), ('ids', 6, torch.int64), ('weights', 6, torch.float32))
    else:
        if predictor is None:
            from .paper_baselines_maps import load_predictor
            predictor = load_predictor(method, maps_path, capacity=1000 if method == 'finemoe' else 48)
        fields = ((('embedding', 2048, torch.bfloat16), ('logits', 64, torch.float32)) if method == 'finemoe'
                  else (('ids', 6, torch.int64),))
    return Prepared(method, predictor, SnapshotPool(ctx, fields), TARGETS)


class BaselineActor(FateActor):
    """Apply predictor-specific observation rules in one ordered CPU worker."""

    def __init__(self, prepared, sink, rid, *, lease_path):
        self.method, self.targets = prepared.method, prepared.targets
        self.is_map = self.method in ('finemoe', 'moe_infinity')
        self.sink, self.rid = sink, rid
        self.step, self.next_step, self.target_index = None, 0, 0
        self.core_timing = []
        super().__init__(prepared.predictor, prepared.pool, lease_path=lease_path)

    def _apply(self, packet, start):
        layer, kind = packet.layer, packet.kind
        data = self.pool.prepare(packet)
        if kind == 'begin':
            if self.step is not None or self.next_step != packet.step:
                raise ValueError('Baseline decode tokens are not contiguous')
            self.step, self.target_index = packet.step, 0
            if self.is_map:
                self.predictor.begin_token(data.get('embedding'))
            return
        if self.step is None or packet.step != self.step:
            raise ValueError('Baseline packet crossed its decode token boundary')
        if kind == 'finish':
            if self.target_index != len(self.targets):
                raise ValueError('Incomplete baseline target predictions')
            if self.is_map:
                self.predictor.finish_token()
            self.step = None
            self.next_step += 1
            return
        if kind == 'gate' and self.is_map:
            if self.method == 'finemoe':
                probabilities = data['logits'].softmax(dim=-1)
                self.predictor.observe_route(layer, probabilities=probabilities)
            else:
                self.predictor.observe_route(layer, ids=data['ids'].tolist())
            if layer == ROUTED[-1]:
                return
            layer += 1
        elif kind != 'predict':
            raise ValueError('Unexpected observation in baseline worker')
        if self.target_index >= len(self.targets) or layer != self.targets[self.target_index]:
            raise ValueError('Duplicate, missing or reordered baseline predictor target')
        self.target_index += 1
        before = time.perf_counter_ns()
        if self.method == 'speculating':
            result = self.predictor.predict(layer, data['residual'], data['ids'], data['weights'])
        elif self.is_map:
            result = routed_prediction(self.predictor.predict_scores(layer))
        elif self.method == 'dali':
            result = routed_prediction(self.predictor.predict_scores(layer, data['normalized']))
        else:
            result = self.predictor.predict(layer, data['normalized'])
        after = time.perf_counter_ns()
        ids = result['ids']
        if ids is not None:
            self.sink(dict(request_id=self.rid, decode_step=packet.step, target_layer=layer,
                           prediction_scores=result['prediction_scores'], schedule_ids=result['schedule_ids'],
                           schedule_score_source=result['schedule_score_source']), ids)
        ready = time.perf_counter_ns()
        self.core_timing.append(dict(step=packet.step, layer=layer, core_ns=after-before))
        self.results.append(dict(step=packet.step, layer=layer, stage='first',
                                 enqueued_ns=packet.enqueue_ns, worker_started_ns=start,
                                 cpu_result_ready_ns=ready, queue_wait_ns=start-packet.enqueue_ns,
                                 ids=[] if ids is None else ids, candidate=result.get('candidate'),
                                 fallback_reason=result.get('fallback_reason')))

    def _run(self):
        import torch
        with torch.inference_mode():
            while True:
                packet = self.q.get()
                try:
                    if packet is None:
                        if self.error is None and self.step is not None:
                            self.error = RuntimeError('Cannot drain an incomplete baseline token')
                        return
                    if self.error is None:
                        start = time.perf_counter_ns()
                        if self.lease is not None:
                            self.lease.check()
                        self._apply(packet, start)
                except BaseException as error:
                    if self.error is None:
                        self.error = error
                finally:
                    self.q.task_done()


def observer_class():
    from .local_single_async import SingleDecodeObserver

    class BaselineObserver(SingleDecodeObserver):
        def __init__(self, ctx, actor, prepared):
            self.prepared = prepared
            super().__init__(ctx.model, ctx.spec, ctx.modules, actor,
                             target_layers=ROUTED[1:], lease_path=ctx.lease_path)
            self.targets = prepared.targets
            self.pool = prepared.pool
            self.residual = None

        def _submit(self, kind, **kwargs):
            # FineMoE starts from the actual decode-token embedding. The
            # embedding hook below owns that token's begin publication.
            if kind == 'begin' and self.prepared.method == 'finemoe':
                return
            self.actor.submit(self.pool.publish(kind, self.step))

        def _send_prediction(self, target, *, source=None, **snapshots):
            if target in self._seen_first:
                raise ValueError('Duplicate baseline prediction trigger')
            self._seen_first.add(target)
            self.boundaries[self.step, target] = {'first_trigger_cpu_ns': time.perf_counter_ns()}
            if source is None:
                self.actor.submit(self.pool.publish('predict', self.step, target, **snapshots))
            else:
                self.actor.submit(self.pool.publish('gate', self.step, source, **snapshots))

        def _norm_done(self, source):
            def hook(module, args, output):
                if self.phase == 'decode':
                    self._send_prediction(source + 1, normalized=output)
            return hook

        def _embedding(self, module, args, output):
            if self.phase == 'decode':
                self.actor.submit(self.pool.publish('begin', self.step, 0, embedding=output))

        def _norm_input(self, source):
            def hook(module, args):
                if self.phase == 'decode':
                    if self.residual is not None:
                        raise ValueError('Unconsumed Speculating Experts source residual')
                    self.residual = source, args[0]
            return hook

        def _observe_gate(self, source):
            method = self.prepared.method

            def hook(module, args, output):
                if self.phase != 'decode':
                    return
                logits, weights, ids = output
                if method == 'speculating':
                    if self.residual is None or self.residual[0] != source:
                        raise ValueError('Speculating Experts source residual does not match Gate')
                    residual = self.residual[1]
                    self.residual = None
                    self._send_prediction(source + 1, residual=residual, ids=ids, weights=weights)
                    return
                data = {'logits': logits} if method == 'finemoe' else {'ids': ids}
                if source < ROUTED[-1]:
                    self._send_prediction(source + 1, source=source, **data)
                else:
                    self.actor.submit(self.pool.publish('gate', self.step, source, **data))
            return hook

        def __enter__(self):
            method = self.prepared.method
            self.handles = [self.model.register_forward_pre_hook(self._pre, with_kwargs=True),
                            self.model.register_forward_hook(self._post, with_kwargs=True)]
            try:
                for target in self.targets:
                    gate = self.modules[target][2].gate
                    self.handles.append(gate.register_forward_pre_hook(self._gate_pre(target)))
                    self.handles.append(gate.register_forward_hook(self._gate(target)))
                if method in ('fate', 'dali'):
                    for target in self.targets:
                        self.handles.append(self.modules[target-1][3].register_forward_hook(self._norm_done(target-1)))
                else:
                    if method == 'finemoe':
                        self.handles.append(self.model.model.embed_tokens.register_forward_hook(self._embedding))
                    for source in ROUTED[:-1] if method == 'speculating' else ROUTED:
                        if method == 'speculating':
                            self.handles.append(self.modules[source][3].register_forward_pre_hook(self._norm_input(source)))
                        self.handles.append(self.modules[source][2].gate.register_forward_hook(self._observe_gate(source)))
            except BaseException:
                self.__exit__(None, None, None)
                raise
            return self
    return BaselineObserver


def verify_predictions(rows, steps, targets=TARGETS, reference=None):
    expected = [(step, target) for step in range(steps) for target in targets]
    if [(r['step'], r['layer']) for r in rows] != expected:
        raise ValueError('Baseline prediction sequence does not match native decode')
    checks = 0
    for row in rows:
        ids = row['ids']
        if ids:
            if len(ids) != 6 or len(set(ids)) != 6 or any(type(x) is not int or x not in range(64) for x in ids):
                raise ValueError('Baseline predictor did not return six distinct valid IDs')
        elif not row['fallback_reason']:
            raise ValueError('Missing baseline IDs without an observed abstention reason')
        if reference is not None:
            wanted = reference[row['step'], row['layer']]
            if (set(ids) != set(wanted['predicted_experts'])
                    or row['fallback_reason'] != wanted['fallback_reason']):
                raise ValueError('Baseline prediction differs from its independent reference')
            checks += 1
    return checks


def _drain_failed(ctx, actor, error):
    if actor is not None and not actor.closed:
        try:
            actor.finish()
        except BaseException as drain_error:
            error.add_note('Baseline actor drain: ' + repr(drain_error))
    if actor is not None and actor.error is not None:
        error.add_note('Baseline actor failure: ' + repr(actor.error))
    for stream in (ctx.model_stream, ctx.prediction_stream, ctx.copy_stream):
        try:
            stream.synchronize()
        except BaseException as drain_error:
            error.add_note('Baseline stream drain: ' + repr(drain_error))
    if ctx.active:
        ctx.release()


def run_request(ctx, layout, plan, cap, move, guard, record, metadata, *, prepared,
                maximum=65, reference=None, audit=False, no_reuse=False):
    """Time one physically executed request through the common native runtime."""
    from .adapters import input_device, reset_request_state
    from .cache_ablation_live import verify_transfer_records
    from .collector import generation_config
    from .cpu_background_runtime import checked_background_context, installed
    from .five_core_live import SerialMethodObserver
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .gamma_async_trial import NativeGateCapture
    from .local_cross_layer_request import _stop_reason
    from .local_prefetch_13g_runtime_v2 import install_persistent_lru
    from .paper1600_live import decode_ms, prefill_ms

    torch, model, M = ctx.torch, ctx.model, ctx.model_stream
    pool, predictor = prepared.pool, prepared.predictor
    method, targets = prepared.method, prepared.targets
    rid, actor, map_active = record['id'], None, False
    is_map = method in ('finemoe', 'moe_infinity')
    ctx.claim()
    started = time.perf_counter_ns()
    try:
        ctx.sink.reset(rid)
        ids = ctx.tokenizer.encode(record['prompt'], add_special_tokens=True, truncation=False)
        if ids != metadata['input_ids']:
            raise ValueError('Paper baseline input IDs changed')
        inputs = torch.tensor([ids], dtype=torch.long, device=input_device(model))
        reset_request_state(model)
        torch.manual_seed(17)
        pool.begin_request()
        if is_map:
            predictor.begin_request()
            map_active = True
        actor = BaselineActor(prepared, ctx.sink, rid, lease_path=ctx.lease_path)
        ctx.last_gpu_actor = actor
        observer = observer_class()(ctx, actor, prepared)

        def check_actor(observed, mode, owner):
            if (observed.actor is not actor or actor.worker.ident in (None, owner)
                    or not actor.worker.is_alive() or actor.closed):
                raise RuntimeError('Paper baseline CPU worker changed ownership')

        def early(layer):
            def hook(module, args):
                if observer.phase == 'decode':
                    ctx.sink.arbiter.close_early(observer.step, layer)
            return hook

        with installed(execution_context=torch.inference_mode), torch.inference_mode(), ExitStack() as stack:
            for layer in targets:
                handle = ctx.modules[layer][2].gate.register_forward_pre_hook(early(layer), prepend=True)
                stack.callback(handle.remove)
            stack.enter_context(observer)
            if audit:
                native_audit = SerialMethodObserver(model, ctx.spec, ctx.modules, 'pure', None,
                                                      ctx.lease_path, expected_trace=record, verify_inputs=True)
                stack.enter_context(native_audit)
            native = stack.enter_context(NativeGateCapture(torch, model, ctx.modules, observer, ctx.native_ids, M))
            stack.enter_context(LruDispatchHooks(model, ctx.dispatch_proof, observer, 'B-A',
                                                 context_check=checked_background_context, actor_check=check_actor))
            cache_state = stack.enter_context(install_persistent_lru(ctx, layout, plan, cap, move, guard,
                                                                    mode='prefetch', request_id=rid))
            try:
                output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                        generation_config=generation_config(model, maximum))
                generated = output.sequences[0, len(ids):].detach().cpu().tolist()
                M.synchronize()
                model_done = time.perf_counter_ns()
                ctx.tokenizer.decode(generated, skip_special_tokens=True)
                text_ready = time.perf_counter_ns()
                steps = len(generated)-1
                rows, queue = actor.finish()
                pool.C.synchronize()
                pool.end_request(actor)
                if actor.next_step != steps:
                    raise ValueError('Async predictor saw a different decode length')
                ctx.release()
                demand = list(ctx.sink.arbiter.demand_events)
                delivered = sum(bool(row['ids']) for row in rows)
                gates = ctx.sink.release(expected_predictions=delivered)
            except BaseException as error:
                _drain_failed(ctx, actor, error)
                raise
        completed = time.perf_counter_ns()
        stop = _stop_reason(generated, model.generation_config.eos_token_id, maximum)
        if generated != metadata['generated_token_ids'][:maximum] or maximum == 65 and stop != metadata['stop_reason']:
            raise ValueError('Paper baseline changed the native generation')
        native_sha = native.validate(record['expert_ids'], steps)
        checks = verify_predictions(rows, steps, targets, reference)
        map_maintenance_ns = 0
        if is_map:
            map_started = time.perf_counter_ns()
            predictor.finish_request()
            map_maintenance_ns = time.perf_counter_ns()-map_started
            map_active = False
        request_ms = (completed-started + map_maintenance_ns)/1e6
        return dict(request_id=rid, arm=method, mode='background', prediction_method=method,
                    decode_steps=steps, generated_token_ids=generated, stop_reason=stop,
                    native_expert_sha256=native_sha, decode_ms=decode_ms(model_done, observer.first_ready_ns),
                    prefill_ms=prefill_ms(model_done, observer.first_ready_ns, observer.prefill_start_ns),
                    text_ready_ms=(text_ready-started)/1e6,
                    tail_drain_ms=(completed-text_ready + map_maintenance_ns)/1e6,
                    request_ms=request_ms, actual_trial_wall_ms=request_ms,
                    map_maintenance_ns=map_maintenance_ns, queue=queue,
                    cache_stats=cache_state['cache_stats'], transfers=cache_state['transfer_records'],
                    demand_events=demand, gate_events=gates, prediction_events=rows,
                    no_cross_token_reuse=no_reuse, native_expert_ids=record['expert_ids'][:steps].tolist(),
                    decode_physical_copies=verify_transfer_records(cache_state['transfer_records']),
                    prediction_reference_checks=checks, prediction_reference_verified=reference is not None,
                    native_generation_verified=True, native_routes_verified=True,
                    gpu_allocated_bytes=torch.cuda.memory_allocated(), gpu_reserved_bytes=torch.cuda.memory_reserved(),
                    gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(), _paper_core_timing=actor.core_timing)
    except BaseException as error:
        _drain_failed(ctx, actor, error)
        if map_active:
            try:
                predictor.abort_request()
            except BaseException as drain_error:
                error.add_note('Baseline map drain: ' + repr(drain_error))
        raise
    finally:
        if ctx.active:
            ctx.release()
