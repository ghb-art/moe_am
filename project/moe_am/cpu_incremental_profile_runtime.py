"""Bounded, separate operation diagnostics for incremental CPU prefetch.

Install inside the selected timing execution scope and before model/history
construction. Warmup stays unrecorded. Only ``capture`` activates the scalar
CPU probes and the independent eight-decode CUDA activity trace. No prediction
rule, Tensor capacity, cache policy or synchronization in the real path changes.
"""
from collections import Counter
from contextlib import contextmanager, nullcontext
import gzip
import json
from pathlib import Path
import threading
import time

from .common import atomic_json, now, sha_file

MAX_CPU_ROWS = 20_000
MAX_NATIVE_ROWS = 1_000
MAX_GPU_PAIRS = 192  # 144 selected expert dependencies +48 attention/MLP.
SAMPLE_LAYERS = (2, 14, 26)


def _quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    position = (len(values)-1)*p
    lo, hi = int(position), min(len(values)-1, int(position)+1)
    return values[lo]+(values[hi]-values[lo])*(position-lo)


class ProfileState:
    """Scalar-only CPU diagnostics; CUDA Event metadata is separately bounded."""
    def __init__(self, path, mode, *, clock=time.perf_counter_ns):
        if mode not in ('demand', 'incremental', 'background'):
            raise ValueError('Unknown diagnostic mode')
        self.path, self.mode, self.clock = Path(path), mode, clock
        self.active = False
        self.rows, self.native_calls, self.gpu_pairs = [], [], []
        self.lock, self.local = threading.Lock(), threading.local()
        self.handles, self.model = [], None
        self.model_forwards, self.model_step = 0, None
        self.model_phase, self._forward_start = 'unknown', None
        self.prediction_calls = 0
        self.tensor_operations, self.tensor_devices = Counter(), Counter()
        self._torch = None
        self._annotation = lambda _: nullcontext()
        self.capture_result = None
        self._capture_started = False

    @property
    def current_event(self):
        return getattr(self.local, 'event', None)

    @current_event.setter
    def current_event(self, value):
        self.local.event = value

    def coordinates(self, *, step=None, layer=None, phase=None):
        event = self.current_event
        if step is None and event is not None:
            step = event[0]
        if layer is None and event is not None:
            layer = event[1]
        if step is None:
            step = self.model_step
        if phase is None:
            phase = 'decode' if step is not None else self.model_phase
        return {'step': step, 'layer': layer, 'phase': phase}

    def add(self, operation, start_ns, end_ns, *, duration_ns=None,
            device_scope='cpu_perf_counter', **fields):
        if duration_ns is None:
            duration_ns = end_ns-start_ns
        if ((start_ns is None) != (end_ns is None)
                or type(duration_ns) is not int or duration_ns < 0
                or (start_ns is not None and (type(start_ns) is not int or type(end_ns) is not int
                                             or end_ns < start_ns))):
            raise ValueError('Invalid diagnostic operation interval')
        row = {'operation': operation, 'start_ns': start_ns, 'end_ns': end_ns,
               'duration_ns': duration_ns, 'thread_id': threading.get_ident(),
               'device_scope': device_scope, **self.coordinates(), **fields}
        with self.lock:
            if len(self.rows) >= MAX_CPU_ROWS:
                raise RuntimeError('Diagnostic operation capacity exhausted; invalidate profile')
            self.rows.append(row)
        return row

    @contextmanager
    def measure(self, operation, **fields):
        if not self.active:
            yield
            return
        start = self.clock()
        success = False
        try:
            with self._annotation('incremental_profile/'+operation):
                yield
            success = True
        finally:
            self.add(operation, start, self.clock(), success=success, **fields)

    def bind_model(self, model, modules=None):
        """Bind only after original model auditing, before the profile request."""
        if self.model is not None or self.active:
            raise RuntimeError('A profiler model is already bound')
        self.model = model

        def before(_module, _args, _kwargs):
            if not self.active:
                return
            self.model_phase = 'prefill' if self.model_forwards == 0 else 'decode'
            self.model_step = None if self.model_forwards == 0 else self.model_forwards-1
            self.model_forwards += 1
            self._forward_start = self.clock()

        def after(_module, _args, _kwargs, _output):
            if self.active and self._forward_start is not None:
                self.add('root_forward_cpu_to_first_posthook', self._forward_start, self.clock())
                self._forward_start = None
                if self.model_forwards == 9:
                    self.model_phase, self.model_step = 'request', None

        self.handles.extend((model.register_forward_pre_hook(before, with_kwargs=True, prepend=True),
                             model.register_forward_hook(after, with_kwargs=True)))
        if modules is None:
            modules = {i: (block, block.self_attn, block.mlp, block.post_attention_layernorm)
                       for i, block in enumerate(model.model.layers)}
        for layer in SAMPLE_LAYERS:
            for name, module in (('attention', modules[layer][1]), ('mlp', modules[layer][2])):
                pending = {}

                def pre(_module, _args, *, layer=layer, name=name, pending=pending):
                    if not self.active or self.model_step is None:
                        return
                    key = self.model_step, layer
                    if key in pending:
                        raise RuntimeError('Duplicate diagnostic module entry')
                    start = self._torch.cuda.Event(enable_timing=True)
                    start.record(self._torch.cuda.current_stream())
                    pending[key] = start

                def post(_module, _args, _output, *, layer=layer, name=name, pending=pending):
                    if not self.active or self.model_step is None:
                        return
                    key = self.model_step, layer
                    start = pending.pop(key)
                    end = self._torch.cuda.Event(enable_timing=True)
                    end.record(self._torch.cuda.current_stream())
                    self.add_gpu_pair('module_'+name+'_model_stream_bracket', start, end,
                                      step=key[0], layer=layer,
                                      scope='Module GPU stream bracket, including stream waits and CPU submission gaps; nested brackets are not additive.')

                self.handles.extend((module.register_forward_pre_hook(pre), module.register_forward_hook(post)))

    def add_gpu_pair(self, operation, start, end, **fields):
        if len(self.gpu_pairs) >= MAX_GPU_PAIRS:
            raise RuntimeError('Diagnostic CUDA Event capacity exhausted')
        self.gpu_pairs.append(({'operation': operation, 'device_scope': 'cuda_event_elapsed', **fields}, start, end))

    @contextmanager
    def capture(self):
        if self.active or self.model is None or self._capture_started:
            raise RuntimeError('Bind one model before one independent profile capture')
        from .cpu_dma_trace import Context
        self._capture_started = True
        self.model_forwards, self.model_step, self.model_phase = 0, None, 'request'
        self.active = True
        try:
            with Context(self.model, self.path/'cuda') as captured:
                yield self
            self.capture_result = captured.result
        finally:
            self.active = False

    def close(self):
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()
        self.model = None

    def write(self, trial):
        """Call after the real request and all its actors/streams have drained."""
        from .cpu_dma_trace import parse_trace
        if self.active or trial.get('decode_steps') != 8 or self.model_forwards != 9:
            raise ValueError('Only an independent prefill plus eight real decode profile is valid')
        if not self.capture_result or not self.capture_result.get('passed'):
            raise ValueError('Actual CUDA activity capture is incomplete')
        incremental = self.mode != 'demand'
        expected = 200 if incremental else 0
        if self.prediction_calls != expected or len(trial.get('prediction_events', [])) != expected:
            raise ValueError('Diagnostic prediction coverage differs')
        if len(self.native_calls) > MAX_NATIVE_ROWS:
            raise RuntimeError('Native diagnostic metadata capacity exhausted')
        counts = Counter(row.get('phase') for row in self.native_calls)
        if counts != (Counter(match=200, route=200) if incremental else Counter()):
            raise ValueError('Native match/route diagnostic coverage differs')
        if incremental and (not self.tensor_operations or set(self.tensor_devices) != {'cpu'}):
            raise ValueError('Actual CPU-only math dispatch coverage is missing')
        for event in trial.get('prediction_events', []):
            fields = {'step': event['step'], 'layer': event['layer'], 'phase': 'decode',
                      'thread_id': None, 'source': 'existing_actual_actor_event'}
            self.add('actor_queue_wait', event['enqueued_ns'], event['worker_started_ns'], **fields)
            self.add('prediction_input_to_cpu_id_ready', event['enqueued_ns'], event['cpu_result_ready_ns'], **fields)
        gpu_rows = []
        for metadata, start, end in self.gpu_pairs:
            if not end.query():
                raise RuntimeError('Diagnostic CUDA events must already be complete; no hidden per-event wait')
            gpu_rows.append({**metadata, 'elapsed_ms': float(start.elapsed_time(end))})
        self.path.mkdir(parents=True, exist_ok=True)
        def compressed(name, value, *, lines=False):
            target = self.path/name
            with gzip.open(str(target)+'.partial', 'wt') as stream:
                if lines:
                    for row in value:
                        stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
                else:
                    json.dump(value, stream, separators=(',', ':'), allow_nan=False)
            Path(str(target)+'.partial').replace(target)
            return sha_file(target)
        operations_sha = compressed('operations.jsonl.gz', self.rows, lines=True)
        native_sha = compressed('native_calls.json.gz', self.native_calls)
        gpu_sha = compressed('gpu_event_brackets.json.gz', gpu_rows)
        summaries = []
        for operation, phase in sorted({(r['operation'], r['phase']) for r in self.rows}):
            durations = [r['duration_ns']/1e3 for r in self.rows if r['operation'] == operation and r['phase'] == phase]
            summaries.append({'operation': operation, 'phase': phase, 'calls': len(durations),
                              'mean_us': sum(durations)/len(durations), 'p50_us': _quantile(durations, .5),
                              'p95_us': _quantile(durations, .95), 'maximum_us': max(durations),
                              'sum_ms': sum(durations)/1000})
        activity = parse_trace(self.path/'cuda/trace.json')
        atomic_json(self.path/'cuda/activity.json', activity)
        result = {'passed': True, 'profile_only': True, 'mode': self.mode,
            'decode_steps': 8, 'prefill_forwards': 1, 'prediction_calls': self.prediction_calls,
            'operation_rows': len(self.rows), 'operations_sha256': operations_sha,
            'native_calls_sha256': native_sha, 'native_call_rows': len(self.native_calls),
            'gpu_event_brackets_sha256': gpu_sha, 'gpu_event_bracket_rows': len(gpu_rows),
            'cuda_trace_sha256': sha_file(self.path/'cuda/trace.json'),
            'cuda_capture_sha256': sha_file(self.path/'cuda/capture.json'),
            'cuda_activity_sha256': sha_file(self.path/'cuda/activity.json'),
            'cpu_math_device_check_passed': bool(self.tensor_operations) if incremental else None,
            'cpu_math_checked_operations': dict(self.tensor_operations),
            'cpu_math_checked_tensor_devices': dict(self.tensor_devices),
            'operation_summaries': summaries,
            'limits': {'cpu_rows': MAX_CPU_ROWS, 'native_rows': MAX_NATIVE_ROWS,
                       'cuda_event_pairs': MAX_GPU_PAIRS, 'actual_cuda_event_pairs': len(gpu_rows),
                       'added_gpu_tensor_bytes': 0,
                       'event_metadata_scope': 'Independent profiling adds up to384 CUDA Event objects; metadata is not claimed to cost zero memory.'},
            'time_domains': {'cpu': 'perf_counter_ns absolute intervals on this host',
                'native_inner': 'C++ steady-clock durations only; no cross-clock subtraction',
                'gpu': 'CUDA elapsed_time or one Kineto Chrome mapped domain; never subtract CPU timestamps'},
            'coordinate_scope': 'Prediction/queue rows carry explicit event coordinates. Asynchronous scheduler/copy probes without explicit packet coordinates use the model position at operation time; do not treat that step as the original prediction intent.',
            'scope': 'Independent intrusive eight-decode diagnostic, excluded from formal timing. CPU rows include prefill/input/tail when labelled. CUDA schedule captures eight model forwards and may omit work after the last forward callback.',
            'interpretation': 'Nested and concurrent intervals overlap. CPU cache acquisition and GPU model-stream dependency brackets are not pure DMA or exact isolated GPU stall. Do not sum them to invent an end-to-end delay.',
            'at': now()}
        atomic_json(self.path/'runtime_profile.json', result)
        return result


@contextmanager
def instrument(path, mode, *, model=None, modules=None):
    """Opt-in probes; no formal caller imports or enters this context."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten
    from . import cpu_background_actor as background
    from . import cpu_native_core as native
    from .cpu_incremental_actor import RealResidual
    from .cpu_incremental_live import IncrementalNorm
    from .cpu_prefetch_core import CpuRequest
    from .local_single_packet import PacketActor
    from .gamma_async_trial import CpuIdSink, CpuSinkRequest
    from .cpu_background_runtime import BackgroundArbiter
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .cpu_stream_cache import StreamExpertSlotCache, StreamConcurrentExpertSlotCache, _StreamDemandHandoff
    from .cpu_fast_cache import FastExpertSlotCache
    from .local_prefetch_13g_pinned import DirectPinnedTransfer
    from .cpu_special_scheduler import CompletionWaitArbiter
    from .cpu_incremental_profile_core import installed as profile_core

    state = ProfileState(path, mode)
    state._torch, state._annotation = torch, torch.profiler.record_function
    saved = []
    def patch(owner, name, value):
        owned = name in vars(owner)
        saved.append((owner, name, owned, vars(owner)[name] if owned else getattr(owner, name)))
        setattr(owner, name, value)

    class CpuMathOnly(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            def checked(values):
                for value in tree_flatten(values)[0]:
                    if isinstance(value, torch.Tensor):
                        state.tensor_devices[str(value.device)] += 1
                        if value.device.type != 'cpu':
                            raise RuntimeError('CPU prediction profiling encountered GPU mathematics')
            checked((args, kwargs)); result = func(*args, **kwargs); checked(result)
            state.tensor_operations[str(func)] += 1
            return result

    def wrap(owner, name, operation, coordinates=None):
        original = getattr(owner, name)
        def measured(this, *args, **kwargs):
            if not state.active:
                return original(this, *args, **kwargs)
            fields = coordinates(this, args, kwargs) if coordinates else {}
            with state.measure(operation, **fields):
                return original(this, *args, **kwargs)
        patch(owner, name, measured)

    def request_coordinates(this, args, kwargs):
        return {'step': this.step, 'layer': args[0] if args and type(args[0]) is int else None,
                'phase': 'decode'}

    try:
        # Wrap the actually selected native method, not the unused Python
        # CpuRequest.first reference. first/predict are aliases in old code.
        for method in ('first', 'predict'):
            original = getattr(native.NativeCpuRequest, method)
            def prediction(this, layer, z, *, original=original):
                if not state.active:
                    return original(this, layer, z)
                state.prediction_calls += 1
                prior = state.current_event
                state.current_event = this.step, layer
                try:
                    with state.measure('cpu_prediction_math_and_python', step=this.step, layer=layer, phase='decode'), CpuMathOnly():
                        return original(this, layer, z)
                finally:
                    state.current_event = prior
            patch(native.NativeCpuRequest, method, prediction)
        wrap(CpuRequest, 'reveal', 'true_branch_reveal_cpu',
             lambda this, a, k: {'step': this.step, 'layer': a[1], 'branch': a[0], 'phase': 'decode'})
        for method in ('commit_token', 'finish_token'):
            wrap(CpuRequest, method, 'online_history_commit_cpu', lambda this, a, k: {'step': this.step, 'phase': 'decode'})
        wrap(RealResidual, 'accept', 'real_z_seed_or_bf16_rebuild_cpu', request_coordinates)
        wrap(CpuSinkRequest, 'first', 'cpu_predict_and_id_delivery', request_coordinates)
        wrap(CpuIdSink, '__call__', 'cpu_id_consumer_store',
             lambda this, a, k: {'step': a[0]['decode_step'], 'layer': a[0]['target_layer'], 'phase': 'decode'})
        wrap(BackgroundArbiter, 'submit', 'prefetch_intent_publish_cpu',
             lambda this, a, k: {'step': a[0]['decode_step'], 'layer': a[0]['target_layer'], 'phase': 'decode'})
        wrap(BackgroundArbiter, 'close_early', 'native_gate_deadline_publish_cpu',
             lambda this, a, k: {'step': a[0], 'layer': a[1], 'phase': 'decode'})
        wrap(BackgroundArbiter, 'finish', 'prefetch_finish_and_join_cpu')
        wrap(PacketActor, 'submit', 'actor_packet_publish_cpu',
             lambda this, a, k: {'step': a[0].step, 'layer': a[0].layer, 'packet_kind': a[0].kind, 'phase': 'decode'})
        wrap(PacketActor, 'finish', 'actor_finish_and_join_cpu')

        original_prepare = background.InputSlots.prepare
        def prepare(this, packet):
            if not state.active:
                return original_prepare(this, packet)
            before = this.copy_submit_ns, this.wait_ns
            with state.measure('input_d2h_prepare_cpu_wall', step=packet.step, layer=packet.layer,
                               packet_kind=packet.kind, phase='decode'):
                result = original_prepare(this, packet)
            if packet.kind != 'begin':
                fields = {'step': packet.step, 'layer': packet.layer, 'phase': 'decode',
                          'device_scope': 'native_duration_only', 'clock_scope': 'C++ steady_clock duration; no absolute timestamp mapping'}
                state.add('input_d2h_native_submit', None, None, duration_ns=this.copy_submit_ns-before[0], **fields)
                state.add('input_d2h_native_wait', None, None, duration_ns=this.wait_ns-before[1], **fields)
            return result
        patch(background.InputSlots, 'prepare', prepare)

        wrap(background.PublishObserver, '_hold', 'gpu_snapshot_submit_cpu',
             lambda this, a, k: {'step': this.step, 'phase': this.phase})
        wrap(background.PublishObserver, '_submit', 'producer_event_and_packet_publish_cpu',
             lambda this, a, k: {'step': this.step, 'layer': k.get('layer'), 'packet_kind': a[0], 'phase': this.phase})
        original_norm = IncrementalNorm._norm
        def norm(this, source):
            hook = original_norm(this, source)
            def measured(*args, **kwargs):
                if not state.active or this.phase != 'decode':
                    return hook(*args, **kwargs)
                with state.measure('source_norm_pre_hook_cpu', step=this.step, layer=source+1, phase='decode'):
                    return hook(*args, **kwargs)
            return measured
        patch(IncrementalNorm, '_norm', norm)

        def acquire_coordinates(this, a, k):
            return {'step': state.model_step, 'layer': a[0][0], 'expert': a[0][1],
                    'phase': state.model_phase}
        for cache_type in (StreamExpertSlotCache, StreamConcurrentExpertSlotCache):
            original_acquire = cache_type.acquire
            def acquire(this, key, *args, original=original_acquire, **kwargs):
                if not state.active:
                    return original(this, key, *args, **kwargs)
                old = getattr(state.local, 'demand_key', None)
                state.local.demand_key = key
                try:
                    with state.measure('real_expert_cache_acquire_cpu', **acquire_coordinates(this, (key,), kwargs)):
                        return original(this, key, *args, **kwargs)
                finally:
                    state.local.demand_key = old
            patch(cache_type, 'acquire', acquire)
        wrap(FastExpertSlotCache, '_choose', 'lru_choose_and_victim_host_wait_cpu')
        wrap(ConcurrentExpertSlotCache, '_drain_victim', 'reserved_victim_drain_cpu')
        wrap(ConcurrentExpertSlotCache, 'prefetch', 'prefetch_cache_admission_cpu',
             lambda this, a, k: {'layer': a[0][0], 'expert': a[0][1]})
        wrap(DirectPinnedTransfer, '_submit', 'expert_h2d_submit_cpu',
             lambda this, a, k: {'layer': a[1][0], 'expert': a[1][1], 'copy_kind': a[2]})
        # Keep the existing static helper static. Waiting happens only on the
        # prefetch scheduler, outside cache locks; this probe adds no new wait.
        original_wait = CompletionWaitArbiter._wait_copy_completion
        def wait_copy(token):
            with state.measure('prefetch_worker_inflight_wait_cpu'):
                return original_wait(token)
        patch(CompletionWaitArbiter, '_wait_copy_completion', staticmethod(wait_copy))

        original_handoff = _StreamDemandHandoff._retain_or_finish_transfer
        def handoff(this, token):
            key = getattr(state.local, 'demand_key', None)
            sampled = (state.active and state.model_phase == 'decode' and key is not None
                       and key[0] in SAMPLE_LAYERS and getattr(this, 'consumer_stream', None) is not None)
            if sampled:
                start = torch.cuda.Event(enable_timing=True)
                start.record(this.consumer_stream)
            with state.measure('real_expert_readiness_handoff_cpu',
                               layer=None if key is None else key[0],
                               expert=None if key is None else key[1]):
                result = original_handoff(this, token)
            if sampled:
                end = torch.cuda.Event(enable_timing=True)
                end.record(this.consumer_stream)
                state.add_gpu_pair('model_stream_expert_dependency_bracket', start, end,
                    step=state.model_step, layer=key[0], expert=key[1], wait_enqueued=result is True,
                    scope='Model stream bracket containing dependency wait and CPU submission gaps. Not exact isolated GPU stall; false means no queued dependency, not measured zero GPU time.')
            return result
        patch(_StreamDemandHandoff, '_retain_or_finish_transfer', handoff)

        with profile_core(state):
            if model is not None:
                state.bind_model(model, modules)
            yield state
    finally:
        state.close()
        for owner, name, owned, value in reversed(saved):
            if owned: setattr(owner, name, value)
            else: delattr(owner, name)
