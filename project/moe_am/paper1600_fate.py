"""Fate's source-Norm CPU predictor extended to physical target layers 1–26.

The source layer 0 dense FFN Norm is used for target 1.  The original native
FateGate math and asynchronous CPU worker are reused unchanged.  Prediction
uses no future input and never changes the actual GPU route.
"""
import time
import inspect
import textwrap
from contextlib import contextmanager

from .fate_small_core import FateRequest, FateGate
from .fate_small_live import FateInputPool, observer_class as old_observer_class


class ScoredFateGate(FateGate):
    """Unchanged original Fate softmax/TopK, with selected values returned."""
    def predict(self, target, normalized):
        import torch
        import torch.nn.functional as F
        from .wildchat_ready_cpu import scheduling_order
        weight = self.matrices[target]
        if (normalized.device.type != 'cpu' or normalized.dtype != torch.bfloat16
                or normalized.numel() != weight.shape[1] or not bool(torch.isfinite(normalized).all())):
            raise ValueError('Fate requires the finite, real, already-normalized CPU BF16 input')
        with torch.inference_mode():
            logits = F.linear(normalized.reshape(1, 1, -1).float(), weight)
            if not bool(torch.isfinite(logits).all()):
                raise ValueError('Nonfinite Fate logits')
            probabilities = logits.softmax(dim=-1, dtype=torch.float32)
            selected = torch.topk(probabilities, self.top_k, dim=-1, sorted=False)
            ids = selected.indices.reshape(-1).tolist()
            scores = selected.values.reshape(-1).tolist()
        return dict(ids=ids, candidate=None, fallback_reason=None, state=normalized,
                    prediction_scores=scores, schedule_ids=scheduling_order(ids, scores),
                    schedule_score_source='same_native_unsorted_topk_values')


@contextmanager
def scored_sink():
    """Deliver the same route values to the existing score-ranked scheduler."""
    from .gamma_async_trial import CpuSinkRequest
    from .wildchat_ready_cpu import _sink_with_scores
    original = CpuSinkRequest.first
    metrics = {'sink_deliveries': 0}
    CpuSinkRequest.first = _sink_with_scores(metrics)
    try:
        yield metrics
    finally:
        CpuSinkRequest.first = original


class FateRequest26(FateRequest):
    def begin_token(self, step):
        if self.closed or self.step is not None or step != self.last_step + 1:
            raise ValueError('Invalid Fate token boundary')
        self.step, self.next_target = step, 1

    def finish_token(self):
        if self.step is None or self.next_target != 27:
            raise ValueError('Incomplete 26-target Fate token')
        self.last_step, self.step, self.next_target = self.step, None, None


class FateInputPool26(FateInputPool):
    """Fixed request-exclusive snapshots including layer0 source Norm."""
    def __init__(self, torch, model_stream, copy_stream):
        from .local_single_packet import Packet
        self.torch, self.M, self.C = torch, model_stream, copy_stream
        self.gpu = torch.empty((64, 26, 2048), dtype=torch.bfloat16, device=model_stream.device)
        self.cpu = torch.empty((64, 26, 2048), dtype=torch.bfloat16, device='cpu', pin_memory=True)
        self.packets = [Packet('unused', -1) for _ in range(64 * 28)]
        self.producer = [torch.cuda.Event() for _ in range(64 * 26)]
        self.copied = [torch.cuda.Event() for _ in range(64 * 26)]
        self.active = False
        self.generation = 0

    def publish(self, kind, step, *, layer=None, value=None):
        if (not self.active or type(step) is not int or not 0 <= step < 64
                or kind not in ('begin', 'predict', 'finish')
                or kind == 'predict' and layer not in range(1, 27)):
            raise ValueError('Invalid Fate 26-target packet')
        offset = 0 if kind == 'begin' else 27 if kind == 'finish' else layer
        index = step * 28 + offset
        if index in self.used:
            raise ValueError('Fate input slot reused before drain')
        self.used.add(index)
        packet = self.packets[index]
        fields = dict(kind=kind, step=step, layer=layer, generation=self.generation,
                      enqueue_ns=time.perf_counter_ns(), z=None)
        if kind == 'predict':
            if (value.device != self.M.device or value.dtype != self.torch.bfloat16
                    or tuple(value.shape) != (1, 1, 2048)):
                raise ValueError('Expected genuine source Norm BF16[1,1,2048]')
            slot = step * 26 + layer - 1
            self.gpu[step, layer-1].copy_(value.detach().reshape(-1), non_blocking=True)
            self.producer[slot].record(self.M)
        for name, item in fields.items():
            object.__setattr__(packet, name, item)
        return packet

    def prepare(self, packet):
        if not self.active or packet.generation != self.generation:
            raise RuntimeError('Stale Fate input generation')
        slot = packet.step * 26 + packet.layer - 1
        started = time.perf_counter_ns()
        with self.torch.cuda.stream(self.C):
            self.C.wait_event(self.producer[slot])
            self.cpu[packet.step, packet.layer-1].copy_(
                self.gpu[packet.step, packet.layer-1], non_blocking=True)
            self.copied[slot].record(self.C)
        self.copy_submit_ns += time.perf_counter_ns() - started
        started = time.perf_counter_ns()
        self.copied[slot].synchronize()
        self.copy_wait_ns += time.perf_counter_ns() - started
        self.vectors += 1
        return self.cpu[packet.step, packet.layer-1]

    def end_request(self, actor, steps):
        if not actor.closed or actor.worker.is_alive() or actor.error is not None or not self.C.query():
            raise RuntimeError('Fate request consumers have not drained')
        if len(self.used) != steps * 28 or self.vectors != steps * 26:
            raise RuntimeError('Incomplete Fate 26-target input protocol')
        self.active = False


def observer_class():
    """Use original E1 observation with the additional dense0 source Norm."""
    base = old_observer_class()
    class FateObserver26(base):
        def __init__(self, *args, target_layers, **kwargs):
            if tuple(target_layers) != tuple(range(1, 27)):
                raise ValueError('Expected all 26 target layers')
            super().__init__(*args, target_layers=tuple(range(2, 27)), **kwargs)
            self.targets = tuple(range(1, 27))

        def __enter__(self):
            # Old observer installs source Norms 1–25, target Gates 2–26,
            # and native FFN completion hooks 1–26.
            result = super().__enter__()
            try:
                self.handles.append(self.modules[0][3].register_forward_hook(self.norm_done(0)))
                gate = self.modules[1][2].gate
                self.handles.append(gate.register_forward_pre_hook(self._gate_pre(1)))
                self.handles.append(gate.register_forward_hook(self._gate(1)))
            except BaseException:
                self.__exit__(None, None, None)
                raise
            return result
    return FateObserver26


def verify_prediction_events_26(events, reference, steps):
    """Compare actual CPU IDs, fallback and candidate with a sealed reference."""
    expected = {(step, layer) for step in range(steps) for layer in range(1, 27)}
    observed = set()
    for row in events:
        key = row['step'], row['layer']
        if key not in expected or key in observed:
            raise ValueError('Prediction event is duplicated or outside the request')
        wanted = reference[key]
        if (set(row['ids']) != set(wanted['predicted_experts'])
                or row['candidate'] != wanted['candidate']
                or row['fallback_reason'] != wanted['fallback_reason']):
            raise ValueError('Fate CPU prediction differs from its reference')
        observed.add(key)
    if observed != expected:
        raise ValueError('Incomplete 26-layer Fate prediction coverage')
    return len(observed)


def prepare_runner():
    """Extend the previously exercised Fate runner without touching its source."""
    from . import fate_small_live as prior
    original = textwrap.dedent(inspect.getsource(prior.run_request))
    changed = original
    edits = (
        ('decode_ms=(model_done-observer.first_ready_ns)/1e6',
         'decode_ms=_paper_decode_ms(model_done,observer.first_ready_ns)', 1),
        ('prefill_ms=(observer.first_ready_ns-observer.prefill_start_ns)/1e6',
         'prefill_ms=_paper_prefill_ms(model_done,observer.first_ready_ns,observer.prefill_start_ns)', 1),
        ('from .cache_ablation_live import BoundaryTracker, verify_prediction_events, verify_transfer_records',
         'from .cache_ablation_live import BoundaryTracker, verify_transfer_records\n'
         '    from .paper1600_fate import verify_prediction_events_26 as verify_prediction_events', 1),
        ('from .fate_small_core import FateRequest, FateActor',
         'from .fate_small_core import FateActor\n'
         '    from .paper1600_fate import FateRequest26 as FateRequest', 1),
        ('target_layers=tuple(range(2, 27))', 'target_layers=tuple(range(1, 27))', 1),
        ('for layer in range(2, 27):', 'for layer in range(1, 27):', 1),
        ('steps*25', 'steps*26', 2),
        ('actor = FateActor(predictor, pool, lease_path=ctx.lease_path)',
         'actor = FateActor(predictor, pool, lease_path=ctx.lease_path)\n'
         '        ctx.last_gpu_actor = actor', 1),
    )
    for before, after, count in edits:
        if changed.count(before) != count:
            raise RuntimeError('The audited Fate runner source changed: ' + before)
        changed = changed.replace(before, after)
    restored = changed
    for before, after, count in reversed(edits):
        if restored.count(after) != count:
            raise RuntimeError('The Fate runner adapter is not reversibly scoped')
        restored = restored.replace(after, before)
    if restored != original:
        raise RuntimeError('Fate runner differs outside the recorded extensions')
    from .paper1600_live import decode_ms, prefill_ms
    namespace = dict(prior.run_request.__globals__, observer_class=observer_class,
                     _paper_decode_ms=decode_ms, _paper_prefill_ms=prefill_ms)
    exec(compile(changed, __file__ + '<fate-runner>', 'exec'), namespace)
    return namespace['run_request']


@contextmanager
def installed(ctx):
    """Wrap the CPU sink and cache scheduler for all 26 real Gate targets."""
    from . import cpu_background_runtime as runtime
    from .first_layer_prefetch_runtime import ExtendedIdSink
    if not isinstance(ctx.fate_pool, FateInputPool26):
        raise TypeError('Expected the request-exclusive Fate 26-layer input pool')
    previous, base = ctx.sink.inner, runtime.BackgroundArbiter
    class Arbiter(base):
        def __init__(self, *args, **kwargs):
            kwargs['targets'] = tuple(range(1, 27))
            super().__init__(*args, **kwargs)
    ctx.sink.inner, runtime.BackgroundArbiter = ExtendedIdSink(previous), Arbiter
    try:
        with scored_sink() as metrics:
            yield metrics
    finally:
        ctx.sink.inner, runtime.BackgroundArbiter = previous, base
