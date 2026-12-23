"""Controls and two narrow handoff changes for the eight-group residual path."""

from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_shifted_gate_readback as readback
from . import shifted_readback_first as score_order
from .residual_anchor_capture import make_capture
from .residual_group_sweep_ours_runtime import request_runner
from .warm_block_native_ids import NativeIds


shifted = readback.trial.shifted
CONCURRENT_CONTROLS = ('cache_only', 'input_only')
EDITED = ('readback_handoff', 'packed_history')
READBACK_PACKED = 'readback_packed'
NO_PREFETCH = (*CONCURRENT_CONTROLS, 'score_only')
METHODS = ('demand', *CONCURRENT_CONTROLS, 'score_only', 'full', *EDITED)


def capture_base(pool):
    if not hasattr(pool, 'shifted_capture'):
        _, original = shifted.current.base.accepted.previous.existing.mixed_capture(shifted.PLAN)
        pool.shifted_capture = shifted.capture_type(original)
    return pool.shifted_capture


class DeliveryOnly:
    """Drain the original pinned inputs through their true CUDA completion events."""

    def __init__(self, predictor, *_):
        self.plan = predictor.plan
        self.commits = self.next_anchor = 0
        self.pending_history = False
        self.matches = []

    def consume(self, step, anchor, buffer, audit=None):
        if step != self.commits or self.pending_history:
            raise ValueError('Input-only control crossed a Token boundary')
        if anchor is None:
            if self.next_anchor != len(self.plan.anchors):
                raise ValueError('Input-only control missed a group')
            self.pending_history = True
        else:
            if anchor != self.plan.anchors[self.next_anchor]:
                raise ValueError('Input-only control changed group order')
            self.next_anchor += 1

    def commit_prepared(self, step):
        if not self.pending_history or step != self.commits:
            raise ValueError('Input-only history delivery is out of order')
        self.commits += 1
        self.next_anchor = 0
        self.pending_history = False

    def close(self):
        if self.pending_history or self.next_anchor:
            raise ValueError('Incomplete diagnostic input delivery')


def delivery_capture(base, enabled):
    class DeliveryCapture(base):
        request_type = DeliveryOnly

        def install(self, stack):
            if enabled:
                super().install(stack)

        def finish(self, steps=None):
            super().finish()
            if steps is None:
                return None
            expected = steps if enabled else 0
            if self.request.commits != expected or self.published != expected * 9 or self.fields:
                raise ValueError('Concurrent cache control did not drain the expected inputs')
            return dict(input_d2h_bytes=self.d2h_bytes, publish_ns=self.publish_ns,
                        input_wait_ns=self.queue_ns, anchor_queries=0, anchor_core_ns=0,
                        history_commit_ns=0, bf16_residual_checks=0)

    return DeliveryCapture


@lru_cache(maxsize=1)
def control_runner():
    factory = _derive(request_runner, (
        ("        ('            for layer in range(1,27):stack.callback', '            for layer in range(2,27):stack.callback'),\n", ''),
        ("('expected_predictions=steps*26', 'expected_predictions=steps*25')",
         "('expected_predictions=steps*26', 'expected_predictions=0')"),
    ))
    return shifted.shifted_runner(factory())


@lru_cache(maxsize=3)
def input_consumer(*, readback=False, pack=False):
    original = make_capture(True)._consume
    edits = [
        ('            while (message := self.messages.get()) is not None:\n',
         '            while (message := self.messages.get()) is not None:\n'
         '                if len(message) == 2:\n'
         '                    step, finished = message\n'
         '                    finished.synchronize()\n'
         '                    self.request.commit_prepared(step)\n'
         '                    continue\n'),
        ('ANCHORS.index(target)', 'slots[target]'),
    ]
    if readback:
        edits.append(('                    stream.wait_event(producer)',
                      '                    if producer is not None:\n'
                      '                        stream.wait_event(producer)'))
    if pack:
        edits.append((
            '                        for field, value, _ in source:\n'
            '                            result[field].copy_(value.reshape(2048), non_blocking=True)\n'
            '                            if value.is_cuda:\n'
            '                                self.d2h_bytes += 4096\n',
            '                        self.pack_history(torch, result, source)\n'))
    return _derive(original, edits, slots={target: i for i, target in enumerate(shifted.PLAN.anchors)})


@contextmanager
def readback_handoff(base, *, packed_slot=None):
    """Publish seven residuals at the existing source-layer CPU readback fence."""
    active = None
    packed = packed_slot is not None
    if packed:
        base = packed_capture(base, packed_slot)

    class HandoffCapture(base):
        _consume = input_consumer(readback=True, pack=packed)

        def __init__(self, *args, **kwargs):
            nonlocal active
            super().__init__(*args, **kwargs)
            active = self
            self.held = None
            self.readback_packets = 0

        def _enqueue(self, step, target, source):
            if target is None or not self.request.plan.source(target):
                return super()._enqueue(step, target, source)
            if self.held is not None:
                raise ValueError('The previous group residual has no native readback')
            self.held = step, target, source

        def release_residual(self, step, layer):
            if (self.held is None or self.held[0] != step
                    or self.request.plan.source(self.held[1]) != layer):
                raise ValueError('Native CPU IDs do not match the captured residual')
            _, target, source = self.held
            self.held = None
            if self.error is not None or self.sequence >= len(self.pool.events):
                raise RuntimeError('The residual worker cannot receive another packet') from self.error
            _, ready = self.pool.events[self.sequence]
            # Blocking native ID D2H has completed the preceding model-stream
            # residual write. The packet owns the source until the real D2H ends.
            self.messages.put_nowait((step, target, None, ready, perf_counter_ns(), source))
            self.sequence += 1
            self.published += 1
            self.readback_packets += 1

        def finish(self, steps=None):
            result = super().finish(steps)
            if steps is not None and (self.held is not None
                                      or self.readback_packets != steps * len(score_order.SOURCE_LAYERS)):
                raise ValueError('Incomplete native-readback residual publication')
            return result

    before = NativeIds.observe

    def observe(reader, layer, tensor, cpu_ids):
        before(reader, layer, tensor, cpu_ids)
        if layer in score_order.SOURCE_LAYERS and reader.observer.phase == 'decode':
            step = (len(reader.rows) - 1) // 26
            active.release_residual(step, layer)

    with patch.object(NativeIds, 'observe', observe):
        yield HandoffCapture


def packed_capture(base, slot):
    class PackedHistory(base):
        _consume = input_consumer(pack=True)

        def pack_history(self, torch, result, source):
            if len(source) != len(slot) or any(i != field or value.device != slot.device
                                              for i, (field, value, _) in enumerate(source)):
                raise ValueError('Packed D2H requires the ordered native CUDA history vectors')
            torch.cat([value.reshape(1, 2048) for _, value, _ in source], out=slot)
            result[:len(source)].copy_(slot, non_blocking=True)
            self.d2h_bytes += slot.numel() * slot.element_size()

    return PackedHistory


def measure(method, ctx, components, record, metadata, *, maximum, buffers, predictor, smoke, probe=None):
    if method == 'demand':
        return readback.trial._DEMAND(ctx, components, record, metadata, maximum=maximum)
    pool, _ = buffers
    if method == 'input_only' and not hasattr(pool, 'history_completion'):
        pool.history_completion = [ctx.torch.cuda.Event(blocking=True) for _ in range(64)]
        for event in pool.history_completion:
            event.record(ctx.model_stream)
        ctx.model_stream.synchronize()
    base = capture_base(pool)
    with ExitStack() as stack:
        if method in CONCURRENT_CONTROLS:
            capture = delivery_capture(base, method == 'input_only')
        elif method in (*EDITED, READBACK_PACKED):
            slot = None
            if method != 'readback_handoff':
                if not hasattr(pool, 'history_pack_slot'):
                    pool.history_pack_slot = ctx.torch.empty((54, 2048), dtype=ctx.torch.bfloat16,
                                                             device=ctx.model_stream.device)
                slot = pool.history_pack_slot
            if method == 'packed_history':
                capture = packed_capture(base, slot)
            else:
                capture = stack.enter_context(readback_handoff(base, packed_slot=slot))
        else:
            capture = base
        if probe is not None:
            capture = probe.capture_class(capture, method in CONCURRENT_CONTROLS)
        stack.enter_context(patch.object(pool, 'shifted_capture', capture))
        if method not in ('readback_handoff', 'cache_only', READBACK_PACKED):
            stack.enter_context(score_order.installed(pool))
        if method in CONCURRENT_CONTROLS:
            with shifted.current.installed():
                return readback.REPLAY.measure_forecast(ctx, (*components[:-1], control_runner()), record, metadata,
                    record['expert_ids'], maximum=maximum, buffers=(pool, pool.shifted_capture),
                    predictor=predictor, smoke=False, method='prediction_only')
        replay = readback.REPLAY.measure_forecast

        def predict_only(*args, **kwargs):
            return replay(*args, **dict(kwargs, method='prediction_only'))

        policy = patch.object(readback.REPLAY, 'measure_forecast', predict_only) if method == 'score_only' else nullcontext()
        with policy:
            return shifted.measure(ctx, components, record, metadata, maximum=maximum,
                                   buffers=buffers, predictor=predictor, smoke=smoke)
