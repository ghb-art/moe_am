"""Dedicated CUDA/CPU diagnostics for the paired whole-expert experiment."""

from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from unittest.mock import patch

from . import paired67_cache as cache
from .gap80_probe import EventClock, _offset
from .history_live_clock import GPUClockProbe, take_cuda_anchor
from .warm_block_layer_probe import Probe


class Timeline(Probe):
    def __init__(self, ctx):
        super().__init__(ctx, False)
        self.copies = []
        self.quota = {}
        self.ready = {}
        self.anchors = None
        self.clock_error = None

    def quota_stamp(self, point, name):
        if point['key'][0] != self.step:
            raise RuntimeError('Quota marker crossed a decode Token')
        self.quota.setdefault(point['key'], {})[name] = self.mark()

    def observe_native(self, base, layer, ids):
        self.ready[self.step, layer] = tuple(e for e, (status, _) in
            cache.observe(base, layer, ids).items() if status == 'ready')

    def copy_origin(self, ctx, token, record):
        origin = None
        if record['kind'] == 'prefetch':
            origin = ctx.sink.arbiter._admitted
            if origin is None or origin[1:] != (record['layer'], record['expert']):
                raise RuntimeError('H2D trace lost the prediction coordinate')
        self.copies.append((token.start, token.end, record, origin))

    def finish(self, result):
        layers = super().resolve(result, result['shared_copy'])
        first = self.anchors[0]['event']
        anchors = [dict(gpu_ns=_offset(first, p['event']), lo_ns=p['low_ns'], hi_ns=p['high_ns'])
                   for p in self.anchors]
        clock = EventClock(anchors, self.clock_error)
        model_ref = self.tokens[0][0][0]
        zero = _offset(first, model_ref)
        def aligned(ns):
            return clock.bounds(zero + ns)

        copies = []
        for (start, end, original, origin), row in zip(self.copies, result['transfers'], strict=True):
            if original != row:
                raise RuntimeError('Physical copy trace differs from retired transfer ledger')
            if row['phase'] == 'decode':
                copies.append(dict(row, start_gpu_ns=_offset(model_ref, start),
                                   end_gpu_ns=_offset(model_ref, end), origin=origin))
        quota = [[step, layer, {name: _offset(model_ref, edge[0]) for name, edge in marks.items()}]
                 for (step, layer), marks in self.quota.items()]
        rows = result['gate_events']
        native = [[r['step'], r['target'], r['true_ready']] for r in rows] if rows else [
            [step, layer, experts] for (step, layer), experts in self.ready.items()]
        if len(native) != result['decode_steps']*26:
            raise RuntimeError('Incomplete readiness audit')
        return dict(layers, transfers=copies, quota=quota, native_ready=native, forecasts=rows,
                    predictions=result['prediction_events'], clock=clock.receipt(),
                    model_gpu_zero_on_clock_ns=zero,
                    model_origin_cpu_ns=self.tokens[0][0][1],
                    first_model_cpu_bounds=aligned(0))


@contextmanager
def capture(ctx):
    from .local_prefetch_13g_pinned import TimedTransferToken
    from .shared_during_copy import PreparedLeases

    probe = Timeline(ctx)
    original_init = TimedTransferToken.__init__
    original_acquire = PreparedLeases.acquire

    def token_init(token, inner, start, end, record):
        original_init(token, inner, start, end, record)
        probe.copy_origin(ctx, token, record)

    def acquire(leases, key):
        token = leases.base._slots[leases.leases[leases.offset]._index].transfer
        if token is None:
            return original_acquire(leases, key)
        before = leases.dependency_events
        start, _ = probe.mark()
        value = original_acquire(leases, key)
        if before != leases.dependency_events:
            after, _ = probe.mark()
            probe.waits[probe.step, key[0]].append((start, token.end, after))
        return value

    device = ctx.model_stream.device
    clock_stream = ctx.torch.cuda.Stream(device=device)
    initial = take_cuda_anchor(ctx.torch, clock_stream)
    sampler = GPUClockProbe(ctx.torch, device, interval_seconds=.20)
    sampler.start()
    try:
        with ExitStack() as stack:
            def add(register, hook, **options):
                stack.callback(register(hook, **options).remove)

            add(ctx.model.register_forward_pre_hook, probe.root_enter, prepend=True, with_kwargs=True)
            add(ctx.model.register_forward_hook, probe.root_exit)
            for layer in range(27):
                block, attention, ffn, _ = ctx.modules[layer]
                add(block.register_forward_pre_hook, probe.hook(layer, 'enter'), prepend=True)
                add(attention.register_forward_hook, probe.hook(layer, 'attention_end'), prepend=True)
                add(ffn.register_forward_hook, probe.hook(layer, 'ffn_end'), prepend=True)
                add(block.register_forward_hook, probe.hook(layer, 'exit'))
                if layer:
                    add(ffn.gate.register_forward_pre_hook, probe.hook(layer, 'gate_start'))
                    add(ffn.gate.register_forward_hook, probe.hook(layer, 'gate_end'), prepend=True)
            stack.enter_context(patch.object(cache.SharedAndQuota, 'probe', probe))
            stack.enter_context(patch.object(TimedTransferToken, '__init__', token_init))
            stack.enter_context(patch.object(PreparedLeases, 'acquire', acquire))
            yield probe
    finally:
        samples = sampler.close()
        finish = take_cuda_anchor(ctx.torch, clock_stream)
        probe.anchors = [initial, *samples, finish]
        probe.clock_error = sampler.error
