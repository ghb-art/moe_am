"""Separate GPU event diagnostic for the three model progression windows."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from .gap80_probe import EVENT_RESOLUTION_NS, _offset
from .warm_block3_policy import horizon


def occupied(spans, start, end):
    """Union of the measured transfer envelopes clipped to one GPU window."""
    cursor, total = start, 0
    for lo, hi in spans:
        if lo >= end:
            break
        lo, hi = max(lo, cursor), min(hi, end)
        if hi > lo:
            total += hi - lo
            cursor = hi
    return total


class Probe:
    def __init__(self, ctx):
        self.ctx = ctx
        cuda = ctx.torch.cuda
        self.stream = ctx.model_stream
        self.first = cuda.Event(enable_timing=True)
        self.first.record(self.stream)
        self.first.synchronize()
        self.attention, self.gates, self.copies = {}, {}, []

    def mark(self, layer, table):
        def hook(*_):
            from .local_prefetch_13g_runtime import _step

            step = _step(self.ctx.sink._bound().observer)
            if step is None:
                return
            key = step, layer
            if key in table:
                raise ValueError('Repeated model GPU marker')
            cuda = self.ctx.torch.cuda
            if cuda.current_stream(self.stream.device) != self.stream:
                raise ValueError('Model GPU marker changed stream')
            table[key] = event = cuda.Event(enable_timing=True)
            event.record(self.stream)
        return hook

    def resolve(self, result):
        steps = result['decode_steps']
        expected = {(s, l) for s in range(steps) for l in range(1, 27)}
        physical = [d for d in result['transfers'] if d['phase'] == 'decode']
        if set(self.attention) != expected or set(self.gates) != expected or len(physical) != len(self.copies):
            raise ValueError('Incomplete GPU attention, Gate or copy trace')
        model_ns = {key: _offset(self.first, e) for key, e in self.attention.items()}
        gate_ns = {key: _offset(self.first, e) for key, e in self.gates.items()}
        spans, speculative = [], defaultdict(list)
        copies = defaultdict(lambda: dict(copies=0, before_gate=0, after_gate=0, uncertain=0))
        for event, (record, start, end, origin) in zip(physical, self.copies, strict=True):
            if record != event:
                raise ValueError('Physical copy order changed')
            lo, hi = _offset(self.first, start), _offset(self.first, end)
            if hi < lo:
                raise ValueError('Physical copy has a negative GPU interval')
            spans.append((lo, hi))
            if origin is not None:
                step, layer = origin[:2]
                h = horizon(layer)
                speculative[step, layer - h].append((lo, hi))
                status = copies[h]
                status['copies'] += 1
                delta = gate_ns[step, layer] - hi
                decide = 'uncertain' if abs(delta) <= EVENT_RESOLUTION_NS else (
                    'before_gate' if delta > 0 else 'after_gate')
                status[decide] += 1

        windows = []
        spans.sort()
        for s in range(steps):
            for l in range(1, 26):
                h = horizon(l + 1)
                lo, hi = model_ns[s, l], model_ns[s, l + 1]
                if hi <= lo:
                    raise ValueError('Attention windows must follow native layer order')
                wins = speculative[s, l - h + 1]
                own = occupied(sorted(wins), lo, hi)
                busy = occupied(spans, lo, hi)
                windows.append(dict(step=s, group_source=l - h + 1, period=h, window_ns=hi-lo,
                                    block_prefetch_ns=own, any_expert_h2d_ns=busy))
        return windows, [dict(horizon=k, **v) for k, v in sorted(copies.items())]


@contextmanager
def capture(ctx):
    """Diagnostic only. Reuse real H2D events and add non-waiting model marks."""
    from .local_prefetch_13g_pinned import TimedTransferToken

    probe = Probe(ctx)
    original = TimedTransferToken.__init__

    def transfer(self, inner, start, end, record):
        original(self, inner, start, end, record)
        if record['phase'] != 'decode':
            return
        origin = None
        if record['kind'] == 'prefetch':
            origin = ctx.sink.arbiter._admitted
            if origin is None or origin[1:] != (record['layer'], record['expert']):
                raise ValueError('Unexpected prefetch submission identity')
        probe.copies.append((record, start, end, origin))

    with ExitStack() as scopes:
        scopes.enter_context(patch.object(TimedTransferToken, '__init__', transfer))
        for layer in range(1, 27):
            _, attention, mlp, *_ = ctx.modules[layer]
            scopes.callback(attention.register_forward_hook(probe.mark(layer, probe.attention),
                                                            prepend=True).remove)
            scopes.callback(mlp.gate.register_forward_pre_hook(probe.mark(layer, probe.gates)).remove)
        yield probe
