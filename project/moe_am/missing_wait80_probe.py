"""Trace only the actual experts consumed in the model-stream execution order."""
from contextlib import contextmanager
from statistics import fmean
from unittest.mock import patch

from .cache_followup_live import require

# CUDA events report float milliseconds at two offsets from one request origin.
MIN_WAIT_MS = .002


class WaitProbe:
    def __init__(self, ctx, labels, local):
        self.ctx, self.labels, self.local = ctx, labels, local
        self.rows, self.latest_copy = {}, {}
        self.step = self.layer = None
        self.origin = self.marker()

    def marker(self):
        event = self.ctx.torch.cuda.Event(enable_timing=True)
        event.record(self.ctx.model_stream)
        return event

    def resolve(self, result):
        from .gap80_probe import _offset

        steps = result['decode_steps']
        expected = {(t, l, e) for t in range(steps) for l in range(1, 27) for e in self.labels[t][l-1]}
        require(set(self.rows) == expected, 'Incomplete actual expert-use coverage')
        forecast = {(p['step'], p['target']): p for p in result.get('gate_events', [])}
        require(len(forecast) == (25*steps if self.local else 0), 'Incomplete prediction coverage')
        cache_waits = result.get('shared_during_copy', {})
        out = []
        for (step, layer, expert), (before, transfer_end, after, origin) in sorted(self.rows.items()):
            residual = bracket = 0.
            if after is not None:
                begin, end = (_offset(self.origin, ev)/1e6 for ev in (before, transfer_end))
                stop = _offset(self.origin, after)/1e6
                require(end <= stop + MIN_WAIT_MS and begin <= stop + MIN_WAIT_MS,
                        'Copy or wait timestamp falls outside its GPU dependency')
                residual, bracket = max(0., end-begin), max(0., stop-begin)
            prefetch_this_target = origin == ('prefetch', step)
            p = forecast.get((step, layer))
            predicted = bool(p and expert in p['schedule_ids'])
            before_gate = bool(predicted and p['native_gate_cpu_ns'] is not None and
                               p['cpu_ready_ns'] < p['native_gate_cpu_ns'])
            require(not prefetch_this_target or predicted, 'Target prefetch outside its predicted IDs')
            out.append((step,layer,expert,residual,bracket,predicted,before_gate,prefetch_this_target,
                        origin[0] if origin is not None else 'prior_residency', after is not None))
        if 'post_shared_dependency_events' in cache_waits:
            require(sum(r[-1] for r in out) == cache_waits['post_shared_dependency_events'],
                    'Probe lost a model-stream dependency')
        return out


@contextmanager
def capture(ctx, _request_id, labels, *, arm):
    from .local_prefetch_13g_pinned import TimedTransferToken
    from .local_prefetch_13g_runtime import _step
    from .shared_during_copy import PreparedLeases, SharedDuringCopies

    probe = WaitProbe(ctx, labels, local=arm == 'B')
    original_decode = SharedDuringCopies._decode
    original_use = PreparedLeases.acquire
    original_copy = TimedTransferToken.__init__

    def copy(token, inner, start, end, record):
        original_copy(token, inner, start, end, record)
        key = record['layer'], record['expert']
        origin = None
        if record['kind'] == 'prefetch':
            origin = ctx.sink._bound().arbiter._admitted
            require(origin is not None and tuple(origin[1:]) == key,
                    'Prefetch has no matching target and expert')
        # Every model use has a pinned lease. The most recent physical write to
        # that expert under the shared submit lock is therefore the consumed one.
        probe.latest_copy[key] = record['kind'], None if origin is None else origin[0]

    def decode(obj, original, experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs):
        step = _step(ctx.sink._bound().observer)
        if step is None:
            return original_decode(obj, original, experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs)
        require(probe.step is None and set(cpu_ids) == set(labels[step][layer-1]), 'Native decode IDs differ')
        probe.step, probe.layer = step, layer
        try:
            return original_decode(obj, original, experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs)
        finally:
            probe.step = probe.layer = None

    def use(leases, key):
        coord = probe.step, *key
        require(probe.step is not None and probe.layer == key[0] and coord not in probe.rows,
                'Unexpected or repeated native expert use')
        slot = leases.base._slots[leases.leases[leases.offset]._index]
        token = slot.transfer
        start = probe.marker() if token is not None else None
        previous = leases.dependency_events
        value = original_use(leases,key)
        waited = leases.dependency_events != previous
        require(not waited or token is not None, 'Unexpected model wait')
        probe.rows[coord] = (start, token.end if waited else None, probe.marker() if waited else None,
                             probe.latest_copy.get(key))
        return value

    with (patch.object(TimedTransferToken, '__init__', copy),
          patch.object(SharedDuringCopies, '_decode', decode),
          patch.object(PreparedLeases, 'acquire', use)):
        yield probe
