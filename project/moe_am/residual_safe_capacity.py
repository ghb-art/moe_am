"""Measure actual prefetch counts and test a causal, opportunistic copy window."""

from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import prefetch_ready_probe, prefetch_two_copy, residual_prefetch_fill_policy as scheduler
from .residual_mixed_tail_schedule import COPY_WINDOW_NS, HISTORY


def preceding_window(gates, step, layer, now):
    """Budget against the next physical Gate, using only earlier completed Tokens."""
    if step < HISTORY or (step, layer) in gates:
        return False
    previous = next((l for l in range(layer - 1, 0, -1) if (step, l) in gates), None)
    if previous is None:
        return False
    spans = []
    for older in range(step - HISTORY, step):
        start, end = gates.get((older, previous)), gates.get((older, previous + 1))
        if start is None or end is None or end <= start:
            return False
        spans.append(end - start)
    deadline = gates[step, previous] + min(spans)
    return deadline - now >= COPY_WINDOW_NS and (step, previous + 1) not in gates


def denied(cache, key):
    step, layer, expert = cache.coordinator._admitted
    if (layer, expert) != key:
        raise RuntimeError('Wrong native prefetch admission identity')
    records = cache.transport.records
    return (bool(records and not records[-1][1].query())
            or not preceding_window(cache.coordinator.gate_ns, step, layer, perf_counter_ns()))


submit_window = _derive(prefetch_two_copy.submit_reserved, (
    ('or deadline_passed(self,ticket.key)):', 'or deadline_passed(self,ticket.key) or denied(self,ticket.key)):'),
), denied=denied)


@contextmanager
def window(ctx):
    from .local_prefetch_13g_runtime import _step

    def note_first_gate(*_):
        request = ctx.sink._bound()
        step = _step(request.observer)
        if step is not None:
            request.arbiter.gate_ns[step, 1] = perf_counter_ns()

    hook = ctx.modules[1][2].gate.register_forward_pre_hook(note_first_gate, prepend=True)
    try:
        with patch.object(scheduler, 'submit_reserved', submit_window):
            yield
    finally:
        hook.remove()


def outcomes(rows, conflicts, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[row['step'], row['layer']].append(row)
    result = []
    for key in keys:
        events = groups.pop(key, ())
        prefix = 0
        for row in events:
            if not row['ready'] or (row['step'], row['layer'], row['expert']) in conflicts:
                break
            prefix += 1
        result.append([len(events), sum(e['ready'] for e in events), prefix])
    if groups:
        raise ValueError('Physical copies did not match the complete forecast grid')
    return result


class CapacityProbe:
    def __init__(self, ready):
        self.ready = ready
        self.last = None
        self.conflicts = set()
        self.overlapped_batches = 0
        self.overlapped_submissions = 0

    def overlap(self):
        last = self.last
        if last is not None and not last[1].query():
            self.conflicts.add(last[0])
            return 1
        return 0

    def resolve(self, result):
        steps = result['decode_steps']
        events = result['gate_events']
        keys = [(event['step'], event['target']) for event in events]
        if keys != [(s, layer) for s in range(steps) for layer in range(2, 27)]:
            raise ValueError('Expected one forecast per target layer and actual decode step')
        rows = self.ready.finish(steps)['events']
        observed = {(r['step'], r['layer'], r['expert']) for r in rows}
        submitted = {(g['step'], g['target'], expert)
                     for g in events for expert in g.get('started_generations', ())}
        copies = sum(r['kind'] == 'prefetch' and r['phase'] == 'decode' for r in result['transfers'])
        if len(rows) != len(observed) or observed != submitted or len(rows) != copies or not self.conflicts <= observed:
            raise ValueError('Unreconciled physical copies or demand overlap')
        by_layer = [sum(k[1] == l for k in self.conflicts) for l in range(2, 27)]
        return dict(events=outcomes(rows, self.conflicts, keys), conflict_by_layer=by_layer,
                    overlap_native_batches=self.overlapped_batches,
                    overlap_demand_submissions=self.overlapped_submissions)


@contextmanager
def capture(ctx, _prefetch):
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .local_prefetch_13g_pinned import DirectPinnedTransfer
    from .local_prefetch_13g_runtime import _step

    with prefetch_ready_probe.installed(ctx) as ready:
        probe = CapacityProbe(ready)
        submit = DirectPinnedTransfer._submit
        begin = ConcurrentExpertSlotCache.begin_demand

        def measure_submit(transport, values, key, kind):
            # All physical submissions already share the cache's submission lock.
            if kind == 'demand' and _step(ctx.sink._bound().observer) is not None:
                probe.overlapped_submissions += probe.overlap()
            token = submit(transport, values, key, kind)
            if kind == 'prefetch':
                probe.last = ctx.sink._bound().arbiter._admitted, token
            return token

        def measure_begin(cache, keys):
            result = begin(cache, keys)
            if _step(ctx.sink._bound().observer) is not None:
                with cache._metadata_lock:
                    if not cache._batch_ready_locked():
                        probe.overlapped_batches += probe.overlap()
            return result

        with (patch.object(DirectPinnedTransfer, '_submit', measure_submit),
              patch.object(ConcurrentExpertSlotCache, 'begin_demand', measure_begin)):
            yield probe
