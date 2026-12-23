"""Attribute physical expert-copy backlog to the routed layer that observes it."""

from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import contextmanager
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import warm_block3_probe as base
from .cache_followup_live import require
from .gap80_probe import EVENT_RESOLUTION_NS as TOLERANCE, _offset


def completion(end, point):
    difference = end - point
    if abs(difference) <= TOLERANCE:
        return 'uncertain'
    return 'pending' if difference > 0 else 'finished'


def active_copy(copies, starts, point):
    """Find the copy actually using the single H2D stream at a GPU marker."""
    before = bisect_right(starts, point) - 1
    for index in (before, before + 1):
        if 0 <= index < len(copies):
            copy = copies[index]
            if copy[0] - TOLERANCE <= point <= copy[1] + TOLERANCE:
                return copy, min(point - copy[0], copy[1] - point) > TOLERANCE
    return None, False


def describe_active(copies, starts, point, coord):
    copy, definite = active_copy(copies, starts, point)
    if copy is None:
        return 'idle', None
    _, _, kind, target, expert = copy
    if not definite:
        return 'uncertain', (*target, expert)
    side = 'earlier' if target < coord else 'later' if target > coord else 'current'
    return f'{side}_{kind}', (*target, expert)


def resolve_layers(steps, gates, demands, attention, physical, forecasts, labels, waits):
    keys = [(step, layer) for step in range(steps) for layer in range(1, 27)]
    require(set(keys) == set(gates) == set(demands) == set(attention), 'Incomplete GPU boundary coverage')
    require(set(forecasts) == {key for key in keys if key[1] >= 2}, 'Incomplete scored forecast coverage')
    spans = sorted(physical)
    require(all(lo <= hi for lo, hi, *_ in spans) and
            all(left[1] <= right[0] + TOLERANCE for left, right in zip(spans, spans[1:])),
            'Expert copies did not use one FIFO stream')
    starts = [row[0] for row in spans]
    pending_by_target, demand_by_target = defaultdict(dict), defaultdict(set)
    for lo, hi, kind, coord, expert in spans:
        require(coord in gates, 'Physical copy has no native target')
        if kind == 'prefetch':
            require(coord in forecasts and expert not in pending_by_target[coord], 'Duplicate prefetch')
            pending_by_target[coord][expert] = hi
        else:
            require(kind == 'demand' and expert in labels[coord[0]][coord[1] - 1]
                    and expert not in demand_by_target[coord], 'Invalid routed demand copy')
            demand_by_target[coord].add(expert)

    result = []
    for step, layer in keys:
        coord = step, layer
        gate, demand = gates[coord], demands[coord]
        require(attention[coord] <= gate <= demand, 'Native model markers reversed')
        started, loaded = pending_by_target[coord], demand_by_target[coord]
        forecast = forecasts.get(coord, {})
        require(set(started) == set(forecast.get('started_generations', {})), 'Prefetch ledger differs')
        native = set(labels[step][layer - 1])
        states = forecast.get('states_at_owner_ingest', {})
        expired = {expert for expert, action in forecast.get('actions', {}).items()
                   if action in ('deadline_before_start', 'late_prediction')}
        gate_counts = Counter(completion(end, gate) for end in started.values())
        gate_needed = sum(expert in native and completion(end, gate) == 'pending' for expert, end in started.items())
        demand_needed = sum(expert in native and completion(end, demand) == 'pending' for expert, end in started.items())
        gate_activity, gate_copy = describe_active(spans, starts, gate, coord)
        demand_activity, demand_copy = describe_active(spans, starts, demand, coord)
        wait = waits.get(coord, {})
        result.append(dict(step=step, layer=layer, attention_gpu_ns=attention[coord], gate_gpu_ns=gate,
                           native_demand_gpu_ns=demand, prefetches=len(started),
                           prefetch_pending_at_gate=gate_counts['pending'],
                           prefetch_gate_uncertain=gate_counts['uncertain'],
                           needed_prefetch_pending_at_gate=gate_needed,
                           needed_prefetch_pending_at_demand=demand_needed,
                           expired_candidates=len(expired),
                           expired_known_missing=sum(states.get(e) == 'missing' for e in expired),
                           expired_then_demand=len(expired & loaded), demand_copies=len(loaded),
                           gate_activity=gate_activity, gate_copy=gate_copy,
                           demand_activity=demand_activity, demand_copy=demand_copy,
                           demand_dependency_ns=wait.get('demand', 0),
                           prefetch_dependency_ns=wait.get('prefetch', 0)))
    require(not pending_by_target[0, 1] and all(r['prefetches'] == 0 and r['demand_copies'] == 0
                for r in result if r['layer'] == 1), 'Resident layer transferred experts')
    return result


class BacklogProbe(base.Probe):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.demands, self.waits = {}, []

    def record(self):
        cuda = self.ctx.torch.cuda
        require(cuda.current_stream(self.stream.device) == self.stream, 'Model stream changed')
        event = cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    def resolve(self, result, labels):
        steps = result['decode_steps']
        gates, attention, demands = ({k: _offset(self.first, e) for k, e in marks.items()}
                                     for marks in (self.gates, self.attention, self.demands))
        records = [row for row in result['transfers'] if row['phase'] == 'decode']
        copies, finished = [], {}
        for record, (observed, begin, end, origin) in zip(records, self.copies, strict=True):
            require(observed == record, 'Physical decode copy order changed')
            coord = origin[:2] if origin is not None else (record['step'], record['layer'])
            close = _offset(self.first, end)
            finished[id(observed)] = close
            copies.append((_offset(self.first, begin), close, record['kind'], coord, record['expert']))
        waits = defaultdict(Counter)
        for coord, row, start, end in self.waits:
            complete = finished[id(row)]
            begin, after = _offset(self.first, start), _offset(self.first, end)
            require(complete <= after + TOLERANCE, 'Native dependency ended before its transfer')
            exposed = min(complete, after) - begin
            if exposed > TOLERANCE:
                waits[coord][row['kind']] += exposed
        forecasts = {(r['step'], r['target']): r for r in result['gate_events']}
        events = resolve_layers(steps, gates, demands, attention, copies, forecasts, labels, waits)
        self.attention.clear()
        self.gates.clear()
        self.copies.clear()
        self.demands.clear()
        self.waits.clear()
        return events


_capture = _derive(base.capture.__wrapped__, (), Probe=BacklogProbe)


@contextmanager
def capture(ctx):
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .local_prefetch_13g_runtime import _step
    from .shared_during_copy import PreparedLeases

    with _capture(ctx) as probe:
        begin_demand, acquire = ConcurrentExpertSlotCache.begin_demand, PreparedLeases.acquire

        def begin(cache, keys):
            value = begin_demand(cache, keys)
            step = _step(ctx.sink._bound().observer)
            if step is not None:
                coord = step, keys[0][0]
                require(coord not in probe.demands and len(keys) == 6, 'Repeated or incomplete native demand')
                probe.demands[coord] = probe.record()
            return value

        def dependency(leases, key):
            slot = leases.base._slots[leases.leases[leases.offset]._index]
            token = slot.transfer
            if token is None:
                return acquire(leases, key)
            before = leases.dependency_events
            start = probe.record()
            value = acquire(leases, key)
            if leases.dependency_events != before:
                coord = _step(ctx.sink._bound().observer), key[0]
                end = probe.record()
                probe.waits.append((coord, token.record, start, end))
            return value

        with patch.object(ConcurrentExpertSlotCache, 'begin_demand', begin), \
             patch.object(PreparedLeases, 'acquire', dependency):
            yield probe
