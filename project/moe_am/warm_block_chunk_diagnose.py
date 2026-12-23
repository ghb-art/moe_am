"""Independent observation of submitted H2D work and model-side dependencies."""

from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from .cache_followup_live import require
from .gap80_probe import EVENT_RESOLUTION_NS as GUARD, _offset
from .warm_block_backlog_probe import describe_active


def union(spans):
    merged = []
    for lo, hi in sorted(spans):
        if hi <= lo:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def duration(spans):
    return sum(hi - lo for lo, hi in union(spans))


def measure(steps, gates, demands, spans, waits):
    """All inputs are in ns from the same device clock, except the busy bit.

    A demand's ready marker is submitted to an independent stream *after*
    submitting that H2D unit; any earlier future-target bytes still moving
    after its marker are a conservative lower bound on physical contention.
    """
    coords = {(s, l) for s in range(steps) for l in range(1, 27)}
    require(set(gates) == set(demands) == coords, 'Missing native checkpoint')
    counts = {layer: Counter(steps=steps, demand_bytes=0, prefetch_bytes=0,
                             demand_pieces=0, prefetch_pieces=0,
                             demand_pieces_with_future_unfinished_after_submit=0,
                             demand_dependency_ns=0, prefetch_dependency_ns=0)
              for layer in range(1, 27)}
    ordered = sorted(enumerate(spans), key=lambda x: (x[1][0], x[0]))
    pieces = [s[:5] for _, s in ordered]
    starts = [s[0] for s in pieces]
    ends = [s[1] for s in pieces]
    require(all(lo <= hi for lo, hi, *_ in pieces)
            and all(a <= b+GUARD for a,b in zip(ends, starts[1:])),
            'Physical H2D measurement violates the single copy stream order')

    contention, observed_waits = defaultdict(list), defaultdict(list)
    confirmed, demand_steps = set(), set()
    for i, (_, event) in enumerate(ordered):
        lo, hi, kind, coord, expert, size, post, confirmed_pending = event
        require(kind in ('demand', 'prefetch') and coord in coords and size > 0,
                'Invalid physical copy unit')
        c = counts[coord[1]]
        c[kind + '_pieces'] += 1
        c[kind + '_bytes'] += size
        if kind != 'demand':
            continue
        demand_steps.add(coord)
        require(post is not None, 'Missing post-submit device marker for demand')
        if confirmed_pending:
            c['demand_pieces_with_future_unfinished_after_submit'] += 1
            confirmed.add(coord)
        # Scan back through this FIFO only as far as the post-enqueue marker.
        # Uniform 4 us inward margin also covers tiny rounding inversions.
        j = i-1
        while j >= 0 and ends[j] > post-GUARD:
            before, after, prior_kind, target, _ = pieces[j]
            if prior_kind == 'prefetch' and target > coord:
                a = max(post, before) + GUARD
                b = min(after, lo) - GUARD
                if b > a:
                    contention[coord].append((a, b))
            j -= 1

    for coord, kind, lo, hi, copy_end in waits:
        require(kind in ('demand','prefetch') and coord in coords and lo <= hi
                and copy_end <= hi+GUARD, 'Incomplete model dependency observation')
        stop = min(hi, copy_end)
        if stop-lo > GUARD:
            observed_waits[coord].append((lo, stop))
            counts[coord[1]][kind + '_dependency_ns'] += stop-lo

    for coord in sorted(coords):
        gate, native = gates[coord], demands[coord]
        require(gate <= native, 'GPU checkpoints reversed')
        c = counts[coord[1]]
        c['steps_with_demand_piece'] += coord in demand_steps
        c['steps_future_pending_after_demand_submit'] += coord in confirmed
        for name, point in (('gate', gate), ('native', native)):
            state, _ = describe_active(pieces, starts, point, coord)
            c[name + '_future_active_steps'] += state == 'later_prefetch'
            c[name + '_uncertain_steps'] += state == 'uncertain'
            if name == 'native':
                c['future_active_with_demand_steps'] += state == 'later_prefetch' and coord in demand_steps
        proven = union(contention[coord])
        c['steps_with_positive_fifo_lower_bound'] += bool(proven)
        c['future_fifo_lower_bound_ns'] += duration(proven)
        waits_here = union(observed_waits[coord])
        c['steps_with_model_dependency'] += bool(waits_here)
        c['model_dependency_ns'] += duration(waits_here)
        c['future_fifo_overlapping_model_dependency_lower_bound_ns'] += duration(
            (max(a, x), min(b, y)) for a, b in proven for x, y in waits_here)

    require(not counts[1]['demand_bytes'] and not counts[1]['prefetch_bytes'],
            'Resident MoE layer transferred weights')
    fields = sorted(set.union(*(set(c) for c in counts.values())))
    rows = [dict(layer=k, **{f: c[f] for f in fields}) for k, c in counts.items()]
    return dict(layers=rows, totals={f: sum(r[f] for r in rows) for f in fields})


class Probe:
    def __init__(self, ctx):
        self.ctx = ctx
        self.cuda = ctx.torch.cuda
        self.model = ctx.model_stream
        self.side = self.cuda.Stream(device=self.model.device)
        self.first = self.event(self.model)
        self.first.synchronize()
        self.gates, self.demands, self.pieces, self.waits = {}, {}, [], []
        self.previous_spec = None

    def event(self, stream):
        event = self.cuda.Event(enable_timing=True)
        event.record(stream)
        return event

    def step(self):
        from .local_prefetch_13g_runtime import _step
        return _step(self.ctx.sink._bound().observer)

    def mark(self, layer, marks):
        step = self.step()
        if step is not None:
            coord = step, layer
            require(coord not in marks, 'Duplicate GPU checkpoint')
            marks[coord] = self.event(self.model)

    def piece(self, kind, key, target_step, start_event, end_event, size):
        """Transport calls this after enqueue, inside the common submission lock."""
        if target_step is None or target_step < 0:
            return
        layer, expert = key
        coord = target_step, layer
        if kind == 'demand':
            prev = self.previous_spec
            pending = bool(prev is not None and prev[0] > coord and not prev[1].query())
            post = self.event(self.side)
        else:
            require(kind == 'prefetch', 'Unknown copy kind')
            self.previous_spec = coord, end_event
            pending, post = False, None
        self.pieces.append((start_event, end_event, kind, coord, expert, size, post, pending))

    def resolve(self, result, labels=None):
        # The request has already drained model/H2D. The extra independent
        # timestamp stream may still have records; wait only outside timing.
        self.side.synchronize()
        offset = lambda event: _offset(self.first, event)
        gates = {coord: offset(event) for coord, event in self.gates.items()}
        demands = {coord: offset(event) for coord, event in self.demands.items()}
        spans = [(offset(a), offset(b), kind, coord, e, n,
                  offset(mark) if mark is not None else None, pending)
                 for a, b, kind, coord, e, n, mark, pending in self.pieces]
        if labels is not None:
            require(all(e in labels[s][layer-1] for _,_,k,(s,layer),e,*_ in spans if k=='demand'),
                    'Physical demand not in native Top-6')
        waits = [(coord, kind, offset(a), offset(b), offset(done))
                 for coord, kind, a, b, done in self.waits]
        value = measure(result['decode_steps'], gates, demands, spans, waits)
        self.pieces.clear()
        self.waits.clear()
        return value


@contextmanager
def capture(ctx):
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .shared_during_copy import PreparedLeases

    probe = Probe(ctx)
    init = ConcurrentExpertSlotCache.begin_demand
    acquire = PreparedLeases.acquire

    def begin(cache, keys):
        ret = init(cache, keys)
        probe.mark(keys[0][0], probe.demands)
        return ret

    def use(leases, key):
        slot = leases.base._slots[leases.leases[leases.offset]._index]
        token = slot.transfer
        if token is None:
            return acquire(leases, key)
        before = leases.dependency_events
        start = probe.event(probe.model)
        value = acquire(leases, key)
        if leases.dependency_events != before:
            step = probe.step()
            require(step is not None, 'Unexpected prefilling routed-expert dependency probe')
            # Final completion for the entire weight, also for a promoted suffix.
            probe.waits.append(((step,key[0]), token.record['kind'], start,
                                probe.event(probe.model), token.end))
        return value

    with ExitStack() as scopes:
        scopes.enter_context(patch.object(ConcurrentExpertSlotCache, 'begin_demand', begin))
        scopes.enter_context(patch.object(PreparedLeases, 'acquire', use))
        for layer in range(1,27):
            gate = ctx.modules[layer][2].gate
            hook = gate.register_forward_pre_hook(lambda *_, layer=layer: probe.mark(layer, probe.gates))
            scopes.callback(hook.remove)
        yield probe
