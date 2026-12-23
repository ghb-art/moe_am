"""Measure model-stream waits for expert weights in a separate diagnostic pass."""

from contextlib import contextmanager
from unittest.mock import patch

from .gap80_probe import EVENT_RESOLUTION_NS, _offset


def exposed_span(begin, complete, after):
    if after < begin - EVENT_RESOLUTION_NS or complete > after + EVENT_RESOLUTION_NS:
        raise ValueError('The model-stream markers do not surround the copy dependency')
    end = min(after, complete)
    return (begin, end) if end - begin > EVENT_RESOLUTION_NS else None


def copy_overlap(waits, copies):
    """Intersect ordered demand stalls and FIFO copies, counting each only once."""
    waits = sorted(waits)
    copies = sorted(copies)
    i = j = 0
    hit_waits, hit_copies, hit_rank6 = set(), set(), set()
    overlap_ns = 0
    while i < len(waits) and j < len(copies):
        begin, end = waits[i]
        start, finish, rank = copies[j]
        shared = min(end, finish) - max(begin, start)
        if shared > EVENT_RESOLUTION_NS:
            hit_waits.add(i)
            hit_copies.add(j)
            if rank == 6:
                hit_rank6.add(j)
            overlap_ns += shared
        if end <= finish:
            i += 1
        else:
            j += 1
    return dict(demand_waits_overlapped=len(hit_waits), tail_copies_overlapped=len(hit_copies),
                tail_rank6_copies_overlapped=len(hit_rank6), overlap_ns=overlap_ns)


class Probe:
    def __init__(self, compute, tails):
        self.compute, self.tails = compute, tails
        self.dependencies, self.copies = [], []
        self.origin = self.mark()

    def mark(self):
        event = self.compute.torch.cuda.Event(enable_timing=True)
        event.record(self.compute.M)
        return event

    def resolve(self, result):
        if len(self.dependencies) != result['shared_copy']['post_shared_dependency_events']:
            raise ValueError('The probe did not see every model weight dependency')
        layers = [dict(layer=layer, demand_wait_ns=0, prefetch_wait_ns=0,
                       demand_dependencies=0, prefetch_dependencies=0) for layer in range(1, 27)]
        demand_spans = []
        last_end = 0
        for layer, token, start, finish in self.dependencies:
            start_ns, copy_ns, finish_ns = (_offset(self.origin, event)
                                           for event in (start, token.end, finish))
            span = exposed_span(start_ns, copy_ns, finish_ns)
            kind = token.record['kind']
            row = layers[layer - 1]
            row[kind + '_dependencies'] += 1
            if span is not None:
                if span[0] < last_end - EVENT_RESOLUTION_NS:
                    raise ValueError('Model-stream waits unexpectedly overlap')
                span = max(last_end, span[0]), span[1]
                row[kind + '_wait_ns'] += span[1] - span[0]
                last_end = span[1]
                if kind == 'demand':
                    demand_spans.append(span)

        ranked = {(g['step'], g['target'], expert): rank
                  for g in result['gate_events'] if g['target'] in self.tails
                  for rank, expert in enumerate(g['ranked_prediction_ids'], 1)
                  if expert in g.get('started_generations', {})}
        spans = []
        for record, start, end in self.copies:
            key = record['step'], record['layer'], record['expert']
            spans.append((_offset(self.origin, start), _offset(self.origin, end), ranked.pop(key)))
        expected = sum(r['phase'] == 'decode' and r['kind'] == 'prefetch' and r['layer'] in self.tails
                       for r in result['transfers'])
        if ranked or len(spans) != expected:
            raise ValueError('The timed group-tail copies did not reconcile')
        return dict(layers=layers, tail_copies=expected, **copy_overlap(demand_spans, spans))


@contextmanager
def capture(compute, tails):
    from .local_prefetch_13g_pinned import DirectPinnedTransfer
    from .shared_during_copy import PreparedLeases

    probe = Probe(compute, tails)
    original_acquire, original_close = PreparedLeases.acquire, DirectPinnedTransfer.close

    def acquire(leases, key):
        token = leases.base._slots[leases.leases[leases.offset]._index].transfer
        if token is None or token.finished:
            return original_acquire(leases, key)
        count, start = leases.dependency_events, probe.mark()
        value = original_acquire(leases, key)
        if leases.dependency_events != count:
            probe.dependencies.append((key[0], token, start, probe.mark()))
        return value

    def close(transport):
        original_close(transport)
        probe.copies.extend((record, token.start, token.end) for record, token in transport.records
                            if record['phase'] == 'decode' and record['kind'] == 'prefetch'
                            and record['layer'] in tails)

    with patch.object(PreparedLeases, 'acquire', acquire), patch.object(DirectPinnedTransfer, 'close', close):
        yield probe
