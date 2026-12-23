"""Dispatch ordinary forecast prefixes before optional copies on one H2D FIFO."""

from contextlib import contextmanager
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import prefetch_two_copy
from .residual_mixed_tail_schedule import COPY_WINDOW_NS, opportunity


def reserve_candidate(row, expert):
    return expert not in row['ranked_prediction_ids']


def scan(arbiter, targets, event_count, inspect, *, reserve):
    """Try the nearest runnable target in this priority class."""
    for target_batch in targets:
        key = target_batch.key
        row = target_batch.record
        if not target_batch.inspected:
            observed = perf_counter_ns()
            states = inspect(arbiter.cache, target_batch)
            with arbiter.condition:
                row['owner_ingest_ns'] = observed
                row['states_at_owner_ingest'] = states
                if key in arbiter.closed_gates:
                    batch._expire(arbiter, target_batch)
                    continue
                row['actions'].update((e, 'merged_'+s) for e, s in states.items() if s != 'missing')
                target_batch.experts = tuple(e for e in target_batch.experts if states[e] == 'missing')
                target_batch.inspected = True
                arbiter.pending.retire_completed()

        while not target_batch.done:
            with arbiter.condition:
                if arbiter.stopping or len(arbiter.events) != event_count:
                    return False
                if key in arbiter.closed_gates:
                    batch._expire(arbiter, target_batch)
                    break
                expert = target_batch.experts[target_batch.cursor]
                if reserve_candidate(row, expert) != reserve:
                    break
                now = perf_counter_ns()
                if reserve:
                    window = opportunity(arbiter.gate_ns, key[0], key[1], now)
                    if window is None:
                        break
                    row['extra_admission'] = (*window, event_count)
                arbiter._admitted = (*key, expert)
                row.setdefault('admitted_ns', {})[expert] = now
                arbiter._count(row, batch.COUNTERS[2])

            expert_key = key[1], expert
            protected = tuple((key[1], e) for e in row['ranked_prediction_ids'])
            started = arbiter.cache.prefetch(expert_key, protected=protected)
            submission = arbiter.cache.last_prefetch_submission if started else None
            if started and (submission is None or submission[0] != expert_key):
                raise RuntimeError('Physical prefetch has the wrong admitted expert')
            state = None if started else arbiter.cache.resident(expert_key)
            with arbiter.condition:
                arbiter._admitted = None
                if started:
                    _, generation, token = submission
                    row['actions'][expert] = 'started'
                    row['new_prefetch_copies_started'] += 1
                    row.setdefault('started_generations', {})[expert] = generation
                    arbiter.inflight = token
                    arbiter.max_prefetch_inflight = 1
                    if generation is not None:
                        arbiter.origins[expert_key, generation] = (*key, 0)
                elif key in arbiter.closed_gates:
                    batch._expire(arbiter, target_batch)
                    break
                elif state != 'missing':
                    row['actions'][expert] = 'merged_'+state
                else:
                    # A blocked slot in this layer leaves the other layers eligible.
                    arbiter._count(row, batch.COUNTERS[1])
                    break
                target_batch.cursor += 1
                arbiter.pending.retire_completed()
                if started:
                    return True
    return False


def process(arbiter):
    inspect = batch._process.__globals__['_inspect']
    while True:
        with arbiter.condition:
            if arbiter.stopping:
                return
            if not arbiter.pending:
                arbiter.condition.wait()
                continue
            arbiter.pending.retire_completed()
            if not arbiter.pending:
                continue
            token = arbiter.inflight
            pending = [item for _, item in sorted(arbiter.pending.heap) if not item.done]
            size = len(arbiter.events)
        if token is not None and not token.query():
            # Remain on the completion event in the background thread.
            arbiter._wait_copy_completion(token)
        arbiter.inflight = None
        if scan(arbiter, pending, size, inspect, reserve=False):
            continue
        if scan(arbiter, pending, size, inspect, reserve=True):
            continue
        with arbiter.condition:
            if not arbiter.stopping and arbiter.pending and len(arbiter.events) == size:
                arbiter.condition.wait(arbiter.RETRY_SECONDS)


def reserve_denied(cache, key):
    arbiter = cache.coordinator
    if arbiter is None:
        return False
    step, layer, expert = arbiter._admitted
    row = arbiter.events[step, layer]
    if not reserve_candidate(row, expert):
        return False
    if key != (layer, expert):
        raise RuntimeError('Reserve expert lost its admission identity')
    next_gate, deadline, count = row['extra_admission']
    copies = cache.transport.records
    return (len(arbiter.events) != count or (step, next_gate) in arbiter.gate_ns
            or deadline - perf_counter_ns() < COPY_WINDOW_NS
            or bool(copies and not copies[-1][1].query()))


run = _derive(batch._run, (), _process=process)
submit_reserved = _derive(prefetch_two_copy.submit_reserved, (
    ('or deadline_passed(self,ticket.key)):',
     'or deadline_passed(self,ticket.key) or reserve_denied(self,ticket.key)):'),
), reserve_denied=reserve_denied)


@contextmanager
def installed():
    with patch.object(batch, '_run', run), patch.object(prefetch_two_copy, 'submit_reserved', submit_reserved):
        yield
