"""Offer a group-tail expert only when ordinary work and H2D permit it."""

from contextlib import contextmanager
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import prefetch_two_copy


TAIL_LAYERS = (4, 7, 10, 13, 17, 21, 25)
HISTORY = 3
COPY_WINDOW_NS = 900_000


def is_extra(record, expert):
    offered = record['prefetch_ids']
    return record['target'] in TAIL_LAYERS and bool(offered) and expert == offered[-1]


def opportunity(gates, step, target, now):
    """Use the next Gate's CPU progress and only prior Token observations."""
    if step < HISTORY:
        return None
    previous = next((layer for layer in range(target - 1, 1, -1)
                     if (step, layer) in gates), None)
    if previous is None:
        return None
    samples = []
    for older in range(step - HISTORY, step):
        start, end = gates.get((older, previous)), gates.get((older, previous + 1))
        if start is None or end is None or end <= start:
            return None
        samples.append(end - start)
    deadline = gates[step, previous] + min(samples)
    return (previous + 1, deadline) if deadline - now >= COPY_WINDOW_NS else None


def extra_intent(arbiter, row):
    """The caller already holds the arbiter condition."""
    for key, waiting in arbiter.pending.heap:
        if key not in arbiter.closed_gates and any(
            not is_extra(waiting.record, other) for other in waiting.experts[waiting.cursor:]
        ):
            return 'extra_ordinary_pending'
    window = opportunity(arbiter.gate_ns, row['step'], row['target'], perf_counter_ns())
    if window is None:
        return 'extra_window_unavailable'
    row['extra_admission'] = (*window, len(arbiter.events))
    return None


def extra_denied(cache, key):
    """Final check while the existing copy submission and metadata locks are held."""
    arbiter = cache.coordinator
    if arbiter is None:
        return False
    step, layer, expert = arbiter._admitted
    row = arbiter.events[step, layer]
    if not is_extra(row, expert):
        return False
    if key != (layer, expert):
        raise RuntimeError('Extra copy lost its forecast identity')
    next_layer, deadline, event_count = row['extra_admission']
    # All physical transfers share a FIFO. A completed tail implies the
    # preceding demand and prefetch copies have completed as well.
    copies = cache.transport.records
    if len(arbiter.events) != event_count:
        row['extra_rejection'] = 'extra_new_forecast'
    elif (step, next_layer) in arbiter.gate_ns or deadline - perf_counter_ns() < COPY_WINDOW_NS:
        row['extra_rejection'] = 'extra_window_closed'
    elif copies and not copies[-1][1].query():
        row['extra_rejection'] = 'extra_h2d_busy'
    else:
        return False
    return True


process = _derive(batch._process, (
    ('if len(inflight) == 2:', 'if len(inflight) == 1:'),
    ('        intent = (*batch.key, expert)\n',
     '        intent = (*batch.key, expert)\n'
     '        extra = is_extra(record, expert)\n'),
    ('            self._admitted = intent',
     '            if extra:\n'
     '                reason = extra_intent(self, record)\n'
     '                if reason is not None:\n'
     "                    record['actions'][expert] = reason\n"
     '                    batch.cursor += 1\n'
     '                    self.pending.retire_completed()\n'
     '                    continue\n'
     '            self._admitted = intent'),
    ("                record['actions'][expert] = 'merged_'+state\n            else:",
     "                record['actions'][expert] = 'merged_'+state\n"
     '            elif extra:\n'
     "                record['actions'][expert] = record.get('extra_rejection', 'extra_cache_admission')\n"
     '            else:'),
), is_extra=is_extra, extra_intent=extra_intent)
run = _derive(batch._run, (), _process=process)

submit_reserved = _derive(prefetch_two_copy.submit_reserved, (
    ('or deadline_passed(self,ticket.key)):',
     'or deadline_passed(self,ticket.key)\n'
     '                                       or extra_denied(self,ticket.key)):'),
), extra_denied=extra_denied)


@contextmanager
def installed():
    with patch.object(batch, '_run', run), patch.object(prefetch_two_copy, 'submit_reserved', submit_reserved):
        yield
