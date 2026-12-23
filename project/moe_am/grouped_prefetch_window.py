"""Use observed CPU Gate progress to admit ranked, missing expert copies."""

from contextlib import contextmanager
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import prefetch_two_copy
from . import residual_prefetch_fill_policy as prior
from .residual_mixed_tail_schedule import COPY_WINDOW_NS, HISTORY, opportunity
from .wildchat_ready_schedule import prior_window_ns


def copy_window(arbiter, step, target, now):
    """Estimate time up to the next Gate from observations already available.

    Gate 2 is the first tracked Gate. Before it is reached, use prior
    ID-ready-to-Gate-2 intervals. Later, use the same adjacent Gate interval
    from the previous Tokens. The minimum is a heuristic, not a GPU deadline.
    """
    if step < HISTORY:
        return None
    gates = arbiter.gate_ns
    if (step, target) in gates:
        return None
    if (step, 2) in gates:
        return opportunity(gates, step, target, now)
    started = arbiter.events.get((step, 2))
    if started is None:
        return None
    window, samples = prior_window_ns(arbiter.events, gates, step, 2, history=HISTORY)
    if len(samples) != HISTORY:
        return None
    deadline = started['cpu_ready_ns'] + window
    return (2, deadline) if deadline - now >= COPY_WINDOW_NS else None


def window_denied(cache, key):
    """Recheck immediately before enqueue, under the existing submission lock."""
    arbiter = cache.coordinator
    step, layer, expert = arbiter._admitted
    if key != (layer, expert):
        raise RuntimeError('Prefetch lost its admitted expert identity')
    row = arbiter.events[step, layer]
    gate, deadline = row['estimated_copy_window']
    if (step, gate) in arbiter.gate_ns or deadline - perf_counter_ns() < COPY_WINDOW_NS:
        row['budget_basis'] = 'window_closed_before_submission'
        return True
    # Every physical copy is submitted under this lock to the same H2D FIFO.
    # A completed last copy proves earlier transfers in the FIFO are complete.
    copies = cache.transport.records
    if copies and not copies[-1][1].query():
        row['budget_basis'] = 'h2d_busy_before_submission'
        return True
    return False


scan = _derive(prior.scan, (
    ('        if not target_batch.inspected:',
     "        if key[0] < HISTORY:\n"
     "            with arbiter.condition:\n"
     "                row['actions'].update((e, 'collecting_gate_samples')\n"
     "                                      for e in target_batch.experts[target_batch.cursor:])\n"
     '                target_batch.cursor = len(target_batch.experts)\n'
     '                arbiter.pending.retire_completed()\n'
     '            continue\n'
     '        if not target_batch.inspected:'),
    ('                if reserve:\n'
     '                    window = opportunity(arbiter.gate_ns, key[0], key[1], now)\n'
     '                    if window is None:\n'
     '                        break\n'
     "                    row['extra_admission'] = (*window, event_count)",
     '                window = copy_window(arbiter, *key, now)\n'
     '                if window is None:\n'
     "                    row['budget_basis'] = 'estimated_window_unavailable'\n"
     '                    break\n'
     "                row['estimated_copy_window'] = window\n"
     "                row['budget_basis'] = 'estimated_window_available'"),
), HISTORY=HISTORY, copy_window=copy_window)

process = _derive(prior.process, (
    ('        if scan(arbiter, pending, size, inspect, reserve=True):\n'
     '            continue\n', ''),
), scan=scan)
run = _derive(batch._run, (), _process=process)
submit_reserved = _derive(prefetch_two_copy.submit_reserved, (
    ('or deadline_passed(self,ticket.key)):',
     'or deadline_passed(self,ticket.key) or window_denied(self,ticket.key)):'),
), window_denied=window_denied)


@contextmanager
def installed():
    """Install on the existing rank-ordered, single-prefetch H2D path."""
    with (patch.object(batch, '_run', run),
          patch.object(prefetch_two_copy, 'submit_reserved', submit_reserved)):
        yield
