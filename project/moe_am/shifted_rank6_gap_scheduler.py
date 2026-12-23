"""Use the current ranked queue with actual transfer completion and idle Top-6 fill."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import cpu_background_runtime, deepseek_shifted_groups, prefetch_two_copy
from . import residual_group_sweep_ours_runtime as live
from . import residual_prefetch_fill_policy as ranked


TAILS = frozenset(layer for layer, count in enumerate(deepseek_shifted_groups.PLAN.caps, start=1) if count == 5)


def idle_candidate(row, expert):
    ids = row['ranked_prediction_ids']
    return row['target'] in TAILS and len(ids) == 6 and expert == ids[5]


def last_copy(cache):
    records = cache.transport.records
    return records[-1][1] if records else None


def stream_idle(cache):
    tail = last_copy(cache)
    return tail is None or tail.query()


scan = _derive(ranked.scan, ((
    '                if reserve:\n'
    '                    window = opportunity(arbiter.gate_ns, key[0], key[1], now)\n'
    '                    if window is None:\n'
    '                        break\n'
    "                    row['extra_admission'] = (*window, event_count)\n",
    '                if reserve and not stream_idle(arbiter.cache):\n'
    '                    break\n',
),), reserve_candidate=idle_candidate, stream_idle=stream_idle)


def require_idle_for_fill(cache, key):
    arbiter = cache.coordinator
    if arbiter is None:
        return False
    step, layer, expert = arbiter._admitted
    if key != (layer, expert):
        raise ValueError('The idle-fill candidate lost its reservation identity')
    return idle_candidate(arbiter.events[step, layer], expert) and not stream_idle(cache)


submit_reserved = _derive(prefetch_two_copy.submit_reserved, ((
    'or deadline_passed(self,ticket.key)):',
    'or deadline_passed(self,ticket.key) or require_idle_for_fill(self,ticket.key)):',
),), require_idle_for_fill=require_idle_for_fill)


def pump(arbiter, *, protected=()):
    # Use the cache's existing demand-progress notifications. A progress tick
    # observed between the scan and wait prevents a lost wake-up.
    with arbiter.condition:
        arbiter.copy_progress = getattr(arbiter, 'copy_progress', 0) + 1
        arbiter.condition.notify()


def process(arbiter, metrics):
    inspect = batch._process.__globals__['_inspect']
    while True:
        with arbiter.condition:
            if arbiter.stopping:
                return
            # The base constructor starts this worker with an empty dict
            # before BatchedArbiter installs Pending and publishes work.
            if not arbiter.pending:
                arbiter.condition.wait()
                continue
            arbiter.pending.retire_completed()
            if not arbiter.pending:
                continue
        token = arbiter.inflight
        if token is not None and not token.query():
            arbiter._wait_copy_completion(token)
        arbiter.inflight = None

        # Refresh the candidates after completion; other groups may have
        # published forecasts while the speculative copy was in flight.
        with arbiter.condition:
            if arbiter.stopping:
                return
            pending = [item for _, item in sorted(arbiter.pending.heap) if not item.done]
            count = len(arbiter.events)
            progress = getattr(arbiter, 'copy_progress', 0)
        if scan(arbiter, pending, count, inspect, reserve=False):
            continue
        if scan(arbiter, pending, count, inspect, reserve=True):
            metrics['idle_fill_starts'] += 1
            continue

        after = last_copy(arbiter.cache)
        if after is not None and after.query():
            after = None
        with arbiter.condition:
            if arbiter.stopping or not arbiter.pending:
                continue
            if len(arbiter.events) != count or getattr(arbiter, 'copy_progress', 0) != progress:
                continue
            if after is None:
                # Slot or lock contention may end independently of the copy
                # stream and notifications, so keep the original bounded retry.
                metrics['fallback_retries'] += 1
                arbiter.condition.wait(arbiter.RETRY_SECONDS)
                continue
        # Wait on the borrowed H2D event only on the background copy worker.
        # It can try the pending candidates as soon as the channel is free.
        metrics['h2d_completion_retries'] += 1
        arbiter._wait_copy_completion(after)


@contextmanager
def installed(measure_forecast):
    metrics = dict(idle_fill_starts=0, h2d_completion_retries=0, fallback_retries=0)
    scope = measure_forecast.__globals__
    before = scope['submit']
    if before is not live.submit:
        raise ValueError('Idle fill needs the actual frozen forecast-submit binding')

    def submit(arbiter, metadata, ids):
        if ids and metadata['target_layer'] in TAILS:
            prefix = metadata['prefetch_ids']
            if tuple(prefix) != tuple(ids[:5]):
                raise ValueError('Idle fill requires the original five offered group-tail candidates')
            metadata = dict(metadata, prefetch_ids=tuple(ids))
        return before(arbiter, metadata, ids)

    scheduler = _derive(batch._run, (), _process=partial(process, metrics=metrics))
    with (patch.dict(scope, {'submit': submit}), patch.object(cpu_background_runtime.BackgroundArbiter, 'pump', pump),
          patch.object(prefetch_two_copy, 'submit_reserved', submit_reserved)):
        yield scheduler, metrics
