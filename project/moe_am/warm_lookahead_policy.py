"""Three lookahead horizons over the warm WildChat Top-6 worker."""

from contextlib import contextmanager
from heapq import heappop, heappush
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import idle_twoahead_predict as one


CAPS = {1: 6, 2: 5, 3: 4}


class Previews(one.Previews):
    """Compose future residuals from the same selected real history row."""

    def after(self, request, layer, first_value):
        if layer == 26:
            return
        started = perf_counter_ns()
        if self._pending is None or self.state is not request.state:
            raise RuntimeError('Missing ordinary match for forecast')
        request_id, step, expected_layer, cutoff, winner = self._pending
        self._pending = None
        if (request.id, request.step, layer, self.state.sequence) != (
                request_id, step, expected_layer, cutoff):
            raise RuntimeError('Lookahead match was used outside its causal position')
        candidate = first_value['candidate']
        reason = first_value['fallback_reason']
        if reason is None and (candidate is None or candidate != winner['coordinate']):
            raise RuntimeError('Ordinary forecast selected a different history row')

        state = None
        if reason is None:
            if layer == 1:
                m0, a1 = one._raw_pair(self.state, winner, 1)
                state = ((request.current['e', 0] + request.current['a', 0]) + m0) + a1
                if not one._finite(state):
                    reason = 'nonfinite_resident_intermediate'
            else:
                state = first_value['state']

        from .wildchat_ready_cpu import scheduling_order

        for target in range(layer + 1, min(layer + 2, 26) + 1):
            horizon = target - layer + 1
            ranked = ()
            if reason is None:
                m, a = one._raw_pair(self.state, winner, target)
                try:
                    state, ids, finite, scores = request.predictor.native.routes[target].route(
                        state, m, a, True)
                except ValueError as error:
                    if str(error) != 'Nonfinite gamma-only router logits':
                        raise
                    reason = 'nonfinite_preview_logits'
                else:
                    if finite:
                        ranked = tuple(scheduling_order(ids.tolist(), scores.tolist()))
                    else:
                        reason = 'nonfinite_preview_composition'
            ready = perf_counter_ns()
            event = dict(request_id=request_id, step=step, source_layer=layer - 1,
                         target=target, horizon=horizon, candidate=candidate,
                         legal_publish_cutoff=cutoff, fallback_reason=reason,
                         ranked_ids=ranked, ready_ns=ready, core_ns=ready - started)
            self.events.append(event)
            self.publish(event)
            started = perf_counter_ns()

    def verify(self, steps):
        expected = ((s, l + h, h) for s in range(steps) for l in range(25)
                    for h in (2, 3) if l + h <= 26)
        if self._pending is not None or any(
                (e['step'], e['target'], e['horizon']) != key
                for e, key in zip(self.events, expected, strict=True)):
            raise RuntimeError('Incomplete or unordered auxiliary forecasts')


class PendingBatches:
    """Keep the closest forecast for each Token/layer in deadline order."""

    def __init__(self):
        self.keys = []
        self.current = {}

    def __bool__(self):
        return bool(self.keys)

    def add(self, item):
        previous = self.current.get(item.key)
        if previous is None:
            heappush(self.keys, item.key)
        elif item.record.get('horizon', 1) >= previous.record.get('horizon', 1):
            raise RuntimeError('Lookahead offers must progress towards the target')
        self.current[item.key] = item

    def head(self):
        return self.current[self.keys[0]]

    def retire_completed(self):
        while self.keys and self.head().done:
            del self.current[heappop(self.keys)]

    def items(self):
        for key, item in self.current.items():
            for expert in item.experts[item.cursor:]:
                yield (*key, expert), item.record

    def clear(self):
        self.current.clear()
        self.keys.clear()


def offer(arbiter, event):
    """Publish only the score-ranked prefix. The shared copy worker owns CUDA."""
    step, target, horizon = event['step'], event['target'], event['horizon']
    key = step, target
    if (event['request_id'] != arbiter.request_id or not 0 <= step < arbiter.max_steps
            or target not in arbiter.targets or horizon not in (2, 3)
            or target - horizon != event['source_layer']):
        raise ValueError('Preview is outside its request or causal horizon')
    ranked = event['ranked_ids']
    if not ranked:
        if event['fallback_reason'] is None:
            raise ValueError('Missing scored preview')
        return
    if len(ranked) != 6 or len(set(ranked)) != 6 or any(not 0 <= e < 64 for e in ranked):
        raise ValueError('Preview must carry a ranked native-width prediction')
    with arbiter.condition:
        if arbiter.error is not None:
            raise RuntimeError('Prefetch worker failed') from arbiter.error
        if arbiter.stopping or arbiter.closed or key in arbiter.closed_gates or key in arbiter.events:
            return
        prefix = ranked[:CAPS[horizon]]
        event.update(schedule_ids=prefix, actions={}, new_prefetch_copies_started=0)
        arbiter.pending.add(batch.Batch(key, event))
        arbiter.condition.notify()


def prepare_worker():
    """Retain the installed scheduler's actual copy and wait machinery."""
    return _derive(batch._process, (
        ('if len(inflight) == 2:', 'if len(inflight) == 1:'),
        ('                record[\'owner_ingest_ns\'] = observed_ns',
         '                if self.pending.head() is not batch:\n'
         '                    continue\n'
         '                record[\'owner_ingest_ns\'] = observed_ns'),
        ('            self._admitted = intent',
         '            self._admitted_batch = batch\n'
         '            self._admitted = intent'),
        ('            self._admitted = None',
         '            self._admitted = None\n'
         '            self._admitted_batch = None'),
        ("                self.max_prefetch_inflight = max(getattr(self, 'max_prefetch_inflight', 0), len(inflight))",
         "                if record.get('horizon', 1) == 1:\n"
         "                    self.max_prefetch_inflight = max(getattr(self, 'max_prefetch_inflight', 0), len(inflight))"),
        ('            elif batch.key in self.closed_gates:',
         '            elif self.pending.head() is not batch:\n'
         '                continue\n'
         '            elif batch.key in self.closed_gates:'),
    ))


@contextmanager
def installed(process):
    from . import prefetch_two_copy as copy

    original = copy.deadline_passed

    def deadline(cache, key):
        if original(cache, key):
            return True
        arbiter = cache.coordinator
        if arbiter is None:
            return False
        item = arbiter._admitted_batch
        # The publisher only replaces an entry. Retirement and CUDA submission
        # are owned by this one copy worker. The stock gate check runs first.
        return item is not None and arbiter.pending.current.get(item.key) is not item

    if copy.CAPACITY != 1:
        raise RuntimeError('Lookahead requires the existing single-copy capacity')
    with patch.object(batch, 'Pending', PendingBatches), patch.object(batch, '_process', process), \
            patch.object(copy, 'deadline_passed', deadline), patch.object(one, 'Previews', Previews):
        yield
