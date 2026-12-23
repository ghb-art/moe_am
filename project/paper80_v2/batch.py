"""One scheduling entry per scored forecast on the resident-layer-1 paper run."""
from contextlib import contextmanager
from heapq import heappop, heappush
import time
from unittest.mock import patch

from moe_am import wildchat_ready_schedule as schedule
from moe_am.cpu_special_scheduler import COUNTERS
from paper80_optimization.live import _order


class Batch:
    __slots__ = ('key', 'record', 'protected', 'experts', 'cursor', 'inspected')

    def __init__(self, key, record):
        self.key = key
        self.record = record
        self.experts = record['schedule_ids']
        self.protected = tuple((key[1], expert) for expert in self.experts)
        self.cursor = 0
        self.inspected = False

    @property
    def done(self):
        return self.cursor == len(self.experts)


class Pending:
    """A single consumer advances each batch; publication may arrive out of order."""
    def __init__(self):
        self.heap = []

    def __bool__(self):
        return bool(self.heap)

    def add(self, batch):
        # Duplicate (step, layer) forecasts are rejected by submit.
        heappush(self.heap, (batch.key, batch))

    def head(self):
        return self.heap[0][1]

    def retire_completed(self):
        # A producer can insert a closer deadline during a cache operation.
        while self.heap and self.head().done:
            heappop(self.heap)

    def items(self):
        # Compatibility with the original end-of-request accounting, after join.
        for _, batch in self.heap:
            for expert in batch.experts[batch.cursor:]:
                yield (*batch.key, expert), batch.record

    def clear(self):
        self.heap.clear()


def _submit(self, metadata, ids):
    step, layer = metadata['decode_step'], metadata['target_layer']
    if (metadata['request_id'] != self.request_id or type(step) is not int
            or not 0 <= step < self.max_steps or layer not in self.targets):
        raise ValueError('Forecast belongs to a different request, Token or layer')
    order = _order(metadata, ids)
    key = step, layer
    with self.condition:
        if self.closed or key in self.events:
            raise RuntimeError('Duplicate or closed forecast')
        if self.error is not None:
            raise RuntimeError('Prefetch worker failed') from self.error
        late = key in self.closed_gates or self.stopping
        record = dict(request_id=self.request_id, step=step, target=layer,
                      predicted_ids=tuple(ids), cpu_ready_ns=time.perf_counter_ns(),
                      owner_ingest_ns=None, deadline_passed=late, actions={},
                      states_at_owner_ingest={}, ranked_prediction_ids=order,
                      schedule_ids=order, prefetch_top_k=6, prefetch_order='score',
                      copy_budget=None, new_prefetch_copies_started=0,
                      budget_basis='disabled', prefetch_resident_bypass=(layer == 1))
        self.events[key] = record
        if layer == 1:
            return
        if late:
            record['actions'] = dict.fromkeys(order, 'late_prediction')
            return
        self.pending.add(Batch(key, record))
        self.condition.notify()


def _inspect(cache, batch):
    # Same starting/busy/transfer semantics as ConcurrentExpertSlotCache.resident.
    # One view of the six slots. No arbiter or submission lock is held here.
    states = {}
    with cache._metadata_lock:
        cache._check_open_locked()
        for key in batch.protected:
            slot = cache._by_key.get(key)
            if key in cache._starting or (slot is not None and id(slot) in cache._busy_slots):
                state = 'inflight'
            elif slot is None:
                state = 'missing'
            elif slot.transfer is not None and not slot.transfer.query():
                state = 'inflight'
            else:
                state = 'ready'
            states[key[1]] = state
    return states


def _expire(self, batch):
    for expert in batch.experts[batch.cursor:]:
        batch.record['actions'][expert] = 'deadline_before_start'
    batch.cursor = len(batch.experts)
    self.pending.retire_completed()


def _process(self):
    inflight = []
    while True:
        with self.condition:
            if self.stopping:
                return
            if not self.pending:
                self.condition.wait()
                continue
            batch = self.pending.head()
            record = batch.record
            if batch.key in self.closed_gates:
                _expire(self, batch)
                continue
        if not batch.inspected:
            observed_ns = time.perf_counter_ns()
            states = _inspect(self.cache, batch)
            with self.condition:
                record['owner_ingest_ns'] = observed_ns
                record['states_at_owner_ingest'] = states
                if batch.key in self.closed_gates:
                    _expire(self, batch)
                    continue
                record['actions'].update((e, 'merged_'+s) for e, s in states.items() if s != 'missing')
                batch.experts = tuple(e for e in batch.experts if states[e] == 'missing')
                batch.inspected = True
                self.pending.retire_completed()
            continue

        # The physical copies share one FIFO H2D stream; a completed prefix
        # can be retired without querying the tail of an unfinished prefix.
        while inflight and inflight[0][0].query():
            del inflight[0]
        self.inflight = inflight[-1][0] if inflight else None
        if len(inflight) == 2:
            token, source = inflight[0]
            self._count(source, COUNTERS[0])
            self._wait_copy_completion(token)
            continue
        expert = batch.experts[batch.cursor]
        key = batch.key[1], expert
        intent = (*batch.key, expert)
        with self.condition:
            if self.stopping:
                return
            if self.pending.head() is not batch:
                continue
            if batch.key in self.closed_gates:
                _expire(self, batch)
                continue
            self._admitted = intent
            record.setdefault('admitted_ns', {})[expert] = time.perf_counter_ns()
            self._count(record, COUNTERS[2])
        # The existing two-copy cache rechecks the current mapping, concurrent
        # reservations, leases, demand priority and deadline before issuing H2D.
        started = self.cache.prefetch(key, protected=batch.protected)
        if started:
            submission = self.cache.last_prefetch_submission
            if submission is None or submission[0] != key:
                raise RuntimeError('Prefetch submission changed identity')
            _, generation, token = submission
        else:
            # Demand may have filled the slot since the batch was inspected.
            # A miss with no reservation still needs its priority-preserving retry.
            state = self.cache.resident(key)
        with self.condition:
            self._admitted = None
            if started:
                record['actions'][expert] = 'started'
                record['new_prefetch_copies_started'] += 1
                record.setdefault('started_generations', {})[expert] = generation
                inflight.append((token, record))
                self.inflight = token
                self.max_prefetch_inflight = max(getattr(self, 'max_prefetch_inflight', 0), len(inflight))
                if generation is not None:
                    self.origins[key, generation] = (*batch.key, 0)
            elif batch.key in self.closed_gates:
                _expire(self, batch)
                continue
            elif state != 'missing':
                record['actions'][expert] = 'merged_'+state
            else:
                self._count(record, COUNTERS[1])
                if not self.stopping:
                    self.condition.wait(self.RETRY_SECONDS)
                continue
            batch.cursor += 1
            self.pending.retire_completed()


def _run(self):
    try:
        _process(self)
    except BaseException as error:
        with self.condition:
            self.error = error
            self.stopping = True
            self.condition.notify_all()


@contextmanager
def installed():
    """Enter inside paper80_optimization.live.installed(), before request setup."""
    from moe_am import cpu_background_runtime as runtime
    previous = schedule.installed

    @contextmanager
    def scoped(*args, **kwargs):
        with previous(*args, **kwargs) as metrics:
            class BatchedArbiter(runtime.BackgroundArbiter):
                # Existing entry checks the score-order contract on the concrete class.
                _intent_priority = schedule._priority
                submit = _submit
                _run = _run

                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    # The base starts its worker with an empty dict. It waits
                    # for the first publication, which can occur only after init.
                    with self.condition:
                        self.pending = Pending()

            with patch.object(runtime, 'BackgroundArbiter', BatchedArbiter):
                yield metrics

    with patch.object(schedule, 'installed', scoped):
        yield
