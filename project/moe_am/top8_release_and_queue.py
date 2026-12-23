"""Batch real-lease releases and estimate the remaining H2D queue."""

from time import perf_counter_ns

from paper80_v2.resident import _derive

from .cpu_background_cache import ConcurrentExpertSlotCache
from .top8_graph_dispatch import GraphDispatch
from .top8_tail_window import COPY_NS, TailWindow


def release_leases(prepared, fences):
    base = prepared.base
    if not isinstance(base, ConcurrentExpertSlotCache):
        raise ValueError('Expected the concurrent cache with prepared expert leases')
    base._model()
    with base._metadata_lock:
        base._check_open_locked()
        for lease, fence in zip(prepared.leases, fences, strict=True):
            base._release(lease, fence)


batched_forward = _derive(GraphDispatch.forward, (
    ('    output = self.workspace.output.clone()',
     '    output = self.workspace.output.clone()\n    fences = []'),
    ('        prepared.release(lease, fence)',
     '        fences.append(fence)\n'
     '    release_leases(prepared, fences)\n'
     '    self.released_batches += 1'),
), release_leases=release_leases)


class CopyQueue:
    """Follow the completed prefix of one request's single FIFO copy stream."""

    def __init__(self):
        self.completed = 0
        self.head_started_by_ns = None

    def estimate(self, records):
        total = len(records)
        if total == self.completed:
            return 0, 0
        tail = records[-1][1]
        if tail.finished or tail.query():
            self.completed = total
            self.head_started_by_ns = None
            return 0, 0

        # The unfinished tail is already known. Only search the new suffix.
        low, high = self.completed, total - 1
        while low < high:
            middle = (low + high) // 2
            token = records[middle][1]
            if token.finished or token.query():
                low = middle + 1
            else:
                high = middle
        if low != self.completed:
            self.completed = low
            self.head_started_by_ns = None

        head = records[low][1]
        age = 0
        if self.head_started_by_ns is not None:
            age = perf_counter_ns() - self.head_started_by_ns
        elif head.start.query():
            # A positive query bounds the actual start from above. A host
            # enqueue timestamp would include time spent waiting in the FIFO.
            self.head_started_by_ns = perf_counter_ns()
        return total - low, min(age, COPY_NS)


class RefinedTailWindow(TailWindow):
    def __init__(self, calibration):
        super().__init__(calibration)
        self.queue = CopyQueue()

    def fits_queue(self, records, available, now):
        self.counts['queue_checks'] += 1
        unfinished, age = self.queue.estimate(records)
        remaining_window = available - (perf_counter_ns() - now)
        full_charge = COPY_NS * (1 + unfinished)
        allowed = remaining_window >= full_charge - age
        if age:
            self.counts['queue_aged_checks'] += 1
            self.counts['queue_aged_ns'] += age
            if allowed and remaining_window < full_charge:
                self.counts['queue_age_admissions'] += 1
        return allowed

    reason_to_skip = _derive(TailWindow.reason_to_skip, ((
        '# Charge one full copy time per unfinished submission, including the\n'
        '    # one already on the copy engine. Reading events never waits for them.\n'
        '    if available < COPY_NS * (1 + backlog_copies(cache.transport.records)):',
        'if not self.fits_queue(cache.transport.records, available, now):',
    ),))
