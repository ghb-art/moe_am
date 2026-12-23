"""Admit ranks seven and eight only when a complete copy fits before demand."""

from statistics import median
from time import perf_counter_ns

from . import single_layer_gain_schedule_factors as factors
from .single_layer_gain_policy import COPY_NS


def backlog_copies(records):
    """Count unfinished FIFO copies using nonblocking completion queries."""
    low, high = 0, len(records)
    if not high or records[high - 1][1].query():
        return 0
    while low < high:
        center = (low + high) // 2
        if records[center][1].query():
            low = center + 1
        else:
            high = center
    return len(records) - low


class TailWindow(factors.NoExtraDrain):
    def __init__(self, calibration):
        super().__init__(calibration)
        self.latest = None
        self.rejections = {}

    def at_native_ids(self, step, layer, now):
        self.latest = step, layer, now

    def process(self, arbiter):
        arbiter.tail_window = self
        super().process(arbiter)

    def foreground_deadline(self, arbiter, step, layer):
        latest = self.latest
        if latest is not None and latest[0] > step:
            return None
        preceding = latest[1] if latest is not None and latest[0] == step else 0
        upcoming = preceding + 1
        if upcoming > layer or (step, upcoming) in arbiter.closed_gates:
            return None

        deadline = None
        if preceding:
            gaps = []
            for past in range(max(0, step - 3), step):
                start = self.native_ready.get((past, preceding))
                end = self.native_ready.get((past, upcoming))
                if start is not None and end is not None and end > start:
                    gaps.append(end - start)
            if gaps:
                deadline = latest[2] + median(gaps)
        if deadline is None:
            row = arbiter.events.get((step, upcoming))
            if row is not None:
                deadline = row.get('gain_deadline_ns',
                                   row['cpu_ready_ns'] + self.calibration.window_ns(upcoming))
        return deadline

    def reason_to_skip(self, cache, row, now):
        deadline = self.foreground_deadline(cache.coordinator, row['step'], row['target'])
        if deadline is None:
            return 'foreground_unknown'
        available = min(deadline, row['gain_deadline_ns']) - now
        if available < COPY_NS:
            return 'foreground_window'
        # Charge one full copy time per unfinished submission, including the
        # one already on the copy engine. Reading events never waits for them.
        if available < COPY_NS * (1 + backlog_copies(cache.transport.records)):
            return 'queue_backlog'
        return None

    run_queue = factors.process(((
        '        tail = demand_tail(arbiter.cache)\n'
        '        if tail is not None:\n'
        "            self.counts['demand_completion_waits'] += 1\n"
        '            arbiter._wait_copy_completion(tail)\n'
        '            continue\n', ''),
        ("            elif state != 'missing':\n", "            elif reason := self.rejections.pop((*target.key, expert), None):\n"
         "                row['actions'][expert] = reason\n"
         "            elif state != 'missing':\n"),
    ))


plain_defer = factors.no_extra_submit.__globals__['defer']


def defer(cache, key):
    if plain_defer(cache, key):
        return True
    arbiter = cache.coordinator
    step, layer, expert = arbiter._admitted
    row = arbiter.events[step, layer]
    if expert in row['ranked_prediction_ids']:
        return False
    model = arbiter.tail_window
    reason = model.reason_to_skip(cache, row, perf_counter_ns())
    if reason is None:
        model.counts['tail_window_admitted'] += 1
        return False
    model.rejections[step, layer, expert] = reason
    model.counts[reason] += 1
    return True


submit_reserved = factors.submission(defer)
