"""Measure when complete-token history work delays the next group's CPU prediction."""

from contextlib import contextmanager
from time import perf_counter_ns
from types import FunctionType
from unittest.mock import patch

from paper80_v2.resident import _derive

from .gap80_probe import EventClock, _offset
from .history_live_clock import GPUClockProbe, take_cuda_anchor
from .residual_anchor_capture import make_capture


def exposed(start, end, ready_low, ready_high):
    """Time spent in this stage after the next query could have been consumed."""
    return (max(0, end - max(start, ready_high)), max(0, end - max(start, ready_low)))


def capture_type(normal, plan):
    slots = {target: i for i, target in enumerate(plan.anchors)}
    commit_slot = len(slots)
    stride = commit_slot + 1
    original = make_capture(True)
    init = normal.__init__

    class TimedRequest(init.__globals__['LocalRequest']):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.delta_timestamps = [(0, 0)] * 64

        def _commit_delta(self, slot, phases):
            entered = perf_counter_ns()
            super()._commit_delta(slot, phases)
            self.delta_timestamps[self.commits] = entered, perf_counter_ns()

    init_timed = FunctionType(init.__code__, dict(init.__globals__, LocalRequest=TimedRequest))

    class ProbeCapture(normal):
        def __init__(self, *args, **kwargs):
            init_timed(self, *args, **kwargs)
            # Columns are before/after publication, dequeue, CPU buffer ready and consume end.
            self.timestamps = [[0] * 5 for _ in self.pool.events]

        _enqueue = _derive(original._enqueue, (
            ('    self.messages.put_nowait((step, target, producer, ready, started, source))',
             '    stamps = self.timestamps[self.sequence]\n'
             '    stamps[0] = perf_counter_ns()\n'
             '    self.messages.put_nowait((step, target, producer, ready, started, source))\n'
             '    stamps[1] = perf_counter_ns()'),
        ))

        _consume = _derive(original._consume, (
            ('                step, target, producer, ready, started, source = message',
             '                step, target, producer, ready, started, source = message\n'
             '                stamps = self.timestamps[step * stride + slots.get(target, commit_slot)]\n'
             '                stamps[2] = perf_counter_ns()'),
            ('                self.queue_ns += perf_counter_ns() - started',
             '                stamps[3] = perf_counter_ns()\n'
             '                self.queue_ns += stamps[3] - started'),
            ('                self.request.consume(step, target, result)',
             '                self.request.consume(step, target, result)\n'
             '                stamps[4] = perf_counter_ns()'),
            ('ANCHORS.index(target)', 'slots[target]'),
        ), slots=slots, commit_slot=commit_slot, stride=stride)

    return ProbeCapture


def diagnostic_events(torch, pool, stride):
    """Time only the first group and the whole-token history message, in their original slots."""
    events = list(pool.events)
    for i in range(len(events)):
        if i % stride in (0, stride - 1):
            pair = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for event in pair:
                event.record(pool.stream)
            events[i] = pair
    pool.stream.synchronize()
    return events


@contextmanager
def observe(ctx, pool, events):
    torch, device = ctx.torch, ctx.model_stream.device
    stream = torch.cuda.Stream(device=device)
    first = take_cuda_anchor(torch, stream)
    sampler = GPUClockProbe(torch, device, interval_seconds=0.2)
    anchors = []
    sampler.start()
    try:
        with patch.object(pool, 'events', events):
            yield anchors, sampler
    finally:
        samples = sampler.close()
        anchors.extend([first, *samples, take_cuda_anchor(torch, stream)])


def resolve(actor, events, samples, sampler, result, plan):
    """Read drained CUDA events and bound query availability on the host clock."""
    first = samples[0]['event']
    anchors = [dict(gpu_ns=_offset(first, x['event']), lo_ns=x['low_ns'], hi_ns=x['high_ns']) for x in samples]
    clock = EventClock(anchors, sampler.error)
    stride = len(plan.anchors) + 1
    steps = result['decode_steps']
    first_target = plan.anchors[0]
    by_step = {e['step']: e for e in result['gate_events'] if e['target'] == first_target}
    if list(by_step) != list(range(steps)) or actor.published != steps * stride:
        raise ValueError('Incomplete chronological anchor and history observations')
    for before, after, dequeued, cpu_ready, ended in actor.timestamps[:steps * stride]:
        if not (0 < before <= after and before <= dequeued <= cpu_ready <= ended):
            raise ValueError('Invalid worker timestamp order')

    history, transitions = [], []
    for step in range(steps):
        index = step * stride + stride - 1
        before, after, dequeued, cpu_ready, done = actor.timestamps[index]
        projected_at, projected_end = actor.request.delta_timestamps[step]
        if projected_at and not cpu_ready <= projected_at <= projected_end <= done:
            raise ValueError('The history projection exited its enclosing CPU stage')
        history.append(dict(step=step, publish_low_ns=before, publish_high_ns=after,
            dequeue_ns=dequeued, d2h_ready_cpu_ns=cpu_ready, consume_end_ns=done,
            d2h_gpu_end_offset_ns=_offset(first, events[index][1]),
            delta_start_ns=projected_at or None, delta_end_ns=projected_end or None))
        if step == steps - 1:
            continue
        next_index = (step + 1) * stride
        pub_low, pub_high, next_dequeue, next_ready, _ = actor.timestamps[next_index]
        gate = by_step[step + 1]
        if not done <= next_dequeue <= next_ready <= gate['cpu_ready_ns']:
            raise ValueError('The next prediction did not follow the complete-token history message')
        gpu_ns = _offset(first, events[next_index][0])
        lo, hi = clock.bounds(gpu_ns)
        row = dict(previous_step=step, next_step=step + 1,
            source_residual_offset_ns=gpu_ns, source_ready_low_ns=None, source_ready_high_ns=None,
            next_publish_low_ns=pub_low, next_publish_high_ns=pub_high,
            next_dequeue_ns=next_dequeue, next_d2h_ready_cpu_ns=next_ready,
            prediction_id_ready_cpu_ns=gate['cpu_ready_ns'], target_gate_pre_cpu_ns=gate['native_gate_cpu_ns'],
            gate_lead_ns=gate['native_gate_cpu_ns'] - gate['cpu_ready_ns'],
            host_published_before_commit_done_ns=max(0, done - pub_high),
            classification='unmeasured', history_low_ns=None, history_high_ns=None,
            d2h_low_ns=None, d2h_high_ns=None, cpu_low_ns=None, cpu_high_ns=None,
            delta_low_ns=None, delta_high_ns=None)
        if lo is not None:
            lo, hi = max(lo, pub_low), min(max(hi, pub_high), next_ready)
            if lo <= hi:
                whole = exposed(dequeued, done, lo, hi)
                d2h = exposed(dequeued, cpu_ready, lo, hi)
                cpu = exposed(cpu_ready, done, lo, hi)
                delta = exposed(projected_at, projected_end, lo, hi) if projected_at else (0, 0)
                row.update(source_ready_low_ns=lo, source_ready_high_ns=hi,
                    classification='blocked' if whole[0] else 'clear' if not whole[1] else 'uncertain',
                    history_low_ns=whole[0], history_high_ns=whole[1], d2h_low_ns=d2h[0], d2h_high_ns=d2h[1],
                    cpu_low_ns=cpu[0], cpu_high_ns=cpu[1], delta_low_ns=delta[0], delta_high_ns=delta[1])
        transitions.append(row)
    return dict(clock=clock.receipt(), history=history, transitions=transitions)
