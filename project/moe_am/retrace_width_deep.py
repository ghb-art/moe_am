"""Host-clock accounting for the DeepSeek group-width comparison.

One group starts with an existing residual packet and becomes ready when its
last layer's ranked IDs are available. The worker publishes each layer as it
goes. Exclude each scheduler call from core time, keeping it in the latency
seen by later layers of that same group. Neither metric times history commits.
"""
from contextlib import contextmanager
from inspect import unwrap
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive
from .deepseek_grouped_13g import rebind


def _clocked_consumer(original, edits, **bindings):
    # Reuse the existing post-D2H timestamp on the CPU prediction thread.
    before = '                self.queue_ns += perf_counter_ns() - started'
    after = '''                cpu_start = perf_counter_ns()
                self.queue_ns += cpu_start - started
                if target is not None:
                    self.request.packet_ns = started
                    self.request.segment_ns = cpu_start'''
    return _derive(original, (*edits, (before, after)), **bindings)


def _capture(parent, consume, tails):
    class Request(parent.request_type):
        group_core_ns = group_ready_ns = groups_ready = 0

        def _publish(self, target, order, extra, scores):
            ready = perf_counter_ns()
            self.group_core_ns += ready - self.segment_ns
            super()._publish(target, order, extra, scores)
            if target in tails:
                self.group_ready_ns += ready - self.packet_ns
                self.groups_ready += 1
            else:
                self.segment_ns = perf_counter_ns()

    class Capture(parent):
        request_type = Request
        _consume = consume

        def finish(self, steps=None):
            result = super().finish(steps)
            if steps is not None:
                result.update(groups_ready=self.request.groups_ready,
                              group_core_ns=self.request.group_core_ns,
                              group_ready_ns=self.request.group_ready_ns)
            return result

    return Capture


@contextmanager
def measure(run):
    """Install before span_bench.deep_engine, in one isolated model worker."""
    from . import shifted_phase_runtime as phase

    tails = frozenset(group['targets'][-1] for group in run.cfg['groups'])
    original = phase.readback_handoff

    @contextmanager
    def handoff(base):
        # Input slots are layout-specific. Build only after one.installed().
        with original(base) as parent:
            factory = rebind(unwrap(phase.input_consumer), _derive=_clocked_consumer)
            yield _capture(parent, factory(readback=True), tails)

    with patch.object(phase, 'readback_handoff', handoff):
        yield


def metrics(run, item, stats):
    """Report total CPU predictor wall time and per-group ready latency in ms."""
    received = stats['delivery']
    count = item['decode_steps'] * len(run.cfg['groups'])
    core, ready = received['group_core_ns'], received['group_ready_ns']
    if (received['anchor_queries'] != count or received['groups_ready'] != count
            or not 0 <= core <= ready or (not count and ready)):
        raise ValueError('Incomplete DeepSeek width prediction timings')
    return dict(predictor_core_ms=core / 1e6,
                predictor_ready_ms=ready / count / 1e6 if count else None)
