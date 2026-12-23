"""Time exposed expert-copy waits on the model stream during diagnostic runs."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

from paper80_v2.resident import _derive

from .cpu_stream_cache import _StreamDemandHandoff
from .gap80_probe import EVENT_RESOLUTION_NS, _offset
from .shared_during_copy import PreparedLeases
from .shifted_rank6_cost import rebind


recorded_handoff = _derive(_StreamDemandHandoff._retain_or_finish_transfer, ((
    '    consumer.wait_event(token.end)',
    '    mark_wait(consumer, token)\n    consumer.wait_event(token.end)',
),))


class WeightWaits:
    def __init__(self, torch, stream, guard):
        self.stream = stream
        self.origin = torch.cuda.Event(enable_timing=True)
        self.events = []
        # Create every event outside request timing. Graph dispatch receives
        # these same CUDA handles and records them only for real dependencies.
        for index in range(64 * 26 * 6):
            if index % 1024 == 0:
                guard()
            event = torch.cuda.Event(enable_timing=True)
            event.record(stream)
            self.events.append(event)
        stream.synchronize()
        self.active_layer = None

    def begin(self):
        self.cursor = 0
        self.dependencies = []
        self.origin.record(self.stream)

    def reserve(self):
        marker = self.events[self.cursor]
        self.cursor += 1
        return marker

    def note(self, layer, token, marker):
        self.dependencies.append((layer, token, marker))

    def mark_wait(self, stream, token):
        if self.active_layer is not None:
            if stream != self.stream:
                raise ValueError('The weight wait moved to a different stream')
            marker = self.reserve()
            marker.record(stream)
            self.note(self.active_layer, token, marker)

    @contextmanager
    def eager(self):
        original_acquire = PreparedLeases.acquire

        def acquire(leases, key):
            self.active_layer = key[0]
            try:
                return original_acquire(leases, key)
            finally:
                self.active_layer = None

        with (patch.object(PreparedLeases, 'acquire', acquire),
              patch.object(_StreamDemandHandoff, '_retain_or_finish_transfer',
                           rebind(recorded_handoff, mark_wait=self.mark_wait))):
            yield

    def resolve(self, expected):
        if len(self.dependencies) != expected:
            raise ValueError('The wait probe did not see exactly the real model dependencies')
        durations, counts = Counter(), Counter()
        last_end = 0
        for layer, token, marker in self.dependencies:
            kind = token.record['kind']
            if kind not in ('demand', 'prefetch') or not 1 <= layer <= 26:
                raise ValueError('Unexpected weight dependency kind or layer')
            counts[kind] += 1
            begin = _offset(self.origin, marker)
            end = _offset(self.origin, token.end)
            if end - begin <= EVENT_RESOLUTION_NS:
                continue
            if begin < last_end - EVENT_RESOLUTION_NS:
                raise ValueError('The single model stream has overlapping wait intervals')
            durations[kind] += end - max(last_end, begin)
            last_end = end
        return dict(demand_ns=durations['demand'], prefetch_ns=durations['prefetch'],
                    demand_dependencies=counts['demand'], prefetch_dependencies=counts['prefetch'])
