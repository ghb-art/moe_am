"""Release group scoring after the source layer's native CPU IDs are available."""

from contextlib import contextmanager
from threading import Condition
from unittest.mock import patch

from . import deepseek_shifted_groups as shifted
from .warm_block_native_ids import NativeIds


SOURCE_LAYERS = frozenset(source for source, _ in shifted.GROUPS if source)


class ReadbackOrder:
    def __init__(self):
        self.changed = Condition()
        self.latest = (-1, 0)
        self.released = 0
        self.scored = 0

    def ready(self, step, layer):
        with self.changed:
            point = step, layer
            if point <= self.latest:
                raise ValueError('Native ID readbacks are out of order')
            self.latest = point
            self.released += 1
            self.changed.notify()

    def wait(self, step, layer):
        with self.changed:
            self.changed.wait_for(lambda: self.latest >= (step, layer))
        self.scored += 1

    def drain(self):
        # An interrupted model can leave a published residual without its readback.
        with self.changed:
            self.latest = (64, 0)
            self.changed.notify()


@contextmanager
def installed(pool):
    """Keep residual D2H in the existing worker and order only its CPU scoring."""
    if not hasattr(pool, 'shifted_capture'):
        _, original = shifted.current.base.accepted.previous.existing.mixed_capture(shifted.PLAN)
        pool.shifted_capture = shifted.capture_type(original)
    base = pool.shifted_capture
    order = ReadbackOrder()

    class OrderedRequest(base.request_type):
        def consume(self, step, anchor, buffer, audit=None):
            if anchor is not None:
                source = self.plan.source(anchor)
                if source:
                    order.wait(step, source)
            return super().consume(step, anchor, buffer, audit)

    class OrderedCapture(base):
        request_type = OrderedRequest

        def finish(self, steps=None):
            complete = steps is not None and order.released == steps * len(SOURCE_LAYERS)
            if not complete:
                order.drain()
            result = super().finish(steps)
            if steps is not None and (not complete or order.scored != order.released):
                raise ValueError('Native readback and CPU score counts differ')
            return result

    original_observe = NativeIds.observe

    def observe(reader, layer, tensor, cpu_ids):
        original_observe(reader, layer, tensor, cpu_ids)
        if layer in SOURCE_LAYERS and reader.observer.phase == 'decode':
            # NativeIds has already validated and appended the ordered CPU list.
            step = (len(reader.rows) - 1) // 26
            order.ready(step, layer)

    with (patch.object(pool, 'shifted_capture', OrderedCapture, create=True),
          patch.object(NativeIds, 'observe', observe)):
        yield order
