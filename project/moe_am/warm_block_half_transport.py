"""Keep one BF16 half in flight and abandon an unused, unsubmitted tail."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from threading import get_ident
import time
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import warm_block_chunk_transport as chunk
from .local_prefetch_13g_pinned import DirectPinnedTransfer

EXPERT_BYTES = chunk.EXPERT_BYTES
HALF_BYTES = EXPERT_BYTES // 2


class Half(chunk.Partial):
    # After cancellation, the midpoint becomes the only recorded end event.
    _write = _derive(chunk.Partial.write, (
        ('self.state.event(timing=bool(callback))', 'self.state.event(timing=True)'),
    ), CHUNK_BYTES=HALF_BYTES)

    def write(self, mode, step):
        if not self.offset:
            self.record['half_split'] = True
            return self._write(mode, step)
        self.record['completion_event_count'] = 3
        self.record['memcpy_calls'] = 3
        if self.state.timings is None:
            return self._write(mode, step)
        return self.state.timings.call('second_half_submit', self._write, mode, step)


class HalfState(chunk.ChunkState):
    create = _derive(chunk.ChunkState.create, (
        ('item = Partial(', 'item = Half('),
    ), Half=Half)
    progress = _derive(chunk.ChunkState.progress, (
        ('fence = item.last', 'fence = item.last\n    if self.active is not item or fence is item.end:\n        return'),
        ('fence.synchronize()', "self.timed('first_half_wait', fence.synchronize)"),
        ('self.changed.wait(.0005)', "self.timed('gate_or_demand_pause', self.changed.wait, .0005)"),
    ))

    def __init__(self, ctx, piece_callback, timings=None):
        super().__init__(ctx, piece_callback)
        self.timings = timings

    def timed(self, name, function, *args):
        if self.timings is None:
            return function(*args)
        return self.timings.call(name, function, *args)

    def abandon(self, cache, item):
        # Hold submission and metadata locks in the same order as the cache.
        # The slot is unkeyed before the token can look complete. Retain the
        # recorded midpoint fence so a later lease cannot overwrite live DMA.
        with cache._metadata_lock:
            slot = cache._by_key[item.key]
            if (slot.transfer is not item.token or slot.pins or id(slot) in cache._busy_slots
                    or item.offset != HALF_BYTES or item.last is None):
                raise RuntimeError('Cannot abandon a leased or inconsistent half-expert')
            del cache._by_key[item.key]
            slot.key = None
            slot.touched = 0
            item.record.update(abandoned_bytes=HALF_BYTES, memcpy_calls=1)
            token = item.token
            token.end = token.inner.event = item.last
            self.active = None
            del token.query, token.synchronize
            item.token = None
        return item.key, slot.generation

    def _publish_native(self, keys):
        gate = self.gate
        if gate is None:
            return
        if any(key[0] != gate[1] for key in keys):
            raise RuntimeError('Gate/demand layer mismatch during a half-expert copy')
        self.native = gate
        self.native_batches += 1
        arbiter = self.ctx.sink.arbiter
        cache = arbiter.cache
        item = self.active
        intent = arbiter._admitted
        discarded = None
        # The intent also covers a same-target head between admission and
        # its slot-map commit. Recheck it after the actual submission lock.
        if ((item is not None and item.origin[:2] == gate)
                or (intent is not None and intent[:2] == gate)):
            with cache._submission_lock:
                item = self.active
                if item is not None and item.origin[:2] == gate:
                    if item.key in keys:
                        with self.ctx.torch.cuda.stream(item.transport.stream):
                            item.write('promote', gate[0])
                    else:
                        discarded = self.timed('abandon_slot', self.abandon, cache, item)
        self.gate = None
        self.notify()
        if discarded is not None and cache.eviction_callback is not None:
            cache.eviction_callback(*discarded)

    def open_for_demand(self, keys):
        if self.gate is not None:
            self.timed('native_demand_control', self._publish_native, keys)


installed = _derive(chunk.installed.__wrapped__, (
    ('*, chunked=True):', '*, chunked=True, timings=None):'),
    ('state = ChunkState(ctx, piece_callback)', 'state = HalfState(ctx, piece_callback, timings)'),
), HalfState=HalfState)


def account(records):
    counts = Counter(decode_speculative_bytes=0, decode_demand_bytes=0, decode_prefetch_pieces=0,
                     decode_promoted_experts=0, decode_promoted_bytes=0, decode_paused_experts=0,
                     decode_abandoned_experts=0, decode_abandoned_bytes=0, decode_prefetch_finished=0,
                     decode_memcpy_calls=0, decode_recorded_copy_events=0)
    for record in records:
        if record['phase'] != 'decode':
            continue
        counts['decode_memcpy_calls'] += record.get('memcpy_calls', 2)
        counts['decode_recorded_copy_events'] += record['completion_event_count']
        if record['kind'] == 'demand':
            counts['decode_demand_bytes'] += EXPERT_BYTES
            continue
        spec = record.get('speculative_bytes', EXPERT_BYTES)
        promoted = record.get('promoted_bytes', 0)
        abandoned = record.get('abandoned_bytes', 0)
        pieces = record.get('speculative_pieces', 1)
        if record.get('half_split'):
            if (spec != pieces * HALF_BYTES or pieces not in (1, 2)
                    or promoted not in (0, HALF_BYTES) or abandoned not in (0, HALF_BYTES)
                    or record['memcpy_calls'] != (1 if abandoned else 3)):
                raise ValueError('Half-expert piece or CUDA submission count differs')
        if record['kind'] != 'prefetch' or spec + promoted + abandoned != EXPERT_BYTES:
            raise ValueError('Physical bytes or unsubmitted tail do not reconcile')
        counts['decode_speculative_bytes'] += spec
        counts['decode_demand_bytes'] += promoted
        counts['decode_prefetch_pieces'] += pieces
        counts['decode_promoted_experts'] += bool(promoted)
        counts['decode_promoted_bytes'] += promoted
        counts['decode_abandoned_experts'] += bool(abandoned)
        counts['decode_abandoned_bytes'] += abandoned
        counts['decode_paused_experts'] += bool(record.get('gate_or_demand_paused'))
        counts['decode_prefetch_finished'] += not abandoned
    return dict(counts)


class Timings:
    """Request-local clocks for an independent diagnostic pass."""

    def __init__(self):
        self.stages = defaultdict(lambda: [0, 0, 0])

    def record(self, name, wall, cpu):
        values = self.stages[name, get_ident()]
        values[0] += 1
        values[1] += time.perf_counter_ns() - wall
        values[2] += time.thread_time_ns() - cpu

    def call(self, name, operation, *args):
        wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
        result = operation(*args)
        self.record(name, wall, cpu)
        return result

    def totals(self):
        totals = {}
        for (name, _), values in self.stages.items():
            item = totals.setdefault(name, dict(calls=0, wall_ns=0, thread_cpu_ns=0))
            for key, value in zip(item, values, strict=True):
                item[key] += value
        return totals

    @contextmanager
    def instrument(self):
        from .cpu_background_runtime import BackgroundArbiter

        submit_copy = DirectPinnedTransfer._submit
        wait_copy = BackgroundArbiter._wait_copy_completion

        def submit(transport, slot, key, kind):
            wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
            token = submit_copy(transport, slot, key, kind)
            if token.record['phase'] == 'decode':
                self.record(kind + '_initial_submit', wall, cpu)
            return token

        def wait(token):
            return self.call('terminal_copy_wait', wait_copy, token)

        with patch.object(DirectPinnedTransfer, '_submit', submit), patch.object(
                BackgroundArbiter, '_wait_copy_completion', staticmethod(wait)):
            yield
