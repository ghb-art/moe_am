"""Opt-in input grouping and deferred history keys for the warm 6544 predictor."""

from contextlib import ExitStack, contextmanager
from functools import lru_cache
import time
from unittest.mock import patch

from paper80_v2.resident import _derive


CAPS = (6, 5, 4, 4)
ANCHORS = tuple(range(2, 27, len(CAPS)))
GROUPS = {target: tuple(range(target - 3, target + 1)) for target in ANCHORS[1:]}
GROUP_STARTS = {targets[0]: target for target, targets in GROUPS.items()}
HISTORY_BEFORE = dict(zip(ANCHORS, ((1,), *(targets[:-1] for targets in GROUPS.values())), strict=True))
VECTOR_BYTES = 4096


class PacketReceiver:
    """The actor processes the original logical packets from one queue item."""

    def __init__(self, queue):
        self.queue = queue
        self.group = ()
        self.cursor = 0

    def put_nowait(self, item):
        self.queue.put_nowait(item)

    def get(self):
        if not self.group:
            item = self.queue.get()
            if not isinstance(item, tuple):
                return item
            self.group = item
            self.cursor = 0
        packet = self.group[self.cursor]
        self.cursor += 1
        return packet

    def task_done(self):
        if self.group and self.cursor < len(self.group):
            return
        self.group = ()
        self.queue.task_done()


def submit_group(actor, packets):
    """Charge all original slots and bytes, using one queue write and wakeup."""
    from .common import BusinessBusy
    from .history_live_queue import QueueOverflow

    cost = sum(p.snapshot_bytes + 512 for p in packets)
    count = len(packets)
    with actor.lock:
        if actor.closed:
            raise RuntimeError('Prediction actor is closed')
        if actor.error is not None:
            if isinstance(actor.error, BusinessBusy):
                raise actor.error
            raise RuntimeError('Prediction worker failed') from actor.error
        total = actor.pending_bytes + actor.retained_bytes + cost
        if total > actor.limit or actor.pending_count + count > actor.max_messages:
            actor.error = QueueOverflow('Grouped input exceeds the existing packet limits')
            raise actor.error
        actor.pending_bytes += cost
        actor.pending_count += count
        actor.max_observed_bytes = max(actor.max_observed_bytes, total)
        actor.max_observed_messages = max(actor.max_observed_messages, actor.pending_count)
        actor.q.put_nowait(packets)


def _copy_group(pool, packet, arena, copier):
    from .cpu_incremental_input import _counts

    started = time.perf_counter_ns()
    target = GROUP_STARTS[packet.layer]
    first_slot = packet.slot_index
    packets = pool.packets[first_slot:first_slot + len(CAPS)]
    if (not pool.active or len(packets) != len(CAPS) or packets[0] is not packet
            or packet.ready is None
            or any(p.kind != 'predict' or p.step != packet.step or p.ready is not packet.ready
                   or p.generation != pool.generation or p.z is not None or p.layer != layer
                   for p, layer in zip(packets, GROUPS[target], strict=True))):
        raise RuntimeError('Grouped input escaped its generation or anchor')
    sources = tuple(value for p in packets for value in (p.m, p.a))
    submitted, waited = copier.copy(pool.generation, packet.step, target, sources,
                                    int(packet.ready.cuda_event))
    arena.release_sources(sources)
    for p in packets:
        offset = 3 * (p.layer - 2)
        object.__setattr__(p, 'm', pool.storage[p.step, offset])
        object.__setattr__(p, 'a', pool.storage[p.step, offset + 1])
    counts = _counts(pool)
    counts['d2h_packets'] += 1
    counts['d2h_copy_calls'] += len(sources)
    counts['d2h_logical_vectors'] += len(sources)
    counts['d2h_merged_packets'] += 1
    pool.copy_submit_ns += submitted
    pool.wait_ns += waited
    pool._incremental_d2h_bytes += len(sources) * VECTOR_BYTES
    pool._native_input_prepare_wall_ns += time.perf_counter_ns() - started


@lru_cache(maxsize=1)
def _unstamped_publish():
    from .prefetch_light_producer import publish

    return _derive(publish, ((
        "    if kind!='begin':\n        ready=pool.producer[index];ready.record(model_stream)\n", ''),))


@contextmanager
def grouped_inputs(ctx, native):
    """Record the anchor's producer event once for its group of true inputs."""
    from . import cpu_background_actor as background
    from .cpu_native_d2h import loaded_cudart_path

    pool, arena = ctx.background_pool, ctx.arena
    if pool.active or pool.stream is not ctx.prediction_stream:
        raise RuntimeError('Grouped inputs require the drained dedicated input stream')
    copier = getattr(pool, '_warm_block_handoff_copier', None)
    if copier is None:
        copier = native.Copier(pool.storage, loaded_cudart_path(), int(pool.stream.cuda_stream),
                               int(pool.stream.device.index))
        pool._warm_block_handoff_copier = copier
    Actor, Observer = background.BackgroundActor, background.PublishObserver
    ungrouped_prepare = background.InputSlots.prepare
    publish = _unstamped_publish()

    class GroupedActor(Actor):
        def _run(self):
            # Both producer and this facade write to the original queue.
            self.q = PacketReceiver(self.q)
            return super()._run()

    class GroupedObserver(Observer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.waiting_inputs = []

        def _submit(self, kind, **fields):
            if kind != 'predict' or fields['layer'] == 2:
                if self.waiting_inputs:
                    raise RuntimeError('Input group did not reach its anchor')
                return super()._submit(kind, **fields)
            packet = publish(pool, kind, self.step, model_stream=ctx.model_stream, **fields)
            pending = self.waiting_inputs
            pending.append(packet)
            if packet.layer in GROUPS:
                if tuple(p.layer for p in pending) != GROUPS[packet.layer]:
                    raise RuntimeError('Incomplete input group at its anchor')
                ready = pool.producer[packet.slot_index]
                ready.record(ctx.model_stream)
                for member in pending:
                    object.__setattr__(member, 'ready', ready)
                submit_group(self.actor, tuple(pending))
                pending.clear()

    def prepare(value, packet):
        if value is not pool:
            raise RuntimeError('Foreign grouped input pool')
        if packet.kind != 'predict' or packet.layer == 2:
            return ungrouped_prepare(value, packet)
        if packet.layer in GROUP_STARTS:
            return _copy_group(pool, packet, arena, copier)
        if not pool.active or packet.generation != pool.generation or packet.m.device.type != 'cpu':
            raise RuntimeError('Group member reached CPU before its D2H completed')

    with patch.multiple(background, BackgroundActor=GroupedActor, PublishObserver=GroupedObserver), \
            patch.object(background.InputSlots, 'prepare', prepare):
        yield


@lru_cache(maxsize=1)
def deferred_policy():
    from . import warm_block3_policy as block, warm_block_grid_policy as grid

    history_keys = block.history_keys
    project = _derive(history_keys, (
        ('target != len(request.predicted) + 1', 'target not in request.predicted'),
        ('    request.predicted.add(target)\n', ''),
    ))
    preview = block._after

    def advance(request, target):
        request.guard()
        needed = ('e', 0) if target == 1 else ('m', target - 2)
        if (request.step is None or target != len(request.predicted) + 1
                or needed not in request.current or ('a', target - 1) not in request.current):
            raise ValueError('History-only inputs must advance in physical order')
        request.predicted.add(target)

    def after(request, target, value):
        # Existing sink has already received this anchor's IDs. It receives
        # the same-row deeper forecasts before filling in the deferred keys.
        preview(request, target, value)
        for earlier in HISTORY_BEFORE[target]:
            project(request, earlier)

    with patch.multiple(block, history_keys=advance, _after=after):
        return grid.prepare.__wrapped__(CAPS)


@contextmanager
def attach_grouping(native):
    from . import paper1600_local as local

    factory = local._adapt_first_layer_scope

    @contextmanager
    def scope(ctx):
        with factory()(ctx), grouped_inputs(ctx, native):
            yield

    with patch.object(local, '_adapt_first_layer_scope', lambda: scope):
        yield
