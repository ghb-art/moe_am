"""Pass the real branches of a four-layer group through one bounded queue item."""

from contextlib import contextmanager
from functools import lru_cache
import time
from unittest.mock import patch

from paper80_v2 import resident

from . import warm_block3_policy as block, warm_block_grid_policy as grid
from . import warm_block_handoff as original
from .cpu_incremental_input import _counts


GROUP_INDEX = {target: (anchor, offset)
               for anchor, targets in original.GROUPS.items()
               for offset, target in enumerate(targets)}
BRANCH_BYTES = 2 * original.VECTOR_BYTES
GROUP_COST = 4 * (BRANCH_BYTES + 512)


class Group:
    __slots__ = ('step', 'anchor', 'generation', 'size', 'sources', 'ready', 'enqueue_ns')

    def __init__(self, step, anchor):
        self.step, self.anchor = step, anchor
        self.generation, self.size = 0, 0
        self.sources = [None] * 8
        self.ready = None
        self.enqueue_ns = 0

    def append(self, generation, offset, m, a):
        if self.generation != generation:
            if self.size or offset != 0 or any(x is not None for x in self.sources):
                raise RuntimeError('Previous grouped inputs are still owned by the actor')
            self.generation = generation
        if offset != self.size or not 0 <= offset < 4:
            raise ValueError('Grouped real branches must arrive in source order')
        self.sources[2 * offset:2 * offset + 2] = (m, a)
        self.size += 1


def submit(actor, group):
    from .common import BusinessBusy
    from .history_live_queue import QueueOverflow

    with actor.lock:
        if isinstance(actor.error, BusinessBusy):
            raise actor.error
        if actor.closed or actor.error is not None:
            raise RuntimeError('The grouped prediction actor cannot accept work') from actor.error
        total = actor.pending_bytes + actor.retained_bytes + GROUP_COST
        if total > actor.limit or actor.pending_count + 4 > actor.max_messages:
            actor.error = QueueOverflow('Grouped branches exceed the existing queue limits')
            raise actor.error
        actor.pending_bytes += GROUP_COST
        actor.pending_count += 4
        actor.max_observed_bytes = max(actor.max_observed_bytes, total)
        actor.max_observed_messages = max(actor.max_observed_messages, actor.pending_count)
        actor.q.put_nowait(group)


@contextmanager
def grouped_inputs(ctx, native):
    from . import cpu_background_actor as background
    from .cpu_native_d2h import loaded_cudart_path

    pool = ctx.background_pool
    if pool.active or pool.stream is not ctx.prediction_stream:
        raise RuntimeError('Grouped slots require the drained input stream')
    if not hasattr(pool, '_group_slots'):
        pool._group_slots = {(step, anchor): Group(step, anchor)
                             for step in range(pool.max_steps) for anchor in original.GROUPS}
    if not hasattr(pool, '_warm_block_handoff_copier'):
        pool._warm_block_handoff_copier = native.Copier(
            pool.storage, loaded_cudart_path(), int(pool.stream.cuda_stream), int(pool.stream.device.index))
    parent = background.PublishObserver

    class Observer(parent):
        def _norm(self, source):
            target = source + 1
            if target not in GROUP_INDEX:
                return super()._norm(source)
            anchor, offset = GROUP_INDEX[target]

            def hook(_module, _args, _kwargs):
                if self.phase != 'decode':
                    return
                if target in self._seen_first:
                    raise RuntimeError('Duplicate real branch boundary')
                self._seen_first.add(target)
                now = time.perf_counter_ns()
                self.boundaries[self.step, target] = {'first_trigger_cpu_ns': now}
                m, a, size = self._take(target)
                if size != BRANCH_BYTES:
                    raise ValueError('Wrong real branch size')
                group = pool._group_slots[self.step, anchor]
                group.append(pool.generation, offset, m, a)
                if offset == 3:
                    index = self.step * 27 + anchor - 1
                    group.enqueue_ns = now
                    group.ready = pool.producer[index]
                    group.ready.record(ctx.model_stream)
                    pool.used.update(range(index - 3, index + 1))
                    submit(self.actor, group)

            return hook

    with patch.object(background, 'PublishObserver', Observer):
        yield


@contextmanager
def attach(native):
    from . import paper1600_local as local

    factory = local._adapt_first_layer_scope

    @contextmanager
    def scope(ctx):
        with factory()(ctx), grouped_inputs(ctx, native):
            # The wrapped resident arena delegates the existing borrowed
            # source accounting after a successful D2H fence.
            ctx.background_pool._compact_arena = ctx.arena
            try:
                yield
            finally:
                del ctx.background_pool._compact_arena

    with patch.object(local, '_adapt_first_layer_scope', lambda: scope):
        yield


def copy_group(actor, group):
    start = time.perf_counter_ns()
    pool = actor.pool
    if (not pool.active or group.generation != pool.generation or group.size != 4
            or pool._group_slots[group.step, group.anchor] is not group):
        raise ValueError('Encountered a stale or incomplete group')
    actor.cached_lease.check()
    submitted, waited = pool._warm_block_handoff_copier.copy(
        group.generation, group.step, group.anchor, group.sources, int(group.ready.cuda_event))
    pool._compact_arena.release_sources(group.sources)
    group.sources[:] = [None] * 8
    group.size, group.ready = 0, None
    actor.cached_lease.check()
    counts = _counts(pool)
    counts['d2h_packets'] += 1
    counts['d2h_copy_calls'] += 8
    counts['d2h_logical_vectors'] += 8
    counts['d2h_merged_packets'] += 1
    pool.copy_submit_ns += submitted
    pool.wait_ns += waited
    pool._incremental_d2h_bytes += 4 * BRANCH_BYTES
    pool._native_input_prepare_wall_ns += time.perf_counter_ns() - start


project = resident._derive(block.history_keys, (
    ('target != len(request.predicted) + 1', 'target not in request.predicted'),
    ('    request.predicted.add(target)\n', ''),
))


def advance_history(request, target):
    request.guard()
    needed = ('e', 0) if target == 1 else ('m', target - 2)
    if (request.step is None or target != len(request.predicted) + 1
            or needed not in request.current or ('a', target - 1) not in request.current):
        raise ValueError('History-only inputs are out of sequence')
    request.predicted.add(target)


def consume_target(actor, step, target, m, a, z, enqueue, started):
    if step != actor._active_step or target != actor._next_target:
        raise ValueError('Grouped consumption crossed a real Token or target boundary')
    predictor = actor.predictor
    request = predictor.inner
    predictor.reveal('ffn', target - 2, m)
    predictor.reveal('a', target - 1, a)
    session = request.state._block3_session
    if target not in original.ANCHORS:
        advance_history(request, target)
    else:
        if session.pressure is not None and not session.pressure.enabled(step, target):
            session.skipped.add((step, target))
            request.predicted.add(target)
            project(request, target)
        else:
            value = predictor.first(target, z)
            ready = time.perf_counter_ns()
            actor.results.append(dict(step=step, layer=target, stage='first', enqueued_ns=enqueue,
                worker_started_ns=started, cpu_result_ready_ns=ready, queue_wait_ns=started-enqueue,
                ids=value['ids'], candidate=value.get('candidate'), fallback_reason=value.get('fallback_reason'),
                candidate_source=value.get('source'), candidate_publish_seq=value.get('publish_seq'),
                legal_publish_cutoff=value.get('legal_publish_cutoff'), score=value.get('score')))
            session.after(request, target, value)
        for earlier in original.HISTORY_BEFORE[target]:
            project(request, earlier)
    actor._next_target += 1


def consume_group(actor, group, started):
    copy_group(actor, group)
    for target in original.GROUPS[group.anchor]:
        offset = 3 * (target - 2)
        m, a, out = actor.pool.storage[group.step, offset:offset+3].unbind(0)
        z = actor.residual.accept(target, m, a, out=out)
        consume_target(actor, group.step, target, m, a, z, group.enqueue_ns, started)


def consume_packet(actor, packet, started):
    actor.prepare(packet)
    if packet.kind == 'begin':
        if actor._active_step is not None:
            raise ValueError('Previous real Token is incomplete')
        actor.predictor.begin_token(packet.step)
        actor._active_step, actor._next_target = packet.step, 1
    elif packet.kind == 'first1':
        if (packet.step, actor._next_target) != (actor._active_step, 1):
            raise ValueError('Resident-layer history does not follow Token start')
        actor.predictor.reveal('e', 0, packet.m)
        actor.predictor.reveal('a', 0, packet.a)
        # The retained 6544 only projects this key after its first anchor.
        advance_history(actor.predictor.inner, 1)
        actor._next_target = 2
    elif packet.kind == 'predict':
        consume_target(actor, packet.step, packet.layer, packet.m, packet.a, packet.z,
                       packet.enqueue_ns, started)
        return
    elif packet.kind == 'finish':
        if (packet.step, actor._next_target) != (actor._active_step, 27):
            raise ValueError('Real Token cannot commit partial history')
        actor.predictor.reveal('ffn', 25, packet.m)
        actor.predictor.reveal('a', 26, packet.a)
        actor.predictor.finish_token()
        actor._active_step = actor._next_target = None
    else:
        raise ValueError('Unknown grouped actor message')
    if packet.kind in ('begin', 'finish'):
        actor.maintenance.append(dict(step=packet.step, kind=packet.kind, branch=None, layer=packet.layer,
            worker_started_ns=started, completed_ns=time.perf_counter_ns(), queue_wait_ns=started-packet.enqueue_ns))


def run_packets(actor):
    import torch

    with torch.inference_mode():
        while True:
            item = actor.q.get()
            if item is None:
                if actor.error is None and actor._active_step is not None:
                    actor.error = RuntimeError('Incomplete real Token at actor close')
                actor.q.task_done()
                return
            grouped = isinstance(item, Group)
            charged = GROUP_COST if grouped else item.snapshot_bytes + 512
            retained = 0
            try:
                if actor.error is None:
                    started = time.perf_counter_ns()
                    if grouped:
                        consume_group(actor, item, started)
                        retained = 4 * BRANCH_BYTES
                    else:
                        consume_packet(actor, item, started)
                        retained = item.branch_bytes
            except BaseException as error:
                with actor.lock:
                    if actor.error is None:
                        actor.error = error
            finally:
                with actor.lock:
                    actor.retained_bytes += retained
                    actor.pending_bytes -= charged
                    actor.pending_count -= 4 if grouped else 1
                    actor.max_observed_bytes = max(actor.max_observed_bytes, actor.pending_bytes + actor.retained_bytes)
                actor.q.task_done()


def actor_scope():
    with patch.object(resident, '_packet_loop', return_value=run_packets):
        return resident._first_scope()


def anchor(step, target):
    return step, 2 + ((target - 2) // 4) * 4


def verify(self, steps):
    expected = ((s, target, h) for s in range(steps) for target in range(2, 27)
                if (h := horizon(target)) > 1 and anchor(s, target) not in self.skipped)
    if self._pending is not None or any(
            (e['step'], e['target'], e['horizon']) != key for e, key in zip(self.events, expected, strict=True)):
        raise ValueError('Incorrect grouped forecast coverage')


def horizon(target):
    return (target - 2) % 4 + 1


def delivered(ctx, rows, steps):
    session = ctx.cpu_history.state._block3_session
    session.verify(steps)
    expected = [(step, target) for step in range(steps) for target in original.ANCHORS
                if (step, target) not in session.skipped]
    if [(row['step'], row['layer']) for row in rows] != expected:
        raise ValueError('Actual searches differ from selected groups')
    count = len(expected) + sum(bool(e['ranked_ids']) for e in session.events)
    if ctx.sink.count != count:
        raise ValueError('Native prediction delivery count differs')
    return count


@lru_cache(maxsize=1)
def prepare_policy():
    with patch.multiple(block, _actor_scope=lru_cache(maxsize=1)(actor_scope), _delivered=delivered), \
            patch.object(block.BlockPreviews, 'verify', verify):
        return grid.prepare.__wrapped__(original.CAPS)
