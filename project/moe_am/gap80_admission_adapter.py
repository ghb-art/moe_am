"""Run the final speculative admission and H2D submission in one native call.

The issuing Python actor borrows a reservation from the existing request cache.
Demand, slot recycling, the Gate cutoff and the prediction queue keep their
original owners. The existing submission lock serializes both kinds of transfer.
"""
from contextlib import contextmanager, ExitStack
from time import perf_counter_ns
from unittest.mock import patch

from . import prefetch_two_copy as pipeline
from .cpu_background_cache import ConcurrentExpertSlotCache
from .expert_cache_runtime import TorchTransferToken
from .local_prefetch_13g_pinned import TimedTransferToken

_REASONS = ('submitted', 'demand_priority', 'gate_closed', 'reservation_conflict',
            'previous_copy_incomplete')


def prepare(ctx):
    """Load the prebuilt extension for this worker's physical expert copy stream."""
    from .gap80_native_admission import load
    from torch.cuda import Event
    engine = ctx.expert_slot_engine
    if engine.active_request is not None or engine.closed or engine.poisoned:
        raise RuntimeError('Prepare the native submitter on an idle healthy engine')
    if hasattr(ctx, '_gap80_native_submitter'):
        raise RuntimeError('Native submitter already prepared')
    stream = engine._transport_factory.stream
    if stream.device.type != 'cuda' or stream.device.index != 0:
        raise RuntimeError('Expected the existing expert H2D stream on visible CUDA0')
    submitter = load().Submitter(int(stream.cuda_stream), int(stream.device.index))
    ctx._gap80_native_submitter = (submitter, stream, Event)


def _snapshot(cache, ticket):
    """Take the last admission observation with the actual cache metadata lock."""
    cache._check_open_locked()
    key, slot = ticket.key, ticket.slot
    reserved = (cache._starting.get(key) is ticket and cache._busy_slots.get(id(slot)) is ticket
                and slot.pins == 1 and key not in cache._by_key)
    # The local none arm uses SubmittedBatchAdmission. Already queued demand
    # copies need not complete. Invoke the installed policy directly here.
    return (cache._demand_waiters, cache._batch_ready_locked(), pipeline.deadline_passed(cache, key),
            reserved)


def _commit(cache, ticket, token):
    """Publish one shared mapping and update the existing retirement protocol."""
    slot, key = ticket.slot, ticket.key
    previous = None
    if cache._starting.get(key) is not ticket or cache._busy_slots.get(id(slot)) is not ticket:
        raise RuntimeError('Native copy lost its reservation')
    if slot.key is not None:
        previous = (slot.key, slot.generation)
        if cache._by_key.get(slot.key) is not slot:
            raise RuntimeError('Native copy victim mapping changed')
        del cache._by_key[slot.key]
        cache.stats['evictions'] += 1
    slot.key = key
    slot.generation += 1
    slot.transfer = token
    cache._by_key[key] = slot
    cache._touch(slot)
    cache._speculative_token = token
    cache.last_prefetch_submission = (key, slot.generation, token)
    ticket._two_copy_token = token
    cache.stats['prefetch_started'] += 1
    cache._rollback_locked(ticket)
    return previous


def _submit(cache, ticket, resources, metrics):
    if not cache._submission_lock.acquire(blocking=False):
        with cache._metadata_lock:
            cache._rollback_locked(ticket)
        metrics['submission_lock_busy'] += 1
        return False

    transport = cache.transport
    submitter, stream, event_factory = resources
    previous = None
    call_started = False
    try:
        if transport.closed or transport.stream is not stream:
            raise RuntimeError('Native attempt changed the open request H2D stream')
        key = ticket.key
        sources, targets = tuple(transport.lookup(key)), tuple(ticket.slot.value)
        start, end = event_factory(enable_timing=True), event_factory(enable_timing=True)
        credit = transport.prefetch_token
        if credit is not None and not isinstance(credit, TimedTransferToken):
            raise RuntimeError('Unrecognized previous speculative completion')
        extra = transport.metadata()
        record = dict(layer=key[0], expert=key[1], kind='prefetch', gpu_stream_ms=None,
                      completion_event_count=2, submit_ns=0)
        if not isinstance(extra, dict) or record.keys() & extra.keys():
            raise RuntimeError('Invalid transport metadata')
        record.update(extra)
        with cache._metadata_lock:
            flags = _snapshot(cache, ticket)
        # Scope intentionally mirrors the old submit_reserved final check:
        # demand published later cannot preempt a transfer admitted here.
        # A lease/reservation keeps this destination exclusive during the call.
        record['submit_ns'] = perf_counter_ns()
        transport._failed_resources = (sources, targets)
        call_started = True
        outcome = submitter.attempt(*flags, None if credit is None else credit.end,
                                    sources, targets, start, end)
        metrics['native_attempts'] += 1
        if not 0 <= outcome < len(_REASONS):
            raise RuntimeError('Unknown native admission response')
        if outcome == 3:
            raise RuntimeError('Native attempt on an invalid cache reservation')
        if outcome:
            call_started = False
            transport._failed_resources = None
            metrics['rejections'][_REASONS[outcome]] += 1
            with cache._metadata_lock:
                cache._rollback_locked(ticket)
            return False

        inner = TorchTransferToken(end, (sources, targets))
        token = TimedTransferToken(inner, start, end, record)
        transport.records.append((record, token))
        transport.prefetch_token = token
        # The old try_start keeps its own bound of one completion handle.
        tokens = getattr(transport, '_two_copy_tokens', None)
        if tokens is None:
            transport._two_copy_tokens = [token]
        else:
            tokens[:] = [token]
        with cache._metadata_lock:
            previous = _commit(cache, ticket, token)
        transport._failed_resources = None
        metrics['native_submitted'] += 1
    except BaseException as exc:
        if call_started:
            try:
                stream.synchronize()
            except BaseException as drain_error:
                exc.add_note('Failed to drain the expert H2D stream: ' + repr(drain_error))
            else:
                transport._failed_resources = None
        with cache._metadata_lock:
            cache.poisoned = True
            if call_started:
                cache._untracked_transfer = True
            if cache._starting.get(ticket.key) is ticket:
                cache._rollback_locked(ticket, exc)
        raise
    finally:
        cache._submission_lock.release()

    if previous is not None and cache.eviction_callback is not None:
        cache.eviction_callback(*previous)
    return True


@contextmanager
def installed(ctx, *, audit=False):
    """Install within the selected single-inflight scheduler, around one request."""
    if pipeline.CAPACITY != 1:
        raise RuntimeError('FineMoE-style admission requires one speculative credit')
    if (ConcurrentExpertSlotCache.prefetch is not pipeline.prefetch or
            ConcurrentExpertSlotCache._submit_reserved is not pipeline.submit_reserved):
        raise RuntimeError('The existing one-inflight transfer protocol must already be installed')
    resources = ctx._gap80_native_submitter
    metrics = dict(cache_prefetch_calls=0, submission_lock_busy=0, native_attempts=0,
                   native_submitted=0, rejections=dict.fromkeys(_REASONS[1:], 0))
    old_submit = pipeline.submit_reserved
    old_prefetch = pipeline.prefetch

    def prefetch(cache, key, *, protected=()):
        metrics['cache_prefetch_calls'] += 1
        return old_prefetch(cache, key, protected=protected)

    def submit(cache, ticket):
        if not ticket.speculative:
            return old_submit(cache, ticket)
        return _submit(cache, ticket, resources, metrics)

    with ExitStack() as stack:
        stack.enter_context(patch.object(ConcurrentExpertSlotCache, '_submit_reserved', submit))
        stack.enter_context(patch.object(ConcurrentExpertSlotCache, 'prefetch', prefetch))
        yield metrics
    if metrics['native_attempts'] != metrics['native_submitted'] + sum(metrics['rejections'].values()):
        raise RuntimeError('Native attempts and physical copy counts disagree')
