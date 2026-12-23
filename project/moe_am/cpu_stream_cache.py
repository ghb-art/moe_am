"""Opt-in GPU dependency handoff for actual expert demand.

This prototype keeps the existing slots, LRU and transfer source lifetime.
For the reviewed direct pinned transport, actual demand enqueues a dependency
on the model stream instead of waiting for H2D on the Python model thread.
An uncompleted transfer remains attached to its protected slot. The original
real synchronization/finalization is still used by eviction and request drain.
Unknown transports and tokens retain the original blocking behavior.

No CUDA context is created at module import or cache construction.
"""
from .cpu_fast_cache import FastConcurrentExpertSlotCache, FastExpertSlotCache
from .expert_cache_runtime import CacheBusy, ExpertLease, TorchTransferToken, _key
from .local_prefetch_13g_pinned import DirectPinnedTransfer, TimedTransferToken


def _stream_identity(stream):
    return stream.device, stream.cuda_stream


def _current_stream(device):
    import torch
    return torch.cuda.current_stream(device=device)


class _StreamDemandHandoff:
    def __init__(self, *args, consumer_stream=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.consumer_stream = consumer_stream
        self._consumer_identity = None if consumer_stream is None else _stream_identity(consumer_stream)
        self._copy_identity = (_stream_identity(self.transport.stream)
                               if type(self.transport) is DirectPinnedTransfer else None)
        self.stats['demand_gpu_wait_events'] = 0

    def _retain_or_finish_transfer(self, token):
        """Return True only when a real GPU wait was queued and token retained.

        ``finished`` is never fabricated. A true query permits normal immediate
        finalization; otherwise both source retention and timing remain pending.
        Event submission and any fallback host wait happen outside cache locks.
        """
        if (self.consumer_stream is None or type(self.transport) is not DirectPinnedTransfer
                or type(token) is not TimedTransferToken or type(token.inner) is not TorchTransferToken):
            token.synchronize()
            return False
        # Both acquire implementations invoke this after leaving their own
        # metadata critical section. Lock.locked() cannot prove current-thread
        # ownership: a concurrent producer may legitimately hold that lock
        # while the model enqueues its independent stream dependency.
        consumer = self.consumer_stream
        copy = self.transport.stream
        if (_stream_identity(consumer) != self._consumer_identity
                or _stream_identity(copy) != self._copy_identity
                or copy.device != consumer.device or token.end.device != consumer.device
                or _stream_identity(_current_stream(consumer.device)) != self._consumer_identity):
            raise RuntimeError('Model/copy stream or transfer event device changed')
        if token.finished:
            return False
        if token.query():
            token.synchronize()
            return False
        consumer.wait_event(token.end)
        self.stats['demand_gpu_wait_events'] += 1
        return True


class StreamExpertSlotCache(_StreamDemandHandoff, FastExpertSlotCache):
    """Plain demand LRU with stream-ordered expert readiness."""
    def acquire(self, key, *, protected=()):
        self._check()
        key = _key(key)
        protected = frozenset(_key(x) for x in protected)
        slot = None
        pinned = False
        try:
            slot = self._by_key.get(key)
            if slot is None:
                self.stats['demand_misses'] += 1
                slot = self._choose(protected, blocking=True)
                if slot is None:
                    raise CacheBusy('No unpinned slot; release consumers before demand')
                self._start(key, slot)
            else:
                self.stats['demand_hits'] += 1
                if slot.transfer is not None and not slot.transfer.query():
                    self.stats['demand_inflight_hits'] += 1
            # A returned lease protects the destination before Python submits
            # expert math. Releasing it still requires a compute completion fence.
            slot.pins += 1
            pinned = True
            transfer = slot.transfer
            if transfer is not None and not self._retain_or_finish_transfer(transfer):
                slot.transfer = None
                self.stats['transfer_waits'] += 1
            self._touch(slot)
            index = next(i for i, candidate in enumerate(self._slots) if candidate is slot)
            return ExpertLease(key, slot.value, index, slot.generation, self)
        except CacheBusy:
            raise
        except BaseException:
            self.poisoned = True
            if pinned:
                slot.pins -= 1
            raise


class StreamConcurrentExpertSlotCache(_StreamDemandHandoff, FastConcurrentExpertSlotCache):
    """Background-prefetch cache with the identical model-stream handoff.

    Reservation, full actual-batch protection and demand priority are unchanged.
    Only the final actual-demand transfer wait differs from the frozen acquire.
    Victim waits remain real waits; a destination is never overwritten early.
    """
    def acquire(self, key, *, protected=()):
        self._model()
        key = _key(key)
        protected = frozenset(_key(x) for x in protected)
        counted_miss = False
        with self._metadata_lock:
            self._check_open_locked()
            self._demand_waiters += 1
        try:
            while True:
                ticket = wait_ticket = transfer = lease = None
                with self._metadata_lock:
                    self._check_open_locked()
                    slot = self._by_key.get(key)
                    wait_ticket = self._starting.get(key)
                    if wait_ticket is None and slot is not None:
                        wait_ticket = self._busy_slots.get(id(slot))
                    if wait_ticket is None:
                        if slot is None:
                            ticket = self._reserve_locked(key, protected | self._active_demand, False)
                            if ticket is None:
                                raise CacheBusy('No unpinned slot for native demand')
                            self.stats['demand_misses'] += 1
                            counted_miss = True
                        else:
                            if not counted_miss:
                                self.stats['demand_hits'] += 1
                            transfer = slot.transfer
                            if not counted_miss and transfer is not None and not transfer.query():
                                self.stats['demand_inflight_hits'] += 1
                            slot.pins += 1
                            self._touch(slot)
                            index = next(i for i, candidate in enumerate(self._slots) if candidate is slot)
                            lease = ExpertLease(key, slot.value, index, slot.generation, self)
                if wait_ticket is not None:
                    wait_ticket.ready.wait()
                    if wait_ticket.error is not None:
                        raise RuntimeError('Concurrent submission failed') from wait_ticket.error
                    continue
                if ticket is not None:
                    try:
                        self._drain_victim(ticket)
                        self._submit_reserved(ticket)
                    except BaseException as error:
                        with self._metadata_lock:
                            self.poisoned = True
                            if self._starting.get(key) is ticket:
                                self._rollback_locked(ticket, error)
                        raise
                    continue
                try:
                    retained = transfer is not None and self._retain_or_finish_transfer(transfer)
                    with self._metadata_lock:
                        self._check_open_locked()
                        if transfer is not None and not retained and slot.transfer is transfer:
                            slot.transfer = None
                            self.stats['transfer_waits'] += 1
                    return lease
                except BaseException:
                    with self._metadata_lock:
                        self.poisoned = True
                        slot.pins -= 1
                    raise
        finally:
            with self._metadata_lock:
                self._demand_waiters -= 1
