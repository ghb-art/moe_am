"""Opt-in cache hot-path improvements over the frozen background campaign.

No tensor, expert slot, history, copy stream or transfer capacity is added.
Only private CPU metadata and already-created completion events are reused.
The ordinary concurrent cache remains unchanged as the comparison reference.

There are two independent optimisations:

* readiness is tested only for a victim that can improve the current LRU
  choice, rather than querying every event of all 256 possible victims;
* completed compute fences are discarded, and explicitly ordered fences from
  one compute stream can subsume earlier events from that same stream.

Unknown or different-stream fences are never subsumed. Transfer tokens retain
their original lifetime and finalisation path, including transfer profiling.
"""
from __future__ import annotations

import threading

from .cpu_background_cache import ConcurrentExpertSlotCache, _Reservation
from .expert_cache_runtime import ExpertLease, ExpertSlotCache


class _OrderedComputeFence:
    """A completion event with provenance from one stream-checked recorder.

    The private constructor is deliberately used only by the recorder below
    (and CPU contract fixtures). A bare CUDA Event has no sufficient stream
    provenance and receives the conservative generic-fence treatment.
    """
    __slots__ = ('event', 'domain', 'sequence')

    def __init__(self, event, domain, sequence):
        self.event, self.domain, self.sequence = event, domain, sequence

    def query(self):
        return self.event.query()

    def synchronize(self):
        return self.event.synchronize()


class OrderedComputeFenceFactory:
    """Record every expert's final read on one explicitly verified CUDA stream.

    Same-stream FIFO means a later recorded event proves completion of earlier
    expert reads on that stream. Verification happens for every recording;
    silently changing compute streams is forbidden. The copy stream never uses
    this factory. Allocation is one event per expert use, as in the reference.
    """
    def __init__(self, device):
        import torch
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('Ordered compute provenance requires a CUDA stream')
        stream = torch.cuda.current_stream(device=self.device)
        self.device = stream.device
        self.stream_identity = (stream.device, stream.cuda_stream)
        self.owner = threading.get_ident()
        self.sequence = 0

    def __call__(self, device):
        import torch
        if threading.get_ident() != self.owner or torch.device(device) != self.device:
            raise RuntimeError('Compute fence recorder changed owner or device')
        stream = torch.cuda.current_stream(device=self.device)
        if (stream.device, stream.cuda_stream) != self.stream_identity:
            raise RuntimeError('Compute fence recorder changed CUDA stream')
        event = torch.cuda.Event(enable_timing=False)
        event.record(stream)
        self.sequence += 1
        return _OrderedComputeFence(event, self, self.sequence)


class _FastFencePolicy:
    """Shared private compute-completion handling for both comparison arms.

    Every metadata operation is still protected by the inherited short lock.
    No host wait or transfer finalisation is moved under that lock. A compute
    fence's ``query() == True`` is the explicit completion proof; dropping that
    completed private reference requires no blocking synchronization. Transfer
    tokens are different: their finalisation can publish timing records, so
    those remain in place for the inherited drain/acquire/close operations.
    """

    @staticmethod
    def _prune_fences(slot, newest=None):
        fences = slot.fences
        write = 0
        for fence in fences:
            if (newest is not None and isinstance(fence, _OrderedComputeFence)
                    and fence.domain is newest.domain and fence is not newest):
                # The recorder's monotonically increasing sequence and stream
                # check establish ordering. Never infer ordering by event age.
                if fence.sequence >= newest.sequence:
                    raise RuntimeError('Nonmonotonic ordered compute fence')
                continue
            if fence is not newest and fence.query():
                continue
            fences[write] = fence
            write += 1
        del fences[write:]

    @staticmethod
    def _ready_slot(slot):
        if slot.transfer is not None and not slot.transfer.query():
            return False
        FastConcurrentExpertSlotCache._prune_fences(slot)
        return not slot.fences

    def _release(self, lease, completion):
        # Validate stream sequencing before modifying the lease state. Generic
        # completion events may come from independent streams and remain valid.
        if (isinstance(completion, _OrderedComputeFence)
                and isinstance(lease, ExpertLease) and lease._owner is self and not lease._released
                and isinstance(lease._index, int)
                and 0 <= lease._index < len(self._slots)):
            for old in self._slots[lease._index].fences:
                if (isinstance(old, _OrderedComputeFence)
                        and old.domain is completion.domain
                        and old.sequence >= completion.sequence):
                    self.poisoned = True
                    raise RuntimeError('Nonmonotonic ordered compute fence')
        super()._release(lease, completion)
        try:
            self._prune_fences(self._slots[lease._index],
                               completion if isinstance(completion, _OrderedComputeFence) else None)
        except BaseException:
            # The lease has already been released, but a failed CUDA event
            # query does not prove its reader is finished. Keep the remaining
            # fences for abort and forbid any further cache use.
            self.poisoned = True
            raise

    def _best_victims(self, protected, busy):
        best_ready = best_fallback = None
        best_rank = None
        for slot in self._slots:
            if slot.pins or id(slot) in busy or slot.key in protected:
                continue
            if best_fallback is None or slot.touched < best_fallback.touched:
                best_fallback = slot
            rank = (slot.key is not None, slot.touched)
            if best_rank is not None and rank >= best_rank:
                continue
            if self._ready_slot(slot):
                best_ready, best_rank = slot, rank
                if slot.key is None and slot.touched == 0:
                    break
        return best_ready, best_fallback


class FastExpertSlotCache(_FastFencePolicy, ExpertSlotCache):
    """Single-owner plain LRU with the same lazy readiness improvement.

    This allows a fair demand-only control rather than comparing an optimised
    prefetch cache to an unnecessarily slower reference victim-selection path.
    The shared payload and original slot count are unchanged.
    """
    def _choose(self, protected, *, blocking):
        ready, fallback = self._best_victims(protected, ())
        slot = ready if ready is not None else (fallback if blocking else None)
        if slot is None:
            return None
        # All waits occur on the owner path. Even a completed transfer must be
        # finalised so its retained CPU source and actual timing record close.
        if slot.transfer is not None:
            slot.transfer.synchronize()
            slot.transfer = None
            if ready is None:
                self.stats['transfer_waits'] += 1
        for fence in slot.fences:
            fence.synchronize()
        slot.fences.clear()
        return slot


class FastConcurrentExpertSlotCache(_FastFencePolicy, ConcurrentExpertSlotCache):
    """The same concurrent reservation/lease protocol, with lazy readiness.

    Nonchosen completed transfer tokens are left for their normal acquire or
    eviction finalisation. They are not discarded merely to shorten metadata.
    """

    def _reserve_locked(self, key, protected, speculative):
        # Preserve stable slot-order ties. Readiness need not be queried for a
        # newer candidate after an older ready candidate is already available:
        # it cannot win the reference min(ready, key=(occupied,touched)).
        best_ready, best_fallback = self._best_victims(protected, self._busy_slots)
        slot = best_ready if best_ready is not None else (None if speculative else best_fallback)
        if slot is None:
            return None
        ticket = _Reservation(key, slot, speculative)
        slot.pins += 1
        self._busy_slots[id(slot)] = ticket
        self._starting[key] = ticket
        return ticket
