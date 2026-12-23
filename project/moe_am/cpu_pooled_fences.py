"""Opt-in fixed physical-slot compute Events; no expert payload duplication.

The model owns every lease and records only on its checked FIFO compute stream.
A model lease pins the slot while its Event is recorded; an eviction reservation
excludes a new lease while a background drainer may wait on the older record.
These existing protocols, rather than Event age, make re-recording safe here.
H2D completion Events/tokens and all generic-fence handling remain unchanged.

Only CUDA Event handles are reused. Each release receives a new ordered-fence
wrapper with an immutable-by-convention sequence; mutating an older wrapper
would break the existing monotonicity audit. The pool contains only Event
objects and integer physical identities, never cache/lease/expert references.
Callers must finish the existing request/cache drain before reusing an engine
or exiting the worker's execution scope. This module launches no experiment.
"""
from contextlib import contextmanager
import threading

from .cpu_fast_cache import OrderedComputeFenceFactory, _OrderedComputeFence
from .expert_cache_runtime import ExpertLease

MAX_SLOTS = 256


class PooledComputeFenceFactory(OrderedComputeFenceFactory):
    def __init__(self, device):
        super().__init__(device)
        self._events = [None] * MAX_SLOTS
        self._physical_ids = [None] * MAX_SLOTS
        self._slot_count = None
        self._failed = False

    def __call__(self, device):
        raise RuntimeError('Pooled completion requires an active physical-slot lease')

    def for_slot(self, device, lease):
        import torch
        if (self._failed or threading.get_ident() != self.owner
                or torch.device(device) != self.device):
            raise RuntimeError('Compute fence recorder changed owner/device or failed')
        stream = torch.cuda.current_stream(device=self.device)
        if (stream.device, stream.cuda_stream) != self.stream_identity:
            raise RuntimeError('Compute fence recorder changed CUDA stream')
        if not isinstance(lease, ExpertLease) or lease._released:
            raise ValueError('Pooled completion requires an unreleased expert lease')
        cache = lease._owner
        if (getattr(cache, '_owner_thread', None) != self.owner or cache.closed
                or type(lease._index) is not int or not 0 <= lease._index < len(cache._slots)
                or not 1 <= len(cache._slots) <= MAX_SLOTS):
            raise ValueError('Pooled completion lease owner or physical capacity differs')
        index = lease._index
        slot = cache._slots[index]
        if (slot.value is not lease.slot or slot.key != lease.key
                or slot.generation != lease._generation or slot.pins < 1
                or id(slot) in getattr(cache, '_busy_slots', {})
                or slot.key in getattr(cache, '_starting', {})):
            raise RuntimeError('Pooled completion lease is stale, unpinned, or reserved')
        if self._slot_count is None:
            self._slot_count = len(cache._slots)
        if self._slot_count != len(cache._slots):
            raise RuntimeError('Pooled completion physical engine capacity changed')
        physical_id = id(slot.value)
        if self._physical_ids[index] is None:
            self._physical_ids[index] = physical_id
        if self._physical_ids[index] != physical_id:
            raise RuntimeError('Pooled completion physical slot identity changed')
        event = self._events[index]
        if event is None:
            event = torch.cuda.Event(enable_timing=False)
            self._events[index] = event
        # This is deliberately outside cache metadata locks, before release
        # removes the live lease pin. Same-stream FIFO includes prior readers.
        try:
            event.record(stream)
        except BaseException:
            self._failed = True
            raise
        self.sequence += 1
        return _OrderedComputeFence(event, self, self.sequence)

    @property
    def event_count(self):
        return sum(event is not None for event in self._events)


@contextmanager
def installed():
    """Enter outside cpu_fast_runtime.installed; restore bindings on any exit.

    There is no implicit GPU synchronization or storage release here. Existing
    engine/cache close owns the drain. Factory references then follow ordinary
    reference counting, with no back-reference from the pool to cache/payload.
    Import and installation do not import Torch or initialize CUDA.
    """
    from . import cpu_fast_runtime as runtime, cpu_fast_runner as runner
    from .cpu_pooled_runner import grouped_forward, verify_sources
    verify_sources()
    previous = runtime.OrderedComputeFenceFactory, runner.grouped_forward
    runtime.OrderedComputeFenceFactory = PooledComputeFenceFactory
    runner.grouped_forward = grouped_forward
    try:
        yield
    finally:
        runtime.OrderedComputeFenceFactory, runner.grouped_forward = previous
