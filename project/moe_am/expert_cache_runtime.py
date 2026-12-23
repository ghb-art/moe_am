"""Experimental, transport-agnostic expert-slot cache for correctness tests.

This module does not hook a model, perform routing, reserve device memory, or
enforce a process-wide GPU memory limit.  The caller supplies fixed-size slots,
a transport, actual native Gate selections and compute-completion fences.  It
must also account for model weights, KV state, temporary buffers, CUDA context
and allocator reservation separately.  Never treat predicted experts as the
model's actual routing decision.

The cache is single-owner-thread.  An outstanding lease protects a slot; after
release, all recorded compute fences must complete before the slot can be
overwritten.  A transfer token is retained, including its CPU source, until
copy completion.  Speculation does not wait for in-flight GPU work or a staging
slot, and never evicts a caller-protected expert.  CPU staging itself is a real
synchronous copy and must be included in wall-clock measurements.  Actual
misses may wait and never silently skip an expert.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading


def _key(value):
    if (not isinstance(value, tuple) or len(value) != 2 or
            any(type(x) is not int or x < 0 for x in value)):
        raise ValueError('Expert identity must be a (physical layer, expert ID) pair')
    return value


class CacheBusy(RuntimeError):
    """All eligible slots are leased; caller must release actual consumers."""


@dataclass
class _Slot:
    value: object
    key: tuple | None = None
    generation: int = 0
    transfer: object | None = None
    pins: int = 0
    fences: list = field(default_factory=list)
    touched: int = 0


@dataclass
class ExpertLease:
    """A pinned resident slot.  Release only after recording the last GPU use."""
    key: tuple
    slot: object
    _index: int
    _generation: int
    _owner: object
    _released: bool = False


class ExpertSlotCache:
    """LRU baseline over caller-owned slots; bytes exclude external resources.

    ``transport.start(slot, key)`` initiates a copy and returns a token whose
    ``query()`` and ``synchronize()`` report copy completion.  The token must
    retain source storage until synchronized.  A consumer completion fence has
    the same two methods and must be recorded *after* every use of its lease.
    """

    def __init__(self, slots, *, slot_bytes, cache_budget_bytes, transport):
        if type(slot_bytes) is not int or slot_bytes <= 0:
            raise ValueError('slot_bytes must be a positive integer')
        if type(cache_budget_bytes) is not int or cache_budget_bytes < 0:
            raise ValueError('cache_budget_bytes must be a nonnegative integer')
        slots = list(slots)
        if not slots or len({id(x) for x in slots}) != len(slots):
            raise ValueError('At least one distinct preallocated slot is required')
        if len(slots) * slot_bytes > cache_budget_bytes:
            raise ValueError('Preallocated slot payload exceeds the cache budget')
        if not callable(getattr(transport, 'start', None)):
            raise TypeError('Transport must provide start(slot, key)')
        validate = getattr(transport, 'validate_slots', None)
        if validate is not None:
            if not callable(validate):
                raise TypeError('Transport slot validator must be callable')
            validate(slots, slot_bytes)
        self._owner_thread = threading.get_ident()
        self._slots = [_Slot(x) for x in slots]
        self._by_key = {}
        self.transport = transport
        self.slot_bytes = slot_bytes
        self.cache_budget_bytes = cache_budget_bytes
        self.payload_bytes = len(slots) * slot_bytes
        self._clock = 0
        self.poisoned = False
        self.closed = False
        self._untracked_transfer = False
        self.stats = {'demand_hits': 0, 'demand_inflight_hits': 0,
                      'demand_misses': 0, 'prefetch_started': 0,
                      'prefetch_skipped': 0, 'evictions': 0, 'transfer_waits': 0}

    def _check(self):
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError('Cache must stay on its owner thread')
        if self.closed or self.poisoned:
            raise RuntimeError('Cache is closed or poisoned')

    @staticmethod
    def _fence(value):
        if not callable(getattr(value, 'query', None)) or not callable(getattr(value, 'synchronize', None)):
            raise TypeError('An explicit GPU-completion fence is required')
        return value

    def _touch(self, slot):
        self._clock += 1
        slot.touched = self._clock

    def _reap(self, slot):
        if slot.transfer is not None and slot.transfer.query():
            slot.transfer.synchronize()
            slot.transfer = None
        remaining = []
        for fence in slot.fences:
            if fence.query():
                fence.synchronize()
            else:
                remaining.append(fence)
        slot.fences = remaining

    def _choose(self, protected, *, blocking):
        # No copy in flight is overwritten.  Nonblocking speculation cannot
        # force work or wait; demand can synchronize an unpinned reader/copy.
        for slot in self._slots:
            self._reap(slot)
        candidates = [s for s in self._slots if s.pins == 0 and s.key not in protected]
        ready = [s for s in candidates if s.transfer is None and not s.fences]
        if ready:
            return min(ready, key=lambda s: (s.key is not None, s.touched))
        if not blocking or not candidates:
            return None
        slot = min(candidates, key=lambda s: s.touched)
        if slot.transfer is not None:
            slot.transfer.synchronize()
            slot.transfer = None
            self.stats['transfer_waits'] += 1
        for fence in slot.fences:
            fence.synchronize()
        slot.fences.clear()
        return slot

    def _start(self, key, slot, *, speculative=False):
        # try_start must return None without touching the destination when its
        # bounded staging pool is full.  Preserve the old resident in that case.
        try:
            if speculative:
                starter = getattr(self.transport, 'try_start', None)
                # A demand-only transport has no documented non-waiting path.
                # Never call start speculatively merely because a slot exists.
                if not callable(starter):
                    return False
                token = starter(slot.value, key)
                if token is None:
                    return False
            else:
                token = self.transport.start(slot.value, key)
            token = self._fence(token)
        except BaseException:
            # A transfer may have partially overwritten the destination; the
            # cache must be invalidated instead of exposing either old or new.
            self._untracked_transfer = True
            self.poisoned = True
            raise
        if slot.key is not None:
            del self._by_key[slot.key]
            self.stats['evictions'] += 1
        slot.key = key
        slot.generation += 1
        self._by_key[key] = slot
        self._touch(slot)
        slot.transfer = token
        return True

    def prefetch(self, key, *, protected=()):
        self._check()
        key = _key(key)
        protected = frozenset(_key(x) for x in protected)
        try:
            if key in self._by_key:
                return False
            slot = self._choose(protected, blocking=False)
            if slot is None:
                self.stats['prefetch_skipped'] += 1
                return False
            if not self._start(key, slot, speculative=True):
                self.stats['prefetch_skipped'] += 1
                return False
            self.stats['prefetch_started'] += 1
            return True
        except BaseException:
            self.poisoned = True
            raise

    def acquire(self, key, *, protected=()):
        """Return the actual routed expert; block on misses and pending copies."""
        self._check()
        key = _key(key)
        protected = frozenset(_key(x) for x in protected)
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
            if slot.transfer is not None:
                slot.transfer.synchronize()
                slot.transfer = None
                self.stats['transfer_waits'] += 1
            self._touch(slot)
            slot.pins += 1
            index = next(i for i, candidate in enumerate(self._slots) if candidate is slot)
            return ExpertLease(key, slot.value, index, slot.generation, self)
        except CacheBusy:
            raise
        except BaseException:
            self.poisoned = True
            raise

    def release(self, lease, completion):
        """Release one use after recording its completion fence on compute stream."""
        self._check()
        self._release(lease, completion)

    def release_after_poison(self, lease, completion):
        """Attach a later proof of completion solely to permit safe abort.

        The fence must be recorded after all operations that may access this
        lease.  This does not unpoison the cache or permit new predictions.
        """
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError('Cache must stay on its owner thread')
        if self.closed or not self.poisoned:
            raise RuntimeError('Recovery release requires a poisoned open cache')
        self._release(lease, completion)

    def _release(self, lease, completion):
        self._fence(completion)
        if (not isinstance(lease, ExpertLease) or lease._owner is not self or lease._released
                or not 0 <= lease._index < len(self._slots)):
            raise ValueError('Invalid or already released expert lease')
        slot = self._slots[lease._index]
        if slot.generation != lease._generation or slot.key != lease.key or slot.pins < 1:
            self.poisoned = True
            raise RuntimeError('Stale expert lease; cache cannot safely continue')
        slot.fences.append(completion)
        slot.pins -= 1
        lease._released = True

    def close(self):
        """Drain outstanding transfers and released readers, never active leases."""
        self._check()
        if any(s.pins for s in self._slots):
            raise CacheBusy('Active expert leases prevent cache close')
        try:
            for slot in self._slots:
                if slot.transfer is not None:
                    slot.transfer.synchronize()
                    slot.transfer = None
                for fence in slot.fences:
                    fence.synchronize()
                slot.fences.clear()
            close = getattr(self.transport, 'close', None)
            if close is not None:
                close()
            self.closed = True
        except BaseException:
            self.poisoned = True
            raise

    def abort(self):
        """Synchronously drain a poisoned cache without releasing active leases.

        A caller must first record a completion fence and release every active
        lease.  If a failed transfer could not produce a token, only a transport
        with an explicit synchronous ``abort`` can prove that work has drained.
        Failure leaves the cache poisoned and keeps its slot/fence references for
        later recovery or process teardown; it is never silently reusable.
        """
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError('Cache must stay on its owner thread')
        if self.closed:
            raise RuntimeError('Cache is already closed')
        if any(slot.pins for slot in self._slots):
            raise CacheBusy('Active expert leases prevent abort; release with a completion fence')
        self.poisoned = True
        try:
            for slot in self._slots:
                if slot.transfer is not None:
                    slot.transfer.synchronize()
                for fence in slot.fences:
                    fence.synchronize()
            abort = getattr(self.transport, 'abort', None)
            if self._untracked_transfer and not callable(abort):
                raise RuntimeError('Transport cannot drain an untracked failed copy')
            if callable(abort):
                abort()
            # Only clear internal references after every required drain succeeds.
            for slot in self._slots:
                slot.transfer = None
                slot.fences.clear()
            self._untracked_transfer = False
            self.closed = True
        except BaseException:
            self.poisoned = True
            raise


class TorchTransferToken:
    """Retain source tensors while a CUDA copy event is in flight."""
    def __init__(self, event, sources):
        self.event, self.sources = event, sources

    def query(self):
        return self.event.query()

    def synchronize(self):
        self.event.synchronize()
        self.sources = None


class TorchExpertTransfer:
    """Copy pinned CPU tensor tuples into preallocated CUDA tensor tuples.

    Slot allocation and total-memory admission are the caller's responsibility.
    Source lookup must be stable, immutable and remain valid until copy complete.
    """
    def __init__(self, lookup, stream):
        if not callable(lookup):
            raise TypeError('lookup must return pinned CPU expert tensors')
        self.lookup, self.stream = lookup, stream
        # If a copy fails after enqueue, retain sources until abort drains the
        # transfer stream, including when the first drain attempt itself fails.
        self._failed_resources = None

    def validate_slots(self, slots, slot_bytes):
        import torch
        seen = set()
        for slot in slots:
            tensors = tuple(slot)
            if not tensors:
                raise ValueError('Each slot must contain at least one tensor')
            total = 0
            for tensor in tensors:
                if (not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cuda'
                        or tensor.device != self.stream.device or not tensor.is_contiguous()):
                    raise ValueError('Every slot tensor must be contiguous on the transfer device')
                storage = tensor.untyped_storage()
                marker = (str(tensor.device), storage.data_ptr())
                # Reject even disjoint views of one storage.  A conservative
                # bound is preferable to overwriting an expert being computed.
                if marker in seen:
                    raise ValueError('Expert slots cannot share backing storage')
                if tensor.storage_offset() != 0 or storage.nbytes() != tensor.numel() * tensor.element_size():
                    raise ValueError('Slot tensor must own its complete backing storage')
                seen.add(marker)
                total += tensor.numel() * tensor.element_size()
            if total != slot_bytes:
                raise ValueError('Declared slot bytes differ from tensor payload')

    def start(self, slot, key):
        import torch
        sources = tuple(self.lookup(_key(key)))
        targets = tuple(slot)
        if not sources or len(sources) != len(targets):
            raise ValueError('Source and preallocated expert tensor counts differ')
        for src, dst in zip(sources, targets):
            if (not isinstance(src, torch.Tensor) or not isinstance(dst, torch.Tensor)
                    or src.device.type != 'cpu' or not src.is_pinned()
                    or dst.device != self.stream.device or dst.device.type != 'cuda'
                    or src.dtype != dst.dtype or src.shape != dst.shape):
                raise ValueError('Expected matching pinned CPU and CUDA slot tensors')
        # Keep strong references to both source and destination through the
        # actual copy event.  No default-stream completion is assumed.
        self._failed_resources = (sources, targets)
        try:
            with torch.cuda.stream(self.stream):
                for src, dst in zip(sources, targets):
                    dst.copy_(src, non_blocking=True)
                event = torch.cuda.Event(enable_timing=False)
                event.record(self.stream)
        except BaseException as error:
            # A prior tensor copy may already be queued.  Retain local source
            # references until it drains; never expose the partially copied slot.
            try:
                self.stream.synchronize()
            except BaseException as drain_error:
                error.add_note('Transfer stream failed to drain: ' + repr(drain_error))
            else:
                self._failed_resources = None
            raise
        self._failed_resources = None
        return TorchTransferToken(event, (sources, targets))

    def abort(self):
        """Drain the producer stream before releasing failed-copy references."""
        self.stream.synchronize()
        self._failed_resources = None


class TorchBoundedPinnedTransfer(TorchExpertTransfer):
    """Pageable CPU experts -> bounded pinned staging -> fixed CUDA slots.

    ``staging_slots`` are caller-owned, preallocated pinned CPU tensor tuples,
    not one copy of the entire model.  No stage is reused until its CUDA copy
    event completes.  ``try_start`` refuses speculation when all stages are in
    use; ``start`` may wait for a stage for a real Gate miss.  The pageable-to-
    pinned copy is synchronous host work even for ``try_start``.
    """
    def __init__(self, lookup, stream, staging_slots):
        super().__init__(lookup, stream)
        self.staging_slots = [tuple(x) for x in staging_slots]
        if not self.staging_slots or any(not x for x in self.staging_slots):
            raise ValueError('A bounded nonempty pinned staging pool is required')
        self.pending = [None] * len(self.staging_slots)
        self.pinned_payload_bytes = None
        self.closed = False
        self.poisoned = False
        self.waits = 0
        self.skipped = 0
        self.started = 0

    def validate_slots(self, slots, slot_bytes):
        import torch
        super().validate_slots(slots, slot_bytes)
        template = tuple(slots[0])
        seen = set()
        for stage in self.staging_slots:
            if len(stage) != len(template):
                raise ValueError('Pinned staging tensor count differs from device slots')
            total = 0
            for value, dst in zip(stage, template):
                if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                        or not value.is_pinned() or not value.is_contiguous()
                        or value.shape != dst.shape or value.dtype != dst.dtype):
                    raise ValueError('Expected preallocated pinned tensors matching each GPU slot')
                storage = value.untyped_storage()
                marker = storage.data_ptr()
                if marker in seen:
                    raise ValueError('Pinned staging tensors cannot share storage')
                if value.storage_offset() != 0 or storage.nbytes() != value.numel() * value.element_size():
                    raise ValueError('Pinned tensor must own its complete backing storage')
                seen.add(marker)
                total += value.numel() * value.element_size()
            if total != slot_bytes:
                raise ValueError('Pinned staging payload differs from declared slot bytes')
        for slot in slots[1:]:
            if len(slot) != len(template) or any(a.shape != b.shape or a.dtype != b.dtype
                                                   for a, b in zip(slot, template)):
                raise ValueError('All GPU slots must match the staging template')
        self.pinned_payload_bytes = len(self.staging_slots) * slot_bytes

    def _stage(self, *, blocking):
        if self.closed or self.poisoned:
            raise RuntimeError('Pinned staging pool is closed or poisoned')
        for i, token in enumerate(self.pending):
            if token is None:
                return i
            if token.query():
                token.synchronize()
                self.pending[i] = None
                return i
        if not blocking:
            self.skipped += 1
            return None
        # FIFO by fixed pool index.  This can block only a genuine demand miss;
        # a better scheduler may choose a different policy after measurement.
        token = self.pending[0]
        token.synchronize()
        self.pending[0] = None
        self.waits += 1
        return 0

    def _submit(self, slot, key, *, blocking):
        import torch
        try:
            i = self._stage(blocking=blocking)
            if i is None:
                return None
            sources = tuple(self.lookup(_key(key)))
            stage, targets = self.staging_slots[i], tuple(slot)
            self._failed_resources = (sources, stage, targets)
            if len(sources) != len(stage) or len(targets) != len(stage):
                raise ValueError('Source, staging and destination part counts differ')
            stage_storages = {v.untyped_storage().data_ptr() for v in stage}
            for src, pinned, dst in zip(sources, stage, targets):
                if (not isinstance(src, torch.Tensor) or src.device.type != 'cpu'
                        or src.dtype != pinned.dtype or src.shape != pinned.shape
                        or dst.shape != pinned.shape or dst.dtype != pinned.dtype
                        or src.untyped_storage().data_ptr() in stage_storages):
                    raise ValueError('CPU source differs or aliases mutable staging')
            # Source copy completes before H2D starts; the source need not be
            # pinned.  The pinned staging allocation is reused only after the
            # event below has completed and been synchronized.
            for src, pinned in zip(sources, stage):
                pinned.copy_(src, non_blocking=False)
            try:
                with torch.cuda.stream(self.stream):
                    for pinned, dst in zip(stage, targets):
                        dst.copy_(pinned, non_blocking=True)
                    event = torch.cuda.Event(enable_timing=False)
                    event.record(self.stream)
            except BaseException as error:
                # Some destinations may already be in flight.  Drain before
                # allowing local references to pinned stage and GPU slot to go.
                try:
                    self.stream.synchronize()
                except BaseException as drain_error:
                    error.add_note('Pinned transfer stream failed to drain: ' + repr(drain_error))
                else:
                    self._failed_resources = None
                raise
            token = TorchTransferToken(event, (stage, targets))
            self.pending[i] = token
            self.started += 1
            self._failed_resources = None
            return token
        except BaseException:
            self.poisoned = True
            raise

    def try_start(self, slot, key):
        return self._submit(slot, key, blocking=False)

    def start(self, slot, key):
        return self._submit(slot, key, blocking=True)

    def close(self):
        if self.closed:
            raise RuntimeError('Pinned staging pool already closed')
        try:
            for token in self.pending:
                if token is not None:
                    token.synchronize()
            self.pending = [None] * len(self.staging_slots)
            self.closed = True
        except BaseException:
            self.poisoned = True
            raise

    def abort(self):
        """Drain all stage and transfer work; keep references if any drain fails."""
        try:
            self.stream.synchronize()
            for token in self.pending:
                if token is not None:
                    token.synchronize()
            self.pending = [None] * len(self.staging_slots)
            self._failed_resources = None
            self.closed = True
        except BaseException:
            self.poisoned = True
            raise
