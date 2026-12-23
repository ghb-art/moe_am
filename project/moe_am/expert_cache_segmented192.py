"""Optional segmented-LRU policy for the existing expert-slot cache.

No allocation, CUDA initialization, model hook or service management occurs
here. The caller supplies the same slots and transport used by ExpertSlotCache.
The protected segment contains at most ``protected_limit`` residents; all other
residents are probationary. Only actual demand hits promote/refresh entries.

For the saved-route simulator's grouped semantics, the caller must call
``begin_demand`` with the *actual* current Gate's entire expert set, acquire
those keys in sorted order and release each lease, then call ``end_demand``.
For prefill that set may contain more than six distinct experts. Never supply
future or predicted experts as actual demand. Explicit GPU completion fences
and the existing single-owner contract remain mandatory.
"""
from __future__ import annotations

from collections import OrderedDict

from .expert_cache_runtime import CacheBusy, ExpertSlotCache, _key


class SegmentedExpertSlotCache(ExpertSlotCache):
    """Shared-capacity SLRU with safe, nonblocking speculative admissions."""

    def __init__(self, slots, *, slot_bytes, cache_budget_bytes, transport,
                 protected_limit=192):
        super().__init__(slots, slot_bytes=slot_bytes,
                         cache_budget_bytes=cache_budget_bytes, transport=transport)
        if (type(protected_limit) is not int or protected_limit < 1
                or protected_limit >= len(self._slots)):
            raise ValueError('Protected limit must be between 1 and capacity-1')
        self.protected_limit = protected_limit
        self.probation = OrderedDict()
        self.protected = OrderedDict()
        self._batch_keys = None
        self._batch_order = ()
        self._batch_offset = 0
        self.stats.update(segment_promotions=0, segment_demotions=0,
                          probation_evictions=0, protected_evictions=0)

    def assert_consistent(self):
        """Explicit audit only; do not put a full cache scan in timing paths."""
        self._check()
        a, b = set(self.probation), set(self.protected)
        if a & b or a | b != set(self._by_key) or len(b) > self.protected_limit:
            raise RuntimeError('Segment metadata and physical cache disagree')
        if len(self._by_key) > len(self._slots):
            raise RuntimeError('Physical cache capacity exceeded')
        return True

    def begin_demand(self, keys):
        """Protect a complete known native Gate demand during its execution."""
        self._check()
        if self._batch_keys is not None:
            raise RuntimeError('A native demand batch is already active')
        ordered = tuple(sorted(_key(key) for key in keys))
        if (not ordered or len(set(ordered)) != len(ordered) or len(ordered) > len(self._slots)
                or len({key[0] for key in ordered}) != 1):
            raise ValueError('Expected unique native demand fitting the cache')
        self._batch_keys = frozenset(ordered)
        self._batch_order = ordered
        self._batch_offset = 0

    def end_demand(self):
        self._check()
        if self._batch_keys is None or self._batch_offset != len(self._batch_order):
            raise RuntimeError('Native demand batch has not been fully acquired')
        self._batch_keys = None
        self._batch_order = ()
        self._batch_offset = 0

    def _choose(self, protected, *, blocking):
        # Keep the parent's exact lease/fence discipline. A busy SLRU victim is
        # skipped for speculation; a true demand waits for that victim rather
        # than silently choosing a different segment/order than the simulator.
        for slot in self._slots:
            self._reap(slot)
        free = [slot for slot in self._slots if slot.key is None and slot.pins == 0]
        if free:
            slot = free[0]
        else:
            slot = None
            for region in (self.probation, self.protected):
                for key in region:
                    candidate = self._by_key[key]
                    if key not in protected and candidate.pins == 0:
                        slot = candidate
                        break
                if slot is not None:
                    break
        if slot is None:
            return None
        if slot.transfer is None and not slot.fences:
            return slot
        if not blocking:
            return None
        if slot.transfer is not None:
            slot.transfer.synchronize()
            slot.transfer = None
            self.stats['transfer_waits'] += 1
        for fence in slot.fences:
            fence.synchronize()
        slot.fences.clear()
        return slot

    def _start(self, key, slot, *, speculative=False):
        previous = slot.key
        if previous is not None and previous not in self.probation and previous not in self.protected:
            self.poisoned = True
            raise RuntimeError('Victim is missing from segment metadata')
        # If staging is busy, parent returns False without touching the slot;
        # if copy submission fails it poisons the cache and retains resources.
        if not super()._start(key, slot, speculative=speculative):
            return False
        try:
            if previous in self.probation:
                del self.probation[previous]
                self.stats['probation_evictions'] += 1
            elif previous in self.protected:
                del self.protected[previous]
                self.stats['protected_evictions'] += 1
            if key in self.probation or key in self.protected:
                raise RuntimeError('Duplicate resident segment entry')
            self.probation[key] = None
        except BaseException:
            # A successful copy submission cannot be rolled back safely.
            self.poisoned = True
            raise
        return True

    def prefetch(self, key, *, protected=()):
        self._check()
        if self._batch_keys is not None:
            raise RuntimeError('Speculation cannot interrupt a native demand batch')
        return super().prefetch(key, protected=protected)

    def acquire(self, key, *, protected=()):
        self._check()
        key = _key(key)
        protected = frozenset(_key(x) for x in protected)
        if self._batch_keys is not None:
            if self._batch_offset >= len(self._batch_order) or key != self._batch_order[self._batch_offset]:
                raise ValueError('Acquire native demand in sorted batch order')
            protected |= self._batch_keys
        was_hit = key in self._by_key
        if was_hit and key not in self.probation and key not in self.protected:
            self.poisoned = True
            raise RuntimeError('Resident is missing from segment metadata')
        demote = None
        if was_hit and key in self.probation and len(self.protected) >= self.protected_limit:
            demote = next((x for x in self.protected if x not in protected), None)
            if demote is None:
                raise CacheBusy('No unprotected entry can be demoted')
        lease = super().acquire(key, protected=protected)
        try:
            if was_hit and key in self.probation:
                del self.probation[key]
                if demote is not None:
                    del self.protected[demote]
                    self.probation[demote] = None
                    self.stats['segment_demotions'] += 1
                self.protected[key] = None
                self.stats['segment_promotions'] += 1
            elif was_hit:
                self.protected.move_to_end(key)
            if self._batch_keys is not None:
                self._batch_offset += 1
        except BaseException:
            # The lease is still held: never expose an untracked GPU reader.
            self.poisoned = True
            raise
        return lease

    def close(self):
        if self._batch_keys is not None:
            raise RuntimeError('End the complete native demand batch before closing')
        return super().close()
