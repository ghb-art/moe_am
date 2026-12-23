"""Opt-in low-priority insertion of unconsumed speculative experts.

Only a speculative replacement keeps the victim's LRU age. Empty-slot
admission and real demand use the existing MRU touch. This is a cache-policy
experiment, not a change to the predictor or to standard LRU's definition.
The existing ordered links, reservations, leases, fences and payload are used.
"""
from contextlib import contextmanager

from .cpu_ordered_runtime import (OrderedSubmittedStreamConcurrentCache,
                                  OrderedSubmittedStreamManagedCache)


class RetainVictimAge:
    def _touch(self, slot):
        ticket = self._busy_slots.get(id(slot))
        if ticket is not None and ticket.speculative and slot.touched > 0:
            # Called by _submit_reserved while its reservation is still live
            # under the metadata lock. The occupied slot stays in the same
            # ordered-list position until actual demand promotes it.
            self.stats['prefetch_cold_insertions'] = self.stats.get('prefetch_cold_insertions', 0) + 1
            return
        super()._touch(slot)


class ColdConcurrentCache(RetainVictimAge, OrderedSubmittedStreamConcurrentCache):
    pass


class ColdManagedCache(RetainVictimAge, OrderedSubmittedStreamManagedCache):
    pass


@contextmanager
def installed(torch=None):
    """Install before the existing ordered runtime creates its bound classes."""
    from . import cpu_ordered_runtime as ordered
    original = ordered.OrderedSubmittedStreamConcurrentCache, ordered.OrderedSubmittedStreamManagedCache
    ordered.OrderedSubmittedStreamConcurrentCache = ColdConcurrentCache
    ordered.OrderedSubmittedStreamManagedCache = ColdManagedCache
    try:
        yield
    finally:
        ordered.OrderedSubmittedStreamConcurrentCache, ordered.OrderedSubmittedStreamManagedCache = original
