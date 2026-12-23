"""Scoped resident LFU over the existing per-layer expert arena.

Only actual successful expert acquires increment frequency. A speculative
load starts at zero; an evicted expert loses its resident frequency. Ties use
the existing recency clock, then physical slot order. No decay or new tensors.
"""
from contextlib import contextmanager, nullcontext


def frequency(slot):
    return slot._lfu_count if getattr(slot, '_lfu_generation', None) == slot.generation else 0


def best_victims(cache, layer, protected, busy):
    ready = fallback = None
    ready_rank = fallback_rank = None
    for slot in cache._layer_slots[layer]:
        if slot.key is not None and slot.key[0] != layer:
            raise RuntimeError('LFU expert escaped its physical layer')
        if slot.pins or id(slot) in busy or slot.key in protected:
            continue
        rank = (slot.key is not None, frequency(slot), slot.touched)
        if fallback_rank is None or rank < fallback_rank:
            fallback, fallback_rank = slot, rank
        if ready_rank is not None and rank >= ready_rank:
            continue
        if cache._ready_slot(slot):
            ready, ready_rank = slot, rank
            if slot.key is None and not slot.touched:
                break
    return ready, fallback


@contextmanager
def installed(enabled):
    """Apply only within one drained request; restore the frozen LRU code."""
    if not enabled:
        yield {'policy': 'LRU'}
        return
    from .layer_lru_13g_cache import LayerScopedLRU
    old_acquire, old_best = LayerScopedLRU.acquire, LayerScopedLRU._layer_best_victims
    caches = []

    def acquire(cache, key, *, protected=()):
        lease = old_acquire(cache, key, protected=protected)
        lock = getattr(cache, '_metadata_lock', None)
        with lock if lock is not None else nullcontext():
            slot = cache._slots[lease._index]
            if slot.key != lease.key or slot.generation != lease._generation or not slot.pins:
                raise RuntimeError('LFU acquire lost its protected slot generation')
            count = frequency(slot)
            slot._lfu_generation, slot._lfu_count = slot.generation, count + 1
            if not hasattr(cache, '_lfu_actual_acquires'):
                cache._lfu_actual_acquires = 0
                caches.append(cache)
            cache._lfu_actual_acquires += 1
        return lease

    evidence = {'policy': 'resident LFU; actual acquire only; LRU ties; reset on eviction/request'}
    LayerScopedLRU.acquire, LayerScopedLRU._layer_best_victims = acquire, best_victims
    try:
        yield evidence
    finally:
        LayerScopedLRU.acquire, LayerScopedLRU._layer_best_victims = old_acquire, old_best
        evidence['logical_caches'] = len(caches)
        evidence['actual_acquires'] = sum(c._lfu_actual_acquires for c in caches)
        caches.clear()
