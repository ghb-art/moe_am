"""Isolated design draft only; not imported by the experiment."""
from contextlib import contextmanager, nullcontext
from moe_am.layer_lru_13g_cache import ProgressiveDemandView


@contextmanager
def installed():
    """Install inside the existing layer-cache execution scope for any arm."""
    from moe_am import deepseek_segmented_cache_adapter as adapter
    original = adapter._GroupedDemandView
    def factory(cache, keys):
        try:
            capacity = getattr(cache, 'layer_capacity', None)
            if callable(capacity) and keys and len(keys) > capacity(keys[0][0]):
                return BoundedFutureView(cache, keys)
            return original(cache, keys)
        except BaseException as error:
            # grouped_forward calls this factory AFTER begin_demand but BEFORE
            # its try/finally. Retire that one batch here on factory failure.
            cache.poisoned = True
            if callable(getattr(cache, 'end_demand', None)):
                try:
                    with cache._metadata_lock:
                        active = cache._demand_active
                        matches = cache._active_demand == frozenset(keys)
                    if active and matches:
                        cache.end_demand()
                    elif active:
                        error.add_note('Active demand identity differs; worker must be discarded')
                except BaseException as cleanup:
                    error.add_note('Factory failure cleanup failed: '+repr(cleanup))
            raise
    adapter._GroupedDemandView = factory
    primary = None
    try:
        yield
    except BaseException as error:
        primary = error
        raise
    finally:
        changed = adapter._GroupedDemandView is not factory
        adapter._GroupedDemandView = original
        if changed:
            message = 'Prefill factory changed while installed'
            if primary is None:
                raise RuntimeError(message)
            primary.add_note(message)


class BoundedFutureView(ProgressiveDemandView):
    """Fallback only if an oversize prefill has no ordinary victim.

    Existing cache code owns selection, copies, lease pins, and GPU fences.
    Temporarily relax just the least-recent eligible future key.
    """
    def __init__(self, cache, keys):
        super().__init__(cache, keys)
        layers = {key[0] for key in self.order}
        if (len(layers) != 1 or not 1 <= self.order[0][0] <= 26
                or any(expert >= 64 for _, expert in self.order)
                or len(self.order) <= cache.layer_capacity(self.order[0][0])):
            raise ValueError('Expected one physical layer with oversize real prefill demand')

    def acquire(self, key):
        if (self._leased is not None or self.offset >= len(self.order)
                or key != self.order[self.offset]):
            raise RuntimeError('Native prefill traversal changed or a lease is still active')
        cache = self.cache
        lock = getattr(cache, '_metadata_lock', None)
        guard = lock if lock is not None else nullcontext()
        relaxed = None
        while True:
            wait_transfer = None
            with guard:
                if lock is not None:
                    cache._check_open_locked()
                    if not cache._demand_active or cache._active_demand != self.keys:
                        raise RuntimeError('Concurrent native batch protection changed')
                slots = cache._layer_slots[key[0]]
                busy = getattr(cache, '_busy_slots', {})
                protected = self.keys
                # Existing cache handles ordinary victims and their fences.
                ordinary = any(not s.pins and id(s) not in busy and s.key not in protected
                               for s in slots)
                if key not in cache._by_key and not ordinary:
                    candidates = [s for s in slots if not s.pins and id(s) not in busy
                                  and s.key in protected and s.key != key]
                    if candidates:
                        try:
                            # Same layer-cache policy: prefer a ready victim;
                            # then choose the LRU blocking fallback. Python's
                            # stable min preserves physical-order tie breaks.
                            ready = fallback = None
                            ready_rank = None
                            for slot in candidates:
                                if fallback is None or slot.touched < fallback.touched:
                                    fallback = slot
                                rank = (slot.key is not None, slot.touched)
                                if ready_rank is not None and rank >= ready_rank:
                                    continue
                                if cache._ready_slot(slot):
                                    ready, ready_rank = slot, rank
                                    if slot.key is None and not slot.touched:
                                        break
                            victim = ready if ready is not None else fallback
                            if victim.transfer is not None and not victim.transfer.query():
                                wait_transfer = victim.transfer
                        except BaseException:
                            cache.poisoned = True
                            raise
                        if wait_transfer is None:
                            relaxed = victim.key
                            protected = protected - {relaxed}
                            if lock is not None:
                                # Bar speculation until acquire returns and the
                                # full active-demand set has been restored.
                                cache._demand_waiters += 1
                                cache._active_demand = protected
            if wait_transfer is None:
                break
            # Never wait under the metadata lock or overwrite an in-flight
            # destination. Recheck slot identity and eligibility afterwards.
            try:
                wait_transfer.synchronize()
                if not wait_transfer.query():
                    raise RuntimeError('Transfer synchronization did not prove completion')
            except BaseException:
                with guard:
                    cache.poisoned = True
                raise
        try:
            lease = cache.acquire(key, protected=protected)
        finally:
            if relaxed is not None and lock is not None:
                with lock:
                    if not cache._demand_active:
                        cache.poisoned = True
                        raise RuntimeError('Concurrent native batch ended during acquire')
                    cache._active_demand = self.keys
                    cache._demand_waiters -= 1
        self._leased = lease
        self.offset += 1
        return lease
