"""Opt-in cache execution improvements over the same stream-aware LRU.

No history, index table, model weight, tensor, stream or Event is allocated.
Physical slot IDs are derived from the already validated contiguous arena.
A native-batch-protected mapped hit can pin under the first metadata lock and
skip waiter bookkeeping; actual misses/reservations retain the original path.
All readiness handoffs remain dynamic, preserving shared-MLP deferral.
"""
from contextlib import contextmanager
from .expert_cache_runtime import CacheBusy,ExpertLease,_key


def physical_index(cache,slot):
    """Constant-time arena identity without a retained index or slot mutation."""
    try:
        gate_up,down=slot.value
        width=gate_up.numel()+down.numel();offset=gate_up.storage_offset()
        if type(width) is not int or width<=0 or type(offset) is not int or offset<0:
            raise ValueError('Invalid arena geometry')
        index,remainder=divmod(offset,width)
        if remainder or not 0<=index<len(cache._slots) or cache._slots[index] is not slot:
            raise ValueError('Arena-derived slot identity differs')
        return index
    except (AttributeError,TypeError,ValueError) as error:
        cache.poisoned=True
        raise RuntimeError('Expected the admitted contiguous expert arena') from error


def plain_acquire(self, key, *, protected=()):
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
        index = physical_index(self,slot)
        return ExpertLease(key, slot.value, index, slot.generation, self)
    except CacheBusy:
        raise
    except BaseException:
        self.poisoned = True
        if pinned:
            slot.pins -= 1
        raise

def concurrent_acquire(self, key, *, protected=()):
    self._model()
    key = _key(key)
    protected = frozenset(_key(x) for x in protected)
    counted_miss = False
    fast_lease=slot=transfer=None
    with self._metadata_lock:
        self._check_open_locked()
        if key in self._active_demand:
            slot=self._by_key.get(key)
            if slot is not None and (key in self._starting or id(slot) in self._busy_slots):
                slot=None
        if slot is None:
            # Same first lock and waiter publication as the original slow path.
            self._demand_waiters += 1
        else:
            pinned=False
            try:
                index=physical_index(self,slot)
                transfer=slot.transfer
                if transfer is not None and not transfer.query():
                    self.stats['demand_inflight_hits']+=1
                self.stats['demand_hits']+=1
                slot.pins+=1;pinned=True
                self._touch(slot)
                fast_lease=ExpertLease(key,slot.value,index,slot.generation,self)
            except BaseException:
                self.poisoned=True
                if pinned:slot.pins-=1
                raise
    if fast_lease is not None:
        try:
            # Honor SharedDuringCopies' dynamic deferred-handoff override.
            # No GPU wait or event submission occurs under the metadata lock.
            retained=transfer is not None and self._retain_or_finish_transfer(transfer)
            with self._metadata_lock:
                self._check_open_locked()
                if transfer is not None and not retained and slot.transfer is transfer:
                    slot.transfer=None;self.stats['transfer_waits']+=1
            return fast_lease
        except BaseException:
            with self._metadata_lock:
                self.poisoned=True;slot.pins-=1
            raise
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
                        index = physical_index(self,slot)
                        slot.pins += 1
                        self._touch(slot)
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

@contextmanager
def installed(enabled=True):
    """Install before constructing/using request caches, after execution binding."""
    if type(enabled) is not bool:raise ValueError('Expected explicit cache fast-path flag')
    if not enabled:yield;return
    from .cpu_stream_cache import StreamExpertSlotCache,StreamConcurrentExpertSlotCache
    old=StreamExpertSlotCache.acquire,StreamConcurrentExpertSlotCache.acquire
    StreamExpertSlotCache.acquire=plain_acquire
    StreamConcurrentExpertSlotCache.acquire=concurrent_acquire
    try:yield
    finally:StreamExpertSlotCache.acquire,StreamConcurrentExpertSlotCache.acquire=old
