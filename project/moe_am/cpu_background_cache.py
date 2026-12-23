"""Concurrent metadata over the existing expert slots, without waiting under locks.

The model owns demand/leases and request lifetime. A background producer may
only try speculative copies. Slot reservations protect a destination while a
copy is submitted outside the metadata lock; the existing completion fences
protect it until the last GPU reader has finished.
"""
from dataclasses import dataclass, field
import threading

from .expert_cache_runtime import CacheBusy, ExpertLease, ExpertSlotCache, _key


@dataclass
class _Reservation:
    key: tuple
    slot: object
    speculative: bool
    ready: object = field(default_factory=threading.Event)
    error: BaseException | None = None


class ConcurrentExpertSlotCache(ExpertSlotCache):
    """The ordinary LRU payload shared by model demand and one prefetch worker.

    This adapter deliberately leaves the original single-owner implementation
    unchanged. ``transport.start``/``try_start`` must enqueue asynchronous H2D;
    neither is called while the metadata lock is held. Physical transfer
    submission is serialized, and all event waits occur outside both locks.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._metadata_lock = threading.Lock()
        self._submission_lock = threading.Lock()
        self._starting = {}
        self._busy_slots = {}
        self._active_demand = frozenset()
        self._demand_active = False
        self._demand_waiters = 0
        self._closing = False
        self._speculative_token = None
        self.last_prefetch_submission = None
        self.eviction_callback = None

    def _model(self):
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError('Demand and lease operations belong to the model thread')

    def _check_open_locked(self):
        if self.closed or self.poisoned or self._closing:
            raise RuntimeError('Concurrent cache is closed, closing or poisoned')

    def _check(self):
        # Existing adapter admission calls this only from the model thread.
        self._model()
        with self._metadata_lock:
            self._check_open_locked()

    @staticmethod
    def _ready_slot(slot):
        return ((slot.transfer is None or slot.transfer.query())
                and all(fence.query() for fence in slot.fences))

    def resident(self, key):
        key = _key(key)
        with self._metadata_lock:
            self._check_open_locked()
            if key in self._starting:
                return 'inflight'
            slot = self._by_key.get(key)
            if slot is None:
                return 'missing'
            if id(slot) in self._busy_slots:
                return 'inflight'
            return 'inflight' if slot.transfer is not None and not slot.transfer.query() else 'ready'

    def begin_demand(self, keys):
        self._model()
        keys = frozenset(_key(key) for key in keys)
        if not keys or len(keys) > len(self._slots):
            raise ValueError('The native expert batch must fit the fixed slots')
        with self._metadata_lock:
            self._check_open_locked()
            if self._demand_active:
                raise RuntimeError('A native demand batch is already active')
            self._active_demand = keys
            self._demand_active = True

    def end_demand(self):
        self._model()
        with self._metadata_lock:
            if not self._demand_active:
                raise RuntimeError('No native demand batch is active')
            self._active_demand = frozenset()
            self._demand_active = False

    def _batch_ready_locked(self):
        for key in self._active_demand:
            slot = self._by_key.get(key)
            if (slot is None or id(slot) in self._busy_slots
                    or (slot.transfer is not None and not slot.transfer.query())):
                return False
        return True

    def _reserve_locked(self, key, protected, speculative):
        candidates = [slot for slot in self._slots if not slot.pins
                      and id(slot) not in self._busy_slots and slot.key not in protected]
        ready = [slot for slot in candidates if self._ready_slot(slot)]
        if ready:
            slot = min(ready, key=lambda x: (x.key is not None, x.touched))
        elif not speculative and candidates:
            slot = min(candidates, key=lambda x: x.touched)
        else:
            return None
        ticket = _Reservation(key, slot, speculative)
        # Keep the old mapping until commit, but never let it be leased while
        # the reserved destination could be overwritten outside the lock.
        slot.pins += 1
        self._busy_slots[id(slot)] = ticket
        self._starting[key] = ticket
        return ticket

    def _rollback_locked(self, ticket, error=None):
        slot = ticket.slot
        if self._busy_slots.get(id(slot)) is not ticket or self._starting.get(ticket.key) is not ticket:
            raise RuntimeError('Expert reservation identity changed')
        del self._busy_slots[id(slot)]
        del self._starting[ticket.key]
        slot.pins -= 1
        ticket.error = error
        ticket.ready.set()

    def _drain_victim(self, ticket):
        # Reservation means no new lease can observe this slot and no other
        # transfer can overwrite it. Completion callbacks never own our lock.
        slot = ticket.slot
        with self._metadata_lock:
            transfer, fences = slot.transfer, tuple(slot.fences)
        if transfer is not None:
            transfer.synchronize()
        for fence in fences:
            fence.synchronize()
        with self._metadata_lock:
            self._check_open_locked()
            if self._busy_slots.get(id(slot)) is not ticket:
                raise RuntimeError('Expert reservation changed during completion wait')
            if transfer is not None and slot.transfer is transfer:
                slot.transfer = None
                if not ticket.speculative:
                    self.stats['transfer_waits'] += 1
            for fence in fences:
                slot.fences.remove(fence)

    def _submit_reserved(self, ticket):
        # Demands can wait for the submission lock; speculation never does.
        acquired = self._submission_lock.acquire(blocking=not ticket.speculative)
        if not acquired:
            with self._metadata_lock:self._rollback_locked(ticket)
            return False
        previous = None
        try:
            with self._metadata_lock:
                self._check_open_locked()
                if ticket.speculative and (self._demand_waiters or not self._batch_ready_locked()):
                    self._rollback_locked(ticket)
                    return False
            starter = self.transport.try_start if ticket.speculative else self.transport.start
            token = starter(ticket.slot.value, ticket.key)
            if token is None and ticket.speculative:
                with self._metadata_lock:self._rollback_locked(ticket)
                return False
            self._fence(token)
            with self._metadata_lock:
                slot = ticket.slot
                previous = (slot.key, slot.generation) if slot.key is not None else None
                if slot.key is not None:
                    if self._by_key.get(slot.key) is not slot:
                        raise RuntimeError('Victim mapping changed while reserved')
                    del self._by_key[slot.key]
                    self.stats['evictions'] += 1
                slot.key = ticket.key
                slot.generation += 1
                slot.transfer = token
                self._by_key[ticket.key] = slot
                self._touch(slot)
                if ticket.speculative:
                    self._speculative_token = token
                    self.last_prefetch_submission = (ticket.key, slot.generation, token)
                    self.stats['prefetch_started'] += 1
                self._rollback_locked(ticket)
        except BaseException as error:
            with self._metadata_lock:
                self.poisoned = self._untracked_transfer = True
                if self._starting.get(ticket.key) is ticket:
                    self._rollback_locked(ticket, error)
            raise
        finally:
            self._submission_lock.release()
        if previous is not None and self.eviction_callback is not None:
            self.eviction_callback(*previous)
        return True

    def prefetch(self, key, *, protected=()):
        key = _key(key)
        protected = frozenset(_key(x) for x in protected)
        if not self._metadata_lock.acquire(blocking=False):
            return False
        ticket = None
        try:
            self._check_open_locked()
            if (self._demand_waiters or not self._batch_ready_locked()
                    or key in self._starting or key in self._by_key
                    or (self._speculative_token is not None and not self._speculative_token.query())):
                return False
            ticket = self._reserve_locked(key, protected | self._active_demand, True)
            if ticket is None:
                self.stats['prefetch_skipped'] += 1
                return False
        finally:
            self._metadata_lock.release()
        try:
            self._drain_victim(ticket)
            return self._submit_reserved(ticket)
        except BaseException as error:
            with self._metadata_lock:
                self.poisoned = True
                if self._starting.get(key) is ticket:self._rollback_locked(ticket, error)
            raise

    def acquire(self, key, *, protected=()):
        self._model();key = _key(key)
        protected = frozenset(_key(x) for x in protected)
        counted_miss = False
        with self._metadata_lock:
            self._check_open_locked();self._demand_waiters += 1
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
                            if ticket is None:raise CacheBusy('No unpinned slot for native demand')
                            self.stats['demand_misses'] += 1
                            counted_miss = True
                        else:
                            if not counted_miss:self.stats['demand_hits'] += 1
                            transfer = slot.transfer
                            if not counted_miss and transfer is not None and not transfer.query():
                                self.stats['demand_inflight_hits'] += 1
                            slot.pins += 1
                            self._touch(slot)
                            index = next(i for i,x in enumerate(self._slots) if x is slot)
                            lease = ExpertLease(key, slot.value, index, slot.generation, self)
                if wait_ticket is not None:
                    wait_ticket.ready.wait()
                    if wait_ticket.error is not None:raise RuntimeError('Concurrent submission failed') from wait_ticket.error
                    continue
                if ticket is not None:
                    try:
                        self._drain_victim(ticket)
                        self._submit_reserved(ticket)
                    except BaseException as error:
                        with self._metadata_lock:
                            self.poisoned = True
                            if self._starting.get(key) is ticket:self._rollback_locked(ticket, error)
                        raise
                    continue
                try:
                    if transfer is not None:transfer.synchronize()
                    with self._metadata_lock:
                        self._check_open_locked()
                        if transfer is not None and slot.transfer is transfer:
                            slot.transfer = None;self.stats['transfer_waits'] += 1
                    return lease
                except BaseException:
                    with self._metadata_lock:
                        self.poisoned = True
                        # No caller received this lease, so no GPU consumer can
                        # legitimately use it. Keep transfer references for abort.
                        slot.pins -= 1
                    raise
        finally:
            with self._metadata_lock:self._demand_waiters -= 1

    def release(self, lease, completion):
        self._model()
        with self._metadata_lock:
            self._check_open_locked();self._release(lease,completion)

    def release_after_poison(self, lease, completion):
        self._model()
        with self._metadata_lock:
            if self.closed or not self.poisoned:raise RuntimeError('Expected a poisoned open cache')
            self._release(lease,completion)

    def _finish(self, abort):
        self._model()
        with self._metadata_lock:
            if self.closed:raise RuntimeError('Cache already closed')
            if self._starting or self._demand_active or any(s.pins for s in self._slots):
                raise CacheBusy('Submission, native batch or lease still active')
            if not abort:self._check_open_locked()
            self._closing=True
            if abort:self.poisoned=True
            work=[(s,s.transfer,tuple(s.fences)) for s in self._slots]
        try:
            for _,transfer,fences in work:
                if transfer is not None:transfer.synchronize()
                for fence in fences:fence.synchronize()
            close=getattr(self.transport,'abort' if abort else 'close',None)
            if self._untracked_transfer and abort and not callable(close):
                raise RuntimeError('Transport cannot drain an untracked failed submission')
            if callable(close):close()
            with self._metadata_lock:
                for slot,_,_ in work:slot.transfer=None;slot.fences.clear()
                self._untracked_transfer=False;self.closed=True
        except BaseException:
            with self._metadata_lock:self.poisoned=True
            raise

    def close(self):return self._finish(False)
    def abort(self):return self._finish(True)
