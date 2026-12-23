"""Independent diagnostic accounting for physical prefetch copy lifetimes.

Only install in the separately run diagnostic.  A copy is identified by its
physical slot, monotonically increasing slot generation and expert key.  No
CUDA work, additional transfer, or blocking GPU synchronization is introduced.
"""
from contextlib import contextmanager
import threading
from unittest.mock import patch


class CopyLedger:
    def __init__(self):
        self.lock = threading.RLock()
        self.copies = {}
        self.events = []
        self.current_request = None
        self.slot_indices = {}

    def begin(self, request_id):
        with self.lock:
            if self.current_request is not None:
                raise RuntimeError('Nested diagnostic request')
            self.current_request = request_id
            self.events = []
            self.slot_indices = {}

    def slot_index(self, cache, slot):
        with self.lock:
            if not self.slot_indices:
                self.slot_indices = {id(value): i for i, value in enumerate(cache._slots)}
            index = self.slot_indices.get(id(slot))
            if index is None or cache._slots[index] is not slot:
                raise RuntimeError('Unknown physical slot')
            return index

    def register(self, slot, generation, key, physical_copy_id):
        with self.lock:
            if self.current_request is None:
                raise RuntimeError('Copy outside diagnostic request')
            ident = (int(slot), int(generation), tuple(key))
            if ident in self.copies:
                raise RuntimeError('Reused physical copy generation')
            row = {'slot': ident[0], 'generation': ident[1], 'layer': key[0],
                   'expert': key[1], 'request_id': self.current_request,
                   'physical_copy_id': int(physical_copy_id), 'used': False,
                   'evicted': False}
            self.copies[ident] = row
            # New generation may be registered just before the old eviction
            # callback: defer replacing active slot until the callback.
            self.events.append({'event': 'prefetch_copy', **row})

    def demand(self, slot, generation, key):
        with self.lock:
            ident = (int(slot), int(generation), tuple(key))
            row = self.copies.get(ident)
            if row is not None:
                if row['evicted']:
                    raise RuntimeError('Demand reached an already evicted generation')
                row['used'] = True
                self.events.append({'event': 'demand_use', 'slot': ident[0],
                    'generation': ident[1], 'layer': key[0], 'expert': key[1]})

    def evict(self, slot, generation, key):
        with self.lock:
            ident = (int(slot), int(generation), tuple(key))
            row = self.copies.get(ident)
            if row is not None:
                if row['evicted']:
                    raise RuntimeError('Repeated generation eviction')
                row['evicted'] = True
                self.events.append({'event': 'eviction', 'slot': ident[0],
                    'generation': ident[1], 'layer': key[0], 'expert': key[1],
                    'used_before_eviction': row['used']})

    def finish(self, snapshot, physical_count):
        with self.lock:
            if self.current_request is None or not isinstance(snapshot, dict):
                raise RuntimeError('Missing drained expert snapshot')
            added = [r for r in self.copies.values() if r['request_id'] == self.current_request]
            if len(added) != physical_count:
                raise RuntimeError('Physical copy count mismatch')
            slots = snapshot['slots']
            for (index, generation, key), row in self.copies.items():
                if not row['evicted']:
                    if index >= len(slots):
                        raise RuntimeError('Missing physical slot')
                    resident_key, resident_generation, _ = slots[index]
                    if tuple(resident_key or ()) != key or resident_generation != generation:
                        raise RuntimeError('Unobserved physical eviction or generation mismatch')
            result = {'request_id': self.current_request, 'events': self.events,
                'physical_prefetch_copies': physical_count,
                'snapshot_verified_after_drain': True}
            self.current_request = None
            self.events = []
            return result

    def summary(self):
        with self.lock:
            if self.current_request is not None:
                raise RuntimeError('Cannot summarize undrained request')
            rows = []
            for row in self.copies.values():
                row = dict(row)
                row['status'] = ('used' if row['used'] else
                    'evicted_unused' if row['evicted'] else 'unresolved_resident')
                rows.append(row)
            return {'diagnostic_only': True, 'copies': rows,
                    'resident_unused_is_not_waste': True,
                    'completion_evidence': 'successful full request drain and verified physical copy count'}


@contextmanager
def installed(ledger):
    """Trace only while diagnostic worker runs; do not install in formal timing."""
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .cpu_background_runtime import BackgroundArbiter
    from .wildchat_ready_probe import ReadinessRecorder
    tls = threading.local()
    original_copy = ReadinessRecorder.register_copy
    original_submit = ConcurrentExpertSlotCache._submit_reserved
    original_demand = BackgroundArbiter.record_demand
    original_eviction = BackgroundArbiter.record_eviction

    def copy(recorder, cache, values, key, token, record_index):
        original_copy(recorder, cache, values, key, token, record_index)
        item = recorder.copy_refs[-1]
        ledger.register(item['slot_index'], item['generation'], key, record_index)

    def submit(cache, ticket):
        if getattr(tls, 'slot', None) is not None:
            raise RuntimeError('Nested physical slot submission')
        tls.slot = ticket.slot
        try:
            return original_submit(cache, ticket)
        finally:
            tls.slot = None

    def demand(arbiter, step, layer, expert, state, elapsed_ns, *, origin=None):
        # Existing caller holds a lease while record_demand runs; the exact
        # generation therefore cannot be replaced before this observation.
        original_demand(arbiter, step, layer, expert, state, elapsed_ns, origin=origin)
        cache = arbiter.cache
        with cache._metadata_lock:
            slot = cache._by_key.get((layer, expert))
            if slot is None:
                raise RuntimeError('Demand lease lost its slot')
            index = ledger.slot_index(cache, slot)
            ledger.demand(index, slot.generation, (layer, expert))

    def eviction(arbiter, key, generation):
        original_eviction(arbiter, key, generation)
        slot = getattr(tls, 'slot', None)
        if slot is None:
            raise RuntimeError('Eviction callback outside physical submission')
        index = ledger.slot_index(arbiter.cache, slot)
        ledger.evict(index, generation, key)

    with patch.object(ReadinessRecorder, 'register_copy', copy), \
         patch.object(ConcurrentExpertSlotCache, '_submit_reserved', submit), \
         patch.object(BackgroundArbiter, 'record_demand', demand), \
         patch.object(BackgroundArbiter, 'record_eviction', eviction):
        yield
