"""Architecture-aware owner of one or more persistent expert slot pools.

Only supplied physical storage is owned here. Allocation, source pinning,
model dispatch and external GPU/actor drain belong to the backend/caller.
Request retirement is transactional: no pool may be borrowed for a later
request while any pool from the current request has unknown work.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
import weakref

from .architecture_contracts import ArchitectureDescriptor
from .expert_cache_runtime import CacheBusy
from .persistent_expert_slots import PersistentExpertSlots
from .request_session import RequestSession


@dataclass(frozen=True)
class PoolResources:
    slots: tuple
    transport_factory: object
    close_resources: object = None
    cache_budget_bytes: int | None = None

    def __post_init__(self):
        object.__setattr__(self, 'slots', tuple(self.slots))
        if not self.slots or not callable(self.transport_factory):
            raise ValueError('Pool needs physical slots and a transport factory')
        if self.close_resources is not None and not callable(self.close_resources):
            raise TypeError('Pool resource closer must be callable')
        if (self.cache_budget_bytes is not None and
                (type(self.cache_budget_bytes) is not int or self.cache_budget_bytes < 0)):
            raise ValueError('Pool cache budget must be nonnegative integer bytes')


def _storage_markers(slot):
    for part in slot if isinstance(slot, (tuple, list)) else (slot,):
        storage_method = getattr(part, 'untyped_storage', None)
        if callable(storage_method):
            storage = storage_method()
            yield ('storage', str(part.device), storage.data_ptr())
        else:
            yield ('object', id(part))


class ExpertCacheEngine:
    def __init__(self, descriptor, pool_resources, *, plan=None):
        if not isinstance(descriptor, ArchitectureDescriptor):
            raise TypeError('An inspected architecture descriptor is required')
        if not descriptor.capabilities.lru:
            raise ValueError('The architecture has no implemented LRU execution capability')
        layouts = {layer.expert_layout.pool_key: layer.expert_layout
                   for layer in descriptor.moe_layers}
        resources = dict(pool_resources)
        if set(resources) != set(layouts):
            raise ValueError('Pool resources must exactly cover the architecture layouts')
        seen = set()
        for key, resource in resources.items():
            if not isinstance(resource, PoolResources):
                raise TypeError('Each layout requires an explicit PoolResources')
            layers = tuple(layer for layer in descriptor.moe_layers
                           if layer.expert_layout.pool_key == key)
            minimum = max(layer.max_live_experts for layer in layers)
            total = sum(layer.num_experts for layer in layers)
            if not minimum <= len(resource.slots) <= total:
                raise ValueError('Pool capacity fails native protected-demand admission')
            if (resource.cache_budget_bytes is not None
                    and resource.cache_budget_bytes < len(resource.slots) * layouts[key].payload_bytes):
                raise ValueError('Physical pool payload exceeds its declared byte budget')
            for slot in resource.slots:
                for marker in _storage_markers(slot):
                    if marker in seen:
                        raise ValueError('Physical expert storage aliases across slots or pools')
                    seen.add(marker)
        if plan is not None:
            from .expert_capacity import CapacityPlan
            if not isinstance(plan, CapacityPlan):
                raise TypeError('An admitted CapacityPlan is required')
            expected = {key: len(resource.slots) for key, resource in resources.items()}
            if dict(plan.slot_counts) != expected:
                raise ValueError('Physical pool counts differ from the admitted capacity plan')
            planned = {pool.pool_key: pool for pool in plan.pools}
            if set(planned) != set(layouts) or any(
                    planned[key].slot_bytes != layouts[key].payload_bytes for key in layouts):
                raise ValueError('Physical layouts differ from the admitted capacity plan')
            for key, pool in planned.items():
                layers = tuple(layer for layer in descriptor.moe_layers
                               if layer.expert_layout.pool_key == key)
                if (pool.layers != tuple(layer.layer_id for layer in layers)
                        or pool.min_slots != max(layer.max_live_experts for layer in layers)
                        or pool.expert_count != sum(layer.num_experts for layer in layers)):
                    raise ValueError('Admitted pool geometry differs from the current architecture')
        self.descriptor = descriptor
        self._owner_thread = threading.get_ident()
        self._pools = {
            key: PersistentExpertSlots(
                resources[key].slots, slot_bytes=layout.payload_bytes,
                cache_budget_bytes=(resources[key].cache_budget_bytes
                    if resources[key].cache_budget_bytes is not None
                    else len(resources[key].slots) * layout.payload_bytes),
                transport_factory=resources[key].transport_factory,
                close_resources=resources[key].close_resources)
            for key, layout in sorted(layouts.items())}
        self._active = None
        self._generation = 0
        self._poisoned = False
        self._closed = False
        self._model_ref = None
        self._model_bound = False
        self.requests_completed = self.requests_aborted = 0

    def _owner(self):
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError('Expert-cache engine must stay on its owner thread')

    @property
    def active_request(self):
        self._owner()
        return self._active

    @property
    def bound_model(self):
        """Identity-only owner binding; the cache never keeps a model alive."""
        self._owner()
        return None if self._model_ref is None else self._model_ref()

    def bind_model(self, model):
        """Bind the inspected native model before requests; never change owner.

        Repeating the exact existing binding is harmless, including during a
        request. A previously unbound engine cannot bind after its first
        generation. An expired weak owner cannot be replaced by another model.
        """
        self._owner()
        if self._closed:
            raise RuntimeError('Closed engine cannot bind a model')
        if self._model_bound:
            if self.bound_model is model:
                return
            raise RuntimeError('Expert-cache model binding is immutable')
        if self._generation:
            raise RuntimeError('Bind the inspected model before the first request')
        try:
            reference = weakref.ref(model)
        except TypeError as error:
            raise TypeError('Model binding requires a weak-referenceable owner') from error
        self._model_ref = reference
        self._model_bound = True

    @property
    def closed(self):
        return self._closed

    @property
    def poisoned(self):
        self._owner()
        if any(pool.poisoned for pool in self._pools.values()):
            self._poisoned = True
        return self._poisoned

    @property
    def payload_bytes(self):
        return sum(pool.payload_bytes for pool in self._pools.values())

    @property
    def slot_count(self):
        return sum(pool.slot_count for pool in self._pools.values())

    def _poison(self):
        self._owner()
        self._poisoned = True
        for pool in self._pools.values():
            pool._poisoned = True
            handle = pool.active_request
            if handle is not None and handle._cache is not None:
                handle._cache.poisoned = True

    def _validate_session(self, session, *, allow_poison=False):
        self._owner()
        if (self._closed or not isinstance(session, RequestSession)
                or session._engine_ref() is not self or session is not self._active
                or session.generation != self._generation or session.retired):
            raise RuntimeError('Stale, foreign or retired multi-pool request')
        if self.poisoned and not allow_poison:
            raise RuntimeError('Poisoned expert-cache engine cannot execute')

    def begin_request(self, request_id, *, policy='cold'):
        self._owner()
        if (self._closed or self.poisoned or self._active is not None):
            raise RuntimeError('Engine is closed, poisoned, or already has an active request')
        if self._model_bound and self.bound_model is None:
            self._poison()
            raise RuntimeError('Bound native model owner no longer exists')
        if not isinstance(request_id, str) or not request_id:
            raise ValueError('A nonempty request ID is required')
        if policy != 'cold':
            raise ValueError('Only verified cold metadata reset is implemented')
        self._generation += 1
        session = RequestSession(self, request_id, self._generation)
        self._active = session
        try:
            for key, pool in self._pools.items():
                session._handles[key] = pool.begin_request(request_id)
        except BaseException:
            # A failing factory may own untracked work. Keep every begun pool
            # and physical slot alive for explicit teardown; never retry here.
            self._poison()
            raise
        return session

    def _no_leases(self, session):
        for handle in session._handles.values():
            if handle._cache is not None:
                PersistentExpertSlots._require_no_leases(handle._cache)

    def _proof(self, drain_predictor):
        if not callable(drain_predictor):
            raise TypeError('An explicit external drain proof is required')
        try:
            if drain_predictor() is not True:
                raise RuntimeError('External drain must return explicit True')
        except BaseException:
            self._poison()
            raise

    def _drain_caches(self, session, *, abort):
        self._validate_session(session, allow_poison=abort)
        self._no_leases(session)
        try:
            for handle in session._handles.values():
                cache = handle._cache
                if cache is not None and not cache.closed:
                    cache.abort() if abort else cache.close()
            for handle in session._handles.values():
                if handle._cache is not None:
                    PersistentExpertSlots._require_drained_cache(handle._cache)
        except BaseException:
            self._poison()
            raise

    def _retire(self, session, *, abort):
        # All pools have complete close/fence proof before *any* pool retires.
        stats = session._cache.stats
        try:
            for key, handle in session._handles.items():
                if handle._cache is not None:
                    method = self._pools[key].abort_request if abort else self._pools[key].end_request
                    method(handle, drain_predictor=lambda: True)
        except BaseException:
            self._poison()
            raise
        if any(not pool._safe_to_release for pool in self._pools.values()):
            self._poison()
            raise RuntimeError('Partial request initialization has no complete drain proof')
        session._cache._final_stats = stats
        session._retire()
        self._active = None
        if abort:
            self.requests_aborted += 1
        else:
            self.requests_completed += 1

    def end_request(self, session, *, drain_predictor):
        self._validate_session(session)
        self._no_leases(session)
        self._proof(drain_predictor)
        self._no_leases(session)
        self._drain_caches(session, abort=False)
        self._retire(session, abort=False)

    def abort_request(self, session, *, drain_predictor):
        self._validate_session(session, allow_poison=True)
        self._poison()
        self._no_leases(session)
        self._proof(drain_predictor)
        self._drain_caches(session, abort=True)
        self._retire(session, abort=True)

    def close(self):
        self._owner()
        if self._closed:
            raise RuntimeError('Expert-cache engine is already closed')
        if self._active is not None or any(not pool._safe_to_release for pool in self._pools.values()):
            raise RuntimeError('Active or unknown request work prevents engine close')
        try:
            for pool in self._pools.values():
                if not pool.closed:
                    pool.close()
        except BaseException:
            self._poison()
            raise
        self._closed = True
        self._model_ref = None
        self._model_bound = False

    def audit(self):
        self._owner()
        return {'closed': self.closed, 'poisoned': self.poisoned,
            'generation': self._generation, 'requests_completed': self.requests_completed,
            'requests_aborted': self.requests_aborted,
            'active_request': None if self._active is None else self._active.request_id,
            'physical_pool_count': len(self._pools), 'payload_bytes': self.payload_bytes,
            'resident_payload_bytes': sum(pool.payload_bytes for pool in self._pools.values()
                                          if not pool.closed),
            'model_bound': self.bound_model is not None,
            'pools': {key: {'slot_count': pool.slot_count, 'slot_bytes': pool.slot_bytes,
                'payload_bytes': pool.payload_bytes, 'closed': pool.closed,
                'slot_object_ids': list(pool.slot_identities)}
                for key, pool in self._pools.items()}}
