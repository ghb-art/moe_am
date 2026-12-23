"""One generation-checked request over an engine's homogeneous slot pools.

The cache facade only routes operations; it allocates no expert storage. The
native dispatch still owns the actual IDs, weights and arithmetic. A request
must be retired through its engine after the caller proves external drain.
"""
from __future__ import annotations

from collections import ChainMap
from types import MappingProxyType
import weakref

from .expert_cache_runtime import ExpertSlotCache


class RequestSession:
    def __init__(self, engine, request_id, generation):
        self._engine_ref = weakref.ref(engine)
        self.request_id, self.generation = request_id, generation
        self._handles = {}
        self._retired = False
        self._cache = RequestCache(self)

    @property
    def retired(self):
        return self._retired

    @property
    def cache(self):
        self._engine()._validate_session(self, allow_poison=True)
        return self._cache

    def _engine(self):
        engine = self._engine_ref()
        if engine is None:
            raise RuntimeError('Request engine no longer exists')
        return engine

    @property
    def pool_caches(self):
        self._engine()._validate_session(self, allow_poison=True)
        return MappingProxyType({key: handle.cache for key, handle in self._handles.items()})

    def cache_for_layer(self, layer_id):
        engine = self._engine()
        engine._validate_session(self, allow_poison=True)
        pool_key = engine.descriptor.layout_for(layer_id).pool_key
        return self._handles[pool_key].cache

    def finish(self, *, drain_predictor):
        return self._engine().end_request(self, drain_predictor=drain_predictor)

    def abort(self, *, drain_predictor):
        return self._engine().abort_request(self, drain_predictor=drain_predictor)

    def _retire(self):
        self._handles.clear()
        self._retired = True


class RequestCache(ExpertSlotCache):
    """LRU facade retaining the original pools as actual ExpertLease owners.

    Subclassing supports existing ``isinstance(ExpertSlotCache)`` consumers.
    The homogeneous cache constructor is intentionally not called. Operations
    use a real pool cache; no base-class allocation/selection routine may be
    invoked on this facade. Exact-type audits should use cache_for_layer().
    """
    def __init__(self, session):
        self._session_ref = weakref.ref(session)
        self._final_stats = None

    def _session(self, *, healthy=False):
        session = self._session_ref()
        if session is None:
            raise RuntimeError('Request cache session no longer exists')
        engine = session._engine()
        engine._validate_session(session, allow_poison=not healthy)
        return session, engine

    def _caches(self):
        session, _ = self._session()
        # A poisoned transaction may have retired an earlier pool before a
        # later pool rejected retirement. Retain and drain the remaining ones.
        return tuple(handle._cache for handle in session._handles.values()
                     if handle._cache is not None)

    @property
    def _owner_thread(self):
        return self._session()[1]._owner_thread

    @property
    def _slots(self):
        return tuple(slot for cache in self._caches() for slot in cache._slots)

    @property
    def _by_key(self):
        return ChainMap(*(cache._by_key for cache in self._caches()))

    @property
    def stats(self):
        if self._final_stats is not None:
            return dict(self._final_stats)
        result = {}
        for cache in self._caches():
            for name, count in cache.stats.items():
                result[name] = result.get(name, 0) + count
        return result

    @property
    def poisoned(self):
        return self._session()[1].poisoned

    @poisoned.setter
    def poisoned(self, value):
        if value is not True:
            raise RuntimeError('Request cache poison cannot be cleared')
        self._session()[1]._poison()

    @property
    def closed(self):
        session = self._session_ref()
        if session is None or session.retired:
            return True
        return all(cache.closed for cache in self._caches())

    @property
    def _untracked_transfer(self):
        return any(cache._untracked_transfer for cache in self._caches())

    @property
    def payload_bytes(self):
        return self._session()[1].payload_bytes

    @property
    def cache_budget_bytes(self):
        return sum(cache.cache_budget_bytes for cache in self._caches())

    @property
    def slot_bytes(self):
        caches = self._caches()
        if len(caches) != 1:
            raise RuntimeError('A heterogeneous cache has no single slot_bytes')
        return caches[0].slot_bytes

    @property
    def transport(self):
        caches = self._caches()
        if len(caches) != 1:
            raise RuntimeError('Use a layer/pool transport for a heterogeneous cache')
        return caches[0].transport

    def _check(self):
        self._session(healthy=True)
        if self.closed:
            raise RuntimeError('Request cache is closed')

    def _route(self, key, protected=(), *, healthy=True):
        session, engine = self._session(healthy=healthy)
        key = engine.descriptor.validate_key(key)
        pool_key = engine.descriptor.layout_for(key[0]).pool_key
        cache = session._handles[pool_key].cache
        pool_protected = []
        for other in protected:
            other = engine.descriptor.validate_key(other)
            if engine.descriptor.layout_for(other[0]).pool_key == pool_key:
                pool_protected.append(other)
        if len(set(pool_protected)) > len(cache._slots):
            raise ValueError('Protected native demand exceeds its compatible pool capacity')
        return cache, key, tuple(pool_protected)

    def acquire(self, key, *, protected=()):
        cache, key, protected = self._route(key, protected)
        try:
            return cache.acquire(key, protected=protected)
        except BaseException:
            if cache.poisoned:
                self.poisoned = True
            raise

    def prefetch(self, key, *, protected=()):
        cache, key, protected = self._route(key, protected)
        try:
            return cache.prefetch(key, protected=protected)
        except BaseException:
            if cache.poisoned:
                self.poisoned = True
            raise

    def _lease_owner(self, lease, *, healthy):
        session, engine = self._session(healthy=healthy)
        cache, _, _ = self._route(getattr(lease, 'key', None), healthy=healthy)
        if getattr(lease, '_owner', None) is not cache:
            raise ValueError('Expert lease belongs to a different request or pool')
        return cache

    def release(self, lease, completion):
        self._lease_owner(lease, healthy=True).release(lease, completion)

    def release_after_poison(self, lease, completion):
        cache = self._lease_owner(lease, healthy=False)
        if not self.poisoned:
            raise RuntimeError('Recovery release requires a poisoned engine')
        cache.poisoned = True
        cache.release_after_poison(lease, completion)

    def close(self):
        session, engine = self._session(healthy=True)
        engine._drain_caches(session, abort=False)

    def abort(self):
        session, engine = self._session()
        engine._poison()
        engine._drain_caches(session, abort=True)
