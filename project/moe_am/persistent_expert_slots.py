"""Keep physical expert storage while replacing each request's cache metadata.

No tensor library is imported and no storage is allocated here.  The caller
allocates the slots once, accounts for their payload and all other memory, and
supplies a fresh transport for each request.  Each request gets an exact
``ExpertSlotCache``; its cold metadata cannot report old slot contents as hits.

The engine and request cache share one owner thread.  Ending a model forward
does not end a request: the caller must first drain its predictor and seal its
sink, then supply an explicit synchronous proof callable to ``end_request``.
That callable must return exactly ``True``.  Cache fences still drain normally.
Failures never authorize another request, even after a successful abort.
"""
from __future__ import annotations

import threading
import weakref

from .expert_cache_runtime import CacheBusy, ExpertSlotCache


class ExpertSlotRequest:
    """Generation-checked request handle; it does not own the engine.

    ``cache`` is the original cache object, suitable for existing forward
    contexts.  It is available only while this handle is the active request.
    On successful end/abort the handle drops its cache reference and the closed
    cache drops its slot/mapping/transport references.  Retaining completed
    handles or raw closed caches cannot keep physical slots alive.  External
    slot aliases and lease objects remain the caller's responsibility.
    """

    __slots__ = ('_engine_ref', '_generation', '_request_id', '_cache', '__weakref__')

    def __init__(self, engine, generation, request_id, cache):
        self._engine_ref = weakref.ref(engine)
        self._generation = generation
        self._request_id = request_id
        self._cache = cache

    @property
    def generation(self):
        return self._generation

    @property
    def request_id(self):
        return self._request_id

    @property
    def cache(self):
        engine = self._engine_ref()
        if engine is None:
            raise RuntimeError('Request engine no longer exists')
        return engine._request_cache(self)


class PersistentExpertSlots:
    """Single-owner physical slot lifetime spanning sequential cold requests.

    ``transport_factory(request_id)`` constructs a new request transport; it
    must not enqueue work during construction.  ``close_resources()``, when
    supplied, synchronously closes shared resources such as streams or staging
    pools after the final request has drained.  It must not capture the engine.
    Request transport ``close`` must leave the engine's physical slots intact.

    There is no destructor, automatic reset, cache method replacement, or GPU
    synchronization assumption.  Call ``end_request`` after external work is
    drained, and ``close`` explicitly after the last request.  Unknown cleanup
    failures retain references rather than silently releasing live storage.
    """

    def __init__(self, slots, *, slot_bytes, cache_budget_bytes,
                 transport_factory, close_resources=None):
        if type(slot_bytes) is not int or slot_bytes <= 0:
            raise ValueError('slot_bytes must be a positive integer')
        if type(cache_budget_bytes) is not int or cache_budget_bytes < 0:
            raise ValueError('cache_budget_bytes must be a nonnegative integer')
        slots = tuple(slots)
        if not slots or len({id(slot) for slot in slots}) != len(slots):
            raise ValueError('At least one distinct preallocated slot is required')
        if len(slots) * slot_bytes > cache_budget_bytes:
            raise ValueError('Preallocated slot payload exceeds the cache budget')
        if not callable(transport_factory):
            raise TypeError('transport_factory must be callable')
        if close_resources is not None and not callable(close_resources):
            raise TypeError('close_resources must be callable or None')
        self._owner_thread = threading.get_ident()
        self._slots = slots
        self._slot_identities = tuple(id(slot) for slot in slots)
        self.slot_bytes = slot_bytes
        self.cache_budget_bytes = cache_budget_bytes
        self.payload_bytes = len(slots) * slot_bytes
        self._transport_factory = transport_factory
        self._close_resources = close_resources
        self._active = None
        self._generation = 0
        self._poisoned = False
        self._closed = False
        self._safe_to_release = True
        self._failed_transport = None

    def _check_owner(self):
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError('Persistent expert slots must stay on their owner thread')

    def _check_open(self):
        self._check_owner()
        if self._closed:
            raise RuntimeError('Persistent expert slots are closed')

    @property
    def slots(self):
        """Immutable physical slot tuple; empty only after successful close."""
        self._check_owner()
        return self._slots

    @property
    def slot_identities(self):
        """Original Python slot identities, useful for out-of-band audits."""
        return self._slot_identities

    @property
    def slot_count(self):
        return len(self._slot_identities)

    @property
    def closed(self):
        return self._closed

    @property
    def poisoned(self):
        self._check_owner()
        if self._active is not None:
            cache = self._active._cache
            if cache.poisoned or getattr(cache.transport, 'poisoned', False):
                self._poisoned = True
        return self._poisoned

    @property
    def active_request(self):
        self._check_owner()
        return self._active

    def _request_cache(self, request):
        self._check_open()
        if (not isinstance(request, ExpertSlotRequest)
                or request._engine_ref() is not self
                or request is not self._active
                or request._generation != self._generation
                or request._cache is None):
            raise RuntimeError('Stale or foreign expert-slot request generation')
        return request._cache

    def begin_request(self, request_id):
        """Create cold logical metadata over the same preallocated slots."""
        self._check_open()
        if self.poisoned:
            raise RuntimeError('Poisoned persistent expert slots cannot begin a request')
        if self._active is not None:
            raise RuntimeError('An expert-slot request is already active')
        self._safe_to_release = False
        transport = None
        try:
            transport = self._transport_factory(request_id)
            cache = ExpertSlotCache(self._slots, slot_bytes=self.slot_bytes,
                                    cache_budget_bytes=self.cache_budget_bytes,
                                    transport=transport)
        except BaseException:
            # The factory/validator failed before a cache can prove its fences.
            # Keep physical and transport resources for explicit process teardown.
            self._failed_transport = transport
            self._poisoned = True
            raise
        self._generation += 1
        request = ExpertSlotRequest(self, self._generation, request_id, cache)
        self._active = request
        return request

    @staticmethod
    def _require_no_leases(cache):
        if any(slot.pins for slot in cache._slots):
            raise CacheBusy('Active expert leases prevent request end or slot reuse')

    def _drain_predictor(self, drain_predictor):
        if not callable(drain_predictor):
            raise TypeError('An explicit predictor-drain proof callable is required')
        try:
            if drain_predictor() is not True:
                raise RuntimeError('Predictor drain must return explicit True evidence')
        except BaseException:
            self._poisoned = True
            raise

    @staticmethod
    def _require_drained_cache(cache):
        if (not cache.closed or cache._untracked_transfer
                or any(slot.pins or slot.transfer is not None or slot.fences
                       for slot in cache._slots)):
            raise RuntimeError('Request cache has no complete drain proof')

    def _drop_request(self, request):
        # Existing forward contexts may still own the exact closed raw cache.
        # Retire its references only after every lease/copy/reader has drained;
        # the immutable engine tuple remains the sole internal storage owner.
        cache = request._cache
        cache._by_key.clear()
        cache._slots.clear()
        cache.transport = None
        request._cache = None
        self._active = None
        self._safe_to_release = True

    def end_request(self, request, *, drain_predictor):
        """Drain a healthy request and drop metadata; never free physical slots.

        A forward context may already have successfully closed this exact
        cache.  The external predictor proof is still mandatory.  Successful
        retirement detaches closed-cache slots, mapping and transport while
        leaving its final statistics readable.  Active
        leases cause ``CacheBusy`` without ending or poisoning the request.
        """
        cache = self._request_cache(request)
        if self.poisoned:
            raise RuntimeError('Poisoned request requires abort_request, never reuse')
        self._require_no_leases(cache)
        self._drain_predictor(drain_predictor)
        self._require_no_leases(cache)
        try:
            if self.poisoned:
                raise RuntimeError('Predictor drain left a poisoned request')
            if not cache.closed:
                cache.close()
            self._require_drained_cache(cache)
            if self.poisoned:
                raise RuntimeError('Request transport is poisoned after close')
        except BaseException:
            self._poisoned = True
            raise
        self._drop_request(request)

    def abort_request(self, request, *, drain_predictor):
        """Prove failed-request cleanup for teardown, permanently forbid reuse.

        Release poisoned-cache leases with ``release_after_poison`` first.
        If a forward context already aborted and closed the cache, its retained
        drain state is checked.  Cleanup failure keeps the request references.
        """
        cache = self._request_cache(request)
        self._poisoned = True
        self._require_no_leases(cache)
        self._drain_predictor(drain_predictor)
        self._require_no_leases(cache)
        if not cache.closed:
            cache.abort()
        self._require_drained_cache(cache)
        self._drop_request(request)

    def close(self):
        """Close shared resources after all fences, then release physical slots.

        Failed cleanup retains slots and callbacks for a later close retry.
        A failed request must be explicitly aborted before closing the engine.
        A failed begin has no cache-level drain proof and remains fail-closed.
        """
        self._check_open()
        if self._active is not None:
            raise RuntimeError('End or abort the active request before engine close')
        if not self._safe_to_release:
            raise RuntimeError('Unknown work prevents physical expert-slot release')
        try:
            if self._close_resources is not None:
                self._close_resources()
        except BaseException:
            self._poisoned = True
            raise
        self._slots = ()
        self._transport_factory = None
        self._close_resources = None
        self._failed_transport = None
        self._closed = True
