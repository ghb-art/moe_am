"""Opt-in owner-only acquisition while a background request is in prefill.

No prediction is published before the first length-one decode forward. During
that interval the background cache can use the same layer-local victim choice
without creating submission tickets. The request's original cache object,
callbacks, stream handoff, leases, fences and payload remain unchanged.

Install inside ``prefetch_cache_fast.installed`` and before constructing a
background request. The first decode root hook restores the inherited path
*before* that hook publishes its first predictor message. This module neither
allocates a Tensor/Event nor changes the LRU or prediction policy.
"""
from contextlib import contextmanager

from .expert_cache_runtime import CacheBusy, ExpertLease, ExpertSlotCache, _key
from .prefetch_cache_fast import physical_index


def _quiet(cache):
    """A phase-boundary check, never an event wait or readiness poll."""
    cache._model()
    arbiter = cache.coordinator
    with arbiter.condition:
        if (arbiter.pending or arbiter.events or arbiter.inflight is not None
                or arbiter._admitted is not None or arbiter.stopping or arbiter.closed
                or arbiter.error is not None):
            raise RuntimeError('Prefill specialization requires no predictor submissions')
        with cache._metadata_lock:
            cache._check_open_locked()
            if (cache._starting or cache._busy_slots or cache._demand_waiters
                    or cache._demand_active or cache._active_demand
                    or any(slot.pins for slot in cache._slots)
                    or getattr(cache, '_two_copy_pending', 0)
                    or getattr(cache, '_two_copy_tokens', ())
                    or cache._speculative_token is not None
                    or cache._submission_lock.locked()):
                raise RuntimeError('Prefill specialization found an active cache submission')


def start_prefill(cache):
    if hasattr(cache, '_serial_prefill_phase'):
        raise RuntimeError('Prefill specialization installed twice on one request')
    _quiet(cache)
    cache._serial_prefill_phase = True
    cache.stats['serial_prefill_acquires'] = 0
    cache.stats['serial_prefill_misses'] = 0
    cache.stats['serial_prefill_decode_transitions'] = 0


def finish_prefill(cache):
    if getattr(cache, '_serial_prefill_phase', False):
        try:
            _quiet(cache)
            cache._serial_prefill_phase = False
            cache.stats['serial_prefill_decode_transitions'] += 1
        except BaseException:
            cache.poisoned = True
            raise


def acquire_prefill(cache, key, *, protected=()):
    """Owner-only equivalent of one unopposed concurrent demand acquisition."""
    cache._model()
    cache._check_open_locked()
    if getattr(cache, '_serial_prefill_phase', False) is not True:
        raise RuntimeError('Owner-only acquire used outside prefill')
    key = _key(key)
    cache.layer_capacity(key[0])
    protected = frozenset(_key(x) for x in protected) | cache._active_demand
    pinned = False
    slot = None
    try:
        cache.stats['serial_prefill_acquires'] += 1
        slot = cache._by_key.get(key)
        if slot is None:
            # Resident physical layer1 must retain all64 mappings. A missing
            # one is an invariant failure, never an invitation to reload it.
            if key[0] == 1 and callable(getattr(cache, 'verify_resident', None)):
                raise RuntimeError('Resident layer1 mapping disappeared during prefill')
            ready, fallback = cache._layer_best_victims(key[0], protected, ())
            slot = ready if ready is not None else fallback
            if slot is None:
                raise CacheBusy('No unpinned layer-local slot for native demand')
            cache.stats['demand_misses'] += 1
            cache.stats['serial_prefill_misses'] += 1
            if slot.transfer is not None:
                slot.transfer.synchronize()
                slot.transfer = None
                cache.stats['transfer_waits'] += 1
            for fence in slot.fences:
                fence.synchronize()
            slot.fences.clear()
            previous = None if slot.key is None else (slot.key, slot.generation)
            # BackgroundRequest deliberately replaces the instance _start
            # with a rejecting identity sentinel. Do not invoke that sentinel
            # or bind a different per-request callback. The base implementation
            # performs exactly the demand copy + mapping/generation commit.
            ExpertSlotCache._start(cache, key, slot)
            if previous is not None and cache.eviction_callback is not None:
                cache.eviction_callback(*previous)
        else:
            cache.stats['demand_hits'] += 1
            if slot.transfer is not None and not slot.transfer.query():
                cache.stats['demand_inflight_hits'] += 1
        index = physical_index(cache, slot)
        slot.pins += 1
        pinned = True
        transfer = slot.transfer
        retained = transfer is not None and cache._retain_or_finish_transfer(transfer)
        if transfer is not None and not retained and slot.transfer is transfer:
            slot.transfer = None
            cache.stats['transfer_waits'] += 1
        cache._touch(slot)
        return ExpertLease(key, slot.value, index, slot.generation, cache)
    except CacheBusy:
        raise
    except BaseException:
        cache.poisoned = True
        if pinned:
            slot.pins -= 1
        raise


@contextmanager
def installed(enabled=True):
    """Specialize only predictor-free prefill; restore all bindings on exit."""
    if type(enabled) is not bool:
        raise ValueError('Expected an explicit prefill specialization flag')
    if not enabled:
        yield None
        return
    from . import cpu_background_runtime as background
    from .cpu_stream_cache import StreamConcurrentExpertSlotCache
    from .local_single_async import SingleDecodeObserver
    old_acquire = StreamConcurrentExpertSlotCache.acquire
    old_install = background.BackgroundRequest.install_callbacks
    old_pre = SingleDecodeObserver._pre
    metrics = dict(requests=0, decode_transitions=0,
                   new_GPU_or_pinned_storage_bytes=0,
                   native_cache_callbacks_unchanged=True)

    def acquire(cache, key, *, protected=()):
        if getattr(cache, '_serial_prefill_phase', False):
            return acquire_prefill(cache, key, protected=protected)
        return old_acquire(cache, key, protected=protected)

    def install_callbacks(request):
        old_install(request)
        start_prefill(request.cache)
        metrics['requests'] += 1

    def pre(observer, module, args, kwargs):
        # This executes before the original root hook changes phase and
        # publishes begin(). It also permits the independent smoke observer:
        # the first observer performs the transition, later ones see False.
        if observer.calls == 1:
            context = vars(module).get('_gamma_13g_lru_context')
            cache = None if context is None else context.cache
            if cache is not None and getattr(cache, '_serial_prefill_phase', False):
                finish_prefill(cache)
                metrics['decode_transitions'] += 1
        return old_pre(observer, module, args, kwargs)

    StreamConcurrentExpertSlotCache.acquire = acquire
    background.BackgroundRequest.install_callbacks = install_callbacks
    SingleDecodeObserver._pre = pre
    try:
        yield metrics
    finally:
        StreamConcurrentExpertSlotCache.acquire = old_acquire
        background.BackgroundRequest.install_callbacks = old_install
        SingleDecodeObserver._pre = old_pre
