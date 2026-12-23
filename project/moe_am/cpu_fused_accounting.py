"""Opt-in demand attribution using the generation protected by its live lease.

The ordinary resident snapshot and concrete cache acquire are unchanged. A
returned lease already pins that exact slot generation, so origin lookup and
used-origin accounting need not look the slot up twice under its metadata
lock. No model, predictor, LRU, queue, history or device capacity is changed.
"""
from contextlib import contextmanager
import threading
import time


def _acquire(request_ref,key,*,protected=()):
    from .local_prefetch_13g_runtime import _step
    from . import cpu_background_runtime as background
    request=request_ref()
    if request is None or request.retired or threading.get_ident()!=request.owner:
        raise RuntimeError('Expired model cache callback')
    cache=request.cache;step=_step(request.observer)
    before=cache.resident(key)
    started=time.perf_counter_ns()
    # Resolve the same scoped concrete class as the reference callback, not
    # cache.acquire (which is this request callback after installation).
    # No accounting condition or metadata lock is held during this operation.
    lease=background.ConcurrentExpertSlotCache.acquire(cache,key,protected=protected)
    arbiter=request.arbiter
    with arbiter.condition:
        generation=lease._generation
        origin=arbiter._origin_locked(key,generation)
        # Retain the reference receipt boundary: acquire plus origin parsing,
        # excluding event construction/publication and notification below.
        elapsed_ns=time.perf_counter_ns()-started
        arbiter.demand_events.append({'phase':'prefill' if step is None else 'decode','step':step,
            'layer':key[0],'expert':key[1],'state_before_acquire':before,
            'acquire_wall_ns':elapsed_ns,'prefetch_origin':origin})
        if origin is not None:arbiter.used_origins.add((key,generation))
        if arbiter.pending:arbiter.condition.notify()
    return lease


@contextmanager
def installed():
    """Enter before request callbacks are installed; own no request resources.

    The background class reference is read at each acquire, so existing
    fast/stream/cache subclasses remain authoritative. Nesting and exceptions
    restore the previous callback; live requests must finish within the scope.
    Import and installation remain Torch/CUDA-lazy.
    """
    from . import cpu_background_runtime as background
    previous=background._acquire
    background._acquire=_acquire
    try:yield
    finally:background._acquire=previous
