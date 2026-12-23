"""Optional removal of per-access telemetry, equally for demand and prefetch.

Only callback wrappers change. Actual cache acquire/start, leases, generation,
victims, GPU readiness dependencies and physical-copy records remain intact.
Apply before request callback construction and drain requests before leaving.
Demand/origin/eviction telemetry becomes UNMEASURED; empty legacy lists must
not be reported as measured zero. Actual routed visits can be exported from
the independent native Gate capture after the measured request has completed.
"""
from contextlib import contextmanager
import threading
from . import local_prefetch_13g_runtime_v2 as runtime
from . import cpu_background_runtime as background


def plain_acquire(cache_ref,request_ref,key,*,protected=()):
    cache,request=runtime._live(cache_ref,request_ref)
    # Resolve the same current class alias as the old callback. The surrounding
    # execution scope binds the reviewed stream handoff/pooled cache variant.
    lease=runtime.ExpertSlotCache.acquire(cache,key,protected=protected)
    if request.mode=='prefetch':
        step=runtime._step(request.observer)
        if step is not None and runtime.actual_batch_ready(cache,protected):
            request.arbiter.pump(protected=protected)
    return lease


def plain_start(cache_ref,request_ref,key,slot,*,speculative=False):
    cache,request=runtime._live(cache_ref,request_ref)
    return runtime.ExpertSlotCache._start(cache,key,slot,speculative=speculative)


def background_acquire(request_ref,key,*,protected=()):
    request=request_ref()
    if request is None or request.retired or threading.get_ident()!=request.owner:
        raise RuntimeError('Expired model cache callback')
    cache=request.cache
    lease=background.ConcurrentExpertSlotCache.acquire(cache,key,protected=protected)
    # record_demand used to notify this same condition after bookkeeping.
    # Preserve that progress notification without recording a demand row.
    if request.arbiter.pending:request.arbiter.pump()
    return lease


def mark_unmeasured(request):
    request.arbiter.demand_access_log_measured=False
    request.arbiter.prefetch_origin_usage_measured=False
    request.arbiter.prefetch_evictions_measured=False


@contextmanager
def installed(enabled=True):
    if type(enabled) is not bool:raise ValueError('Expected an explicit telemetry flag')
    flags=dict(demand_access_log='unmeasured',prefetch_origin_usage='unmeasured',
        prefetch_evictions='unmeasured',physical_copy_records='measured',
        native_routed_visits='export_actual_native_capture_after_wall_clock')
    if not enabled:yield None;return
    plain_callbacks=runtime.SlotRequestRuntime.install_callbacks
    background_callbacks=background.BackgroundRequest.install_callbacks
    before=(runtime._cache_acquire,runtime._cache_start,background._acquire)
    def plain_install(request):
        plain_callbacks(request);mark_unmeasured(request)
    def background_install(request):
        background_callbacks(request)
        request.cache.eviction_callback=None
        mark_unmeasured(request)
    runtime._cache_acquire,runtime._cache_start=plain_acquire,plain_start
    background._acquire=background_acquire
    runtime.SlotRequestRuntime.install_callbacks=plain_install
    background.BackgroundRequest.install_callbacks=background_install
    try:yield flags
    finally:
        runtime._cache_acquire,runtime._cache_start,background._acquire=before
        runtime.SlotRequestRuntime.install_callbacks=plain_callbacks
        background.BackgroundRequest.install_callbacks=background_callbacks
