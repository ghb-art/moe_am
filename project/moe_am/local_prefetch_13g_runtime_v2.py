"""One engine-owned expert slot pool, with cold metadata for each request.

This additive runtime keeps the original model, dispatch audit, transfer and
prefetch policy. Physical allocation happens only in initialize_persistent_slots.
Generation completion is *not* request completion: the actor and CPU sink must
also drain before a lease can be retired. No CUDA API is called at import time.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import threading
import time
import weakref

from .expert_cache_runtime import ExpertSlotCache
from .local_prefetch_13g_core import PrefetchArbiter, actual_batch_ready
from .local_prefetch_13g_pinned import DirectPinnedTransfer
from .local_prefetch_13g_runtime import _step
from .persistent_expert_slots import PersistentExpertSlots
from .common import digest


def drain_context(ctx, mode='prefetch', *, allow_actor_error=False):
    """Require explicit completion evidence; do not infer drain from generate()."""
    if mode not in ('demand', 'prefetch'):
        raise ValueError('Unknown expert-cache mode')
    if getattr(ctx, 'active', True):
        raise RuntimeError('Model trial is still active')
    actor = getattr(ctx, 'last_gpu_actor', None)
    if mode == 'prefetch' and actor is None:
        raise RuntimeError('Prediction actor drain evidence is missing')
    if actor is not None:
        if (getattr(actor, 'closed', False) is not True
                or getattr(actor, 'worker', None) is None or actor.worker.is_alive()):
            raise RuntimeError('Prediction actor has not drained')
        if getattr(actor, 'error', None) is not None and not allow_actor_error:
            raise RuntimeError('Prediction actor failed; slots cannot be reused')
    for name in ('model_stream', 'prediction_stream', 'copy_stream'):
        stream = getattr(ctx, name, None)
        if stream is None or stream.query() is not True:
            raise RuntimeError('Missing or incomplete stream drain: ' + name)
    return True


def _live(cache_ref, request_ref):
    cache, request = cache_ref(), request_ref()
    if cache is None or request is None or request.retired:
        raise RuntimeError('Expired cache callback')
    if threading.get_ident() != request.owner or request.cache is not cache:
        raise RuntimeError('Expert callback escaped its owner or request generation')
    return cache, request


def _cache_start(cache_ref, request_ref, key, slot, *, speculative=False):
    cache, request = _live(cache_ref, request_ref)
    previous, generation = slot.key, slot.generation
    result = ExpertSlotCache._start(cache, key, slot, speculative=speculative)
    if result and previous is not None:
        request.arbiter.record_eviction(previous, generation)
    return result


def _cache_acquire(cache_ref, request_ref, key, *, protected=()):
    cache, request = _live(cache_ref, request_ref)
    step = _step(request.observer)
    before = request.arbiter._resident(cache, key)
    origin = request.arbiter.prefetch_origin(key)
    started = time.perf_counter_ns()
    lease = ExpertSlotCache.acquire(cache, key, protected=protected)
    elapsed = time.perf_counter_ns() - started
    request.arbiter.record_demand(step, key[0], key[1], before, elapsed, origin=origin)
    if request.mode == 'prefetch' and step is not None and actual_batch_ready(cache, protected):
        request.arbiter.pump(protected=protected)
    return lease


def _metadata(request_ref):
    request = request_ref()
    if request is None or request.retired:
        raise RuntimeError('Expired transfer metadata callback')
    step = _step(request.observer)
    return {'phase': 'prefill' if step is None else 'decode', 'step': step}


def _gate_pre(request_ref, layer, _module, _args):
    request = request_ref()
    if request is None or request.retired:
        raise RuntimeError('Expired native Gate hook')
    cache = request.cache
    if (threading.get_ident() != request.owner
            or vars(cache).get('acquire') is not request.cache_acquire
            or vars(cache).get('_start') is not request.cache_start):
        raise RuntimeError('Cache owner or request callbacks changed')
    step = _step(request.observer)
    if step is not None:
        request.arbiter.close_gate(step, layer)


class EngineBridgeSink:
    """The sink never owns a request/cache and rejects stale delivery first."""
    def __init__(self, inner, ctx):
        self.inner = inner
        self._ctx = weakref.ref(ctx)
        self._request = None

    def _bound(self):
        request = self._request() if self._request is not None else None
        if request is None or request.retired:
            raise RuntimeError('Sink has no active expert-slot request')
        return request

    @property
    def arbiter(self):
        request = self._request() if self._request is not None else None
        return None if request is None or request.retired else request.arbiter

    def reset(self, request_id):
        if self._request is not None:
            raise RuntimeError('Previous expert-slot request was not retired')
        ctx = self._ctx()
        if ctx is None:
            raise RuntimeError('Prediction engine no longer exists')
        engine = getattr(ctx, 'expert_slot_engine', None)
        if engine is not None and (engine.active_request is not None or engine.poisoned):
            raise RuntimeError('Previous expert-slot lease is active or poisoned')
        self.inner.reset(request_id)

    def bind_request(self, request):
        if self._request is not None or request.ctx is not self._ctx():
            raise RuntimeError('Overlapping or foreign expert-slot sink binding')
        self._request = weakref.ref(request)

    def __call__(self, metadata, ids):
        request = self._bound()
        if request.mode != 'prefetch' or request.model_retired:
            # model_retired only becomes true after all prediction delivery.
            raise RuntimeError('Unexpected asynchronous prediction delivery')
        if metadata.get('request_id') != request.request_id:
            raise RuntimeError('Prediction belongs to a different request')
        self.inner(metadata, ids)
        request.arbiter.submit(metadata, ids)

    def get(self, step, layer): return self.inner.get(step, layer)
    def check_complete(self, *args, **kwargs): return self.inner.check_complete(*args, **kwargs)
    @property
    def count(self): return self.inner.count

    def release(self, expected_predictions):
        request = self._bound()
        result = request.finish(expected_predictions)
        self._request = None
        return result

    def _unbind_failed(self, request):
        if self._request is not None and self._request() is request:
            self._request = None


class SlotRequestRuntime:
    """Request-owned metadata with only weak links from hooks and transports."""
    def __init__(self, ctx, engine, mode, request_id, observer):
        if mode not in ('demand', 'prefetch') or not isinstance(ctx.sink, EngineBridgeSink):
            raise ValueError('A persistent engine bridge and known policy are required')
        self.ctx, self.engine, self.mode = ctx, engine, mode
        self.request_id, self.observer = request_id, observer
        self.owner = threading.get_ident()
        self.handle = self.arbiter = self.transport = None
        self.cache_acquire = self.cache_start = None
        self.model_finished = self.model_retired = self.retired = False

    @property
    def cache(self):
        if self.handle is None:
            raise RuntimeError('Request has no expert-slot lease')
        return self.handle.cache

    def begin(self):
        if self.handle is not None or self.retired:
            raise RuntimeError('Expert-slot request cannot begin twice')
        self.handle = self.engine.begin_request(self.request_id)
        cache = self.cache
        self.transport = cache.transport
        self.arbiter = PrefetchArbiter(self.request_id, cache)
        self.transport.metadata = partial(_metadata, weakref.ref(self))
        self.install_callbacks()
        self.ctx.sink.bind_request(self)
        return self

    def install_callbacks(self):
        cache = self.cache
        if 'acquire' in vars(cache) or '_start' in vars(cache):
            raise RuntimeError('Cache already contains an instance method override')
        refs = weakref.ref(cache), weakref.ref(self)
        self.cache_acquire = partial(_cache_acquire, *refs)
        self.cache_start = partial(_cache_start, *refs)
        cache.acquire, cache._start = self.cache_acquire, self.cache_start

    def _detach(self):
        # Only called after actor, copies and readers have drained. Closed-cache
        # metadata has already been detached by the physical slot engine.
        cache = self.handle._cache
        if cache is not None:
            for name in ('acquire', '_start'):
                vars(cache).pop(name, None)
        if self.arbiter is not None:
            self.arbiter.cache = None
            self.arbiter.inflight = None
        if self.transport is not None:
            self.transport.records.clear()
            self.transport.prefetch_token = None
            self.transport.metadata = None
            self.transport.lookup = None
            self.transport.stream = None
        self.transport = self.observer = None
        self.cache_acquire = self.cache_start = None
        self.retired = True
        # A caller may retain cache_state as a receipt. It must not thereby own
        # the model, engine, actor, primitive event log or a retired lease.
        self.ctx = self.engine = self.arbiter = self.handle = None

    def finish(self, expected_predictions):
        if not self.model_finished or self.retired:
            raise RuntimeError('Generation has not completed cleanly')
        drain_context(self.ctx, self.mode)
        result = self.arbiter.finish(expected_predictions=expected_predictions)
        self.model_retired = True
        cache = self.cache
        # Restore ordinary class dispatch before dropping a retired cache.
        for name, callback in (('acquire', self.cache_acquire), ('_start', self.cache_start)):
            if vars(cache).get(name) is not callback:
                self.engine._poisoned = True
                raise RuntimeError('Cache callback integrity changed at request end')
            delattr(cache, name)
        self.engine.end_request(self.handle, drain_predictor=partial(drain_context, self.ctx, self.mode))
        self._detach()
        return result

    def abort(self):
        """An error never permits another request, even if teardown succeeds."""
        if self.retired:
            return
        self.ctx.model._expert_cache_poisoned = True
        self.engine._poisoned = True
        if self.handle is None or self.retired:
            return
        drain_context(self.ctx, self.mode, allow_actor_error=True)
        self.engine.abort_request(self.handle, drain_predictor=partial(
            drain_context, self.ctx, self.mode, allow_actor_error=True))
        self.model_retired = True
        self.ctx.sink._unbind_failed(self)
        self._detach()


class _DirectTransportFactory:
    def __init__(self, lookup, stream):
        self.lookup, self.stream = lookup, stream

    def __call__(self, request_id):
        if self.lookup is None or self.stream is None:
            raise RuntimeError('Expert transport factory is closed')
        return DirectPinnedTransfer(self.lookup, self.stream)

    def close(self):
        self.stream.synchronize()
        self.lookup = self.stream = None


def initialize_persistent_slots(ctx, layout, plan, cap, move, guard):
    """The sole physical allocation site; called once after model assembly."""
    from .deepseek_13gb_assembly_v2 import allocate_expert_cache
    if getattr(ctx, 'expert_slot_engine', None) is not None or getattr(ctx, 'active', True):
        raise RuntimeError('Persistent slots require an idle, uninitialized engine')
    guard()
    bootstrap, allocation = allocate_expert_cache(ctx.model, layout, 'cuda:0', plan=plan,
        allocator_receipt=cap, move_receipt=move, observe=guard)
    if bootstrap._by_key or len(bootstrap._slots) != 256:
        raise RuntimeError('Expected one cold pool of exactly 256 expert slots')
    factory = _DirectTransportFactory(bootstrap.transport.lookup, bootstrap.transport.stream)
    slots = tuple(slot.value for slot in bootstrap._slots)
    bootstrap.close()
    engine = PersistentExpertSlots(slots, slot_bytes=plan.per_expert_bytes,
        cache_budget_bytes=plan.cache_payload_bytes,
        transport_factory=factory, close_resources=factory.close)
    ctx.expert_slot_engine = engine
    allocation = dict(allocation, cpu_master_pinned=True, transfer='direct_pinned_h2d',
        pinned_staging_slot_count=0, pinned_staging_payload_bytes=0,
        lifetime='engine', request_reset='cold_metadata_only', physical_allocation_count=1)
    ctx.expert_slot_allocation = allocation
    # The bootstrap metadata/staging must not retain the engine-owned slots.
    bootstrap._slots.clear()
    bootstrap.transport = None
    del bootstrap, slots
    initial = slot_audit(ctx)
    if initial['unique_storage_bytes'] != engine.payload_bytes:
        engine._poisoned = True
        raise RuntimeError('Physical expert slots do not match the admitted payload')
    ctx.expert_slot_storage_signature = initial['storage_signature']
    guard()
    return engine, allocation


def slot_audit(ctx):
    engine = getattr(ctx, 'expert_slot_engine', None)
    if engine is None:
        return {'initialized': False}
    storages = {}
    for parts in engine.slots:
        for value in parts:
            storage = value.untyped_storage()
            storages[(str(value.device), storage.data_ptr())] = storage.nbytes()
    handle = engine.active_request
    signature = digest(sorted((device, pointer, size)
                              for (device, pointer), size in storages.items()))
    if (not engine.closed and getattr(ctx, 'expert_slot_storage_signature', signature) != signature):
        engine._poisoned = True
        raise RuntimeError('Persistent physical expert storage changed across requests')
    return {'initialized': True, 'closed': engine.closed, 'poisoned': engine.poisoned,
        'physical_allocation_count': ctx.expert_slot_allocation['physical_allocation_count'],
        'slot_count': engine.slot_count, 'payload_bytes': engine.payload_bytes,
        'unique_storage_bytes': sum(storages.values()),
        'storage_signature': signature,
        'storage_addresses': [pointer for _, pointer in sorted(storages)],
        'slot_object_ids': list(engine.slot_identities),
        'generations': engine._generation,
        'active_request': None if handle is None else handle.request_id,
        'active_generation': None if handle is None else handle.generation}


def close_persistent_slots(ctx):
    engine = getattr(ctx, 'expert_slot_engine', None)
    if engine is None or engine.closed:
        return
    if engine.active_request is not None or ctx.sink._request is not None:
        raise RuntimeError('Active request prevents physical expert-slot release')
    drain_context(ctx, 'demand')
    engine.close()


@contextmanager
def install_persistent_lru(ctx, layout, plan, cap, move, guard, *, mode, request_id):
    """Borrow physical slots; retain request ownership until sink.release()."""
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .local_single_no_clone import _hook_snapshot

    engine = getattr(ctx, 'expert_slot_engine', None)
    if (engine is None or engine.closed or engine.poisoned or engine.slot_count != 256
            or not isinstance(ctx.sink, EngineBridgeSink)):
        raise RuntimeError('One initialized, healthy 256-slot engine is required')
    model, owner = ctx.model, threading.get_ident()
    if 'generate' in vars(model):
        raise RuntimeError('Model generate already has an instance override')
    native = model.generate
    state = {'calls': 0, 'cold': False, 'cache_stats': None,
             'allocation': dict(ctx.expert_slot_allocation), 'transfer_records': None,
             'gate_hook_count': 0, '_request': None}

    def wrapped(*args, **kwargs):
        if threading.get_ident() != owner or state['calls']:
            raise RuntimeError('Only one generation on the cache owner is allowed')
        state['calls'] += 1
        audit = vars(model).get('_gamma_13g_dispatch_hooks')
        if type(audit) is not LruDispatchHooks or audit.owner != owner:
            raise RuntimeError('A reviewed native dispatch audit is required')
        observer = audit.observer
        guard()
        before_storage = slot_audit(ctx)
        request = SlotRequestRuntime(ctx, engine, mode, request_id, observer)
        state['_request'] = request  # no request->state back reference
        request.begin()
        state['allocation'].update(request_generation=request.handle.generation,
            storage_signature=before_storage['storage_signature'],
            physical_storage_reused=True)
        cache = request.cache
        if cache._by_key or any(slot.key is not None for slot in cache._slots):
            raise RuntimeError('Cold request inherited a previous expert mapping')
        state['cold'] = True
        expected = getattr(observer, '_expected_hooks', None)
        before = _hook_snapshot(model) if expected is not None else None
        handles, owned = [], {}
        try:
            if expected is not None and before != expected:
                raise RuntimeError('Observer hooks changed before owner-pump installation')
            for layer in range(1, 27):
                callback = partial(_gate_pre, weakref.ref(request), layer)
                gate = model.model.layers[layer].mlp.gate
                handle = gate.register_forward_pre_hook(callback)
                handles.append(handle)
                owned[(id(gate), '_forward_pre_hooks', handle.id)] = id(callback)
            if expected is not None:
                after = _hook_snapshot(model)
                if (len(owned) != 26 or set(after) - set(before) != set(owned)
                        or any(after.get(k) != v for k, v in before.items())
                        or any(after.get(k) != v for k, v in owned.items())):
                    raise RuntimeError('Unexpected hooks changed during prefetch installation')
                observer._expected_hooks = after
            state['gate_hook_count'] = len(handles)
            with CachedExpertForwardContext(model, cache, layout=layout,
                    runner=grouped_cached_experts_forward) as dispatch:
                if '_gamma_13g_lru_context' in vars(model):
                    raise RuntimeError('Overlapping LRU dispatch context')
                model._gamma_13g_lru_context = dispatch
                try:
                    result = native(*args, **kwargs)
                finally:
                    # Native dispatch must recover before its context disappears.
                    if audit.removed or audit.active is not None:
                        audit.recover()
                    if vars(model).get('_gamma_13g_lru_context') is not dispatch:
                        model._expert_cache_poisoned = True
                        raise RuntimeError('Native cache context changed during generation')
                    delattr(model, '_gamma_13g_lru_context')
            state['cache_stats'] = dict(cache.stats)
            state['transfer_records'] = [dict(record) for record, _ in request.transport.records]
            if any(row['gpu_stream_ms'] is None for row in state['transfer_records']):
                raise RuntimeError('A submitted H2D copy did not drain')
            if slot_audit(ctx)['storage_signature'] != before_storage['storage_signature']:
                raise RuntimeError('Request changed physical expert-slot storage')
            request.model_finished = True
            return result
        finally:
            for handle in handles:
                handle.remove()
            if expected is not None:
                if _hook_snapshot(model) != before:
                    model._expert_cache_poisoned = True
                    raise RuntimeError('Native Gate-hook cleanup differs')
                observer._expected_hooks = before

    model.generate = wrapped
    try:
        yield state
    except BaseException as error:
        request = state['_request']
        if request is not None:
            try:
                request.abort()
            except BaseException as cleanup:
                model._expert_cache_poisoned = True
                error.add_note('Persistent slot cleanup unknown; worker must exit: ' + repr(cleanup))
        raise
    finally:
        if vars(model).get('generate') is not wrapped:
            engine._poisoned = True
            raise RuntimeError('Generation wrapper ownership changed')
        delattr(model, 'generate')
