"""Scoped24 GB capacity for the unchanged incremental CPU predictor.

The old13 GB experiments stay frozen. Only this explicit adapter changes
the memory target and expert-slot count; dispatch ownership, storage reuse,
cold reset, predictor math and expert transport remain the same. Importing
this module allocates no CUDA storage and starts no worker.
"""
from contextlib import contextmanager
from functools import partial
import threading
import weakref

from .deepseek_13gb_assembly_v2 import MemoryPlan

LIMIT = 24_000_000_000
ALLOCATOR_LIMIT = 22_000_000_000
EXPERT_BYTES = 17_301_504
SLOTS = (LIMIT - 8_500_000_000) // EXPERT_BYTES
CACHE_BYTES = SLOTS * EXPERT_BYTES
LAYERS = tuple(range(1, 27))


class CapacityMemoryPlan(MemoryPlan):
    """Same accounting as MemoryPlan, with this run's explicit24 GB ceiling."""
    def __post_init__(self):
        values = vars(self)
        if any(type(x) is not int or x < 0 for x in values.values()):
            raise ValueError('Memory plan must use nonnegative integer bytes/counts')
        if (self.total_gpu_limit != LIMIT or not self.fixed_nonrouted_bytes
                or not self.per_expert_bytes or not self.expert_slots
                or not self.pinned_staging_slots or not self.external_context_reserve
                or not self.kv_reserve or not self.workspace_reserve
                or not self.prediction_reserve or not self.allocator_slack):
            raise ValueError('Required24 GB capacity/reserves are missing')
        if self.planned_allocator_bytes > self.allocator_limit:
            raise ValueError('Planned allocator allocations exceed24 GB budget')


def memory_plan():
    return CapacityMemoryPlan(fixed_nonrouted_bytes=3_000_000_000,
        per_expert_bytes=EXPERT_BYTES, expert_slots=SLOTS, pinned_staging_slots=2,
        external_context_reserve=2_000_000_000, kv_reserve=900_000_000,
        workspace_reserve=800_000_000, prediction_reserve=1_400_000_000,
        allocator_slack=400_000_000, total_gpu_limit=LIMIT)


def validate_plan(plan):
    expected = memory_plan()
    if (not isinstance(plan, MemoryPlan) or vars(plan) != vars(expected)
            or plan.allocator_limit != ALLOCATOR_LIMIT
            or plan.cache_payload_bytes != CACHE_BYTES
            or plan.planned_allocator_bytes != 21_984_846_080
            or plan.planned_allocator_bytes > ALLOCATOR_LIMIT
            or plan.planned_allocator_bytes + plan.external_context_reserve > LIMIT):
        raise ValueError('Unexpected24 GB experiment memory plan')
    return True


def enforce_device_limit(snapshot, *, initial=False):
    from .cache_transfer_probe import MAX_INITIAL_DEVICE_USED_BYTES
    required = ('total_bytes', 'used_bytes', 'free_bytes')
    if any(type(snapshot.get(k)) is not int or snapshot[k] < 0 for k in required):
        raise ValueError('Unknown or invalid device memory reading')
    if snapshot['used_bytes'] + (1 << 20) > LIMIT:
        raise RuntimeError('24 GB total device sampling target exceeded')
    if initial and snapshot['used_bytes'] > MAX_INITIAL_DEVICE_USED_BYTES:
        raise RuntimeError('Initial device memory exceeds probe admission ceiling')
    return True


def initialize_persistent_slots(ctx, layout, plan, cap, move, guard):
    """Allocate once, then transfer the same physical references to the engine."""
    from . import local_prefetch_13g_runtime_v2 as runtime
    from .deepseek_13gb_assembly_v2 import allocate_expert_cache
    validate_plan(plan)
    if getattr(ctx, 'expert_slot_engine', None) is not None or getattr(ctx, 'active', True):
        raise RuntimeError('Persistent slots require an idle, uninitialized engine')
    guard()
    bootstrap, allocation = allocate_expert_cache(ctx.model, layout, 'cuda:0',
        plan=plan, allocator_receipt=cap, move_receipt=move, observe=guard)
    if bootstrap._by_key or len(bootstrap._slots) != SLOTS:
        raise RuntimeError('Expected one cold pool of exactly895 expert slots')
    factory = runtime._DirectTransportFactory(bootstrap.transport.lookup, bootstrap.transport.stream)
    slots = tuple(slot.value for slot in bootstrap._slots)
    bootstrap.close()
    engine = runtime.PersistentExpertSlots(slots, slot_bytes=plan.per_expert_bytes,
        cache_budget_bytes=plan.cache_payload_bytes,
        transport_factory=factory, close_resources=factory.close)
    ctx.expert_slot_engine = engine
    allocation = dict(allocation, cpu_master_pinned=True, transfer='direct_pinned_h2d',
        pinned_staging_slot_count=0, pinned_staging_payload_bytes=0,
        lifetime='engine', request_reset='cold_metadata_only', physical_allocation_count=1)
    ctx.expert_slot_allocation = allocation
    bootstrap._slots.clear()
    bootstrap.transport = None
    del bootstrap, slots
    initial = runtime.slot_audit(ctx)
    if initial['unique_storage_bytes'] != engine.payload_bytes:
        engine._poisoned = True
        raise RuntimeError('Physical expert slots do not match the admitted payload')
    ctx.expert_slot_storage_signature = initial['storage_signature']
    guard()
    return engine, allocation


@contextmanager
def install_persistent_lru(ctx, layout, plan, cap, move, guard, *, mode, request_id):
    """Original request lifecycle, checking the real895-slot engine capacity."""
    from . import local_prefetch_13g_runtime_v2 as runtime
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .local_single_no_clone import _hook_snapshot

    validate_plan(plan)
    engine = getattr(ctx, 'expert_slot_engine', None)
    if (engine is None or engine.closed or engine.poisoned or engine.slot_count != SLOTS
            or engine.payload_bytes != CACHE_BYTES
            or not isinstance(ctx.sink, runtime.EngineBridgeSink)):
        raise RuntimeError('One initialized, healthy895-slot engine is required')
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
        before_storage = runtime.slot_audit(ctx)
        request = runtime.SlotRequestRuntime(ctx, engine, mode, request_id, observer)
        state['_request'] = request
        request.begin()
        state['allocation'].update(request_generation=request.handle.generation,
            storage_signature=before_storage['storage_signature'], physical_storage_reused=True)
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
            for layer in LAYERS:
                callback = partial(runtime._gate_pre, weakref.ref(request), layer)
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
            if runtime.slot_audit(ctx)['storage_signature'] != before_storage['storage_signature']:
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


def checked_context(model, owner, *, cache_type, runner):
    """Same concrete owner/runner/module checks; only capacity differs."""
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext
    context = vars(model).get('_gamma_13g_lru_context')
    if (threading.get_ident() != owner or getattr(model, '_expert_cache_poisoned', False)
            or type(context) is not CachedExpertForwardContext
            or context.model is not model or context.entered is not True
            or context.runner is not runner or type(context.cache) is not cache_type
            or context.cache._owner_thread != owner or context.cache.closed or context.cache.poisoned
            or len(context.cache._slots) != SLOTS or context.layers != LAYERS
            or len(context.patched) != 26 or set(context.bound_by_layer) != set(LAYERS)):
        raise RuntimeError('Unreviewed24 GB cache owner, runner, or layer coverage')
    rows = []
    for layer, module, bound in context.patched:
        if context.bound_by_layer.get(layer) is not bound or vars(module).get('forward') is not bound:
            raise RuntimeError('Expert binding changed before dispatch audit')
        context._check_layer(layer, module)
        rows.append((layer, module, bound))
    if {row[0] for row in rows} != set(LAYERS) or len({id(row[1]) for row in rows}) != 26:
        raise RuntimeError('Duplicate or missing expert module')
    return context, rows


def checked_lru_context(model, owner):
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    from .expert_cache_runtime import ExpertSlotCache
    return checked_context(model, owner, cache_type=ExpertSlotCache,
                           runner=grouped_cached_experts_forward)


def checked_background_context(model, owner):
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    from .cpu_background_runtime import ManagedCache
    return checked_context(model, owner, cache_type=ManagedCache,
                           runner=grouped_cached_experts_forward)


@contextmanager
def installed():
    """Explicit local bindings; restore every old13 GB binding even on error."""
    from . import deepseek_13gb_assembly_v2 as assembly
    from . import gamma_13g_experiment_v2 as model
    from . import cache_transfer_probe as probe
    from . import local_prefetch_13g_runtime_v2 as runtime
    from . import cpu_fast_runtime as fast
    from . import gamma_13g_dispatch_v2 as dispatch
    from . import cpu_background_runtime as background
    from . import cpu_pooled_fences as fences
    replacements = ((assembly, 'MAX_GPU_PROCESS_BYTES', LIMIT),
        (model, 'memory_plan', memory_plan), (model, 'validate_plan', validate_plan),
        (probe, 'enforce_device_limit', enforce_device_limit),
        (runtime, 'initialize_persistent_slots', initialize_persistent_slots),
        (runtime, 'install_persistent_lru', install_persistent_lru),
        (fast, 'checked_context', checked_context),
        # One existing compute-completion Event per physical expert slot. The
        # larger pool is necessary capacity metadata, not a second expert pool.
        (fences, 'MAX_SLOTS', SLOTS),
        (dispatch, '_checked_context', checked_lru_context),
        (background, 'checked_background_context', checked_background_context))
    previous = [(module, name, getattr(module, name)) for module, name, _ in replacements]
    for module, name, value in replacements:
        setattr(module, name, value)
    try:
        yield
    finally:
        for module, name, value in reversed(previous):
            setattr(module, name, value)
