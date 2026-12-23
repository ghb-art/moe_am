"""Explicit310-slot plan and full resident physical MoE1; old implementations retained.

Only cache metadata is cold per request. First64 contiguous payload slots hold
native layer1 weights initialized once; layers2..26 retain10/9-slot partitions.
"""
from contextlib import contextmanager
from functools import partial
import threading,time,weakref
from . import local_prefetch_13g_runtime_v2 as runtime
from .common import digest
from .layer_lru_13g_cache import allocate_arena_slots
from .persistent_expert_slots import PersistentExpertSlots

SLOT_COUNT=310
SLOT_BYTES=17301504
COUNTS={l:64 if l==1 else 10 if l<=22 else 9 for l in range(1,27)}
LAYER_SLOT_COUNTS=COUNTS
EngineBridgeSink=runtime.EngineBridgeSink
slot_audit=runtime.slot_audit


def memory_plan():
    from .deepseek_13gb_assembly_v2 import MemoryPlan
    return MemoryPlan(fixed_nonrouted_bytes=3000000000,per_expert_bytes=SLOT_BYTES,
        expert_slots=310,pinned_staging_slots=2,external_context_reserve=2000000000,
        kv_reserve=900000000,workspace_reserve=800000000,prediction_reserve=400000000,
        allocator_slack=400000000,total_gpu_limit=13000000000)


def validate_plan(plan):
    if (plan.expert_slots!=310 or plan.cache_payload_bytes!=5363466240
        or plan.planned_allocator_bytes!=10863466240 or plan.allocator_limit!=11000000000
        or plan.prediction_reserve!=400000000 or plan.total_gpu_limit!=13000000000):
        raise ValueError('Explicit CPU-predictor310-slot plan differs')
    return True


class ResidentSeed:
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if len(self._slots)!=310 or self.layer_capacity(1)!=64 or self._by_key:
            raise ValueError('Resident layer requires64 initialized dedicated slots')
        for expert,slot in enumerate(self._layer_slots[1]):
            if slot.key is not None or slot.pins:raise RuntimeError('Resident metadata is not fresh')
            slot.key=(1,expert);slot.generation=1;self._by_key[slot.key]=slot;self._touch(slot)

    def verify_resident(self):
        for e,slot in enumerate(self._layer_slots[1]):
            if slot.key!=(1,e) or self._by_key.get((1,e)) is not slot or slot.generation!=1:
                raise RuntimeError('Resident layer1 mapping changed')
        return True

    def _reserve_locked(self,key,protected,speculative):
        if key[0]==1:raise RuntimeError('Resident layer1 must never load or evict')
        return super()._reserve_locked(key,protected,speculative)

    def close(self):
        self.verify_resident();return super().close()

def allocate_expert_cache(model, layout, device, *, plan, allocator_receipt, move_receipt, observe):
    """Original assembly admission checks, with a direct single-arena allocation.

    This intentionally never allocates the old individual slots/staging first.
    CPU expert masters were pinned by the existing worker before this call.
    """
    import torch
    from . import deepseek_13gb_assembly_v2 as assembly
    from .deepseek_expert_cache_adapter import HostPackedExperts
    from .expert_cache_runtime import ExpertSlotCache
    from .local_prefetch_13g_pinned import DirectPinnedTransfer
    device = torch.device(device)
    if (not isinstance(plan, assembly.MemoryPlan)
            or not isinstance(allocator_receipt, assembly.AllocatorReceipt)
            or allocator_receipt.process_id != os.getpid()
            or allocator_receipt.plan_identity != id(plan)
            or allocator_receipt.device != str(device) or device.type != 'cuda'
            or allocator_receipt.total_process_target_bytes != plan.total_gpu_limit
            or allocator_receipt.allocator_limit_bytes != plan.allocator_limit
            or not isinstance(move_receipt, assembly.NonRoutedMoveReceipt)
            or move_receipt.process_id != os.getpid() or move_receipt.device != str(device)
            or move_receipt.layout_identity != id(layout)
            or move_receipt.fixed_nonrouted_bytes != layout['fixed_nonrouted_bytes']
            or not callable(observe)):
        raise ValueError('Validated device, cap, plan and live observer are required')
    if (plan.expert_slots != SLOT_COUNT or plan.per_expert_bytes != SLOT_BYTES
            or plan.total_gpu_limit != 13_000_000_000
            or layout['fixed_nonrouted_bytes'] > plan.fixed_nonrouted_bytes
            or layout['per_expert_bytes'] != plan.per_expert_bytes
            or set(layout['experts']) != set(LAYER_SLOT_COUNTS)):
        raise ValueError('Contiguous slot experiment requires the fixed 13 GB DeepSeek layout')
    assembly._check_live_allocator(torch, device, plan, allocator_receipt)
    for group in layout['groups']:
        values = [assembly._get_state(model, name, group['kind']) for name in group['names']]
        if (not values or any(value is not values[0] for value in values)
                or (group['routed'] and (values[0] is not group['value']
                    or values[0].device.type != 'cpu' or not values[0].is_pinned()))
                or (not group['routed'] and values[0].device != device)):
            raise RuntimeError('Pinned routed CPU or tied non-routed CUDA placement changed')
    host = HostPackedExperts({layer: (parts['gate_up_proj'].detach(), parts['down_proj'].detach())
                              for layer, parts in layout['experts'].items()})
    examples = host((min(layout['experts']), 0))
    slots = []
    try:
        with torch.inference_mode():
            observe(); assembly._check_live_allocator(torch, device, plan, allocator_receipt)
            slots = allocate_arena_slots(examples, plan.expert_slots, device=device, torch=torch)
            assembly._check_live_allocator(torch, device, plan, allocator_receipt); observe()
            transfer = DirectPinnedTransfer(host, torch.cuda.Stream(device=device))
            cache = ExpertSlotCache(slots, slot_bytes=plan.per_expert_bytes,
                                    cache_budget_bytes=plan.cache_payload_bytes, transport=transfer)
            observe()
        return cache, {'gpu_slot_count': plan.expert_slots,
                       'gpu_slot_payload_bytes': cache.payload_bytes,
                       'pinned_staging_slot_count': 0, 'pinned_staging_payload_bytes': 0,
                       'hard_process_limit': False, 'slot_arena': 'contiguous_single_arena'}
    except BaseException:
        slots.clear()
        raise

def checked_context(model, owner, *, cache_type, runner):
    """The unchanged ownership, exact type, binding and physical layer audit."""
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext
    context = vars(model).get('_gamma_13g_lru_context')
    if (threading.get_ident() != owner or getattr(model, '_expert_cache_poisoned', False)
            or type(context) is not CachedExpertForwardContext
            or context.model is not model or context.entered is not True
            or context.runner is not runner or type(context.cache) is not cache_type
            or context.cache._owner_thread != owner or context.cache.closed or context.cache.poisoned
            or len(context.cache._slots) != 310 or context.layers != tuple(range(1, 27))
            or len(context.patched) != 26 or set(context.bound_by_layer) != set(range(1, 27))):
        raise RuntimeError('Unreviewed optimized cache owner, runner, or layer coverage')
    rows = []
    for layer, module, bound in context.patched:
        if context.bound_by_layer.get(layer) is not bound or vars(module).get('forward') is not bound:
            raise RuntimeError('Optimized expert binding changed before dispatch audit')
        context._check_layer(layer, module)
        rows.append((layer, module, bound))
    if {row[0] for row in rows} != set(range(1, 27)) or len({id(row[1]) for row in rows}) != 26:
        raise RuntimeError('Duplicate or missing optimized expert module')
    return context, rows

def initialize_persistent_slots(ctx, layout, plan, cap, move, guard):
    """The sole physical allocation site; called once after model assembly."""
    if getattr(ctx, 'expert_slot_engine', None) is not None or getattr(ctx, 'active', True):
        raise RuntimeError('Persistent slots require an idle, uninitialized engine')
    guard()
    bootstrap, allocation = allocate_expert_cache(ctx.model, layout, 'cuda:0', plan=plan,
        allocator_receipt=cap, move_receipt=move, observe=guard)
    if bootstrap._by_key or len(bootstrap._slots) != 310:
        raise RuntimeError('Expected one cold pool of exactly310 expert slots')
    start=time.perf_counter()
    for expert,slot in enumerate(bootstrap._slots[:64]):
        guard();bootstrap.transport.start(slot.value,(1,expert))
    bootstrap.transport.stream.synchronize()
    for _,token in bootstrap.transport.records:token.synchronize()
    initialization=dict(experts=64,bytes=64*SLOT_BYTES,wall_seconds=time.perf_counter()-start,
        transfers=[dict(row) for row,_ in bootstrap.transport.records])
    ctx.resident_initialization=initialization
    factory = runtime._DirectTransportFactory(bootstrap.transport.lookup, bootstrap.transport.stream)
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

@contextmanager
def install_persistent_lru(ctx, layout, plan, cap, move, guard, *, mode, request_id):
    """Borrow physical slots; retain request ownership until sink.release()."""
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .local_single_no_clone import _hook_snapshot

    engine = getattr(ctx, 'expert_slot_engine', None)
    if (engine is None or engine.closed or engine.poisoned or engine.slot_count != 310
            or not isinstance(ctx.sink, EngineBridgeSink)):
        raise RuntimeError('One initialized, healthy 310-slot engine is required')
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
        request = runtime.SlotRequestRuntime(ctx, engine, mode, request_id, observer)
        state['_request'] = request  # no request->state back reference
        request.begin()
        state['allocation'].update(request_generation=request.handle.generation,
            storage_signature=before_storage['storage_signature'],
            physical_storage_reused=True)
        cache = request.cache
        if set(cache._by_key)!={(1,e) for e in range(64)} or any(slot.key is not None for slot in cache._slots[64:]):
            raise RuntimeError('Only resident layer1 may survive logical reset')
        cache.verify_resident()
        state['cold'] = False
        state['remaining_layers_cold'] = True
        expected = getattr(observer, '_expected_hooks', None)
        before = _hook_snapshot(model) if expected is not None else None
        handles, owned = [], {}
        try:
            if expected is not None and before != expected:
                raise RuntimeError('Observer hooks changed before owner-pump installation')
            for layer in range(1, 27):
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

@contextmanager
def installed():
    """Actual310 capacity is visible to every receipt and dispatch validator."""
    from . import gamma_13g_experiment_v2 as gamma,cpu_fast_runtime as fast
    from . import layer_lru_13g_cache as layer
    original_class=layer.cache_class
    def cache_class(base,policy='layer'):
        if policy!='layer':raise ValueError('Resident experiment requires per-layer LRU')
        selected=original_class(base,policy)
        return type('Resident'+selected.__name__,(ResidentSeed,selected),{'__module__':__name__})
    # layer.installed imports fast.checked_context when entered, after this scope.
    bindings=[(gamma,'memory_plan',memory_plan),(gamma,'validate_plan',validate_plan),
        (fast,'checked_context',checked_context),(runtime,'initialize_persistent_slots',initialize_persistent_slots),
        (runtime,'install_persistent_lru',install_persistent_lru),(layer,'allocate_expert_cache',allocate_expert_cache),
        (layer,'SLOT_COUNT',310),(layer,'LAYER_SLOT_COUNTS',COUNTS),(layer,'cache_class',cache_class)]
    previous=[(m,n,getattr(m,n)) for m,n,_ in bindings]
    for m,n,value in bindings:setattr(m,n,value)
    try:yield
    finally:
        for m,n,value in reversed(previous):setattr(m,n,value)
