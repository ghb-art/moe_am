"""Explicit resident-prefix layouts over the existing persistent expert arena.

The context changes metadata capacity and the number of initially copied real
experts. It keeps the existing arena allocator, cache reservations, H2D,
leases, generation protection and cold logical request lifecycle. No Torch,
CUDA allocation or model loading occurs on import or context entry.
"""
from contextlib import contextmanager
from functools import partial
import os
import csv
from pathlib import Path
import threading
import time
from types import FunctionType
import weakref

from . import local_prefetch_13g_runtime_v2 as runtime
from . import twoahead_resident_cache as previous
from .persistent_expert_slots import PersistentExpertSlots

SLOT_BYTES=17_301_504
FIXED_NONROUTED_BYTES=2_623_266_048
MAX_INPUT_TOKENS=512
MAX_NEW_TOKENS=65
GPU_LIMIT=13_000_000_000
ALLOCATOR_LIMIT=11_000_000_000
KV_RESERVE=200_000_000
WORKSPACE_RESERVE=300_000_000
PREDICTION_RESERVE=64<<20
ALLOCATOR_SLACK=400_000_000
MEMORY_PARENT=Path('/opt/moe/data/results/deepseek_prefetch_residual_fused_system_v1')
MEMORY_EVIDENCE_SHA256={
    'final_complete.json':'efe980aed6d5e2b36547d50ac883023afe1648393bf18ceca3c3e706f7b0618e',
    'timing/setup.json':'3c13e51fc62964dd11c2b22ad0f5e5e6fdadbeb8ea48e8f5a71b2dd92968793c',
    'report/trials.csv':'447a68e0c7fc24d604e44794a5532c3e0f3bda283b7fb9cddfe18918740fba24'}


def _depth(value):
    if type(value) is not int or value not in (1,2,3):
        raise ValueError('Resident prefix must contain one, two or three physical MoE layers')
    return value


def slot_counts(depth):
    depth=_depth(depth)
    return {layer:64 if layer<=depth else 10 if layer<=22 else 9 for layer in range(1,27)}


def slots(depth):return sum(slot_counts(depth).values())


def expected_resident_keys(depth):
    return frozenset((layer,expert) for layer in range(1,_depth(depth)+1) for expert in range(64))


def memory_evidence():
    """Small sealed readback for the controller's configuration, outside timing."""
    from .common import read_json,sha_file
    hashes={str(MEMORY_PARENT/name):sha_file(MEMORY_PARENT/name) for name in MEMORY_EVIDENCE_SHA256}
    if any(hashes[str(MEMORY_PARENT/name)]!=sha for name,sha in MEMORY_EVIDENCE_SHA256.items()):
        raise ValueError('Sealed measured memory evidence changed')
    setup=read_json(MEMORY_PARENT/'timing/setup.json')
    with (MEMORY_PARENT/'report/trials.csv').open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    peak=max(int(float(row['gpu_peak_allocated_bytes'])) for row in rows)
    if (not read_json(MEMORY_PARENT/'final_complete.json')['passed'] or len(rows)!=45
            or setup['model_proof']['nonrouted_bytes']!=FIXED_NONROUTED_BYTES
            or setup['gpu_snapshot_bytes']!=20_185_088 or peak!=8_169_843_712):
        raise ValueError('Measured native BF16 checkpoint or buffer geometry differs')
    return dict(source_hashes=hashes,measured_nonrouted_bytes=FIXED_NONROUTED_BYTES,
        measured_max_allocated_bytes=peak,reference_slots=310,
        dynamic_excess_bytes=peak-FIXED_NONROUTED_BYTES-310*SLOT_BYTES,
        reserve_interpretation='Empirical fixed-input planning; unchanged11GB allocator and13GB sampling remain enforced')


def memory_accounting(depth):
    """Transparent accounting, not a claim of a hard instantaneous GPU bound.

    Native expanded KV uses16 heads,192 key and128 value coordinates, BF16,
    27 layers and at most512+65 positions. Workspace is an explicit empirical
    reserve above the old run's entire183,111,424-byte dynamic allocated
    excess, not a mathematical worst-case bound for arbitrary prompts.
    """
    count=slots(depth)
    return dict(resident_depth=depth,slots=count,per_expert_bytes=SLOT_BYTES,
        cache_payload_bytes=count*SLOT_BYTES,fixed_nonrouted_bytes=FIXED_NONROUTED_BYTES,
        expanded_KV_formula='27 * 16 * (128 + 64 + 128) * 2 * (512 + 65)',
        expanded_KV_max_bytes=27*16*(128+64+128)*2*(MAX_INPUT_TOKENS+MAX_NEW_TOKENS),
        kv_reserve=KV_RESERVE,workspace_reserve=WORKSPACE_RESERVE,
        old_actual_dynamic_excess_bytes=8_169_843_712-FIXED_NONROUTED_BYTES-310*SLOT_BYTES,
        workspace_bound='Empirical fixed-shape reserve; live allocator and NVML monitoring remain mandatory',
        predictor_GPU_inventory=dict(common_arena_bytes=20_185_088,
            borrowed_native_source_bound_bytes=64*56*2048*2,
            source0_extra_GPU_buffer_bytes=64*3*2048*2,
            native_labels_bytes=64*26*6*8),
        prediction_reserve=PREDICTION_RESERVE,allocator_slack=ALLOCATOR_SLACK,
        external_context_reserve=GPU_LIMIT-ALLOCATOR_LIMIT,total_gpu_sample_target=GPU_LIMIT,
        allocator_limit=ALLOCATOR_LIMIT,max_input_tokens=MAX_INPUT_TOKENS,max_new_tokens=MAX_NEW_TOKENS,
        source='Sealed final model_proof.nonrouted_bytes and actual GPU allocated peaks; same fixed checkpoint and BF16 geometry')


def memory_plan(depth=1):
    from .deepseek_13gb_assembly_v2 import MemoryPlan
    return MemoryPlan(fixed_nonrouted_bytes=FIXED_NONROUTED_BYTES,per_expert_bytes=SLOT_BYTES,
        expert_slots=slots(depth),pinned_staging_slots=2,
        external_context_reserve=GPU_LIMIT-ALLOCATOR_LIMIT,kv_reserve=KV_RESERVE,
        workspace_reserve=WORKSPACE_RESERVE,prediction_reserve=PREDICTION_RESERVE,
        allocator_slack=ALLOCATOR_SLACK,total_gpu_limit=GPU_LIMIT)


def validate_plan(plan,depth=1):
    expected=memory_plan(depth)
    if type(plan) is not type(expected) or vars(plan)!=vars(expected):
        raise ValueError('Explicit resident-prefix memory plan differs')
    if plan.allocator_limit!=ALLOCATOR_LIMIT or plan.planned_allocator_bytes>ALLOCATOR_LIMIT-(1<<20):
        raise ValueError('Resident prefix exceeds the unchanged conservative allocator cap')
    return True


def validate_request_bounds(input_ids,maximum):
    if (not input_ids or len(input_ids)>MAX_INPUT_TOKENS or type(maximum) is not int
            or not 1<=maximum<=MAX_NEW_TOKENS):
        raise ValueError('Resident-grid reserves require at most512 input and65 new Tokens')
    return True


def resident_seed_class(depth):
    depth=_depth(depth);count=slots(depth)
    class ResidentPrefix:
        resident_depth=depth
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if len(self._slots)!=count or self._by_key:
                raise ValueError('Resident prefix requires the exact cold physical arena')
            for layer in range(1,depth+1):
                if self.layer_capacity(layer)!=64:
                    raise ValueError('Each resident layer requires all64 physical expert slots')
                for expert,slot in enumerate(self._layer_slots[layer]):
                    if slot.key is not None or slot.pins:
                        raise RuntimeError('Resident metadata is not fresh')
                    slot.key=(layer,expert);slot.generation=1
                    self._by_key[slot.key]=slot;self._touch(slot)
        def verify_resident(self):
            for layer in range(1,depth+1):
                for expert,slot in enumerate(self._layer_slots[layer]):
                    if slot.key!=(layer,expert) or self._by_key.get((layer,expert)) is not slot or slot.generation!=1:
                        raise RuntimeError('Resident prefix expert mapping or generation changed')
            return True
        def _reserve_locked(self,key,protected,speculative):
            if key[0]<=depth:
                raise RuntimeError('Resident prefix must never load or evict an expert')
            return super()._reserve_locked(key,protected,speculative)
        def close(self):
            self.verify_resident();return super().close()
    return ResidentPrefix


def _allocator(depth):
    """Reuse the exact old allocation code with truthful layout globals.

    Only the function's isolated globals differ; the original module and its
    file/code remain intact. The existing implementation already validates
    these generic count/partition globals against its MemoryPlan and layout.
    """
    namespace=dict(previous.allocate_expert_cache.__globals__,os=os,
                   SLOT_COUNT=slots(depth),LAYER_SLOT_COUNTS=slot_counts(depth))
    old=previous.allocate_expert_cache
    return FunctionType(old.__code__,namespace,old.__name__,old.__defaults__,old.__closure__)


def _checked_context(count,model,owner,*,cache_type,runner):
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext
    context=vars(model).get('_gamma_13g_lru_context')
    if (threading.get_ident()!=owner or getattr(model,'_expert_cache_poisoned',False)
            or type(context) is not CachedExpertForwardContext or context.model is not model
            or context.entered is not True or context.runner is not runner or type(context.cache) is not cache_type
            or context.cache._owner_thread!=owner or context.cache.closed or context.cache.poisoned
            or len(context.cache._slots)!=count or context.layers!=tuple(range(1,27))
            or len(context.patched)!=26 or set(context.bound_by_layer)!=set(range(1,27))):
        raise RuntimeError('Unreviewed resident-prefix dispatch, owner or physical capacity')
    rows=[]
    for layer,module,bound in context.patched:
        if context.bound_by_layer.get(layer) is not bound or vars(module).get('forward') is not bound:
            raise RuntimeError('Resident-prefix expert binding changed before dispatch')
        context._check_layer(layer,module);rows.append((layer,module,bound))
    if {row[0] for row in rows}!=set(range(1,27)) or len({id(row[1]) for row in rows})!=26:
        raise RuntimeError('Duplicate or missing optimized expert module')
    return context,rows


def _initialize(depth,allocator,ctx,layout,plan,cap,move,guard):
    import torch
    if getattr(ctx,'expert_slot_engine',None) is not None or getattr(ctx,'active',True):
        raise RuntimeError('Persistent arena requires an idle uninitialized engine')
    if layout['fixed_nonrouted_bytes']!=FIXED_NONROUTED_BYTES:
        raise ValueError('Measured checkpoint nonrouted storage identity changed')
    validate_plan(plan,depth);guard()
    with torch.inference_mode():
        bootstrap,allocation=allocator(ctx.model,layout,'cuda:0',plan=plan,
            allocator_receipt=cap,move_receipt=move,observe=guard)
        if bootstrap._by_key or len(bootstrap._slots)!=slots(depth):
            raise RuntimeError('Expected one exact cold resident-prefix arena')
        start=time.perf_counter();offset=0
        for layer in range(1,depth+1):
            for expert in range(64):
                guard();bootstrap.transport.start(bootstrap._slots[offset+expert].value,(layer,expert))
            offset+=64
        bootstrap.transport.stream.synchronize()
        for _,token in bootstrap.transport.records:token.synchronize()
    ctx.resident_initialization=dict(experts=64*depth,bytes=64*depth*SLOT_BYTES,
        resident_layers=list(range(1,depth+1)),wall_seconds=time.perf_counter()-start,
        transfers=[dict(row) for row,_ in bootstrap.transport.records])
    factory=runtime._DirectTransportFactory(bootstrap.transport.lookup,bootstrap.transport.stream)
    values=tuple(slot.value for slot in bootstrap._slots);bootstrap.close()
    engine=PersistentExpertSlots(values,slot_bytes=plan.per_expert_bytes,
        cache_budget_bytes=plan.cache_payload_bytes,transport_factory=factory,close_resources=factory.close)
    ctx.expert_slot_engine=engine
    allocation=dict(allocation,cpu_master_pinned=True,transfer='direct_pinned_h2d',
        pinned_staging_slot_count=0,pinned_staging_payload_bytes=0,lifetime='engine',
        request_reset='cold_metadata_only',physical_allocation_count=1,
        resident_layers=list(range(1,depth+1)))
    ctx.expert_slot_allocation=allocation
    bootstrap._slots.clear();bootstrap.transport=None;del bootstrap,values
    initial=runtime.slot_audit(ctx)
    if initial['unique_storage_bytes']!=engine.payload_bytes:
        engine._poisoned=True;raise RuntimeError('Resident-prefix arena storage differs from actual count')
    ctx.expert_slot_storage_signature=initial['storage_signature'];guard()
    return engine,allocation


@contextmanager
def _request(depth,ctx,layout,plan,cap,move,guard,*,mode,request_id):
    """Original request wrapper with explicit prefix/count instead of64/310."""
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .local_single_no_clone import _hook_snapshot
    engine=getattr(ctx,'expert_slot_engine',None)
    if (engine is None or engine.closed or engine.poisoned or engine.slot_count!=slots(depth)
            or not isinstance(ctx.sink,runtime.EngineBridgeSink)):
        raise RuntimeError('One exact healthy resident-prefix arena is required')
    model,owner=ctx.model,threading.get_ident()
    if 'generate' in vars(model):raise RuntimeError('Model generation already has an override')
    native=model.generate
    state=dict(calls=0,cold=False,cache_stats=None,allocation=dict(ctx.expert_slot_allocation),
               transfer_records=None,gate_hook_count=0,_request=None)
    def wrapped(*args,**kwargs):
        if threading.get_ident()!=owner or state['calls']:
            raise RuntimeError('Only one generation on the cache owner is allowed')
        ids=kwargs.get('input_ids',args[0] if args else None)
        maximum=getattr(kwargs.get('generation_config'),'max_new_tokens',None)
        if ids is None or len(ids.shape)!=2 or ids.shape[0]!=1:
            raise ValueError('Resident-grid reserves require one native input request')
        validate_request_bounds(range(ids.shape[-1]),maximum)
        state['calls']+=1;audit=vars(model).get('_gamma_13g_dispatch_hooks')
        if type(audit) is not LruDispatchHooks or audit.owner!=owner:
            raise RuntimeError('A reviewed native dispatch audit is required')
        observer=audit.observer;guard();before_storage=runtime.slot_audit(ctx)
        request=runtime.SlotRequestRuntime(ctx,engine,mode,request_id,observer)
        state['_request']=request;request.begin()
        state['allocation'].update(request_generation=request.handle.generation,
            storage_signature=before_storage['storage_signature'],physical_storage_reused=True)
        cache=request.cache
        if (set(cache._by_key)!=expected_resident_keys(depth)
                or any(slot.key is not None for slot in cache._slots[64*depth:])):
            raise RuntimeError('Only the explicit resident prefix may survive logical reset')
        cache.verify_resident();state['remaining_layers_cold']=True
        expected=getattr(observer,'_expected_hooks',None)
        before=_hook_snapshot(model) if expected is not None else None
        handles,owned=[],{}
        try:
            if expected is not None and before!=expected:
                raise RuntimeError('Observer hooks changed before owner-pump installation')
            for layer in range(1,27):
                callback=partial(runtime._gate_pre,weakref.ref(request),layer)
                gate=model.model.layers[layer].mlp.gate
                handle=gate.register_forward_pre_hook(callback);handles.append(handle)
                owned[(id(gate),'_forward_pre_hooks',handle.id)]=id(callback)
            if expected is not None:
                after=_hook_snapshot(model)
                if (len(owned)!=26 or set(after)-set(before)!=set(owned)
                        or any(after.get(k)!=v for k,v in before.items())
                        or any(after.get(k)!=v for k,v in owned.items())):
                    raise RuntimeError('Unexpected hooks changed during resident-prefix installation')
                observer._expected_hooks=after
            state['gate_hook_count']=len(handles)
            with CachedExpertForwardContext(model,cache,layout=layout,
                    runner=grouped_cached_experts_forward) as dispatch:
                if '_gamma_13g_lru_context' in vars(model):raise RuntimeError('Overlapping cache dispatch context')
                model._gamma_13g_lru_context=dispatch
                try:result=native(*args,**kwargs)
                finally:
                    if audit.removed or audit.active is not None:audit.recover()
                    if vars(model).get('_gamma_13g_lru_context') is not dispatch:
                        model._expert_cache_poisoned=True;raise RuntimeError('Native dispatch changed during generation')
                    delattr(model,'_gamma_13g_lru_context')
            state['cache_stats']=dict(cache.stats)
            state['transfer_records']=[dict(record) for record,_ in request.transport.records]
            if any(row['gpu_stream_ms'] is None for row in state['transfer_records']):
                raise RuntimeError('A submitted expert copy did not drain')
            if runtime.slot_audit(ctx)['storage_signature']!=before_storage['storage_signature']:
                raise RuntimeError('Request changed physical resident-prefix storage')
            request.model_finished=True;return result
        finally:
            for handle in handles:handle.remove()
            if expected is not None:
                if _hook_snapshot(model)!=before:
                    model._expert_cache_poisoned=True;raise RuntimeError('Resident-prefix hook cleanup differs')
                observer._expected_hooks=before
    model.generate=wrapped
    try:yield state
    except BaseException as error:
        request=state['_request']
        if request is not None:
            try:request.abort()
            except BaseException as cleanup:
                model._expert_cache_poisoned=True;error.add_note('Resident-prefix cleanup unknown: '+repr(cleanup))
        raise
    finally:
        if vars(model).get('generate') is not wrapped:
            engine._poisoned=True;raise RuntimeError('Resident-prefix generation ownership changed')
        delattr(model,'generate')


@contextmanager
def installed(depth):
    """Enter outside existing execution/cache scopes and all model lifecycle."""
    depth=_depth(depth);counts=slot_counts(depth);count=slots(depth)
    from . import gamma_13g_experiment_v2 as gamma,cpu_fast_runtime as fast
    from . import layer_lru_13g_cache as layer,cpu_pooled_fences as pooled
    allocator=_allocator(depth);old_class=layer.cache_class;seed=resident_seed_class(depth)
    def cache_class(base,policy='layer'):
        if policy!='layer':raise ValueError('Resident-prefix experiment requires per-layer LRU')
        selected=old_class(base,policy)
        return type('ResidentPrefix'+selected.__name__,(seed,selected),{'__module__':__name__})
    bindings=[(gamma,'memory_plan',partial(memory_plan,depth)),
        (gamma,'validate_plan',partial(validate_plan,depth=depth)),
        (fast,'checked_context',partial(_checked_context,count)),
        (runtime,'initialize_persistent_slots',partial(_initialize,depth,allocator)),
        (runtime,'install_persistent_lru',partial(_request,depth)),
        (layer,'allocate_expert_cache',allocator),(layer,'SLOT_COUNT',count),
        (layer,'LAYER_SLOT_COUNTS',counts),(layer,'cache_class',cache_class),(pooled,'MAX_SLOTS',count)]
    before=[(module,name,getattr(module,name)) for module,name,_ in bindings]
    for module,name,value in bindings:setattr(module,name,value)
    try:yield dict(depth=depth,slots=count,layer_slot_counts=counts,memory=memory_accounting(depth))
    finally:
        for module,name,value in reversed(before):setattr(module,name,value)


resident_layout=installed
