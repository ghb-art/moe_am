"""Scoped 256-slot global/per-layer LRU over one persistent BF16 arena.

This adapter allocates no model/history copies and changes no routing math.
The existing engine owns the arena across cold logical requests.  Only the
victim domain changes for the layer arm; leases, copy reservations, compute
fences, demand priority and transfer lifetime remain the reviewed ones.
"""
from __future__ import annotations

from contextlib import contextmanager
import os

from .expert_cache_runtime import _key
from .cpu_background_cache import _Reservation


SLOT_COUNT = 256
SLOT_BYTES = 17_301_504
LAYER_SLOT_COUNTS = {layer: 10 if layer <= 22 else 9 for layer in range(1, 27)}


def _policy(value):
    if value not in ('global', 'layer'):
        raise ValueError('Cache policy must be global or layer')
    return value


def _counts(value):
    value = dict(value)
    if (not value or any(type(layer) is not int or layer < 1 or type(count) is not int
                         or count < 1 for layer, count in value.items())):
        raise ValueError('Expected positive physical MoE layer slot counts')
    return dict(sorted(value.items()))


class LayerScopedLRU:
    """Restrict the inherited lazy LRU victim search to one physical layer.

    The ordinary cache has one owner.  In a concurrent cache the selection
    domain is set only while the existing metadata lock owns a reservation.
    No host/CUDA wait is moved into that lock.
    """
    cache_policy = 'layer'

    def __init__(self, *args, layer_slot_counts=None, **kwargs):
        counts = _counts(LAYER_SLOT_COUNTS if layer_slot_counts is None else layer_slot_counts)
        super().__init__(*args, **kwargs)
        if sum(counts.values()) != len(self._slots):
            raise ValueError('Layer partitions must cover every physical slot exactly once')
        self._layer_slot_counts = counts
        self._layer_slots = {}
        offset = 0
        for layer, count in counts.items():
            self._layer_slots[layer] = tuple(self._slots[offset:offset + count])
            offset += count
        self._selection_layer = None

    def layer_capacity(self, layer):
        try:
            return self._layer_slot_counts[layer]
        except (KeyError, TypeError):
            raise ValueError('Dense or unknown layer has no routed expert slots') from None

    @contextmanager
    def _selection(self, key):
        layer = _key(key)[0]
        self.layer_capacity(layer)
        previous = self._selection_layer
        self._selection_layer = layer
        try:
            yield
        finally:
            self._selection_layer = previous

    def acquire(self, key, *, protected=()):
        if hasattr(self, '_metadata_lock'):
            # _reserve_locked establishes the domain under the inherited lock.
            self.layer_capacity(_key(key)[0])
            return super().acquire(key, protected=protected)
        with self._selection(key):
            return super().acquire(key, protected=protected)

    def prefetch(self, key, *, protected=()):
        if hasattr(self, '_metadata_lock'):
            self.layer_capacity(_key(key)[0])
            return super().prefetch(key, protected=protected)
        with self._selection(key):
            return super().prefetch(key, protected=protected)

    def _reserve_locked(self, key, protected, speculative):
        # Same FastConcurrentExpertSlotCache reservation protocol. The layer is
        # a local argument, so producer and model never share a selection field.
        layer = _key(key)[0]
        self.layer_capacity(layer)
        ready, fallback = self._layer_best_victims(layer, protected, self._busy_slots)
        slot = ready if ready is not None else (None if speculative else fallback)
        if slot is None:
            return None
        ticket = _Reservation(key, slot, speculative)
        slot.pins += 1
        self._busy_slots[id(slot)] = ticket
        self._starting[key] = ticket
        return ticket

    def _best_victims(self, protected, busy):
        if self._selection_layer not in self._layer_slots:
            raise RuntimeError('Layer LRU selection requires the requesting physical layer')
        return self._layer_best_victims(self._selection_layer, protected, busy)

    def _layer_best_victims(self, layer, protected, busy):
        ready = fallback = None
        ready_rank = None
        # Physical order resolves untouched/empty ties exactly as global LRU.
        for slot in self._layer_slots[layer]:
            if slot.key is not None and slot.key[0] != layer:
                raise RuntimeError('Expert mapping escaped its physical layer partition')
            if slot.pins or id(slot) in busy or slot.key in protected:
                continue
            if fallback is None or slot.touched < fallback.touched:
                fallback = slot
            rank = (slot.key is not None, slot.touched)
            if ready_rank is not None and rank >= ready_rank:
                continue
            if self._ready_slot(slot):
                ready, ready_rank = slot, rank
                if slot.key is None and not slot.touched:
                    break
        return ready, fallback

    def close(self):
        result = super().close()
        self._layer_slots.clear()
        self._selection_layer = None
        return result

    def abort(self):
        result = super().abort()
        self._layer_slots.clear()
        self._selection_layer = None
        return result


def cache_class(base_cls, policy='layer'):
    """Wrap an already selected fast/stream/managed cache class, without rebinding it."""
    _policy(policy)
    if policy == 'global':
        return base_cls
    if not callable(getattr(base_cls, '_best_victims', None)):
        raise TypeError('Layer adaptation requires the existing lazy-victim cache')
    return type('Layer' + base_cls.__name__, (LayerScopedLRU, base_cls),
                {'__module__': __name__})


def allocate_arena_slots(examples, slot_count, *, device, torch):
    """Allocate once, then return nonoverlapping contiguous matrix views.

    CPU is accepted for small contract tests. Production admission separately
    requires CUDA and the exact 256-slot/17,301,504-byte DeepSeek layout.
    """
    examples = tuple(examples)
    if (type(slot_count) is not int or slot_count < 1 or len(examples) != 2
            or any(not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16
                   or not x.is_contiguous() or x.numel() < 1 for x in examples)):
        raise ValueError('Expected two nonempty BF16 expert matrix templates')
    sizes = [x.numel() for x in examples]
    width = sum(sizes)
    arena = torch.empty(slot_count * width, dtype=torch.bfloat16, device=device)
    slots = []
    for index in range(slot_count):
        parts, offset = [], index * width
        for example, size in zip(examples, sizes):
            parts.append(arena.narrow(0, offset, size).view(tuple(example.shape)))
            offset += size
        slots.append(tuple(parts))
    validate_arena_slots(slots, width * arena.element_size(), device=device,
                         require_cuda=torch.device(device).type == 'cuda', torch=torch)
    return slots


def validate_arena_slots(slots, slot_bytes, *, device=None, require_cuda=True, torch=None):
    """Validate the *entire* single arena, including byte ranges and part shapes.

    Accepting shared storage is safe only for these disjoint, ordered views;
    aliases, gaps, incorrect offsets, extra retained payload and dtype/device
    differences remain errors. This is run at creation/request boundaries only.
    """
    if torch is None:
        import torch
    slots = tuple(tuple(slot) for slot in slots)
    if not slots or type(slot_bytes) is not int or slot_bytes < 1:
        raise ValueError('A nonempty fixed-byte arena is required')
    expected_device = None if device is None else torch.device(device)
    storage_marker = storage_bytes = None
    offset = 0
    template = None
    for slot in slots:
        if len(slot) != 2:
            raise ValueError('Each expert slot must contain the two packed matrices')
        shapes = tuple(tuple(x.shape) if isinstance(x, torch.Tensor) else None for x in slot)
        if template is None:
            template = shapes
        elif shapes != template:
            raise ValueError('All arena slot part shapes must match')
        start = offset
        for tensor in slot:
            if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16
                    or not tensor.is_contiguous() or tensor.numel() < 1
                    or (require_cuda and tensor.device.type != 'cuda')
                    or (expected_device is not None and tensor.device != expected_device)):
                raise ValueError('Expected contiguous BF16 arena views on the admitted device')
            storage = tensor.untyped_storage()
            marker = str(tensor.device), storage.data_ptr()
            if storage_marker is None:
                storage_marker, storage_bytes = marker, storage.nbytes()
            if marker != storage_marker or storage.nbytes() != storage_bytes:
                raise ValueError('Every expert view must share the one arena storage')
            current = tensor.storage_offset() * tensor.element_size()
            size = tensor.numel() * tensor.element_size()
            if current != offset or current + size > storage_bytes:
                raise ValueError('Expert arena ranges overlap, contain gaps, or escape storage')
            offset += size
        if offset - start != slot_bytes:
            raise ValueError('Expert arena slot payload differs from the admitted bytes')
    if offset != storage_bytes or offset != len(slots) * slot_bytes:
        raise ValueError('Arena storage includes missing or extra physical payload')
    return {'unique_storage_count': 1, 'unique_storage_bytes': storage_bytes,
            'slot_count': len(slots), 'slot_bytes': slot_bytes,
            'part_shapes': [list(x) for x in template], 'device': storage_marker[0]}


def _validate_transfer_arena(self, slots, slot_bytes):
    return validate_arena_slots(slots, slot_bytes, device=self.stream.device)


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


class ProgressiveDemandView:
    """Consume a large real prefill batch in ascending expert order.

    Only future/current real experts remain protected. A consumed expert becomes
    evictable *after* its existing lease release records the compute fence. No
    tensor math or real expert traversal changes, and fences still govern reuse.
    """
    def __init__(self, cache, keys):
        self.cache = cache
        self.order = tuple(sorted(_key(key) for key in keys))
        if not self.order or len(set(self.order)) != len(self.order):
            raise ValueError('Expected unique actual prefill expert keys')
        self.keys = frozenset(self.order)
        self.offset = 0
        self._leased = None

    @property
    def poisoned(self):
        return self.cache.poisoned

    @poisoned.setter
    def poisoned(self, value):
        self.cache.poisoned = value

    def acquire(self, key):
        if (self._leased is not None or self.offset >= len(self.order)
                or key != self.order[self.offset]):
            raise RuntimeError('Native prefill traversal changed or a lease is still active')
        lease = self.cache.acquire(key, protected=self.keys)
        self._leased = lease
        self.offset += 1
        return lease

    def release(self, lease, completion):
        if self._leased is not lease:
            raise ValueError('Unknown progressive prefill lease')
        result = self.cache.release(lease, completion)
        self._leased = None
        self.keys = frozenset(self.order[self.offset:])
        if hasattr(self.cache, '_metadata_lock'):
            with self.cache._metadata_lock:
                if not self.cache._demand_active:
                    raise RuntimeError('Progressive native demand lost its active batch')
                self.cache._active_demand = self.keys
        return result


def layout_metadata(ctx, policy):
    _policy(policy)
    engine = getattr(ctx, 'expert_slot_engine', None)
    if engine is None or engine.closed or engine.slot_count != SLOT_COUNT:
        raise ValueError('A live persistent 256-slot expert engine is required')
    result = validate_arena_slots(engine.slots, SLOT_BYTES)
    if result['unique_storage_bytes'] != SLOT_COUNT * SLOT_BYTES:
        raise RuntimeError('Contiguous expert arena payload changed')
    return dict(result, policy=policy, slot_arena='contiguous_single_arena',
                layer_slot_counts=({str(k): v for k, v in LAYER_SLOT_COUNTS.items()}
                                   if policy == 'layer' else {}),
                logical_reset='cold_metadata_only', lifetime='engine')


@contextmanager
def installed(policy, torch=None):
    """Enter after the selected execution scopes and before model assembly.

    All bindings, including inherited transport validation, are restored on any
    exit. Request/model work must drain before leaving this scope.
    """
    _policy(policy)
    from . import deepseek_13gb_assembly_v2 as assembly
    from . import persistent_expert_slots as slots
    from . import local_prefetch_13g_runtime_v2 as runtime
    from . import cpu_background_runtime as background
    from . import deepseek_segmented_cache_adapter as adapter
    from . import gamma_13g_dispatch_v2 as dispatch
    from .cpu_fast_runtime import checked_context
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .local_prefetch_13g_pinned import DirectPinnedTransfer

    # The selected worker adapts only its active mode. In demand mode the
    # background class bindings deliberately remain raw; in background mode
    # runtime.ExpertSlotCache is the unused raw single-owner reference. Do not
    # require the inactive mode to have the selected lazy/stream helpers.
    background_active = issubclass(slots.ExpertSlotCache, ConcurrentExpertSlotCache)
    selected = cache_class(slots.ExpertSlotCache, policy)
    plain = (runtime.ExpertSlotCache if background_active
             else cache_class(runtime.ExpertSlotCache, policy))
    concurrent = (cache_class(background.ConcurrentExpertSlotCache, policy)
                  if background_active else background.ConcurrentExpertSlotCache)
    managed = selected if background_active else background.ManagedCache
    original_runner = adapter.grouped_cached_experts_forward
    original_view = adapter._GroupedDemandView
    original_background = background.installed

    def demand_view(cache, keys):
        capacity = getattr(cache, 'layer_capacity', None)
        if callable(capacity) and keys and len(keys) > capacity(keys[0][0]):
            return ProgressiveDemandView(cache, keys)
        return original_view(cache, keys)

    def check(model, owner):
        return checked_context(model, owner, cache_type=selected, runner=original_runner)

    @contextmanager
    def background_install(*, execution_context=None):
        with original_background(execution_context=execution_context):
            adapter.grouped_cached_experts_forward = original_runner
            slots.ExpertSlotCache = selected
            yield

    bindings = [(assembly, 'allocate_expert_cache', allocate_expert_cache),
                (slots, 'ExpertSlotCache', selected), (runtime, 'ExpertSlotCache', plain),
                (background, 'ManagedCache', managed),
                (background, 'ConcurrentExpertSlotCache', concurrent),
                (background, 'checked_background_context', check),
                (background, 'installed', background_install),
                (adapter, '_GroupedDemandView', demand_view),
                (dispatch, '_checked_context', check)]
    previous = [(module, name, getattr(module, name)) for module, name, _ in bindings]
    had_validator = 'validate_slots' in vars(DirectPinnedTransfer)
    previous_validator = vars(DirectPinnedTransfer).get('validate_slots')
    try:
        for module, name, value in bindings:
            setattr(module, name, value)
        DirectPinnedTransfer.validate_slots = _validate_transfer_arena
        yield
    finally:
        if had_validator:
            DirectPinnedTransfer.validate_slots = previous_validator
        else:
            delattr(DirectPinnedTransfer, 'validate_slots')
        for module, name, value in reversed(previous):
            setattr(module, name, value)
