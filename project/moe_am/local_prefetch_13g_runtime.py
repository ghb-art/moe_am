"""Per-request pinned LRU and asynchronous prediction bridge.

Only the model owner mutates the cache; the separate prediction worker delivers
CPU IDs to a bounded queue.  The native Gate remains the sole expert selector.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading
import time
import types

from .local_prefetch_13g_core import PrefetchArbiter, actual_batch_ready
from .local_prefetch_13g_pinned import DirectPinnedTransfer


class BridgeSink:
    """Forward every validated prediction to the old sink and to the inbox."""
    def __init__(self, inner):
        self.inner = inner
        self.arbiter = None
        self.mode = None

    def reset(self, request_id):
        if self.arbiter is not None:
            raise RuntimeError('Previous prefetch request was not released')
        self.inner.reset(request_id)

    def bind(self, arbiter, mode):
        if self.arbiter is not None or mode not in ('demand', 'prefetch'):
            raise ValueError('Invalid sink binding')
        self.arbiter, self.mode = arbiter, mode

    def __call__(self, metadata, ids):
        self.inner(metadata, ids)
        if self.mode != 'prefetch' or self.arbiter is None:
            raise RuntimeError('Unexpected asynchronous prediction delivery')
        self.arbiter.submit(metadata, ids)

    def get(self, step, layer): return self.inner.get(step, layer)
    def check_complete(self, *args, **kwargs): return self.inner.check_complete(*args, **kwargs)
    @property
    def count(self): return self.inner.count

    def release(self, expected_predictions):
        if self.arbiter is None:
            raise RuntimeError('Sink has no active request')
        try:
            return self.arbiter.finish(expected_predictions=expected_predictions)
        finally:
            self.arbiter, self.mode = None, None


def _step(observer):
    if getattr(observer, 'phase', None) != 'decode':
        return None
    step = getattr(observer, 'step', None)
    if step is None:
        step = observer.calls - 2
    if type(step) is not int or not 0 <= step < 64:
        raise RuntimeError('Invalid observed decode coordinate')
    return step


@contextmanager
def install_pinned_lru(ctx, layout, plan, cap, move, guard, *, mode, request_id):
    """Install one cold cache for exactly one native model.generate call.

    The existing gamma 13 GB trial installs its reviewed observer and dispatch
    guard before calling the temporary generate wrapper.  The wrapper adds
    exactly 26 owner-thread Gate prehooks, then verifies and restores the hook
    inventory before the surrounding guard exits.
    """
    from .deepseek_13gb_assembly_v2 import allocate_expert_cache, CachedExpertForwardContext
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .local_single_no_clone import _hook_snapshot

    if mode not in ('demand', 'prefetch') or not isinstance(ctx.sink, BridgeSink):
        raise ValueError('Expected one pinned LRU policy and bridge sink')
    model = ctx.model
    if 'generate' in vars(model):
        raise RuntimeError('Model generate already has an instance override')
    native = model.generate
    state = {'calls': 0, 'cold': False, 'cache_stats': None, 'allocation': None,
             'transfer_records': None, 'gate_hook_count': 0}
    owner = threading.get_ident()

    def wrapped(*args, **kwargs):
        if threading.get_ident() != owner or state['calls']:
            raise RuntimeError('Only one generation on the cache owner is allowed')
        state['calls'] += 1
        audit = vars(model).get('_gamma_13g_dispatch_hooks')
        if type(audit) is not LruDispatchHooks or audit.owner != owner:
            raise RuntimeError('A reviewed native dispatch audit is required')
        observer = audit.observer
        guard()
        cache, allocation = allocate_expert_cache(model, layout, 'cuda:0', plan=plan,
            allocator_receipt=cap, move_receipt=move, observe=guard)
        if cache._by_key or len(cache._slots) != 256:
            raise RuntimeError('Expected a cold, fixed 256-slot LRU')
        state['cold'] = True
        # Existing allocator constructs the reviewed device slots. Swap only
        # its still-unused pageable staging transport for direct pinned master
        # sources, preserving the same owner and transfer stream.
        old_transport = cache.transport
        def transfer_metadata():
            step = _step(observer)
            return {'phase': 'prefill' if step is None else 'decode', 'step': step}
        transport = DirectPinnedTransfer(old_transport.lookup, old_transport.stream,
                                         metadata=transfer_metadata)
        transport.validate_slots([slot.value for slot in cache._slots], cache.slot_bytes)
        old_transport.close()
        cache.transport = transport
        del old_transport
        allocation.update({'cpu_master_pinned': True, 'transfer': 'direct_pinned_h2d',
                           'pinned_staging_slot_count': 0, 'pinned_staging_payload_bytes': 0})
        state['allocation'] = allocation
        arbiter = PrefetchArbiter(request_id, cache)
        ctx.sink.bind(arbiter, mode)
        original_acquire = cache.acquire
        original_start = cache._start

        def start(bound_cache, key, slot, *, speculative=False):
            if bound_cache is not cache or threading.get_ident() != owner:
                raise RuntimeError('Expert transfer escaped the cache owner')
            previous, generation = slot.key, slot.generation
            result = original_start(key, slot, speculative=speculative)
            if result and previous is not None:
                arbiter.record_eviction(previous, generation)
            return result

        bound_start = types.MethodType(start, cache)
        cache._start = bound_start

        def acquire(bound_cache, key, *, protected=()):
            if bound_cache is not cache or threading.get_ident() != owner:
                raise RuntimeError('Expert access escaped the cache owner')
            phase_step = _step(observer)
            before = arbiter._resident(cache, key)
            origin = arbiter.prefetch_origin(key)
            started = time.perf_counter_ns()
            lease = original_acquire(key, protected=protected)
            elapsed = time.perf_counter_ns() - started
            arbiter.record_demand(phase_step, key[0], key[1], before, elapsed, origin=origin)
            if mode == 'prefetch' and phase_step is not None and actual_batch_ready(cache, protected):
                arbiter.pump(protected=protected)
            return lease

        bound_acquire = types.MethodType(acquire, cache)
        cache.acquire = bound_acquire
        expected = getattr(observer, '_expected_hooks', None)
        before_hooks = _hook_snapshot(model) if expected is not None else None
        if expected is not None and before_hooks != expected:
            raise RuntimeError('Observer hooks changed before owner-pump installation')
        handles, owned = [], {}
        try:
            for layer in range(1, 27):
                def gate_pre(_module, _args, _layer=layer):
                    if (threading.get_ident() != owner or vars(cache).get('acquire') is not bound_acquire
                            or vars(cache).get('_start') is not bound_start):
                        raise RuntimeError('Cache owner or acquire wrapper changed')
                    current = _step(observer)
                    if current is not None:
                        arbiter.close_gate(current, _layer)
                gate = model.model.layers[layer].mlp.gate
                handle = gate.register_forward_pre_hook(gate_pre)
                handles.append(handle)
                owned[(id(gate), '_forward_pre_hooks', handle.id)] = id(gate_pre)
            if expected is not None:
                after = _hook_snapshot(model)
                if (len(owned) != 26 or set(after) - set(before_hooks) != set(owned)
                        or any(after.get(k) != v for k, v in before_hooks.items())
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
            state['transfer_records'] = [dict(record) for record, _ in transport.records]
            if any(row['gpu_stream_ms'] is None for row in state['transfer_records']):
                raise RuntimeError('A submitted H2D copy did not drain')
            return result
        finally:
            for handle in handles:
                handle.remove()
            if expected is not None:
                if _hook_snapshot(model) != before_hooks:
                    model._expert_cache_poisoned = True
                    raise RuntimeError('Native Gate-hook cleanup differs')
                observer._expected_hooks = before_hooks

    model.generate = wrapped
    try:
        yield state
    finally:
        if vars(model).get('generate') is not wrapped:
            raise RuntimeError('Generation wrapper ownership changed')
        delattr(model, 'generate')
