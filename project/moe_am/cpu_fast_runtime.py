"""Scoped integration of the common native-ID runner and lazy fence cache.

Only this independent worker changes module bindings. Frozen campaign sources,
prediction math, slot payload and the native model modules remain unchanged.
The original bindings are restored on success and on an exception.
"""
from contextlib import contextmanager
import threading

from .cpu_background_runtime import ManagedCache
from .cpu_fast_cache import (FastConcurrentExpertSlotCache, FastExpertSlotCache,
                             OrderedComputeFenceFactory)
from .expert_cache_runtime import ExpertSlotCache


class FastManagedCache(FastConcurrentExpertSlotCache):
    """Retain the existing scheduler join-before-drain lifecycle."""
    def close(self):
        if getattr(self, 'coordinator', None) is not None:
            self.coordinator.stop_background()
        return super().close()

    def abort(self):
        if getattr(self, 'coordinator', None) is not None:
            self.coordinator.stop_background(raise_error=False)
        return super().abort()


def checked_context(model, owner, *, cache_type, runner):
    """The unchanged ownership, exact type, binding and physical layer audit."""
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext
    context = vars(model).get('_gamma_13g_lru_context')
    if (threading.get_ident() != owner or getattr(model, '_expert_cache_poisoned', False)
            or type(context) is not CachedExpertForwardContext
            or context.model is not model or context.entered is not True
            or context.runner is not runner or type(context.cache) is not cache_type
            or context.cache._owner_thread != owner or context.cache.closed or context.cache.poisoned
            or len(context.cache._slots) != 256 or context.layers != tuple(range(1, 27))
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


@contextmanager
def installed(variant, mode, torch):
    """Install one arm in one independent worker; never patch platform state.

    ``runner`` changes only common expert traversal. ``cache`` additionally
    uses the same lazy-fence policy for demand and background arms. The fence
    recorder is created at the first actual expert operation, after the model
    exists, on the model's current stream; every later use verifies that stream.
    """
    from . import cpu_background_runtime as background
    from . import deepseek_segmented_cache_adapter as adapter
    from . import gamma_13g_dispatch_v2 as dispatch
    from . import local_prefetch_13g_runtime_v2 as runtime
    from . import persistent_expert_slots as slots
    from .cpu_fast_runner import grouped_forward

    if variant not in ('runner', 'cache') or mode not in ('demand', 'background'):
        raise ValueError('Unknown independent execution variant or arm')
    cache_type = (FastManagedCache if variant == 'cache' else ManagedCache) if mode == 'background' else (
        FastExpertSlotCache if variant == 'cache' else ExpertSlotCache)
    # Store all replaced references before modifying any binding. The nested
    # original background context still owns its own scheduler/runtime changes.
    originals = (slots.ExpertSlotCache, runtime.ExpertSlotCache,
                 adapter.grouped_cached_experts_forward, dispatch._checked_context,
                 background.ManagedCache, background.ConcurrentExpertSlotCache,
                 background.checked_background_context, background.installed)
    original_background_install = background.installed
    factory = None

    def runner(experts, layer, hidden, ids, weights, cache, **kwargs):
        nonlocal factory
        if variant == 'cache':
            if 'completion_factory' in kwargs:
                raise RuntimeError('Optimized worker requires the stream-verified recorder')
            if factory is None:
                factory = OrderedComputeFenceFactory(hidden.device)
            kwargs['completion_factory'] = factory
        return grouped_forward(experts, layer, hidden, ids, weights, cache, **kwargs)

    def check(model, owner):
        return checked_context(model, owner, cache_type=cache_type, runner=runner)

    @contextmanager
    def background_install(*, execution_context=None):
        with original_background_install(execution_context=execution_context):
            # The frozen context installs its own old runner. Replace only that
            # owned binding inside its lifetime; its finalizer restores correctly.
            adapter.grouped_cached_experts_forward = runner
            slots.ExpertSlotCache = cache_type
            yield

    slots.ExpertSlotCache = cache_type
    adapter.grouped_cached_experts_forward = runner
    dispatch._checked_context = check
    if mode == 'demand':
        # Request callbacks invoke this class directly rather than virtual
        # instance acquire, so their class reference must match the new cache.
        runtime.ExpertSlotCache = cache_type
    else:
        background.ManagedCache = cache_type
        if variant == 'cache':
            background.ConcurrentExpertSlotCache = FastConcurrentExpertSlotCache
        background.checked_background_context = check
        background.installed = background_install
    try:
        yield
    finally:
        (slots.ExpertSlotCache, runtime.ExpertSlotCache,
         adapter.grouped_cached_experts_forward, dispatch._checked_context,
         background.ManagedCache, background.ConcurrentExpertSlotCache,
         background.checked_background_context, background.installed) = originals
