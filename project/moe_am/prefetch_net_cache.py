"""Opt-in low-priority admission over the existing layer-local expert cache.

Only private CPU slot metadata and victim priority change.  No expert payload,
history, staging tensor, CUDA stream or event is allocated by this module.
Unused speculative experts are below demand-used experts in replacement order;
their first real acquire promotes them through the retained ``_touch`` path.

Enter ``installed('low_priority')`` *inside* the existing selected execution
scope, around both model assembly and all requests using that model.  All
in-flight work must drain before leaving it.  ``installed('original')`` is a
no-op and provides the same caller interface for the reference arm.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading

from .cpu_background_cache import ConcurrentExpertSlotCache


POLICIES = ('original', 'low_priority')


def _policy(value):
    if value not in POLICIES:
        raise ValueError('Expected original or low_priority prefetch admission')
    return value


class LowPriorityPrefetch:
    """Metadata-only priority tier, preserving the inherited transfer protocol.

    A generation stamp is stored on each existing ``_Slot``.  Stale stamps
    cannot classify a replacement generation as an unused prefetch.  Empty
    slots are always preferred, followed by unused prefetches, then real-demand
    records; ordinary touch order and physical slot order resolve ties inside
    each tier.  Only eligible, unleased destinations are examined.
    """
    prefetch_admission_policy = 'low_priority'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._net_submission = threading.local()
        self.stats['low_priority_prefetch_admissions'] = 0
        self.stats['low_priority_demand_promotions'] = 0

    @staticmethod
    def _unused_prefetch(slot):
        return (slot.key is not None and
                getattr(slot, '_net_prefetch_generation', -1) == slot.generation)

    def _touch(self, slot):
        if getattr(self._net_submission, 'speculative', False):
            # Keep the inherited monotonic timestamp for order *within* the
            # speculative tier.  The rank below prevents this from promoting
            # the record into the demand/MRU tier.
            super()._touch(slot)
            slot._net_prefetch_generation = slot.generation
            self.stats['low_priority_prefetch_admissions'] += 1
        else:
            if self._unused_prefetch(slot):
                self.stats['low_priority_demand_promotions'] += 1
            slot._net_prefetch_generation = -1
            super()._touch(slot)

    def _submit_reserved(self, ticket):
        # The flag is thread-local: a concurrent model acquire must never
        # inherit the producer's speculative admission while H2D is submitted.
        previous = getattr(self._net_submission, 'speculative', False)
        if previous:
            raise RuntimeError('Nested speculative cache submission')
        self._net_submission.speculative = bool(ticket.speculative)
        try:
            return super()._submit_reserved(ticket)
        finally:
            self._net_submission.speculative = previous

    def _net_rank(self, slot):
        return slot.key is not None, not self._unused_prefetch(slot), slot.touched

    def _net_best_victims(self, slots, protected, busy, *, layer=None):
        ready = fallback = None
        ready_rank = fallback_rank = None
        for slot in slots:
            if layer is not None and slot.key is not None and slot.key[0] != layer:
                raise RuntimeError('Expert mapping escaped its physical layer partition')
            if slot.pins or id(slot) in busy or slot.key in protected:
                continue
            rank = self._net_rank(slot)
            if fallback_rank is None or rank < fallback_rank:
                fallback, fallback_rank = slot, rank
            if ready_rank is not None and rank >= ready_rank:
                continue
            if self._ready_slot(slot):
                ready, ready_rank = slot, rank
                if slot.key is None and not slot.touched:
                    break
        return ready, fallback

    def _best_victims(self, protected, busy):
        # Current production uses LayerScopedLRU._reserve_locked, which calls
        # _layer_best_victims directly.  Retain the generic fast-cache route
        # for small CPU contracts without accidentally bypassing a partition.
        partitions = getattr(self, '_layer_slots', None)
        if partitions is not None:
            layer = getattr(self, '_selection_layer', None)
            if layer not in partitions:
                raise RuntimeError('Layer-local victim selection has no physical layer')
            return self._net_best_victims(partitions[layer], protected, busy, layer=layer)
        return self._net_best_victims(self._slots, protected, busy)

    def _layer_best_victims(self, layer, protected, busy):
        return self._net_best_victims(self._layer_slots[layer], protected, busy, layer=layer)


def cache_class(base, policy='low_priority'):
    """Wrap one already-selected concurrent class; do not build another cache."""
    _policy(policy)
    if policy == 'original':
        return base
    if not isinstance(base, type) or not issubclass(base, ConcurrentExpertSlotCache):
        raise TypeError('Low-priority admission requires the existing concurrent cache')
    if issubclass(base, LowPriorityPrefetch):
        raise RuntimeError('Low-priority admission cannot be installed twice')
    return type('LowPriority' + base.__name__, (LowPriorityPrefetch, base),
                {'__module__': __name__})


@contextmanager
def installed(policy='low_priority'):
    """Adapt the selected execution classes and exact native-context audit.

    The inherited background scope has captured its prior class.  It is
    therefore wrapped, not bypassed, and the new exact class is reapplied
    after that scope enters.  All bindings are restored on every exit.
    """
    _policy(policy)
    if policy == 'original':
        yield {'policy': policy, 'extra_GPU_or_pinned_storage_bytes': 0}
        return
    from . import persistent_expert_slots as slots
    from . import cpu_background_runtime as background
    from . import deepseek_segmented_cache_adapter as adapter
    from . import gamma_13g_dispatch_v2 as dispatch
    from .cpu_fast_runtime import checked_context

    selected = cache_class(slots.ExpertSlotCache)
    concurrent = cache_class(background.ConcurrentExpertSlotCache)
    original_install = background.installed
    runner = adapter.grouped_cached_experts_forward

    def check(model, owner):
        return checked_context(model, owner, cache_type=selected, runner=runner)

    @contextmanager
    def background_install(*, execution_context=None):
        with original_install(execution_context=execution_context):
            # Existing nested scopes may reset these two captured bindings.
            # Preserve the same real expert runner and our selected cache type.
            slots.ExpertSlotCache = selected
            adapter.grouped_cached_experts_forward = runner
            yield

    bindings = [(slots, 'ExpertSlotCache', selected),
                (background, 'ManagedCache', selected),
                (background, 'ConcurrentExpertSlotCache', concurrent),
                (background, 'checked_background_context', check),
                (background, 'installed', background_install),
                (dispatch, '_checked_context', check)]
    before = [(module, name, getattr(module, name)) for module, name, _ in bindings]
    try:
        for module, name, value in bindings:
            setattr(module, name, value)
        yield {'policy': policy, 'selected_cache_class': selected.__name__,
               'extra_GPU_or_pinned_storage_bytes': 0,
               'metadata_bound': 'one generation stamp per existing slot plus one thread-local submission flag'}
    finally:
        for module, name, value in reversed(before):
            setattr(module, name, value)
