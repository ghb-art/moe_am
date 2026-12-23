"""Opt-in, transport-safe removal of cross-decode expert-weight reuse.

Only logical residency changes.  The existing payload arena, transfer tokens,
compute fences, demand protection and pinned CPU source remain owned by their
original implementations.  A model observer calls ``begin_decode(step)`` once
before that token's prediction publications and ``finish_decode_layer(l, step)``
after the physical MoE layer has submitted and released its actual batch.
Prefill uses the unmodified selected cache.  No CUDA operation occurs here.
"""
from contextlib import contextmanager, nullcontext

from .expert_cache_runtime import CacheBusy, ExpertSlotCache, _key
from .cpu_background_cache import ConcurrentExpertSlotCache


class NoCrossTokenReuse:
    """One-token expert buffers over an existing fixed-slot implementation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ablation_step = None
        self._ablation_closed_layers = set()
        self._ablation_callbacks = []
        self.stats.update(ablation_prefill_invalidations=0,
                          ablation_decode_invalidations=0,
                          ablation_deferred_invalidations=0,
                          ablation_late_commit_invalidations=0)

    def _ablation_guard(self):
        return getattr(self, '_metadata_lock', None) or nullcontext()

    def _ablation_owner(self):
        # Both cache variants retain the original model-thread checks.
        self._check()

    def _ablation_open_locked(self):
        check = getattr(self, '_check_open_locked', None)
        if check is not None:
            check()
        elif self.closed or self.poisoned:
            raise RuntimeError('Expert cache is closed or poisoned')

    def _ablation_retire_locked(self, slot):
        generation = getattr(slot, '_ablation_expired_generation', None)
        if generation is None:
            return False
        if generation != slot.generation:
            raise RuntimeError('Expired expert generation changed before retirement')
        if slot.pins or id(slot) in getattr(self, '_busy_slots', {}):
            return False
        key = slot.key
        if key is not None:
            if self._by_key.get(key) is not slot:
                raise RuntimeError('Expired expert mapping changed unexpectedly')
            del self._by_key[key]
            self._ablation_callbacks.append((key, slot.generation))
            slot.key = None
        slot._ablation_expired_generation = None
        # Deliberately retain transfer, fences, source references and generation.
        return key is not None

    def _ablation_flush_callbacks(self):
        # Origin accounting acquires coordinator locks, never under metadata.
        with self._ablation_guard():
            pending, self._ablation_callbacks = self._ablation_callbacks, []
        callback = getattr(self, 'eviction_callback', None)
        if callback is not None:
            for key, generation in pending:
                callback(key, generation)

    def _ablation_expire_locked(self, layer, *, prefill):
        retired = 0
        for slot in self._slots:
            if slot.key is None or (layer is not None and slot.key[0] != layer):
                continue
            if getattr(slot, '_ablation_expired_generation', None) is None:
                slot._ablation_expired_generation = slot.generation
                counter = ('ablation_prefill_invalidations' if prefill
                           else 'ablation_decode_invalidations')
                self.stats[counter] += 1
                if slot.pins or id(slot) in getattr(self, '_busy_slots', {}):
                    self.stats['ablation_deferred_invalidations'] += 1
            retired += self._ablation_retire_locked(slot)
        # An admitted producer may be outside the metadata lock submitting H2D.
        # Mark its generation for retirement at reservation commit/rollback.
        for ticket in getattr(self, '_starting', {}).values():
            if layer is None or ticket.key[0] == layer:
                ticket._ablation_expired = True
        return retired

    def begin_decode(self, step):
        """Drop prefill once, then advance the token epoch without global clears.

        Repeated notification of the current step is harmless.  Backwards or
        skipped notifications are protocol errors; no future-layer prefetch is
        cleared when moving from decode t to t+1.
        """
        self._ablation_owner()
        if type(step) is not int or step < 0:
            raise ValueError('Expected a nonnegative physical decode step')
        with self._ablation_guard():
            previous = self._ablation_step
            if previous == step:
                return False
            if (previous is None and step != 0) or (previous is not None and step != previous + 1):
                raise ValueError('Decode steps must begin at zero and advance once')
            if previous is None:
                self._ablation_expire_locked(None, prefill=True)
            self._ablation_step = step
            self._ablation_closed_layers.clear()
        self._ablation_flush_callbacks()
        return True

    def finish_decode_layer(self, layer, step):
        """Expire only this layer after its real expert uses have been released.

        In-flight transfers and reader fences stay attached to the physical
        slots; their usual drain protocol still protects the next overwrite.
        A still-live lease is marked and logically retired on its later release.
        """
        self._ablation_owner()
        if type(layer) is not int or layer < 1:
            raise ValueError('Only physical routed-MoE layers may be finished')
        with self._ablation_guard():
            if step != self._ablation_step or self._ablation_step is None:
                raise ValueError('Layer retirement belongs to another decode step')
            if layer in self._ablation_closed_layers:
                raise ValueError('Physical MoE layer already finished this token')
            capacity = getattr(self, 'layer_capacity', None)
            if callable(capacity):
                capacity(layer)
            self._ablation_closed_layers.add(layer)
            retired = self._ablation_expire_locked(layer, prefill=False)
        self._ablation_flush_callbacks()
        return retired

    def _ablation_check_demand(self, key):
        with self._ablation_guard():
            if self._ablation_step is not None and key[0] in self._ablation_closed_layers:
                raise CacheBusy('The physical expert layer already finished this token')
            slot = self._by_key.get(key)
            if (slot is not None and getattr(slot, '_ablation_expired_generation', None) is not None
                    and id(slot) not in getattr(self, '_busy_slots', {})):
                raise CacheBusy('An expired expert still has a live consumer lease')

    def acquire(self, key, *, protected=()):
        key = _key(key)
        self._ablation_check_demand(key)
        return super().acquire(key, protected=protected)

    def prefetch(self, key, *, protected=()):
        key = _key(key)
        with self._ablation_guard():
            self._ablation_open_locked()
            if self._ablation_step is not None and key[0] in self._ablation_closed_layers:
                return False
        try:
            return super().prefetch(key, protected=protected)
        finally:
            self._ablation_flush_callbacks()

    def resident(self, key):
        key = _key(key)
        with self._ablation_guard():
            self._ablation_open_locked()
            if self._ablation_step is not None and key[0] in self._ablation_closed_layers:
                return 'missing'
            ticket = getattr(self, '_starting', {}).get(key)
            if ticket is not None:
                return 'missing' if getattr(ticket, '_ablation_expired', False) else 'inflight'
            slot = self._by_key.get(key)
            if slot is None or getattr(slot, '_ablation_expired_generation', None) is not None:
                return 'missing'
            if id(slot) in getattr(self, '_busy_slots', {}):
                return 'inflight'
            return 'inflight' if slot.transfer is not None and not slot.transfer.query() else 'ready'

    def _reserve_locked(self, key, protected, speculative):
        if self._ablation_step is not None and key[0] in self._ablation_closed_layers:
            return None
        ticket = super()._reserve_locked(key, protected, speculative)
        if ticket is not None:
            ticket._ablation_generation = ticket.slot.generation
            ticket._ablation_expired = False
        return ticket

    def _rollback_locked(self, ticket, error=None):
        slot = ticket.slot
        # The base calls rollback both for a committed transfer and cancellation.
        committed = slot.generation != ticket._ablation_generation
        if committed and not getattr(ticket, '_ablation_expired', False):
            # A globally selected slot could have retired an old different
            # layer while this reservation safely installed its new identity.
            slot._ablation_expired_generation = None
        if getattr(ticket, '_ablation_expired', False) and committed:
            if slot.key != ticket.key or slot.generation != ticket._ablation_generation + 1:
                raise RuntimeError('Expired reservation committed an unexpected generation')
            slot._ablation_expired_generation = slot.generation
            self.stats['ablation_late_commit_invalidations'] += 1
        super()._rollback_locked(ticket, error)
        self._ablation_retire_locked(slot)

    def _submit_reserved(self, ticket):
        try:
            return super()._submit_reserved(ticket)
        finally:
            self._ablation_flush_callbacks()

    def _release(self, lease, completion):
        super()._release(lease, completion)
        self._ablation_retire_locked(self._slots[lease._index])

    def release(self, lease, completion):
        try:
            return super().release(lease, completion)
        finally:
            self._ablation_flush_callbacks()

    def release_after_poison(self, lease, completion):
        try:
            return super().release_after_poison(lease, completion)
        finally:
            self._ablation_flush_callbacks()

    def ablation_audit(self):
        """Small CPU-only snapshot before request close; contains no payload."""
        with self._ablation_guard():
            return {'decode_step': self._ablation_step,
                    'closed_layers': sorted(self._ablation_closed_layers),
                    'logical_resident_count': len(self._by_key),
                    'pending_reservation_count': len(getattr(self, '_starting', {})),
                    'deferred_retirement_count': sum(
                        getattr(s, '_ablation_expired_generation', None) is not None
                        for s in self._slots),
                    'live_lease_count': sum(s.pins for s in self._slots),
                    'retained_transfer_count': sum(s.transfer is not None for s in self._slots),
                    'retained_fence_count': sum(len(s.fences) for s in self._slots),
                    'physical_payload_bytes': self.payload_bytes,
                    'invalidations': {k: v for k, v in self.stats.items()
                                      if k.startswith('ablation_')}}


def cache_class(base):
    """Wrap an already-selected layer/stream policy without allocating payload."""
    if not isinstance(base, type) or not issubclass(base, ExpertSlotCache):
        raise TypeError('Expected an existing expert-slot implementation')
    if issubclass(base, NoCrossTokenReuse):
        raise ValueError('No-reuse policy is already installed')
    return type('NoCrossToken' + base.__name__, (NoCrossTokenReuse, base),
                {'__module__': __name__})


@contextmanager
def installed(no_reuse=True):
    """Scope the opt-in policy inside the old selected execution context.

    Restores every binding, including nested background installer/type checks.
    Cache requests and all their pending work must drain before leaving scope.
    """
    if type(no_reuse) is not bool:
        raise TypeError('no_reuse must be bool')
    if not no_reuse:
        yield {'no_cross_token_reuse': False, 'extra_payload_bytes': 0}
        return
    from . import persistent_expert_slots as slots
    from . import local_prefetch_13g_runtime_v2 as runtime
    from . import cpu_background_runtime as background
    from . import deepseek_segmented_cache_adapter as adapter
    from . import gamma_13g_dispatch_v2 as dispatch
    from .cpu_fast_runtime import checked_context

    concurrent_active = issubclass(slots.ExpertSlotCache, ConcurrentExpertSlotCache)
    selected = cache_class(slots.ExpertSlotCache)
    plain = runtime.ExpertSlotCache if concurrent_active else cache_class(runtime.ExpertSlotCache)
    concurrent = cache_class(background.ConcurrentExpertSlotCache) if concurrent_active else background.ConcurrentExpertSlotCache
    managed = selected if concurrent_active else background.ManagedCache
    original_install = background.installed
    runner = adapter.grouped_cached_experts_forward

    def check(model, owner):
        return checked_context(model, owner, cache_type=selected, runner=runner)

    @contextmanager
    def background_install(*, execution_context=None):
        with original_install(execution_context=execution_context):
            slots.ExpertSlotCache = selected
            adapter.grouped_cached_experts_forward = runner
            yield

    bindings = [(slots, 'ExpertSlotCache', selected), (runtime, 'ExpertSlotCache', plain),
                (background, 'ManagedCache', managed),
                (background, 'ConcurrentExpertSlotCache', concurrent),
                (background, 'checked_background_context', check),
                (background, 'installed', background_install),
                (dispatch, '_checked_context', check)]
    before = [(module, name, getattr(module, name)) for module, name, _ in bindings]
    try:
        for module, name, value in bindings:
            setattr(module, name, value)
        yield {'no_cross_token_reuse': True, 'extra_payload_bytes': 0,
               'selected_cache_class': selected.__name__,
               'lifetime': 'prefill retained; decode weights expire after real layer batch'}
    finally:
        for module, name, value in reversed(before):
            setattr(module, name, value)
