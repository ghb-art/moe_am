"""Global versus layer victim domains over the same persistent 256-slot arena.

Reuse the frozen LFU accounting and all transport/lease machinery. The global
LRU path calls the existing base cache's global victim selector; global LFU
uses that same full physical slot domain, with the frozen resident counts.
"""
from contextlib import contextmanager
from .lfu_small_policy import installed as lfu_installed, frequency


def global_lfu_victims(cache, protected, busy):
    ready = fallback = None
    ready_rank = fallback_rank = None
    for slot in cache._slots:
        if slot.pins or id(slot) in busy or slot.key in protected:
            continue
        rank = (slot.key is not None, frequency(slot), slot.touched)
        if fallback_rank is None or rank < fallback_rank:
            fallback, fallback_rank = slot, rank
        if ready_rank is not None and rank >= ready_rank:
            continue
        if cache._ready_slot(slot):
            ready, ready_rank = slot, rank
            if slot.key is None and not slot.touched:
                break
    return ready, fallback


@contextmanager
def installed(domain, replacement):
    if domain not in ('layer', 'global') or replacement not in ('lru', 'lfu'):
        raise ValueError('Unknown cache domain or replacement')
    from .layer_lru_13g_cache import LayerScopedLRU
    caches = []
    with lfu_installed(replacement == 'lfu') as lfu:
        old_init, old_capacity, old_best = (LayerScopedLRU.__init__, LayerScopedLRU.layer_capacity,
                                           LayerScopedLRU._layer_best_victims)

        def initialize(cache, *args, **kwargs):
            old_init(cache, *args, **kwargs)
            cache.replacement_domain, cache.replacement_algorithm = domain, replacement
            cache._scope_selections = 0
            caches.append(cache)

        def capacity(cache, layer):
            # Validate that dense/unknown layers still cannot request experts.
            original = old_capacity(cache, layer)
            return len(cache._slots) if domain == 'global' else original

        def best(cache, layer, protected, busy):
            cache._scope_selections += 1
            if domain == 'layer':return old_best(cache, layer, protected, busy)
            if replacement == 'lfu':return global_lfu_victims(cache, protected, busy)
            return super(LayerScopedLRU, cache)._best_victims(protected, busy)

        evidence = dict(domain=domain, replacement=replacement, slot_domain='all slots' if domain == 'global' else 'requesting layer only')
        LayerScopedLRU.__init__, LayerScopedLRU.layer_capacity, LayerScopedLRU._layer_best_victims = initialize, capacity, best
        try:yield evidence
        finally:
            LayerScopedLRU.__init__, LayerScopedLRU.layer_capacity, LayerScopedLRU._layer_best_victims = old_init, old_capacity, old_best
            evidence['logical_caches'] = len(caches)
            evidence['victim_selections'] = sum(c._scope_selections for c in caches)
            caches.clear()
    evidence['frequency'] = lfu
