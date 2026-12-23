"""Bounded sharing of expert slots inside the existing prediction groups."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import accumulate
from unittest.mock import patch

from . import layer_lru_13g_cache as layer_cache


@dataclass(frozen=True)
class SlotLayout:
    counts: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]
    shared: bool = False

    def __post_init__(self):
        if (not self.counts or any(type(n) is not int or n < 6 for n in self.counts)
                or not all(self.groups)
                or tuple(l for group in self.groups for l in group) != tuple(range(1, len(self.counts) + 1))
                or self.shared and any(self.counts[l - 1] < 7 for g in self.groups if len(g) > 1 for l in g)):
            raise ValueError('Expected complete ordered MoE groups with room for the real Top-6')

    def eligible_slots(self):
        offsets = (0, *accumulate(self.counts))
        fixed = {l: range(offsets[l - 1], offsets[l]) for l in range(1, len(offsets))}
        if not self.shared:
            return fixed
        # Reuse the last physical slot of each member as a group-owned slot.
        for group in self.groups:
            if len(group) == 1:
                continue
            pool = tuple(fixed[l][-1] for l in group)
            for layer in group:
                # Prefer an empty private slot before filling the shared pool.
                fixed[layer] = (*fixed[layer][:-1], *pool)
        return fixed


class GroupVictims:
    """Run the layer LRU's victim order over the bounded layer and group slots."""

    def _layer_best_victims(self, layer, protected, busy):
        ready = fallback = None
        ready_rank = None
        for slot in self._layer_slots[layer]:
            if slot.pins or id(slot) in busy or slot.key in protected:
                continue
            if fallback is None or slot.touched < fallback.touched:
                fallback = slot
            rank = (slot.key is not None, slot.touched)
            if (ready_rank is None or rank < ready_rank) and self._ready_slot(slot):
                ready, ready_rank = slot, rank
                if slot.key is None and not slot.touched:
                    break
        return ready, fallback


@contextmanager
def installed(layout):
    """Select the geometry before the normal cache factory is entered."""
    from .deepseek_grouped_13g import rebind
    from .residual_group_sweep_ours_runtime import restore

    original = layer_cache.cache_class
    eligible = layout.eligible_slots()
    counts = dict(enumerate(layout.counts, 1))
    restore_snapshot = rebind(restore, LAYER_INDICES=eligible)

    def cache_class(base, policy='layer'):
        if policy != 'layer':
            raise ValueError('This experiment uses the layer-cache execution path')
        selected = original(base, policy)

        class ConfiguredCache(selected):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, layer_slot_counts=counts, **kwargs)

            restore_warm = staticmethod(restore_snapshot)
            allowed_indices = eligible

        if not layout.shared:
            return ConfiguredCache

        class GroupCache(GroupVictims, ConfiguredCache):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._layer_slots = {l: tuple(self._slots[i] for i in pool) for l, pool in eligible.items()}
                # The existing oversized-prefill path uses the full eligible
                # capacity, including group slots it can consume progressively.
                self._layer_slot_counts = {l: len(pool) for l, pool in eligible.items()}

        return GroupCache

    with patch.object(layer_cache, 'cache_class', cache_class):
        yield
