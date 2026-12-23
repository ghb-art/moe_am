"""Prediction-score ordering for eligible victims of a speculative copy."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

from paper80_v2.resident import _derive

from .layer_lru_13g_cache import LayerScopedLRU
from .residual_group_sweep_ours_runtime import Publication


def choose_slot(cache, layer, protected, busy, bands):
    """Prefer empty slots, then low score bands, then the oldest touch."""
    best = best_rank = None
    for slot in cache._layer_slots[layer]:
        key = slot.key
        if key is not None and key[0] != layer:
            raise RuntimeError("Expert mapping escaped its physical layer partition")
        if slot.pins or id(slot) in busy or key in protected:
            continue
        rank = (key is not None, bands[key[1]] if key is not None else 0, slot.touched)
        if best_rank is not None and rank >= best_rank:
            continue
        if cache._ready_slot(slot):
            best, best_rank = slot, rank
            if key is None and not slot.touched:
                break
    return best


def select_bands(forecasts, cache, key, speculative):
    if not speculative:
        return None
    coordinator = getattr(cache, "coordinator", None)
    intent = getattr(coordinator, "_admitted", None)
    if intent is None or intent[1:] != key:
        return None
    step, layer, _ = intent
    row = forecasts.get(layer)
    return row[1] if row is not None and row[0] == step else None


@contextmanager
def installed(predictor, native):
    """Share one bounded, immutable score snapshot per physical layer."""
    forecasts = {}
    counters = Counter()
    pending = None
    original_publish = Publication.publish

    def rank(target, base, delta, scale):
        nonlocal pending
        if predictor.plan.width(target) > 6:
            raise ValueError("The eviction comparison expects the current Top-6 predictor")
        ids, scores, bands = native.rank_with_bands(base, delta, scale)
        pending = (target, bands) if ids is not None else None
        return ids, scores, ()

    def publish(self, step, target, ranked, offered):
        nonlocal pending
        if pending is not None:
            layer, bands = pending
            if layer != target or len(bands) != 64 or len(ranked) != 6:
                raise ValueError("Eviction scores do not match their forecast")
            forecasts[target] = (step, bands)
            counters["score_publications"] += 1
        else:
            forecasts.pop(target, None)
        pending = None
        return original_publish(self, step, target, ranked, offered)

    def victims(cache, key, layer, protected, speculative):
        bands = select_bands(forecasts, cache, key, speculative)
        if bands is None:
            return cache._layer_best_victims(layer, protected, cache._busy_slots)
        ready = choose_slot(cache, layer, protected, cache._busy_slots, bands)
        if ready is not None:
            counters["scored_reservations"] += 1
        return ready, None

    reserve = _derive(LayerScopedLRU._reserve_locked, ((
        "ready, fallback = self._layer_best_victims(layer, protected, self._busy_slots)",
        "ready, fallback = victims(self, key, layer, protected, speculative)",
    ),), victims=victims)
    with (patch.object(predictor, "rank", rank),
          patch.object(Publication, "publish", publish),
          patch.object(LayerScopedLRU, "_reserve_locked", reserve)):
        yield counters
        if pending is not None:
            raise ValueError("A completed request left unpublished eviction scores")
