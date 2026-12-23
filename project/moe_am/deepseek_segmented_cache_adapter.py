"""Grouped native DeepSeek cache execution without modifying frozen sources.

The actual Gate's IDs/weights remain the sole inputs to the original reviewed
expert computation. The grouped wrapper reads the complete actual demand to
protect residents during that operation; reading IDs to CPU synchronizes CUDA
and is part of real inference cost. It must never be supplied predicted IDs.
"""
from __future__ import annotations

from .deepseek_expert_cache_adapter import cached_experts_forward, record_compute_completion
from .expert_cache_runtime import ExpertSlotCache, _key
from .expert_cache_segmented192 import SegmentedExpertSlotCache


class _GroupedDemandView:
    """Protect the same actual batch for the plain-LRU comparison arm."""
    def __init__(self, cache, keys):
        self.cache, self.keys = cache, frozenset(keys)
        self.order, self.offset = tuple(sorted(keys)), 0

    @property
    def poisoned(self):
        return self.cache.poisoned

    @poisoned.setter
    def poisoned(self, value):
        self.cache.poisoned = value

    def acquire(self, key):
        if self.offset >= len(self.order) or key != self.order[self.offset]:
            raise RuntimeError('Native expert traversal does not match the actual batch')
        lease = self.cache.acquire(key, protected=self.keys)
        self.offset += 1
        return lease

    def release(self, lease, completion):
        return self.cache.release(lease, completion)


def grouped_cached_experts_forward(experts, layer, hidden_states, top_k_index,
                                   top_k_weights, cache, *,
                                   completion_factory=record_compute_completion):
    """Execute unmodified eager expert math with a protected real Gate batch.

    Both regular LRU and segmented caches receive the same batch protection and
    CPU ID read, so the comparison does not silently pin more keys for one arm.
    On a partial execution failure the cache is poisoned; the owner must drain
    it via the existing context manager / ``abort`` and discard the request.
    """
    import torch
    if (not isinstance(cache, ExpertSlotCache) or type(layer) is not int or layer < 0
            or type(getattr(experts, 'num_experts', None)) is not int
            or not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2
            or not isinstance(top_k_index, torch.Tensor) or top_k_index.ndim != 2
            or not isinstance(top_k_weights, torch.Tensor) or top_k_weights.ndim != 2
            or top_k_index.dtype != torch.int64 or top_k_index.shape != top_k_weights.shape
            or top_k_index.shape[0] != hidden_states.shape[0]
            or hidden_states.device != top_k_index.device
            or hidden_states.device != top_k_weights.device):
        raise ValueError('Expected the native Gate inputs and an expert-slot cache')
    # This snapshot comes only from the current, already-executed real Gate.
    # Explicit D2H/CPU work is deliberately not excluded from the hot path.
    ids = top_k_index.detach().reshape(-1).to('cpu').tolist()
    if not ids or any(type(i) is not int or i < 0 or i >= experts.num_experts for i in ids):
        raise ValueError('Actual Gate expert IDs are empty or out of range')
    keys = tuple((layer, i) for i in sorted(set(ids)))
    if len(keys) > len(cache._slots):
        raise ValueError('Full native Gate demand does not fit the protected cache')
    grouped = isinstance(cache, SegmentedExpertSlotCache)
    view = cache if grouped else _GroupedDemandView(cache, keys)
    if grouped:
        cache.begin_demand(keys)
    try:
        result = cached_experts_forward(experts, layer, hidden_states, top_k_index,
                                        top_k_weights, view,
                                        completion_factory=completion_factory)
        if grouped:
            cache.end_demand()
        elif view.offset != len(keys):
            raise RuntimeError('Native expert batch did not consume every selected expert')
        return result
    except BaseException:
        cache.poisoned = True
        raise


def protected_prefetch_batch(cache, keys):
    """Try ordered predictions without evicting earlier members of the batch.

    A present entry can still be in flight. Successful submission is not a
    completed hit; an unavailable victim or staging slot is recorded as skipped.
    """
    if not isinstance(cache, ExpertSlotCache):
        raise TypeError('Expected an expert-slot cache')
    cache._check()
    ordered = tuple(_key(key) for key in keys)
    if (len(ordered) != len(set(ordered)) or len(ordered) > len(cache._slots)
            or len({key[0] for key in ordered}) > 1):
        raise ValueError('Expected unique same-target-layer prediction keys')
    results = []
    for key in ordered:
        if key in cache._by_key:
            status = 'present_or_inflight'
        else:
            started = cache.prefetch(key, protected=ordered)
            status = 'started_not_proven_complete' if started else 'skipped'
        results.append({'key': key, 'status': status})
    return results
