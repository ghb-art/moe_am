"""Decode-only expert traversal using the already delivered native Gate IDs.

No prediction is used here. Both LRU and prefetch arms use this same runner.
The prefill path remains the reviewed native mask/index-add implementation.
"""
from .deepseek_expert_cache_adapter import cached_experts_forward, record_compute_completion


def decode_experts_forward(experts, layer, hidden, ids, weights, cache, cpu_ids,
                           *, completion_factory=record_compute_completion):
    import torch
    import torch.nn.functional as F
    if hidden.ndim != 2 or hidden.shape[0] != 1:
        return cached_experts_forward(experts, layer, hidden, ids, weights, cache,
                                      completion_factory=completion_factory)
    if (ids.ndim != 2 or ids.shape[0] != 1 or weights.shape != ids.shape
            or ids.dtype != torch.int64 or hidden.device != ids.device or weights.device != ids.device
            or len(cpu_ids) != ids.numel() or len(set(cpu_ids)) != len(cpu_ids)
            or any(type(i) is not int or not 0 <= i < experts.num_experts for i in cpu_ids)):
        raise ValueError('Expected unique, actual single-token native Gate IDs')
    # A single index is smaller than the original expert-mask workspace. Keep
    # the same index_add_ and ascending expert accumulation order as native.
    token_index = ids.new_zeros(1)
    output = torch.zeros_like(hidden)
    for position in sorted(range(len(cpu_ids)), key=cpu_ids.__getitem__):
        lease = cache.acquire((layer, cpu_ids[position]))
        computed = False
        try:
            gate_up, down = lease.slot
            if (gate_up.device != hidden.device or down.device != hidden.device
                    or gate_up.dtype != hidden.dtype or down.dtype != hidden.dtype):
                raise ValueError('Expert slot device/dtype differs from native input')
            gate, up = F.linear(hidden, gate_up).chunk(2, dim=-1)
            value = F.linear(experts.act_fn(gate) * up, down)
            value = value * weights[:, position:position+1]
            output.index_add_(0, token_index, value.to(output.dtype))
            computed = True
        finally:
            try:
                cache.release(lease, completion_factory(hidden.device))
            except BaseException:
                cache.poisoned = True
                raise
            if not computed:
                cache.poisoned = True
    return output


def grouped_forward(experts, layer, hidden, ids, weights, cache,
                    *, completion_factory=record_compute_completion):
    """One CPU ID delivery; complete-batch protection for both cache arms."""
    from .deepseek_segmented_cache_adapter import _GroupedDemandView
    cpu_ids = ids.detach().reshape(-1).to('cpu').tolist()
    keys = tuple((layer, i) for i in sorted(set(cpu_ids)))
    if not keys or len(keys) > len(cache._slots):
        raise ValueError('The complete native demand batch must fit the cache')
    concurrent = callable(getattr(cache, 'begin_demand', None))
    if concurrent:
        cache.begin_demand(keys)
    view = _GroupedDemandView(cache, keys)
    try:
        result = decode_experts_forward(experts, layer, hidden, ids, weights, view, cpu_ids,
                                        completion_factory=completion_factory)
        if view.offset != len(keys):
            raise RuntimeError('Native expert execution did not consume all selected IDs')
        return result
    except BaseException:
        cache.poisoned = True
        raise
    finally:
        if concurrent:
            cache.end_demand()
