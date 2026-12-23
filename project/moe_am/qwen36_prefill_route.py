"""Qwen prompt dispatch with resident-first compute and native BF16 add order."""

from collections import Counter


def route_prompt(flat, selected, weights, cache, layer, top_k, shared_ffn, native):
    import torch

    flat_ids = selected.reshape(-1)
    groups = sorted(Counter(flat_ids.tolist()).items())
    active = [cache._indices[layer, expert] for expert, _ in groups]
    bounds = {}
    offset = 0
    for index, (_, count) in zip(active, groups, strict=True):
        bounds[index] = slice(offset, offset + count)
        offset += count
    stream = torch.cuda.current_stream(cache.device).cuda_stream
    order = native.begin_prompt(cache._native, active)
    contributions = {}
    try:
        shared = shared_ffn(flat)
        occurrences = flat_ids.argsort(stable=True)
        packed = flat.index_select(0, occurrences // top_k)
        coefficients = weights.reshape(-1).index_select(0, occurrences).unsqueeze(1)
        for index in order:
            section = bounds[index]
            slot = native.acquire(cache._native, index, None, stream)
            try:
                value = cache.slots[slot].compute(packed[section])
                contributions[index] = (value * coefficients[section]).to(flat.dtype)
            finally:
                native.release_prompt(cache._native, slot, stream)
    finally:
        native.end_prompt(cache._native)

    # Restore ascending expert ID per token and round after each of its additions.
    # The contribution in each rank remains separate through the BF16 casts.
    source = torch.cat([contributions[index] for index in active])
    inverse = occurrences.argsort().view_as(selected)
    _, expert_order = selected.sort(dim=-1, stable=True)
    rows = inverse.gather(1, expert_order).reshape(-1)
    by_token = source.index_select(0, rows).view(len(flat), top_k, flat.shape[-1])
    routed = flat.new_zeros(flat.shape)
    for rank in range(top_k):
        routed.add_(by_token[:, rank])
    return routed, shared
