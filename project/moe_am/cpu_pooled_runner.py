"""Reference expert math with only lease-aware completion dispatch changed.

Sources: cpu_fast_runner.decode_experts_forward/grouped_forward and
deepseek_expert_cache_adapter.cached_experts_forward, bound below by SHA256.
The prefill fallback is copied too, so every release can select the physical
slot's Event. Native IDs, traversal, activation, weights, index_add_ and dtype
operations match those references. No predictor or model arithmetic changes.
"""
from pathlib import Path

from .deepseek_expert_cache_adapter import record_compute_completion

REFERENCE_SHA256 = {
    'cpu_fast_runner.py': '3e67fc9a49e2e5f8751a2a63af57ef753c23a59ff48222ce9227edad86e5b187',
    'deepseek_expert_cache_adapter.py': '3b99fb8b4515586efa45cfc58ffa08bccd70c3d5ca73179a2ff4462011840247',
}


def verify_sources():
    from .common import sha_file
    for name, expected in REFERENCE_SHA256.items():
        if sha_file(Path(__file__).with_name(name)) != expected:
            raise RuntimeError('Pooled runner reference source changed: ' + name)


def completion(factory, device, lease):
    method = getattr(factory, 'for_slot', None)
    return method(device, lease) if callable(method) else factory(device)


def cached_experts_forward(experts, layer, hidden_states, top_k_index, top_k_weights,
                           cache, *, completion_factory=record_compute_completion):
    """Execute actual native Gate selections from cached weight slots.

    ``top_k_index`` and ``top_k_weights`` must be the unmodified output of the
    native Gate for this forward.  Predictions may only warm the cache, never
    supply these arguments.  This function does not add the shared expert;
    the original MoE must still perform that addition exactly once afterwards.
    """
    import torch
    import torch.nn.functional as F
    if (type(layer) is not int or layer < 0 or type(experts.num_experts) is not int
            or experts.num_experts < 1 or not callable(experts.act_fn)):
        raise ValueError('Expected physical layer and reviewed expert module')
    if (not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2
            or not isinstance(top_k_index, torch.Tensor) or top_k_index.ndim != 2
            or not isinstance(top_k_weights, torch.Tensor) or top_k_weights.ndim != 2
            or top_k_index.shape != top_k_weights.shape
            or top_k_index.shape[0] != hidden_states.shape[0]
            or hidden_states.device != top_k_index.device
            or hidden_states.device != top_k_weights.device):
        raise ValueError('Native hidden states, top-k indices and weights must align')
    if not callable(completion_factory):
        raise TypeError('Compute completion fence factory is required')

    final_hidden_states = torch.zeros_like(hidden_states)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=experts.num_experts)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == experts.num_experts:
            continue
        # Match native expert_hit traversal and use the actual Gate IDs.  The
        # scalar conversion is explicit; its CUDA synchronization is part of
        # runtime cost and cannot be omitted from a performance comparison.
        expert_number = int(expert_idx)
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        lease = cache.acquire((layer, expert_number))
        computed = False
        try:
            if not isinstance(lease.slot, (tuple, list)) or len(lease.slot) != 2:
                raise ValueError('Expert slot must contain gate_up and down matrices')
            gate_up_proj, down_proj = lease.slot
            if (gate_up_proj.device != hidden_states.device or down_proj.device != hidden_states.device
                    or gate_up_proj.dtype != hidden_states.dtype or down_proj.dtype != hidden_states.dtype):
                raise ValueError('Expert slot device or precision differs from model')
            gate, up = F.linear(current_state, gate_up_proj).chunk(2, dim=-1)
            current_hidden_states = experts.act_fn(gate) * up
            current_hidden_states = F.linear(current_hidden_states, down_proj)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
            computed = True
        finally:
            # This event must cover all uses of slot weights.  If it cannot be
            # recorded the slot is never made reusable; poison the owner.
            try:
                done = completion(completion_factory, hidden_states.device, lease)
                cache.release(lease, done)
            except BaseException:
                cache.poisoned = True
                raise
            if not computed:
                # A partial native result must never allow this cache/request
                # to proceed, even if its outstanding GPU work was fenced.
                cache.poisoned = True

    return final_hidden_states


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
                cache.release(lease, completion(completion_factory, hidden.device, lease))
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
