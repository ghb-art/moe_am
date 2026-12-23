"""Experimental adapter for the pinned DeepSeek-V2 eager expert operation.

The stock model and its Gate are not modified or wrapped here.  Call this
function only *after* the real native Gate has produced its expert IDs and
weights.  The caller is responsible for model integration, precision/runtime
validation, GPU admission, the global memory cap, and native output audits.

The matching source is the pinned Transformers 5.14.1 eager implementation:
one-hot mask, ascending expert_hit traversal, fused gate/up linear, activation,
down linear, native routing weight, and index_add_ in that order.  Each cache
lease stays protected until a fence recorded after its last compute use.
"""
from __future__ import annotations


class _CompletedCPUFence:
    """CPU ops have completed before Python returns; suitable for tests only."""
    def query(self):
        return True

    def synchronize(self):
        return None


def record_compute_completion(device):
    """Record after compute on its actual current stream, never a copy stream."""
    import torch
    device = torch.device(device)
    if device.type == 'cpu':
        return _CompletedCPUFence()
    if device.type != 'cuda':
        raise ValueError('Only CPU tests and CUDA execution are supported')
    stream = torch.cuda.current_stream(device=device)
    event = torch.cuda.Event(enable_timing=False)
    event.record(stream)
    return event


class HostPackedExperts:
    """Read-only CPU views into the model's packed per-layer expert weights.

    Input ``layers`` maps physical layer to (gate_up_proj, down_proj), both
    already on CPU with leading expert dimension.  This class neither pins the
    full model nor copies it to GPU.  Returned slices keep strong references to
    their underlying owner; the caller must not mutate or free them in flight.
    """
    def __init__(self, layers):
        import torch
        if not layers:
            raise ValueError('At least one expert layer is required')
        self.layers = {}
        for layer, pair in layers.items():
            if type(layer) is not int or layer < 0 or len(pair) != 2:
                raise ValueError('Expected physical layer and two packed tensors')
            gate_up, down = pair
            if (not isinstance(gate_up, torch.Tensor) or not isinstance(down, torch.Tensor)
                    or gate_up.device.type != 'cpu' or down.device.type != 'cpu'
                    or gate_up.dtype != down.dtype or gate_up.ndim != 3 or down.ndim != 3
                    or gate_up.shape[0] != down.shape[0] or gate_up.shape[1] != 2*down.shape[2]
                    or gate_up.shape[2] != down.shape[1]
                    or not gate_up.is_contiguous() or not down.is_contiguous()):
                raise ValueError('CPU packed expert geometry/dtype differs')
            self.layers[layer] = (gate_up, down)

    def __call__(self, key):
        if (not isinstance(key, tuple) or len(key) != 2 or
                any(type(v) is not int or v < 0 for v in key)):
            raise ValueError('Expected (physical layer, expert ID)')
        layer, expert = key
        if layer not in self.layers or expert >= self.layers[layer][0].shape[0]:
            raise KeyError(key)
        gate_up, down = self.layers[layer]
        return gate_up[expert], down[expert]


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
                done = completion_factory(hidden_states.device)
                cache.release(lease, done)
            except BaseException:
                cache.poisoned = True
                raise
            if not computed:
                # A partial native result must never allow this cache/request
                # to proceed, even if its outstanding GPU work was fenced.
                cache.poisoned = True

    return final_hidden_states
