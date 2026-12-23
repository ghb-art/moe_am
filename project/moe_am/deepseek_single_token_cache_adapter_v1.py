"""Single-token native expert adapter for controlled evaluation only.

This independent candidate is not installed in any running experiment.  It
uses the existing phase controller, actual native Gate result, cache and lease
protocol.  Prefill is delegated to the unchanged, reviewed v2 adapter.  Decode
requires exactly one token and six unique actual expert IDs.  Those IDs are
already copied to the CPU by the v2 adapter to protect the full demand batch;
using that same snapshot also supplies the order and weight positions without
GPU ``nonzero`` or ``where``.  Native arithmetic and ascending expert traversal
are preserved, but bitwise CUDA equivalence and speed must be demonstrated on
the real model before any use outside a guarded comparison.
"""
from __future__ import annotations

from .deepseek_expert_cache_adapter import record_compute_completion
from .deepseek_layer_distance_adapter_v2 import (
    LayerDistancePhaseHooks, layer_distance_cached_experts_forward,
)
from .deepseek_segmented_cache_adapter import _GroupedDemandView
from .expert_cache_layer_distance import LayerDistanceExpertSlotCache
from .expert_cache_runtime import ExpertSlotCache
from .expert_cache_segmented192 import SegmentedExpertSlotCache


def _decode_order(ids, num_experts):
    """Map one native Top-6 to ascending expert IDs and original positions."""
    if (type(num_experts) is not int or not 1 <= num_experts <= 64
            or not isinstance(ids, (list, tuple)) or len(ids) != 6
            or any(type(i) is not int or not 0 <= i < num_experts for i in ids)
            or len(set(ids)) != 6):
        raise ValueError('Decode requires six unique valid native expert IDs')
    return tuple(sorted((expert, position) for position, expert in enumerate(ids)))


def _one_token_experts(experts, layer, hidden_states, top_k_weights, view,
                       ordered, *, completion_factory):
    """Apply eager expert operations with the native sorted reduction order."""
    import torch
    import torch.nn.functional as F

    final_hidden_states = torch.zeros_like(hidden_states)
    # The original torch.where produces a CUDA int64 tensor containing [0].
    # Allocate one equivalent token index once per layer, never mutate Gate IDs.
    token_idx = torch.zeros((1,), dtype=torch.int64, device=hidden_states.device)
    for expert_number, top_position in ordered:
        current_state = hidden_states[token_idx]
        lease = view.acquire((layer, expert_number))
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
            # The actual weight, including its original dtype, is read on-device.
            # For B=1 and unique IDs this view equals weights[token_idx, pos, None].
            selected_weight = top_k_weights[0, top_position].reshape(1, 1)
            current_hidden_states = current_hidden_states * selected_weight
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
            computed = True
        finally:
            try:
                view.release(lease, completion_factory(hidden_states.device))
            except BaseException:
                view.poisoned = True
                raise
            if not computed:
                view.poisoned = True
    return final_hidden_states


def single_token_cached_experts_forward(experts, layer, hidden_states, top_k_index,
                                        top_k_weights, cache, *, controller=None,
                                        completion_factory=record_compute_completion):
    """Experiment candidate with identical v2 phase and native batch contracts."""
    if not isinstance(cache, ExpertSlotCache):
        raise TypeError('Expected expert-slot cache')
    if not isinstance(controller, LayerDistancePhaseHooks) or controller.cache is not cache:
        cache.poisoned = True
        raise ValueError('Every arm requires its active phase controller')
    # The general implementation handles batch/multi-token prefill exactly as before.
    if controller.active != 'decode':
        return layer_distance_cached_experts_forward(
            experts, layer, hidden_states, top_k_index, top_k_weights, cache,
            controller=controller, completion_factory=completion_factory,
        )
    try:
        import torch
        if (type(layer) is not int or not 1 <= layer <= controller.layer_count
                or type(getattr(experts, 'num_experts', None)) is not int
                or not 1 <= experts.num_experts <= 64 or not callable(getattr(experts, 'act_fn', None))
                or not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2
                or not isinstance(top_k_index, torch.Tensor) or top_k_index.ndim != 2
                or not isinstance(top_k_weights, torch.Tensor) or top_k_weights.ndim != 2
                or top_k_index.dtype != torch.int64 or tuple(top_k_index.shape) != (1, 6)
                or top_k_index.shape != top_k_weights.shape
                or hidden_states.shape[0] != 1 or hidden_states.shape[0] != controller.sequence_length
                or hidden_states.device != top_k_index.device
                or hidden_states.device != top_k_weights.device or not callable(completion_factory)):
            raise ValueError('Expected actual single-token native Gate IDs and weights')
        # Same one D2H read as v2.  Never substitute predicted expert IDs.
        ids = top_k_index.detach().reshape(-1).to('cpu').tolist()
        ordered = _decode_order(ids, experts.num_experts)
        keys = tuple((layer, expert) for expert, _ in ordered)
        if len(keys) > len(cache._slots):
            raise ValueError('Actual Gate batch exceeds cache capacity')
        controller.gate_begin(cache, layer, top_k_weights, top_k_index)
        grouped = isinstance(cache, (SegmentedExpertSlotCache, LayerDistanceExpertSlotCache))
        view = cache if grouped else _GroupedDemandView(cache, keys)
        if grouped:
            cache.begin_demand(keys)
        result = _one_token_experts(experts, layer, hidden_states, top_k_weights, view,
                                    ordered, completion_factory=completion_factory)
        if grouped:
            cache.end_demand()
        elif view.offset != len(keys):
            raise RuntimeError('Native expert batch did not consume every selected expert')
        controller.gate_end(cache, layer)
        return result
    except BaseException:
        cache.poisoned = True
        raise
