"""FineMoE cache sizing within the project-wide device limits, with host readback."""

from .aligned_finemoe import LAYOUTS


RATIO = 0.8
RESERVE = 2 * 1024**3
TRACE_CAPACITY = 64
ATTENTION = {
    'deepseek': 'DeepSeek-V2 MLA SDPA, Transformers 5.17.0 YaRN mscale_all_dim',
    'qwen': 'FineMoE Qwen SDPA and DeltaNet graphs, FLA 0.5.2, Transformers 5.17.0 convolution',
}


def cache_plan(layout, *, cuda_free, cuda_total, nvml_used, allocator_reserved):
    """Apply upstream model_offload.py after dense placement, using whole-card headroom."""
    values = cuda_free, cuda_total, nvml_used, allocator_reserved
    if (any(type(v) is not int or v < 0 for v in values) or not cuda_total or cuda_free > cuda_total
            or allocator_reserved > layout.allocator):
        raise ValueError('Invalid device or allocator memory reading')
    used = max(cuda_total - cuda_free, nvml_used)
    effective_free = min(cuda_free, layout.budget - used)
    available = int(effective_free * RATIO) - RESERVE
    slots = min(available // layout.expert_bytes, layout.layers * layout.experts)
    if slots < 1 or slots * layout.expert_bytes > layout.allocator - allocator_reserved:
        raise ValueError('Insufficient memory for FineMoE under the whole-card and allocator limits')
    return dict(cuda_free=cuda_free, cuda_total=cuda_total, nvml_used=nvml_used,
                allocator_reserved=allocator_reserved, effective_free=effective_free,
                expert_slots=slots, cache_weight_bytes=slots * layout.expert_bytes)


def verify_plan(family, plan):
    if not isinstance(plan, dict):
        raise ValueError('Missing FineMoE cache plan')
    expected = cache_plan(LAYOUTS[family], **{key: plan.get(key) for key in
                          ('cuda_free', 'cuda_total', 'nvml_used', 'allocator_reserved')})
    if plan != expected:
        raise ValueError('FineMoE cache plan does not reproduce the declared slot count')
