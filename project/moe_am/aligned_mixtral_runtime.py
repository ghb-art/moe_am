"""Native text models with Mixtral Offloading's quantized, hit-first dispatch.

Sparse dispatch adapted from dvmazur/mixtral-offloading src/custom_layers.py.
Copyright (c) 2023 Artyom Eliseev, Denis Mazur, MIT.
See vendor/mixtral_offloading/LICENSE.
"""

from contextlib import contextmanager
from dataclasses import asdict
from functools import partial

import torch
from torch import nn
from vendor.mixtral_offloading.upstream.src.expert_cache import ExpertCache

from .aligned_mixtral import BUFFERS, CACHE_SHA256, COMMIT, HASHES, WORKSPACE, slots
from .aligned_mixtral_hqq import ATTENTION, EXPERT, HQQ_COMMIT, PackedExpert, PackedLinear
from .aligned_mixtral_source import dispatch


def load(ctx, layout):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).total_memory < layout.allocator_limit:
        raise RuntimeError('Expected one guarded GPU with sufficient memory')
    torch.set_num_threads(1)
    torch.manual_seed(17)
    if ctx.family == 'qwen':
        from .qwen36_grouped_runtime import load_model
        model, _, tokenizer, setup = load_model(ctx.model_path, ctx.guard)
        return model, model.model.language_model, tokenizer, setup['device_binding']

    from .cuda_driver_uuid import verify_current_cuda_uuid
    from .native_author_workload import load_deepseek, setup_gpu

    setup_gpu(dict(allocator_bytes=layout.allocator_limit))
    torch.cuda.current_stream(device=layout.device)
    torch.cuda.synchronize()
    binding = verify_current_cuda_uuid(torch, ctx.guard.latest['uuid'])
    model = load_deepseek(ctx.model_path)
    return model, model.model, None, binding


class RoutedExperts(nn.Module):
    """Replace only the native experts. Gate scaling and shared paths stay native."""

    _dispatch = dispatch()

    def __init__(self, layer, count, cache):
        super().__init__()
        self.layer_id = layer
        self.num_experts = count
        self.experts = cache

    def forward(self, hidden_states, top_k_index, top_k_weights):
        # The author casts native router probabilities to the FP16 expert
        # activation dtype before multiplication and hit-first accumulation.
        result = self._dispatch(hidden_states.half().unsqueeze(0), top_k_index, top_k_weights)
        return result.squeeze(0).to(hidden_states.dtype)


@contextmanager
def finite_generation(model):
    """Reject nonfinite logits before committing a request, with one host check."""
    extrema = []

    def collect(_model, _inputs, output):
        extrema.extend(torch.aminmax(output.logits[..., -1, :]))

    handle = model.register_forward_hook(collect)
    try:
        yield
        if not extrema or not torch.isfinite(torch.stack(extrema)).all().item():
            raise ValueError('Missing or nonfinite mixed-precision generation logits')
    finally:
        handle.remove()


def counters(cache):
    if cache.active:
        raise RuntimeError('An expert iterator still owns the exchange buffers')
    hits = sum(group.hits for group in cache.group_infos.values())
    misses = sum(group.misses for group in cache.group_infos.values())
    # The unmodified ExpertCache performs exactly one bidirectional exchange
    # per offloaded expert in a completed, unique load_experts request.
    return dict(cache_hits=hits, cache_misses=misses, swaps=misses,
                h2d_bytes=misses * cache.module_size, d2h_bytes=misses * cache.module_size)


def pack_attention(ctx, text):
    names = {
        'deepseek': ('q_proj', 'kv_a_proj_with_mqa', 'kv_b_proj', 'o_proj'),
        'qwen': ('q_proj', 'k_proj', 'v_proj', 'o_proj'),
    }
    projections = {}
    for block in text.layers:
        ctx.guard()
        if ctx.family == 'qwen' and hasattr(block, 'linear_attn'):
            # The 32-row recurrent control projections in_proj_a/b have no
            # whole group of 64 output channels. Preserve them explicitly.
            attention = block.linear_attn
            targets = ('in_proj_qkv', 'in_proj_z', 'out_proj')
        else:
            attention = block.self_attn
            targets = names[ctx.family]
        for target in targets:
            linear = getattr(attention, target)
            packed = PackedLinear.attention(linear)
            setattr(attention, target, packed)
            projections[target] = projections.get(target, 0) + 1
    return projections


def split_experts(layout, text):
    if len(text.layers) != layout.layers or text.config.hidden_act != 'silu':
        raise ValueError('Unexpected decoder architecture')
    masters = {}
    for i in range(layout.offset, layout.layers):
        mlp = text.layers[i].mlp
        experts = mlp.experts
        gate, down = experts.gate_up_proj, experts.down_proj
        if (gate.shape != (layout.experts, 2 * layout.intermediate, layout.hidden)
                or down.shape != (layout.experts, layout.hidden, layout.intermediate)
                or mlp.gate.top_k != layout.top_k
                or any(w.device.type != 'cpu' or w.dtype != torch.bfloat16 for w in (gate, down))):
            raise ValueError(f'Unexpected frozen routed expert layout in layer {i}')
        masters[i] = experts
        del mlp.experts
    return masters


def warm_projections(text, cache, guard):
    """Compile representative GEMM specializations without touching router or LRU."""
    examples = {}
    for owner in (text, cache.main_modules[0]):
        for layer in owner.modules():
            if isinstance(layer, PackedLinear):
                key = (layer.config.bits, *layer.W_q.shape, layer.W_q.data_ptr() % 16)
                examples.setdefault(key, layer)
    for layer in examples.values():
        guard()
        for rows in (1, 16, 17):
            x = layer.W_q.new_zeros((rows, layer.in_features), dtype=torch.float16)
            if not torch.isfinite(layer(x)).all().item():
                raise ValueError('Nonfinite HQQ projection during initialization')
    return len(examples)


def install(ctx, layout, model, text):
    masters = split_experts(layout, text)
    if ctx.family == 'deepseek':
        model.to(layout.device)
    projections = pack_attention(ctx, text)
    factory = partial(PackedExpert, layout.hidden, layout.intermediate, layout.device)
    stage = factory()
    size = len(stage.storage)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    fixed = torch.cuda.memory_reserved()
    width = slots(layout, fixed, size)
    layer_count = len(masters)
    cache = ExpertCache(factory, main_size=width * layer_count,
                        offload_size=(layout.experts-width) * layer_count, buffer_size=BUFFERS)
    for index in range(layout.offset, layout.layers):
        ctx.guard()
        master = masters.pop(index)
        for expert in range(layout.experts):
            if expert % 16 == 0:
                ctx.guard()
            stage.quantize(master.gate_up_proj[expert], master.down_proj[expert])
            cache.add_expert((index, expert), stage, eviction_group=index, offload=expert < layout.experts - width)
        text.layers[index].mlp.experts = RoutedExperts(index, layout.experts, cache)
        del master
    del stage
    if cache.module_size != size or len(cache.registered_experts) != layer_count * layout.experts:
        raise ValueError('Incomplete Mixtral expert inventory')
    model.eval()
    examples = warm_projections(text, cache, ctx.guard)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    ctx.guard()
    settings = dict(author_commit=COMMIT, cache_sha256=CACHE_SHA256, hqq_commit=HQQ_COMMIT,
                    vendor_sha256=HASHES, warmed_projections=examples,
                    family=ctx.family, attention_int4_projections=projections,
                    attention_bf16_controls=['in_proj_a', 'in_proj_b'] if ctx.family == 'qwen' else [],
                    attention_quantization=asdict(ATTENTION), expert_quantization=asdict(EXPERT),
                    axis=0, quant_zero_bits=8, quant_scale_bits=8, compute='FP16 Triton, FP32 accumulator',
                    native_gate=True, shared_experts='BF16', first_moe_layer=layout.offset,
                    expert_reduction='FP16 multiply and index_add, cast once to BF16',
                    initialization='HQQ quantized from target BF16 checkpoint at startup',
                    generation='independent greedy WildChat requests, natural EOS',
                    finite_check='projection metadata and per-forward last-token logit extrema',
                    budget_bytes=layout.budget, allocator_bytes=layout.allocator_limit,
                    working_reserve_bytes=WORKSPACE, fixed_reserved_bytes=fixed,
                    installed_reserved_bytes=torch.cuda.memory_reserved(), expert_bytes=size,
                    target_slots_per_layer=layout.experts // 2, slots_per_layer=width,
                    quota_source='demo_4_of_8' if width == layout.experts // 2 else 'allocator_headroom',
                    resident_slots=len(cache.main_modules), offload_per_layer=layout.experts - width,
                    cpu_slots=len(cache.offloaded_storages), exchange_pairs=BUFFERS,
                    pinned_payload_bytes=(len(cache.offloaded_storages) + BUFFERS) * size,
                    host_slots='individual pinned storage per expert',
                    cache_policy='per-layer LRU, unordered hit-first, warm across requests',
                    speculative_prefetch=False)
    return cache, settings
