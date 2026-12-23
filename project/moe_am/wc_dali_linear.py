"""Qwen3-30B-A3B-Marlin.yaml projections on the Qwen3.6 text backbone."""

import torch
from torch import nn


BITS = 8
GROUP = 64
PACK_ELEMENTS = 4 << 20
PROJECTIONS = ('q_proj', 'k_proj', 'v_proj', 'o_proj')


def _weight(source):
    if isinstance(source, nn.Linear):
        if source.bias is not None:
            raise ValueError('Unexpected bias on a Qwen Marlin projection')
        source = source.weight
    if (not isinstance(source, torch.Tensor) or source.ndim != 2 or source.dtype != torch.bfloat16
            or not source.numel() or source.is_meta or source.shape[1] % 128 or source.shape[0] % 64):
        raise ValueError('Expected a BF16 projection aligned to Marlin K=128 and N=64')
    return source.detach()


class MarlinLinear(nn.Module):
    """DALI's generation-mode KLinearMarlin contract with bounded GGML conversion."""

    @torch.no_grad()
    def __init__(self, source, codec, native, guard):
        super().__init__()
        weight = _weight(source)
        n, k = weight.shape
        self.in_features, self.out_features = k, n
        self.bias = None
        self._gemm = native.ops.gptq_marlin_gemm
        marlin = native.marlin
        guard()
        # As in KLinearMarlin, weight is the packed int32 matrix. Keep no dense copy.
        self.register_buffer('weight', torch.empty((k // 16, n * 4), dtype=torch.int32, device=weight.device))
        self.register_buffer('marlin_s', weight.new_empty((k // GROUP, n)))
        # Each group spans K, and the Marlin permutations span 64 output columns.
        # Copy whole N tiles into one contiguous GEMM operand, even for the LM head.
        rows = max(64, PACK_ELEMENTS // k // 64 * 64)
        for start in range(0, n, rows):
            guard()
            stop = min(start + rows, n)
            encoded = codec.encode(weight[start:stop], 'q8_0')
            block = codec.decode(encoded, 'q8_0').view(stop - start, k).to(weight)
            packed, scales, g_idx, sort_idx, _ = marlin.marlin_quantize(
                block.T.contiguous(), BITS, GROUP, act_order=False)
            if (packed.shape != (k // 16, (stop - start) * 4) or packed.dtype != torch.int32
                    or scales.shape != (k // GROUP, stop - start) or g_idx.numel() or sort_idx.numel()):
                raise ValueError('Unexpected DALI Marlin tile layout or activation order')
            self.weight[:, start * 4:stop * 4].copy_(packed)
            self.marlin_s[:, start:stop].copy_(scales)
            del encoded, block, packed, scales
        self.register_buffer('g_idx', g_idx, persistent=False)
        self.register_buffer('sort_indices', sort_idx, persistent=False)
        workspace = marlin.MarlinWorkspace(n, marlin.GPTQ_MARLIN_MIN_THREAD_N,
                                           marlin.GPTQ_MARLIN_MAX_PARALLEL, weight.device)
        self.register_buffer('scratch', workspace.scratch, persistent=False)
        self.eval()
        guard()

    def forward(self, x):
        if x.shape[-1] != self.in_features or x.device != self.weight.device or not x.is_floating_point():
            raise ValueError('Unexpected Qwen Marlin input width, device or dtype')
        flat = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        result = self._gemm(flat, self.weight, self.marlin_s, self.g_idx, self.sort_indices,
                            self.scratch, BITS, flat.shape[0], self.out_features, self.in_features, True)
        return result.reshape(*x.shape[:-1], self.out_features).to(torch.bfloat16)


def pack_qwen(model, codec, native, guard):
    """Replace only full-attention Q/K/V/O and the untied vocabulary projection."""
    layers = model.model.language_model.layers
    cfg = model.config.get_text_config()
    full = [layer.self_attn for layer in layers if layer.block_type == 'full_attention']
    linear = sum(layer.block_type == 'linear_attention' for layer in layers)
    if (len(layers), len(full), linear) != (40, 10, 30) or cfg.tie_word_embeddings:
        raise ValueError('Expected the Qwen3.6 10/30 hybrid decoder and untied LM head')
    width = cfg.hidden_size
    query = cfg.num_attention_heads * cfg.head_dim
    kv = cfg.num_key_value_heads * cfg.head_dim
    # The query projection also supplies the output gate on this hybrid model.
    shapes = dict(q_proj=(2 * query, width), k_proj=(kv, width), v_proj=(kv, width),
                  o_proj=(width, query), lm_head=(cfg.vocab_size, width))
    targets = [(attention, name) for attention in full for name in PROJECTIONS] + [(model, 'lm_head')]
    for parent, name in targets:
        if not isinstance(getattr(parent, name), nn.Linear):
            raise ValueError('Expected an unpacked Qwen linear module')
        if _weight(getattr(parent, name)).shape != shapes[name]:
            raise ValueError(f'Unexpected Qwen {name} shape')
    dense_bytes = packed_bytes = 0
    for parent, name in targets:
        dense_bytes += getattr(parent, name).weight.nbytes
        projection = MarlinLinear(getattr(parent, name), codec, native, guard)
        setattr(parent, name, projection)
        packed_bytes += projection.weight.nbytes + projection.marlin_s.nbytes
    return dict(full_attention_layers=len(full), native_deltanet_layers=linear,
                attention_projections=len(full) * len(PROJECTIONS), lm_head=1, linears=len(targets),
                ggml='Q8_0', operator='MarlinLinear', author_operator='KLinearMarlin',
                kernel='gptq_marlin_gemm', bits=BITS, group_size=GROUP, act_order=False,
                activation_dtype='bfloat16', mode='GENERATE', dense_bytes=dense_bytes,
                packed_weight_and_scale_bytes=packed_bytes, max_pack_elements=PACK_ELEMENTS)
