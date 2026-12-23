"""DeepSeek-V2's native FP32 router coefficients in the BF16 FineMoE expert cache."""

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from math import isclose, log
from pathlib import Path

import torch
from finemoe.runtime import expert_cache

from . import wc_finemoe_assets as assets


def verify_attention(model):
    """Require the frozen Lite checkpoint's YaRN softmax scale on every MLA layer."""
    cfg = model.config
    rope = cfg.rope_parameters
    if (cfg._attn_implementation != 'sdpa' or rope.get('rope_type') != 'yarn'
            or rope.get('factor') != 40 or rope.get('mscale_all_dim') != .707):
        raise ValueError('Expected DeepSeek-V2-Lite SDPA with YaRN')
    scale = (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** -0.5 * (1 + .1 * .707 * log(40)) ** 2
    if any(not isclose(layer.self_attn.scaling, scale, rel_tol=1e-12) for layer in model.model.layers):
        raise ValueError('Unexpected DeepSeek MLA attention scale')


def _load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def cache_module():
    """Give DeepSeek its own native dispatcher and matching workspace. Leave Qwen untouched."""
    assets.verify('deepseek')
    # Aliasing the two-byte module globally would risk a four-byte copy to a
    # BF16 destination in other engines. Reuse the verified Python source in
    # a separate module namespace, including the author's original Triton kernel.
    cache = _load(__name__ + '.expert_cache', expert_cache.__file__)
    cache._cache = _load(__name__ + '._cache', assets.ROOT / '_cache.so')
    if Path(cache._cache.__file__).resolve() != (assets.ROOT / '_cache.so').resolve():
        raise RuntimeError('Unexpected DeepSeek FineMoE dispatcher')

    class FP32Workspace(cache.DecodeWorkspace):
        def __init__(self, slot):
            super().__init__(slot)
            self.weight = self.weight.to(dtype=torch.float32)

    cache.DecodeWorkspace = FP32Workspace
    return cache
