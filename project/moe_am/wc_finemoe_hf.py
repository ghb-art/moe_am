"""FineMoE's pinned Transformers version and benchmark timing sites."""

from functools import lru_cache
from pathlib import Path

from paper80_v2.resident import _derive

from . import wc_finemoe_assets as assets, wc_timing
from .common import sha_file


def verify_runtime(family):
    import accelerate
    import einops
    import tokenizers
    import torch
    import transformers
    import triton
    from transformers.generation import utils

    modules = [accelerate, tokenizers, transformers]
    if family == 'qwen':
        import fla
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as native
        modules.append(fla)
        expected = assets.MODEL_SHA
    elif family == 'deepseek':
        from transformers.models.deepseek_v2 import modeling_deepseek_v2 as native
        expected = assets.DEEP_MODEL_SHA
    else:
        raise ValueError('Unknown FineMoE family')
    if (any(not Path(pkg.__file__).resolve().is_relative_to(assets.ROOT / 'qwen') for pkg in modules)
            or torch.__version__ != '2.11.0+cu130' or triton.__version__ != '3.6.0'
            or transformers.__version__ != '5.17.0' or einops.__version__ != '0.8.2'
            or sha_file(native.__file__) != expected or sha_file(utils.__file__) != assets.SAMPLER_SHA):
        raise ValueError('Unexpected FineMoE runtime')


# 5.17 moves streamer.put into StopCheck. Keep both shared CPU timing probes in
# the same locations, after appending the token and just before streamer.end.
_sampler = _derive(wc_timing.instrument_sample, ((
    r'if streamer is not None:\n[ ]+streamer\.put\(next_tokens\.cpu\(\)\)',
    r'unfinished_sequences = unfinished_sequences & ~stopping_criteria\(input_ids, scores\)',
),))
hf_request = _derive(wc_timing.hf_request.__wrapped__, (), _sampler=lru_cache(maxsize=1)(_sampler))
