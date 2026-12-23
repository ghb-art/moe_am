"""Guarded Mixtral Offloading worker. Importing the launcher needs no CUDA stack."""

from dataclasses import dataclass
from time import perf_counter_ns

from .aligned_mixtral_source import COMMIT as COMMIT, HASHES, verify_source


CACHE_SHA256 = HASHES['src/expert_cache.py']
BUFFERS = 4
WORKSPACE = 3_500_000_000


@dataclass(frozen=True)
class Layout:
    budget: int
    layers: int
    offset: int
    experts: int
    top_k: int
    hidden: int
    intermediate: int
    device: str = 'cuda:0'

    @property
    def allocator_limit(self):
        return self.budget - 2_000_000_000


LAYOUTS = {
    'deepseek': Layout(13_000_000_000, 27, 1, 64, 6, 2048, 1408),
    'qwen': Layout(24_000_000_000, 40, 0, 256, 8, 2048, 512),
}


def mounts():
    return []


def environment(family=None):
    return dict(PYTORCH_ALLOC_CONF='expandable_segments:True', TRITON_CACHE_DIR='/tmp/mixtral-triton')


def slots(layout, fixed_reserved, expert_bytes):
    """Default to the notebook's 4/8 ratio with one LRU per MoE layer."""
    available = layout.allocator_limit - fixed_reserved - WORKSPACE
    # A separate CUDA allocation backs each swappable module, rounded to 512 B.
    aligned = ((expert_bytes + 511) // 512) * 512
    fit = (available // aligned - BUFFERS) // (layout.layers - layout.offset)
    if fit < 1:
        raise ValueError('Insufficient space for the Mixtral per-layer cache and exchange buffers')
    return min(fit, layout.experts // 2)


def run(context):
    verify_source()
    import torch
    from .aligned_mixtral_runtime import counters, finite_generation, install, load
    from .wc_timing import generate

    layout = LAYOUTS[context.family]
    if context.budget_bytes != layout.budget or context.max_new_tokens < 1:
        raise ValueError('Unexpected Mixtral memory or generation budget')
    started = perf_counter_ns()
    context.guard()
    with torch.inference_mode():
        model, text, tokenizer, binding = load(context, layout)
        cache, settings = install(context, layout, model, text)
        settings.update(device_binding=binding, max_new_tokens=context.max_new_tokens,
                        setup_ms=(perf_counter_ns() - started) / 1e6)
        for row in context.rows:
            context.guard()
            ids = (row['input_ids'] if context.family == 'deepseek' else
                   tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False))
            if not ids or len(ids) + context.max_new_tokens > text.config.max_position_embeddings:
                raise ValueError(f"Input exceeds the model context or is empty for {row['id']}")
            before = counters(cache)
            with finite_generation(model):
                result = generate(model, ids, layout.device, context.max_new_tokens, context.guard)
            context.guard()
            delta = {k: v - before[k] for k, v in counters(cache).items()}
            context.emit(row, dict(result, mixtral_counters=delta))
        settings.update(counters(cache))
    return settings
