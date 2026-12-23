"""WildChat entry for the model-specific port of ProMoE's full-eval configuration."""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter_ns

from . import aligned_promoe_native as native
from .aligned_promoe_runtime_cache import slot_counts
from .aligned_promoe_train import SOURCE, SPECS, WEIGHTS, load_predictors
from .common import digest, read_json, sha_file


@dataclass(frozen=True)
class Layout:
    budget: int
    allocator: int
    slots: int
    intermediate: int
    pinned_layers: int

    @property
    def expert_bytes(self):
        return 3 * 2048 * self.intermediate * 2


LAYOUTS = {
    'deepseek': Layout(13_000_000_000, 11_000_000_000, 428, 1408, 26),
    'qwen': Layout(24_000_000_000, 22_000_000_000, 2400, 512, 36),
}


def mounts():
    # The common launcher supplies the read-only SepPredictor directory.
    return []


def environment(family):
    if family not in LAYOUTS:
        raise ValueError('Unknown ProMoE checkpoint')
    return dict(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')


def prompt_ids(family, row, tokenizer):
    if family == 'deepseek':
        return row['input_ids']
    if family == 'qwen':
        return tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)
    raise ValueError('Unknown ProMoE checkpoint')


def stage_profile(counters):
    """Report cache membership and use-time readiness as distinct ratios."""
    profile = {}
    for stage in ('prefill', 'decode'):
        hits, misses, ready, unready = (counters[stage + '_' + suffix]
                                        for suffix in ('hits', 'misses', 'ready', 'unready'))
        total = hits + misses
        if total != ready + unready:
            raise RuntimeError('ProMoE cache access and readiness totals differ')
        profile[stage + '_stage_experts'] = total
        profile[stage + '_stage_hit_rate'] = hits / total if total else None
        profile[stage + '_stage_ready_rate'] = ready / total if total else None
    return profile


def run(context, *, wildchat=None, evaluator=None):
    family = context.family
    layout = LAYOUTS[family]
    n, experts, k, _, revision = SPECS[family]
    if context.budget_bytes != layout.budget or not 1 <= context.max_new_tokens <= 65 or not context.rows:
        raise ValueError('Invalid ProMoE evaluation budget or empty cohort')
    context.guard()
    from .aligned_promoe_runtime import build

    start = perf_counter_ns()
    directory = WEIGHTS / family if wildchat is None else wildchat
    manifest = read_json(directory/'manifest.json')
    expected = context.options.get('predictors_sha256')
    if expected is not None and expected != digest(manifest):
        raise ValueError('ProMoE predictors changed after preflight')
    calibration = set(manifest['train'] + manifest['validation'])
    if any(row['id'] in calibration for row in context.rows):
        raise ValueError('ProMoE calibration and evaluation overlap')
    if wildchat is None:
        heads, mapping = load_predictors(directory, family)
        counts = slot_counts(layout.slots, n)
        description = 'ProMoE Python scheduler port, TorchScript SepPredictor'
        source = 'independent GSM8K decode traces'
    else:
        # No runtime fallback. Both the predictor and scheduler must use the checked C++ implementation.
        lib = native.library(context.guard)
        counts = native.counts(lib, n, layout.slots)
        heads = native.Heads(lib, directory, family)
        mapping = heads.mapping
        description = native.IMPLEMENTATION
        source = 'independent WildChat decode traces'
        build = evaluator
    try:
        setup_ms, totals, profiled = _measure(context, build, layout, counts, heads, mapping, start)
    finally:
        if wildchat is not None:
            heads.close()
    return dict(author_commit=SOURCE, engine=description,
                author_binary=False, cpp_worker=wildchat is not None, checkpoint=revision, weight_dtype='BF16',
                predictor_manifest_sha256=sha_file(directory/'manifest.json'),
                predictor_heads=len(heads), predictor_source=source,
                predictor_type='sep', predict_input_mode='moe_layer_logits', layer_predict_interval=1,
                layer_predict_max_window=3, limit_layer_0_window=mapping[n][1], layer_predict_use_last_output=True,
                num_predict_expert_per_layer=k, per_layer_cache=True, cache_policy='lru', chunk_prefetch=True,
                reorder_experts=True, early_preempt=True, promote_hit_in_prefetch=True,
                reset_cache_per_request=False, reset_generation_per_request=True,
                terminal_prefetch='drain and retain in per-layer LRU',
                prediction_input='seq_len == 1', prediction_accuracy='within-request decode only',
                stage_profile=stage_profile(profiled), stage_profile_skip_multitoken_prompts=4,
                expert_slots=sum(counts), slots_per_layer=counts,
                cache_rate=sum(counts) / (n * experts), allocator_bytes=layout.allocator,
                host_pinned_expert_bytes=layout.pinned_layers * experts * layout.expert_bytes,
                host_mmap_expert_bytes=(n-layout.pinned_layers) * experts * layout.expert_bytes,
                staging_bytes=layout.expert_bytes if n > layout.pinned_layers else 0,
                expert_bytes=layout.expert_bytes,
                attention='HF SDPA' if family == 'deepseek' else 'HF eager',
                requests=len(context.rows), setup_ms=setup_ms, counters=dict(totals))


def _measure(context, build, layout, counts, heads, mapping, start):
    family = context.family
    engine, tokenizer, max_positions = build(context, layout, counts, heads, mapping)
    if isinstance(heads, native.Heads) and not isinstance(engine.cache, native.Scheduler):
        raise RuntimeError('ProMoE C++ scheduler was not installed')
    totals = Counter()
    profiled = Counter()
    multi_prompts = 0
    with engine:
        setup_ms = (perf_counter_ns() - start) / 1e6
        for row in context.rows:
            context.guard()
            ids = prompt_ids(family, row, tokenizer)
            if not ids or len(ids) + context.max_new_tokens > max_positions:
                raise ValueError(f'Invalid ProMoE prompt length for {row["id"]}')
            result = engine.generate(ids, context.max_new_tokens)
            result['model_input_sha256'] = digest(ids)
            totals.update(result['promoe'])
            # The author's Transformers profiler starts at the fifth forward
            # with seq_len > 1. Keep every WildChat row for the common clock.
            multi_prompts += int(len(ids) > 1)
            if multi_prompts > 4:
                profiled.update(result['promoe'])
            context.guard()
            context.emit(row, result)
    return setup_ms, totals, profiled
