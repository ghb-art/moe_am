"""WildChat-only FineMoE history collection, independent readback and offline inference."""

from pathlib import Path
from time import perf_counter_ns

from . import aligned_finemoe as fine, wc_finemoe_assets as assets
from .aligned_finemoe_archive import INDICES, publish_archive, verify_archive
from .common import digest, sha_file
from .wc_finemoe_policy import ATTENTION, RATIO, RESERVE, TRACE_CAPACITY, verify_plan


# Tokenized with the two checkpoint tokenizers, including their respective special tokens.
HISTORY_TOKENS = {
    'deepseek': '64445e0bb94484ca8dedb0a39adcca6c12e6a06a73cffd469b99d85e67ee1ee1',
    'qwen': '29b72cb314bbaf358f30e7ca775c754dc3b379f855b8ee9b3df3839446f642d8',
}
PREFIX = 16
HISTORY_COUNT = 64


def environment(family):
    if family not in fine.LAYOUTS:
        raise ValueError('Unknown FineMoE family')
    return {'PYTHONPATH': f"{assets.ROOT / 'qwen'}:/opt/moe/project:/opt/moe/data/runtime_deps"}


def identity(family):
    from .wc_data import INPUTS, MANIFEST, load

    history = load('history')
    if len(history) != HISTORY_COUNT or any(r['dataset'] != 'wildchat' for r in history):
        raise ValueError('Expected exactly 64 independent WildChat history requests')
    observations = HISTORY_COUNT * (PREFIX + fine.HISTORY_GENERATION - 1)
    layout = fine.LAYOUTS[family]
    kernels = assets.verify(family)
    return dict(format_version=3, family=family, author_commit=fine.COMMIT, kernel_assets=kernels,
                author_source_sha256=fine.SOURCE_HASH, native_sha256=kernels["native_sha256"],
                model_index_sha256=INDICES[family], history_dataset='wildchat',
                dataset_manifest_sha256=MANIFEST, history_file_sha256=sha_file(INPUTS/'history.jsonl'),
                history_sha256=digest(history), history_ids_sha256=digest([r['id'] for r in history]),
                history_input_sha256=HISTORY_TOKENS[family], history_requests=HISTORY_COUNT, history_max_tokens=PREFIX,
                history_new_tokens=fine.HISTORY_GENERATION, map_observations=observations,
                prefetch_distance=fine.DISTANCE, map_capacity=fine.MAP_CAPACITY,
                map_size=min(observations, fine.MAP_CAPACITY), hidden_size=2048, layers=layout.layers,
                experts=layout.experts, top_k=layout.top_k, dropped_updates=0,
                attention=ATTENTION[family], trace_capacity=TRACE_CAPACITY, device_memory_ratio=RATIO,
                reserve_bytes=RESERVE, budget_bytes=layout.budget, allocator_limit_bytes=layout.allocator)


def verify_maps(family, directory):
    """Read the frozen data identity and validate the author NPZ without loading GPU dependencies."""
    manifest = verify_archive(family, directory, identity(family))
    verify_plan(family, manifest.get('build_cache'))
    return manifest


def check_split(context, *, preparing):
    from .wc_data import load
    if preparing and context.rows != load('d3'):
        raise ValueError('FineMoE preparation must exclude the complete 1600-request evaluation pool')
    if fine.check_split(context) != PREFIX:
        raise ValueError('The frozen FineMoE history uses the first 16 tokens')
    if any(r['dataset'] != 'wildchat' or not r['id'].startswith('wildchat:')
           for rows in (context.rows, context.history) for r in rows):
        raise ValueError('This FineMoE run accepts only WildChat inputs')
    for key in ('document_group', 'normalized_text_sha256', 'input_ids_sha256'):
        seen = {r[key] for r in context.rows}
        for row in context.history:
            if not row[key] or row[key] in seen:
                raise ValueError(f'Overlapping or missing WildChat {key}')
            seen.add(row[key])


def _settings(context, *, preparing):
    expected = identity(context.family)
    layout = fine.LAYOUTS[context.family]
    if not context.options.get('map_dir'):
        raise ValueError('FineMoE requires an explicit per-model map_dir')
    check_split(context, preparing=preparing)
    if (context.budget_bytes != layout.budget or context.max_new_tokens < 1
            or digest(context.history) != expected['history_sha256']
            or context.options.get('history_sha256', expected['history_sha256']) != expected['history_sha256']
            or sha_file(context.model_path / 'model.safetensors.index.json') != INDICES[context.family]):
        raise ValueError('Unexpected WildChat history, model index or budget')
    context.guard()
    return layout, Path(context.options['map_dir']), expected


def _inputs(context, tokenizer, max_positions, expected):
    history, evaluation = fine.inputs(context, tokenizer, PREFIX, max_positions)
    total = sum(len(ids) + fine.HISTORY_GENERATION - 1 for ids in history)
    if digest(history) != expected['history_input_sha256'] or total != expected['map_observations']:
        raise ValueError('WildChat history tokenization differs from the frozen model inputs')
    prefixes = {tuple(ids) for ids in history}
    if len(prefixes) != HISTORY_COUNT or any(tuple(ids[:PREFIX]) in prefixes for ids in evaluation):
        raise ValueError('WildChat history prefixes overlap or repeat')
    return history, evaluation


def prepare(context):
    layout, directory, expected = _settings(context, preparing=True)
    if (directory / 'manifest.json').exists() or (directory / 'maps.npz').exists():
        return verify_maps(context.family, directory)
    fine.bind_author()
    from .aligned_finemoe_runtime import build, collect

    owner, tokenizer, max_positions = build(context, layout, phase='online')
    with owner:
        verify_plan(context.family, owner.engine.cache_plan)
        history, _ = _inputs(context, tokenizer, max_positions, expected)
        owner.warmup()
        frozen = collect(owner, history, context.guard)
        trace = owner.engine.expert_tracer.trace
        if len(trace) != HISTORY_COUNT or sum(len(row.iters) for row in trace.values()) != expected['map_observations']:
            raise RuntimeError('Incomplete FineMoE history trace')
        return publish_archive(context, owner.engine.expert_map_store, frozen,
                               dict(expected, build_cache=owner.engine.cache_plan))


def run(context):
    layout, directory, expected = _settings(context, preparing=False)
    manifest = verify_maps(context.family, directory)
    binding = digest(manifest)
    if context.options.get('map_manifest_sha256', binding) != binding:
        raise ValueError('The selected FineMoE map manifest changed')
    fine.bind_author()
    from .aligned_finemoe_runtime import build, generate, load_maps, verify_offline

    start = perf_counter_ns()
    owner, tokenizer, max_positions = build(context, layout, phase='offline')
    with owner:
        verify_plan(context.family, owner.engine.cache_plan)
        _, evaluation = _inputs(context, tokenizer, max_positions, expected)
        frozen = load_maps(owner, directory, manifest)
        owner.warmup()
        verify_offline(owner.engine, frozen, 0)
        setup_ms = (perf_counter_ns() - start) / 1e6
        decoded = 0
        for row, ids in zip(context.rows, evaluation, strict=True):
            context.guard()
            result = generate(owner, ids, context.max_new_tokens, context.guard)
            verify_offline(owner.engine, frozen, result['decode_steps'],
                           inspect_routes=not decoded and result['decode_steps'] > 0)
            decoded += result['decode_steps']
            context.emit(row, result)
        stats = owner.engine.cache.stats
        accesses = stats.hits + stats.misses
        return dict(expected, engine='FineMoE CudaMapPredictor', cache_policy='global',
                    expert_slots=owner.engine.cache.capacity, eval_cache=owner.engine.cache_plan,
                    build_cache=manifest['build_cache'], expert_hit_rate=stats.hits / accesses if accesses else None,
                    host_pinned_expert_bytes=layout.layers * layout.experts * layout.expert_bytes,
                    map_manifest_sha256=binding, map_dir=str(directory), eval_mode='offline',
                    collect_maps=False, cache_hits=stats.hits, cache_misses=stats.misses,
                    setup_ms=setup_ms, gpu_decode_steps=decoded, **frozen)
