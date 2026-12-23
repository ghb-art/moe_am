"""FineMoE on the two guarded WildChat checkpoints. Heavy imports stay in the worker."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
from time import perf_counter_ns

from .common import digest, sha_file


COMMIT = '80717e96e6f52aaad6032b8844d6973a2daccca6'
UPSTREAM = (Path('/opt/moe/data/execution/deepseek_native_baselines_13g_v1/upstream')
            / f'FineMoE-EuroSys26-{COMMIT}')
SOURCE_HASH = '89fdc7edb0393d2d6ac66d78ba23d785b921b39a00a23f6f8032697b24ed6b14'
CACHE_HASH = 'ee9457cf16bbbf8bb423daf82ec532d30a3c35b4f307915fa590f1aafe7c7a58'
DISTANCE, MAP_CAPACITY = 6, 1000
HISTORY_GENERATION = 16


@dataclass(frozen=True)
class Layout:
    budget: int
    allocator: int
    slots: int
    layers: int
    experts: int
    top_k: int
    expert_bytes: int
    chunks: tuple[int, ...]


# Pack in near-power-of-two chunks to avoid a single 64 GiB pinned allocation.
LAYOUTS = {
    'deepseek': Layout(13_000_000_000, 11_000_000_000, 428, 26, 64, 6, 17_301_504, (62, 2)),
    'qwen': Layout(24_000_000_000, 22_000_000_000, 2400, 40, 256, 8, 6_291_456, (85, 85, 85, 1)),
}


def verify_source(root):
    package = root / 'finemoe'
    h = hashlib.sha256()
    for path in sorted(p for p in package.rglob('*') if p.suffix in ('.py', '.cpp', '.h')):
        h.update(path.relative_to(root).as_posix().encode() + b'\0' + path.read_bytes() + b'\0')
    if h.hexdigest() != SOURCE_HASH:
        raise ValueError('The unmodified FineMoE package no longer matches the pinned commit')
    binary = package / '_cache.cpython-312-x86_64-linux-gnu.so'
    if sha_file(binary) != CACHE_HASH:
        raise ValueError('Expected the unmodified native cache build')
    return binary


def bind_author():
    binary = verify_source(UPSTREAM)
    for name, module in tuple(sys.modules.items()):
        if name == 'finemoe' or name.startswith('finemoe.'):
            file = getattr(module, '__file__', None)
            if not file or not Path(file).resolve().is_relative_to(UPSTREAM.resolve()):
                raise RuntimeError(f'Different FineMoE already loaded in this process: {name}')
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from finemoe import _cache
    if Path(_cache.__file__).resolve() != binary.resolve():
        raise RuntimeError('Loaded a different FineMoE dispatcher')


def check_split(context):
    if not context.history or not context.rows:
        raise ValueError('Both calibration and evaluation require requests')
    ids = {row['id'] for row in context.rows}
    texts = {' '.join(row['prompt'].split()).casefold() for row in context.rows}
    for row in context.history:
        text = ' '.join(row['prompt'].split()).casefold()
        if not text or text in texts or row['id'] in ids:
            raise ValueError(f'Duplicate or overlapping FineMoE history: {row["id"]}')
        ids.add(row['id'])
        texts.add(text)
    limit = context.options.get('history_max_tokens', 16)
    if type(limit) is not int or not 1 <= limit <= 512:
        raise ValueError('history_max_tokens must be an integer between 1 and 512')
    return limit


def inputs(context, tokenizer, limit, max_positions):
    """Materialize the fixed inputs before collecting any maps or starting the clocks."""
    history = []
    for row in context.history:
        ids = tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=True, max_length=limit)
        if not 1 <= len(ids) <= limit or len(ids) + HISTORY_GENERATION > max_positions:
            raise ValueError('FineMoE history does not fit the model context')
        history.append(ids)
    seen = {tuple(ids) for ids in history}
    evaluation = []
    for row in context.rows:
        ids = (row['input_ids'] if context.family == 'deepseek' else
               tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False))
        if tuple(ids) in seen:
            raise ValueError('Calibration and test requests encode to identical input IDs')
        if not ids or len(ids) + context.max_new_tokens > max_positions:
            raise ValueError(f'Full prompt and generation exceed the model context: {row["id"]}')
        evaluation.append(ids)
    return history, evaluation


def verify_maps(family, directory):
    """Validate a persisted official archive on the host without loading Torch."""
    from .aligned_finemoe_maps import verify_maps as readback
    return readback(family, directory)


def _settings(context):
    from .aligned_finemoe_maps import validate_inputs

    layout = LAYOUTS[context.family]
    if context.budget_bytes != layout.budget or context.max_new_tokens < 1:
        raise ValueError('Unexpected FineMoE memory or generation budget')
    if not context.options.get('map_dir'):
        raise ValueError('FineMoE requires an explicit per-model map_dir')
    limit = check_split(context)
    validate_inputs(context, limit)
    context.guard()
    return layout, limit, Path(context.options['map_dir'])


def prepare(context):
    """Build only the independent history. Do not generate any evaluation requests."""
    from .aligned_finemoe_maps import check_tokens, publish

    layout, limit, directory = _settings(context)
    if (directory / 'manifest.json').exists() or (directory / 'maps.npz').exists():
        return verify_maps(context.family, directory)
    bind_author()
    from .aligned_finemoe_runtime import build, collect

    owner, tokenizer, max_positions = build(context, layout)
    with owner:
        history, _ = inputs(context, tokenizer, limit, max_positions)
        check_tokens(context.family, history)
        owner.warmup()
        frozen = collect(owner, history, context.guard)
        return publish(context, owner.engine.expert_map_store, frozen)


def run(context):
    """Offline evaluation fails before model allocation if the frozen bank is missing."""
    from .aligned_finemoe_maps import check_tokens

    layout, limit, directory = _settings(context)
    manifest = verify_maps(context.family, directory)
    binding = digest(manifest)
    if context.options.get('map_manifest_sha256', binding) != binding:
        raise ValueError('The selected FineMoE map manifest changed')
    bind_author()
    from .aligned_finemoe_runtime import build, generate, load_maps, verify_offline

    start = perf_counter_ns()
    owner, tokenizer, max_positions = build(context, layout)
    with owner:
        history, evaluation = inputs(context, tokenizer, limit, max_positions)
        check_tokens(context.family, history)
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
        return dict(author_commit=COMMIT, author_source_sha256=SOURCE_HASH, native_sha256=CACHE_HASH,
                    engine='FineMoE CudaMapPredictor', attention='HF SDPA' if context.family == 'deepseek'
                    else 'HF eager', expert_slots=layout.slots, cache_policy='global',
                    prefetch_distance=DISTANCE, map_capacity=MAP_CAPACITY,
                    host_pinned_expert_bytes=layout.layers * layout.experts * layout.expert_bytes,
                    map_manifest_sha256=binding, map_dir=str(directory),
                    history_requests=len(history), history_ids_sha256=digest([r['id'] for r in context.history]),
                    history_input_sha256=digest(history), history_max_tokens=limit,
                    history_new_tokens=HISTORY_GENERATION, eval_mode='offline', collect_maps=False,
                    cache_hits=stats.hits, cache_misses=stats.misses, setup_ms=setup_ms,
                    gpu_decode_steps=decoded, **frozen)
