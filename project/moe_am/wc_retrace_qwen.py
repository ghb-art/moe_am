"""Qwen3.6 ReTrace using the unified runtime and the WildChat D1 request clock."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace

from . import wc_data
from .common import digest, read_json, sha_file


PACKAGE = Path(__file__).resolve().parent
REFERENCE = wc_data.ROOT.parent / 'deepseek_qwen36_retrace_unified1600_v1'
CONFIG = REFERENCE / 'qwen/ours/config.json'
CONFIG_SHA = '86e5c7b699dba8430faa46b33f70616e86ec261d5a5698c83aca50552a0c8be4'
HISTORY = REFERENCE / 'history/qwen'
AUTHOR = PACKAGE.parent / 'data/five_paper_author_13g_80_v1/execution/finemoe-release'
LAYERS, TOP_K = 40, 8
COUNTS = ('prefill_demand_copies', 'prefill_prefetch_copies', 'decode_demand_copies',
          'decode_prefetch_copies', 'cache_hits', 'cache_misses')


def mounts():
    # The guarded launcher already maps the project, model tree and /opt/moe/data.
    return []


def environment(family):
    if family != 'qwen':
        raise ValueError('Qwen ReTrace requires the Qwen3.6 text checkpoint')
    return {'PYTORCH_ALLOC_CONF': 'pinned_use_cuda_host_register:True,pinned_num_register_threads:2'}


def _reference():
    if sha_file(CONFIG) != CONFIG_SHA:
        raise ValueError('Qwen ReTrace reference configuration changed')
    return read_json(CONFIG)


def _sources(cfg):
    # The unified queue snapshot supersedes the earlier retest source entry
    # for qwen36_baseline_repairs.py.
    expected = {Path(path): value for path, value in cfg['source'].items()}
    expected.update({PACKAGE / name: value for name, value in cfg['queue_sources'].items()})
    if any(sha_file(path) != value for path, value in expected.items()):
        raise ValueError('A Qwen ReTrace unified implementation file changed')
    extra = [PACKAGE / (name + '.py') for name in (
        'wc_retrace_qwen', 'wc_timing', 'wc_data', 'retrace_qwen_bank_recovery',
        'qwen36_spec', 'finemoe_residual_copies', 'finemoe_prefill_overlap_native',
        'qwen36_prefill_route', 'qwen36_collect', 'shifted_rank6_score_13g_80',
        'adapters', 'collector', 'local_cross_layer_request', 'deepseek_grouped_13g')]
    extra.append(PACKAGE.parent / 'paper80_v2/resident.py')
    extra.extend((AUTHOR / 'finemoe').rglob('*.py'))
    return {str(p): sha_file(p) for p in sorted(set(expected).union(extra))}


def _history(cfg):
    plan = read_json(HISTORY.parent / 'plan.json')
    manifest = read_json(HISTORY / 'bank.json')
    if (str(HISTORY) != cfg['history_bank'] or sha_file(HISTORY / 'bank.json') != cfg['history_sha256']
            or sha_file(HISTORY / 'bank.safetensors') != manifest['bank_sha256']
            or digest(plan) != cfg['shared_history_plan_sha256'] or digest(plan) != manifest['input_sha256']
            or manifest['revision'] != cfg['revision'] or manifest['records'] != cfg['coarse']
            or sha_file(plan['inputs']) != plan['input_sha256']):
        raise ValueError('Qwen ReTrace frozen history or source changed')
    ids = set(plan['request_ids'])
    if (ids != set(cfg['history_ids']) or len(ids) != manifest['requests']
            or not all(i in ids for i, _ in manifest['coordinates'])
            or ids.intersection(r['id'] for r in wc_data.load('d3'))):
        raise ValueError('Unexpected Qwen ReTrace history membership')
    return dict(path=str(HISTORY), manifest_sha256=cfg['history_sha256'],
                source_sha256=plan['input_sha256'], bank_sha256=manifest['bank_sha256'],
                build_requests=len(ids), represented_requests=manifest['represented_requests'],
                coarse=manifest['records'], fine=cfg['fine'])


def settings():
    """Read and validate only CPU-side metadata, including native dispatch source."""
    cfg = _reference()
    return dict(engine='ReTrace unified Qwen3.6', source_config_sha256=CONFIG_SHA,
                implementation_sha256=_sources(cfg), history=_history(cfg),
                revision=cfg['revision'], checkpoint_index_sha256=cfg['model_index_sha256'],
                precision='BF16 with FP32 retrieval', attention='Transformers 5.14.1 eager',
                budget_bytes=cfg['gpu_sample_bytes'], allocator_bytes=cfg['allocator_bytes'],
                expert_slots=cfg['expert_slots'], slots_per_layer=cfg['expert_slots'] // cfg['layers'],
                groups=cfg['groups'], top_k=cfg['top_k'], scale=cfg['scale'], matcher=cfg['matcher'],
                prefetch_caps=cfg['prefetch_caps'], admission=cfg['rank6_score'],
                warmup_id=wc_data.load('calibration')[0]['id'], warmup_max_tokens=3,
                reset_after_warmup=True, persistent_experts_and_history=True)


def _rates(counts):
    positions, hits, exact, missing = (counts[k] for k in ('positions', 'hits', 'exact', 'missing'))
    denominator = positions * TOP_K
    return dict(hits=hits, exact=exact, positions=positions, missing=missing, denominator=denominator,
                recall_at8_pct=100 * hits / denominator if denominator else None,
                exact_pct=100 * exact / positions if positions else None)


def _prediction_counts(actor, routes, steps):
    """Compare actual decode gate IDs with the forecasts recorded by the worker."""
    if len(routes) != steps or actor.predictor.done != steps:
        raise ValueError('Qwen decode and predictor commits differ')
    counters = {name: Counter() for name in ('main', 'step0', 'all')}
    for step, targets in enumerate(routes):
        if len(targets) != LAYERS:
            raise ValueError('Missing Qwen route layer')
        for layer, actual in enumerate(targets):
            predicted = actor.forecasts.get((step, layer), ())
            if (len(predicted) not in (0, TOP_K) or len(set(predicted)) != len(predicted)
                    or len(actual) != TOP_K or len(set(actual)) != TOP_K):
                raise ValueError('Invalid Qwen Top-8 event')
            count = len(set(predicted).intersection(actual))
            counters['all'].update(positions=1, hits=count, exact=int(count == TOP_K), missing=int(not predicted))
            if layer >= 2:
                subset = 'main' if step else 'step0'
                counters[subset].update(positions=1, hits=count, exact=int(count == TOP_K), missing=int(not predicted))
    if len(actor.forecasts) + counters['all']['missing'] != steps * LAYERS:
        raise ValueError('Unexpected Qwen prediction outside the measured decode steps')
    return {k: _rates(v) for k, v in counters.items()}


def _measure(model, tokenizer, engine, scorer, bank, row, guard, maximum):
    import torch
    from .adapters import reset_request_state
    from .collector import generation_config
    from .local_cross_layer_request import _stop_reason
    from .wc_timing import hf_request

    guard()
    before = engine.cache.stats
    ids = tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)
    # Include host-to-device transfer and request setup. The last output ID
    # ends E2E, while joining the CPU workers is part of the separate drain.
    with hf_request() as request:
        reset_request_state(model)
        inputs = torch.tensor([ids], dtype=torch.int64, device='cuda:0')
        engine.begin(row, scorer, bank, guard)
        try:
            config = generation_config(model, maximum)
            result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                    generation_config=config)
            generated = result.sequences[0, len(ids):].tolist()
        finally:
            actor = engine.end()
    timing = request.finish(generated)
    steps = len(generated) - 1
    metrics = _prediction_counts(actor, engine.routes, steps)
    end = engine.cache.copies()
    split = engine.decode_start[1] if engine.decode_start is not None else end
    after = engine.cache.stats
    counts = dict(cache_hits=after.hits - before.hits, cache_misses=after.misses - before.misses,
                  prefill_demand_copies=split[0] - engine.copies_start[0],
                  prefill_prefetch_copies=split[1] - engine.copies_start[1],
                  decode_demand_copies=end[0] - split[0], decode_prefetch_copies=end[1] - split[1])
    if any(n < 0 for n in counts.values()):
        raise ValueError('Invalid Qwen cache counter')
    metrics.update(counts, admission=engine.admission_stats)
    return dict(generated_ids=generated, model_input_sha256=digest(ids), decode_steps=steps,
                stop_reason=_stop_reason(generated, config.eos_token_id, maximum),
                native_sha256=digest(engine.routes), prediction_sha256=digest(sorted(actor.forecasts.items())),
                retrace=metrics, **timing)


def run(context):
    import torch
    from . import qwen36_finemoe_cache as cache, qwen36_group_live as grouped
    from . import qwen36_wildchat_retest as recent, qwen36_grouped_runtime as runtime
    from .retrace_qwen_bank_recovery import qwen_adapter

    started = perf_counter_ns()
    cfg = _reference()
    details = settings()
    if (context.family != 'qwen' or context.budget_bytes != details['budget_bytes']
            or context.max_new_tokens != cfg['max_new_tokens'] or cache.AUTHOR != AUTHOR
            or sha_file(Path(context.model_path) / 'model.safetensors.index.json') != cfg['model_index_sha256']
            or [list(g) for g in grouped.GROUPS] != details['groups']
            or {str(k): v for k, v in grouped.CAPS.items()} != details['prefetch_caps']
            or context.rows != wc_data.load('d1')):
        raise ValueError('Incorrect Qwen checkpoint, layout or WildChat input')
    with ExitStack() as lifetime:
        lifetime.enter_context(torch.inference_mode())
        # Install the reference recovery's 384-row bank loader in the compiled
        # graph builder. The old benchmark loop and its evaluation warmup stay unused.
        qwen_adapter(SimpleNamespace(cfg=cfg), lifetime)
        model, modules, tokenizer, setup = runtime.load_model(context.model_path, context.guard)
        work = Path(lifetime.enter_context(TemporaryDirectory(prefix='retrace-qwen-', dir='/tmp')))
        engine, (scorer, bank, _, _), meta = recent.build_engine(
            model, modules, 'ours', work, context.guard, str(HISTORY))
        lifetime.callback(engine.close)
        if (meta['slots'] != cfg['expert_slots'] or meta['host_pinned_expert_bytes'] != cfg['pinned_checkpoint_master_bytes']
                or tuple(bank.coarse_keys.shape) != (14, 384, 256)
                or tuple(bank.coarse_delta.shape) != (384, 40, 256) or len(bank.coordinates) != 64):
            raise ValueError('Qwen ReTrace engine size differs from the unified configuration')
        details.update(native_build=read_json(work / 'native/build.json')['files'],
                       pinned_expert_bytes=meta['host_pinned_expert_bytes'],
                       model_source_sha256=setup['source_sha256'])
        engine.learn_admission = False
        warmup = wc_data.load('calibration')[0]
        probe = _measure(model, tokenizer, engine, scorer, bank, warmup, context.guard, details['warmup_max_tokens'])
        engine.cache.clear()
        bank.clock.clear()
        bank.group.clear()
        bank.coordinates[:] = [None] * len(bank.coordinates)
        engine.learn_admission = True
        details.update(warmup_decode_steps=probe['decode_steps'], setup_ms=(perf_counter_ns() - started) / 1e6)
        totals = Counter()
        for row in context.rows:
            result = _measure(model, tokenizer, engine, scorer, bank, row, context.guard, context.max_new_tokens)
            totals.update({name: result['retrace'][name] for name in COUNTS})
            context.emit(row, result)
        stats = engine.cache.stats
        if (totals['cache_hits'], totals['cache_misses']) != (stats.hits, stats.misses):
            raise ValueError('Qwen per-request cache deltas do not sum to the final counters')
        if torch.cuda.max_memory_reserved() > details['allocator_bytes']:
            raise RuntimeError('Qwen allocator budget exceeded')
        details.update(requests=len(context.rows), counters=dict(totals),
                       prediction_scope='Main uses layers 2–39 after step 0. All covers layers 0–39, including step 0.')
    return details

