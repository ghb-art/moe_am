"""Fixed eight-group DeepSeek ReTrace, rolling prefill B, single-request D1."""

from contextlib import ExitStack
import gc
import json
from math import isclose
from pathlib import Path
from statistics import fmean
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from . import wc_data
from .common import atomic_json, digest, read_json, sha_file

RESULTS = Path('/opt/moe/data/results')
REFERENCE = RESULTS / 'deepseek_retrace_prefill_wildchat1600_v1/full/B/config.json'
CONFIG_SHA = '9517133a9b4ed46246f0a7ab87eda7acf885235bac1bf1ccb96a8b1493a729a6'
BUILD_INPUTS = RESULTS / 'deepseek_wildchat_coarse_v1/inputs/build.jsonl'
PACKAGE = Path(__file__).parent
# Non-runner files that evolved after the offline bank was built. The original
# snapshots are still checked byte for byte by _d1_bank.
LIVE = {
    'moe_am/__main__.py': '4ad6557c71879eb6c9b17b4ed6d047b100e88ffe08f23cac5e0afec43c4162fc',
    'moe_am/prompts.py': 'f0a595c263f71643ff08b4d51fd67c33a8738b241708c3f9022717bc1a76d80c',
    'finemoe_timing_nodes_1plus3_80.py': '00957448855d20212e487a94be9621860f8a5ccaac8447b840cfd4e441e7fe90',
}


def mounts():
    # Use the worker’s existing mounts. Inputs are only opened for reading.
    return []


def environment(family):
    if family != 'deepseek':
        raise ValueError('Expected DeepSeek-V2-Lite')
    return {'LD_LIBRARY_PATH': '/usr/local/lib/python3.12/site-packages/torch/lib:'
            '/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64'}


def _check(path, expected):
    if sha_file(path) != expected:
        raise ValueError('ReTrace B input changed: ' + str(path))


def _config():
    _check(REFERENCE, CONFIG_SHA)
    cfg = read_json(REFERENCE)
    if (cfg['family'], cfg['prefill_arm'], len(cfg['groups']), cfg['gpu_sample_bytes'],
        cfg['expert_slots'], cfg['coarse_records'], cfg['fine_records'], cfg['top_k']) != (
            'deepseek', 'B', 8, 13_000_000_000, 428, 384, 64, 6):
        raise ValueError('Invalid fixed eight-group B configuration')
    return cfg


def settings():
    from . import paper1600_sealed_bank as bank, wildchat_ready_cpu as scored

    cfg = _config()
    for name in ('source_sha256', 'queue_sources', 'author_sha256'):
        root = Path(cfg['author_path']) if name == 'author_sha256' else PACKAGE
        for file, expected in cfg[name].items():
            _check(root / file, LIVE.get(file, expected))
    predictor = cfg['predictor']
    cpu_build = scored.DEFAULT_BUILD / 'build.json'
    _check(cpu_build, '87b1f7615e85fb52146cfc9ea7cfd3b614e596e73c13c5439bb2641243421356')
    cpu = read_json(cpu_build)
    dependencies = {
        predictor['extension']['path']: predictor['extension']['sha256'],
        predictor['calibration_path']: predictor['calibration_sha256'],
        cpu['extension']: cpu['extension_sha256'],
        str(Path(cfg['model_directory']) / 'model.safetensors.index.json'): cfg['model_index_sha256'],
    }
    for path in (cfg['cache_extension'], BUILD_INPUTS, bank.SAMPLED / 'selection/selection.json'):
        dependencies[str(path)] = cfg['reference_files'][str(path)]
    for path, expected in dependencies.items():
        _check(path, expected)
    sources = ('wc_retrace_deep', 'wc_data', 'wc_timing', 'token_endpoint_timing', 'paper1600_sealed_bank',
               'retrace_unified_recovery', 'retrace_prefill_inference_repair', 'retrace_prefill_runtime',
               'retrace_unified_history', 'retrace_unified_prefetch', 'deepseek_wildchat_ablation_runtime')
    metadata = {k: cfg[k] for k in ('family', 'model_revision', 'author_commit', 'author_path', 'groups',
        'caps', 'top_k', 'prefill_arm', 'rolling_demand', 'probability_eviction', 'rank6_score',
        'predictor', 'timing_nodes', 'timing_probes', 'coarse_records', 'fine_records', 'layer_slots',
        'expert_slots', 'expert_slot_bytes', 'gpu_sample_bytes', 'allocator_bytes', 'max_new_tokens')}
    return dict(metadata, reference=str(REFERENCE), reference_sha256=CONFIG_SHA, dependencies=dependencies,
                source_sha256={s: sha_file(PACKAGE / (s + '.py')) for s in sources},
                live_source_revisions=LIVE, dataset_manifest_sha256=wc_data.MANIFEST,
                dtype='bfloat16', batch_size=1, split='d1', requests=80, warmup_requests=2,
                warmup_dataset='calibration', warmup_max_new_tokens=9, expert_bytes=cfg['expert_slot_bytes']//428,
                timing='ready_cpu_input_ids_to_cpu_tokens', history='reset_after_warmup_then_carry')


def _d1_bank(rows, warmup, guard):
    """Load only the sealed build side and verify independence against today's D1.

    Old validation payloads and smoke audit tensors have been retired. Their
    hashes still bind the original selection and setup receipts. No archived
    validation traces are reconstructed or used as evaluation data.
    """
    from paper80_v2.resident import _derive
    from . import coarse1000_layer1_worker as old, paper1600_sealed_bank as bank
    from .coarse1000_layer1_eval import validate_disjoint

    guard()
    if rows != wc_data.load('d1') or warmup != wc_data.load('calibration')[:2]:
        raise ValueError('Changed D1 split or warmup')
    _check(BUILD_INPUTS, _config()['reference_files'][str(BUILD_INPUTS)])
    with BUILD_INPUTS.open() as source:
        build_keys = list(zip(*(wc_data.keys(json.loads(line)) for line in source)))
    for build, active in zip(build_keys, zip(*map(wc_data.keys, rows + warmup)), strict=True):
        if len(build) != 1000 or len(set(active)) != len(active) or set(build).intersection(active):
            raise ValueError('ReTrace offline, D1 or warmup samples overlap')
    build = read_json(old.BUILD)
    validation = dict(kind='validation', passed=True, model_revision=bank.REVISION, request_count=len(rows),
                      traces=[dict(id=r['id'], document_group=r['document_group']) for r in rows])
    split = validate_disjoint(build, validation)

    def inventory(sources, live_root, snapshot_root, *, guard):
        original = {k: v for k, v in sources.items() if k not in LIVE}
        n = bank.verify_inventory(original, live_root, snapshot_root, guard=guard)
        for name in sources.keys() & LIVE.keys():
            _check(bank._file(Path(snapshot_root)/name), sources[name])
            _check(bank._file(Path(live_root)/name), LIVE[name])
            n += 1
        return n

    def smoke_setup():
        path = bank._file(bank.LEGACY / 'phases/smoke/complete.json')
        receipt = read_json(bank._file(bank.LEGACY_EX / 'receipts/smoke.json'))
        marker = read_json(path)
        if (receipt['marker_sha256'] != sha_file(path) or marker['stage'] != 'smoke'
                or any(r['identity'] != bank.LEGACY_ID or r['passed'] is not True for r in (receipt, marker))):
            raise ValueError('Original smoke marker binding changed')
        return path

    # Retain upstream provenance and sidecar checks. The retired validation
    # digest is read only for checking the historic selection's parent binding.
    identities = _derive(bank.sealed_identities, (
        ("for name,want in legacy['input_manifest_sha256'].items():",
         "for name,want in legacy['input_manifest_sha256'].items():\n        if name == str(old.VALIDATION): continue"),
        ("for stage in ('contracts','smoke'):", "for stage in ('contracts',):"),
        ("smoke,_=study.verify_marker('smoke',LEGACY_ID)", "smoke=smoke_setup()"),
        ("valid_sha=sha_file(_file(old.VALIDATION))", "valid_sha=legacy['input_manifest_sha256'][str(old.VALIDATION)]"),
    ), verify_inventory=inventory, smoke_setup=smoke_setup)
    with patch.object(old, 'manifests', lambda: (build, validation)):
        chain = identities(guard=guard)
    return chain, dict(split, offline_inputs=1000, independent_warmup=len(warmup), shared_keys=0,
                       build_sha256=sha_file(old.BUILD), selection_sha256=chain['selection_sha256'],
                       values_identity=chain['values_config']['identity'], legacy_validation_used=False)


def _timed_measure(original):
    from .token_endpoint_timing import clock_scope
    from .wc_timing import timing

    def measure(engine, row, maximum):
        before = engine.cache.stats
        with clock_scope() as clock:
            item = original(engine, row, maximum)
            done = perf_counter_ns()
        clock.metrics(item['generated_ids'], done)
        after = engine.cache.stats
        item['endpoints'] = timing(clock.start, clock.first[0], clock.last[0], done, len(item['generated_ids']))
        item['cache'] = dict(hits=after.hits - before.hits, misses=after.misses - before.misses)
        if (item['id'] != row['id'] or item['input_ids_sha256'] != row['input_ids_sha256']
                or min(item['cache'].values()) < 0):
            raise ValueError('Unexpected request or cache counters')
        return item

    return measure


def _smoke(run, engine, measure):
    checked = []
    for row in run.warmup:
        run.guard()
        item = measure(engine, row, 9)
        stats = engine.summarize(item['decode_steps'])
        checked.append(dict(id=row['id'], output_sha256=digest(item['generated_ids']),
                            native_sha256=digest(stats['native_ids']), forecast_sha256=digest(stats['ranked_ids'])))
    atomic_json(run.attempt / 'smoke.json', checked)
    scheduler = engine.predictor
    scheduler.drain()
    engine.cache.synchronize()
    engine.cache.clear()
    scheduler.model = type(scheduler.model)(run.cfg['rank6_score'], {})
    scheduler.events.clear()
    scheduler.forecast_scores.clear()

    def start_empty():
        import torch
        # The inherited runner creates a fresh residual state after smoke.
        run.guard()
        with torch.inference_mode():
            engine.cache.storage.zero_()
        engine.cache.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        state, model = engine.residual_predictor.state, scheduler.model
        zero = dict(fine_size=state.size, active=int(state._active.sum()), history_sequence=state.sequence,
                    history_uses=sum(state.counters.values()),
                    resident=sum(engine.cache.contains(k) for k in engine.cache._indices),
                    pending=len(scheduler._pending), queue=len(scheduler._queue), samples=len(model.native_ready),
                    layer_obs=sum(model.layer_count.values()), expert_obs=sum(model.expert_count.values()))
        if any(zero.values()) or (state.n, state.capacity, len(engine.cache._indices)) != (384, 64, 1664):
            raise ValueError('ReTrace B warmup state leaked: ' + str(zero))
        atomic_json(run.attempt / 'reset.json', dict(cleared=zero, storage_zeroed=True,
                    expert_slots=engine.cache.capacity, offline=state.n, online=state.capacity))
        yield from run.rows

    run.pending = start_empty()


def _quality(stats, steps):
    # These are uncapped rank-6 forecasts, not numbers of submitted copies.
    if len(stats['native_ids']) != steps or len(stats['ranked_ids']) != steps * 26:
        raise ValueError('Missing actual routes or forecasts')
    result = {}
    for cold, key in ((False, 'main'), (True, 'step0')):
        layers = [row for row in stats['layers'] if row['first'] == cold]
        n = sum(row['events'] for row in layers)
        hits, exact, missing = (sum(row[k] for row in layers) for k in ('hits', 'exact', 'missing'))
        if n != 26 * (int(steps > 0) if cold else max(0, steps-1)):
            raise ValueError('Incorrect number of prediction events')
        recall = 100 * hits / (6 * n) if n else None
        match = 100 * exact / n if n else None
        for field, value in (('recall', recall), ('exact', match)):
            reference = stats[('cold_' if cold else '') + field]
            if reference != value and (reference is None or value is None or not isclose(reference, value)):
                raise ValueError('Forecast counts differ from reference rates')
        result[key] = dict(positions=n, denominator=6*n, hits=hits, exact=exact, missing=missing,
                           recall_at6_pct=recall, exact_pct=match)
    return dict(result, native_sha256=digest(stats['native_ids']), forecast_sha256=digest(stats['ranked_ids']),
                prompt_routes_sha256=stats['prompt_routes_sha256'], on_time_forecasts=stats['on_time_forecasts'])


def run(context):
    from . import finemoe_residual_copies as cache, paper1600_sealed_bank as bank
    from . import retrace_prefill_runtime as runtime, retrace_prefill_inference_repair as repaired
    from . import token_endpoint_timing as endpoints
    from .deepseek_grouped_13g import rebind
    from .wc_retrace_d1 import budget

    context.guard()
    cfg, metadata = _config(), settings()
    if (context.family, Path(context.model_path).resolve(), context.budget_bytes, context.max_new_tokens) != (
            cfg['family'], Path(cfg['model_directory']).resolve(), cfg['gpu_sample_bytes'], cfg['max_new_tokens']):
        raise ValueError('Changed model, budget or generation limit')
    rows, warmup = context.rows, wc_data.load('calibration')[:2]
    chain, metadata['bank'] = _d1_bank(rows, warmup, context.guard)
    evaluation = wc_data.INPUTS / 'd1.jsonl'
    cfg.update(requests=len(rows), request_ids=[r['id'] for r in rows], input_path=str(evaluation),
               input_sha256=sha_file(evaluation), order_sha256=digest([r['id'] for r in rows]))
    records = []

    def save(item, stats):
        context.guard()
        row = rows[len(records)]
        if item['id'] != row['id'] or item['input_ids_sha256'] != row['input_ids_sha256']:
            raise ValueError('ReTrace request order or input mismatch')
        scores = _quality(stats, item['decode_steps'])
        copies = {k: stats[k] for k in ('prefill_demand_copies', 'prefill_prefetch_copies',
                  'decode_demand_copies', 'decode_prefetch_copies', 'decode_copy_bytes')}
        copies['prefill_copy_bytes'] = copies['prefill_demand_copies'] * metadata['expert_bytes']
        if (copies['prefill_prefetch_copies'] != 0 or copies['decode_copy_bytes'] !=
                (copies['decode_demand_copies'] + copies['decode_prefetch_copies']) * metadata['expert_bytes']):
            raise ValueError('Inconsistent B transport counters')
        item['cache'].update({k: stats[k] for k in ('coarse_matches', 'fine_matches', 'history_misses',
                                                     'probability_evictions')})
        scores.update(cache=item['cache'], copies=copies)
        context.emit(row, dict(generated_ids=item['generated_ids'], model_input_sha256=digest(row['input_ids']),
                               decode_steps=item['decode_steps'], stop_reason=item['stop_reason'],
                               retrace=scores, **item['endpoints']))
        records.append(scores)

    job = SimpleNamespace(method='B', job={'smoke_only': False}, cfg=cfg, rows=rows, warmup=warmup, guard=context.guard,
                          progress=lambda _: context.guard(), attempt=Path(context.output), save=save)
    with ExitStack() as lifetime:
        lifetime.enter_context(patch.object(sys, 'path', [cfg['author_path'], *sys.path]))
        lifetime.enter_context(patch.object(runtime, 'rolling_prompt', repaired.rolling_prompt))
        lifetime.enter_context(patch.object(bank, 'sealed_identities', lambda *, guard: chain))
        lifetime.enter_context(patch.object(endpoints, 'timed_measure', _timed_measure))
        runner = repaired.previous.deep_adapter(lifetime)
        installed = cache.install

        def install(path):
            extension = installed(path)
            runtime.install_engine(lifetime, extension, 'B')
            return extension

        lifetime.enter_context(patch.object(cache, 'install', install))
        rebind(runner, expert_forward=runtime.expert_forward, smoke=_smoke)(job, lifetime, budget)
    context.guard()
    if len(records) != len(rows):
        raise ValueError('Incomplete ReTrace B results')
    for key in ('main', 'step0'):
        valid = [r[key] for r in records if r[key]['positions']]
        metadata[key] = {k: sum(r[k] for r in valid) for k in ('positions', 'denominator', 'hits', 'exact', 'missing')}
        metadata[key].update(requests=len(valid), **{
            k: fmean(r[k] for r in valid) if valid else None for k in ('recall_at6_pct', 'exact_pct')})
    for key in ('copies', 'cache'):
        metadata[key] = {k: sum(r[key][k] for r in records) for k in records[0][key]}
    return metadata
