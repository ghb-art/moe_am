"""Run the accepted residual predictor and two published cores at 13 GB."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
from functools import partial
import json
from pathlib import Path
import shlex
import shutil
import sys
from time import monotonic
from types import FunctionType
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import grouped_budget_compare as comparison
from . import residual_tail_rank6 as accepted
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, check_lease, digest, now, read_json, sha_file


ROOT = accepted.ROOT.with_name('deepseek_grouped_13g_baselines_v1')
EXECUTION = accepted.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_grouped_13g'
UNIT = 'moe-deepseek-grouped-13g-20261128-v3'
SOURCES = (Path(__file__), Path(comparison.__file__))
SLOT_COUNT = 256
GPU_LIMIT = 13_000_000_000
ALLOCATOR_LIMIT = 11_000_000_000
PAYLOAD = 4_429_185_024
TARGETS = tuple(range(2, 27))
METHODS = comparison.METHODS
ORDERS = comparison.ORDERS
budget = _derive(accepted.previous.existing.balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(accepted.previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    reference = accepted.ROOT
    old = read_json(reference/'config.json')
    owner = read_json(reference/'owners/residual_tail_rank6.json')
    sealed, measured = (read_json(reference/f'{name}.json') for name in ('complete', 'measurement'))
    if (not sealed['passed'] or not measured['passed'] or not usable(Path(owner['attempt']), True)
            or owner['sha256'] != sha_file(reference/'measurement.json')
            or owner['sha256'] != sealed['measurement_sha256'] or measured['binding'] != digest(old)
            or old['groups'] != list(map(list, accepted.GROUPS)) or old['caps']['tail5'] != accepted.CAPS['tail5']):
        raise ValueError('The accepted eight-group implementation or results changed')
    checked_outputs(reference, measured['files'])
    checked_outputs(reference, sealed['files'])
    dependencies = ('paper1600_model.py', 'paper1600_cache.py', 'layer_lru_13g_cache.py',
                    'gamma_13g_experiment_v2.py', 'paper_baselines_live.py', 'paper_baselines_dali.py',
                    'paper1600_fate.py', 'residual_tail_rank6.py')
    paths = (*SOURCES, *(Path(__file__).with_name(name) for name in dependencies))
    return dict(model='DeepSeek-V2-Lite 13 GB', model_revision=old['model_revision'], top_k=6,
                gpu_sample_bytes=GPU_LIMIT, allocator_bytes=ALLOCATOR_LIMIT, expert_slots=SLOT_COUNT,
                expert_payload_bytes=PAYLOAD, methods=list(METHODS), orders=[list(order) for order in ORDERS],
                ids=old['heldout_ids'][:16], full_ids=old['full_ids'], smoke_ids=old['fit_ids'][:2],
                groups=old['groups'], prefetch_caps=accepted.CAPS['tail5'], predictor=old['predictor'],
                native_sha256=old['native_reference_sha256'], reference_measurement_sha256=owner['sha256'],
                sources={**old['sources'], **{p.name: sha_file(p) for p in paths}},
                report_notes=['WildChat 每类两题，保持原验证流前 16 题顺序。每组开头清空逻辑缓存，组内跨请求保留。',
                              '全 26 个 MoE 层使用分层 LRU，未锁定首个 MoE 层。主方法继续使用 384 条粗库与 LRU64。',
                              '三种预测方法只预取物理层 2–26，沿用同一组尾限额和最多两笔在途复制。'])


def rebind(fn, **bindings):
    clone = FunctionType(fn.__code__, dict(fn.__globals__, **bindings), fn.__name__,
                         fn.__defaults__, fn.__closure__)
    clone.__kwdefaults__ = fn.__kwdefaults__
    return clone


def model_builder():
    from .paper1600_model import build

    return _derive(build, (('slot_count != 895', 'slot_count != 256'),
                           ('plan.cache_payload_bytes != 15_484_846_080',
                            'plan.cache_payload_bytes != 4_429_185_024'),
                           ('resident_layers=[1], expert_slots=895', 'resident_layers=[], expert_slots=256'),
                           ('expert_payload_bytes=15_484_846_080', 'expert_payload_bytes=4_429_185_024')))


@contextmanager
def layout_scope():
    from . import cpu_fast_runtime, cpu_pooled_fences, gamma_13g_experiment_v2 as gamma
    from . import layer_lru_13g_cache as layer, local_prefetch_13g_runtime_v2 as runtime
    from . import paper1600_cache as warm, prefetch_fused_grid_cache as fixed
    from . import residual_group_sweep_ours_runtime as original

    counts = dict(layer.LAYER_SLOT_COUNTS)
    partitions = {k: range(sum(counts[j] for j in range(1, k)), sum(counts[j] for j in range(1, k+1)))
                  for k in counts}
    restore = rebind(original.restore, LAYER_INDICES=partitions)
    slots_type = type('Warm13Slots', (original.WarmOrdinarySlots,), {
        'begin_request': rebind(original.WarmOrdinarySlots.begin_request, restore=restore)})

    def verify_layout(cache, depth):
        if depth != 0 or {k: len(group) for k, group in cache._layer_slots.items()} != counts:
            raise ValueError('Expected 256 ordinary DeepSeek layer slots')

    def slots(depth):
        if depth != 0:
            raise ValueError('13 GB layout has no locked resident prefix')
        return SLOT_COUNT

    prefixed = warm.prepare()
    initialize = rebind(fixed._initialize, slots=slots, PersistentExpertSlots=slots_type,
                        validate_plan=lambda plan, depth: not depth and gamma.validate_plan(plan))
    request = contextmanager(rebind(prefixed['request'].__wrapped__, slots=slots,
                                    _warm_validate_request=verify_layout))
    with (patch.object(cpu_fast_runtime, 'checked_context', partial(fixed._checked_context, SLOT_COUNT)),
          patch.object(cpu_pooled_fences, 'MAX_SLOTS', SLOT_COUNT),
          patch.multiple(runtime, initialize_persistent_slots=partial(initialize, 0, layer.allocate_expert_cache),
                         install_persistent_lru=partial(request, 0))):
        yield


def measure_baseline(ctx, components, record, metadata, method, prepared, *, maximum):
    from paper80_v2 import batch
    from paper80_single_inflight import policy as single
    from . import cpu_background_runtime, paper1600_prefill, paper_baselines_live
    from . import prefetch_cache_fast, prefetch_full_policy, prefetch_hotpath, prefetch_native_h2d
    from . import prefetch_serial_prefill, prefetch_transfer_finish, warm_block_native_ids, wildchat_ready_schedule
    from . import residual_group_sweep_ours_runtime as original, residual_prefetch_fill_policy
    from .cpu_shared_completion import installed as shared
    from .layer_ahead_13g import execution

    guard, layout, memory, cap, move, compute, h2d, _ = components

    def submit(arbiter, data, ids):
        width = accepted.CAPS['tail5'][data['target_layer'] - 2]
        order = tuple(data['schedule_ids'])
        original.submit(arbiter, dict(data, prefetch_ids=order[:width]), order)

    observed = []
    with ExitStack() as scopes:
        native = scopes.enter_context(warm_block_native_ids.dispatch(reuse=True))
        scopes.enter_context(execution('l1', ctx.torch))
        scopes.enter_context(shared())
        scopes.enter_context(paper1600_prefill.installed())
        scopes.enter_context(prefetch_native_h2d.installed(ctx, module=h2d))
        scopes.enter_context(prefetch_transfer_finish.installed(True))
        scopes.enter_context(prefetch_cache_fast.installed(True))
        scopes.enter_context(prefetch_hotpath.installed(True))
        scopes.enter_context(prefetch_serial_prefill.installed(True))
        scopes.enter_context(batch.installed())
        scopes.enter_context(single.installed(observed))
        scopes.enter_context(prefetch_full_policy.installed(k=6, pipeline=True, score_order=False))
        scopes.enter_context(wildchat_ready_schedule.installed(
            enabled=True, score_order=True, gate_budget=False, copy_cap=2))
        scopes.enter_context(residual_prefetch_fill_policy.installed())
        scopes.enter_context(patch.object(cpu_background_runtime.BackgroundArbiter, 'submit', submit))
        scopes.enter_context(native.install_capture())
        scopes.enter_context(compute.installed(audit=False))
        result = paper_baselines_live.run_request(ctx, layout, memory, cap, move, guard, record,
                                                  metadata, prepared=prepared, maximum=maximum)
        compute.validate(result['decode_steps'])
    if observed != [int(any(e['new_prefetch_copies_started'] for e in result['gate_events']))]:
        raise ValueError(f'{method} copy pipeline did not reconcile')
    return result


def summarize(row, result, method, predictor=None):
    from collections import Counter
    from statistics import fmean

    steps = result['decode_steps']
    copies = [item for item in result['transfers'] if item['phase'] == 'decode']
    kinds = Counter(copy['kind'] for copy in copies)
    item = dict(id=row['id'], category=row['category'], decode_steps=steps,
                generated_ids=result['generated_token_ids'], native_sha256=result['native_expert_sha256'],
                stop_reason=result['stop_reason'], request_ms=result['request_ms'], prefill_ms=result['prefill_ms'],
                decode_ms_per_token=result['decode_ms']/steps, tail_ms=result['tail_drain_ms'],
                decode_demand_copies=kinds['demand'], decode_prefetch_copies=kinds['prefetch'],
                gpu_peak_reserved_bytes=result['gpu_peak_reserved_bytes'])
    if method == 'demand':
        if result['gate_events'] or kinds['prefetch']:
            raise ValueError('Demand LRU launched prefetch')
        return item
    accepted.check_offers(result['gate_events'], accepted.CAPS['tail5'])
    native = result.get('native_actual_ids', result.get('native_expert_ids'))
    native = [dict(zip(range(1, 27), layers, strict=True)) for layers in native]
    if method == 'ours':
        ledger = accepted.previous.summarize(row, result, predictor.plan)
        item['forecast_sha256'] = ledger['forecast_sha256']
        item['history_sha256'] = result['_early_history']['fine_sha256']
        item['match_sha256'] = ledger.get('match_sha256')
        events = {(e['step'], e['target']): e['ranked_prediction_ids'] for e in result['gate_events']}
        item['cpu_ready_ms'] = None  # This path's optional layer-2 measurement has a different start boundary.
        item['layer2_release_to_id_ms'] = fmean((e['id_ready_cpu_ns'] - e['release_cpu_ns']) / 1e6
                                               for e in result['_early_history']['layer2'])
    else:
        forecasts = result['prediction_events']
        events = {(e['step'], e['layer']): e['ids'] for e in forecasts}
        item['cpu_ready_ms'] = fmean((e['cpu_result_ready_ns'] - e['enqueued_ns']) / 1e6 for e in forecasts)
        item['forecast_sha256'] = digest(list(events.values()))
    item.update(comparison.forecast_quality(events, native, TARGETS, 6))
    return item


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch

    from . import cache_transfer_probe, paper1600_system_worker, paper_baselines_live
    from . import prefetch_native_h2d, residual_group_sweep_ours_runtime as original, residual_mixed_groups as mixed
    from .cache_ablation_gpu import _apply_precision
    from .cache_followup_live import original_inputs
    from .collector import json_native_info
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .paper1600_cleanup import close_resources
    from .paper1600_fate import ScoredFateGate
    from .paper1600_run_control import MODEL_PATH
    from .residual_prefetch_balance_runtime import measure_demand
    from .shared_during_copy import SharedDuringCopies, cache_binding
    from .wildchat_oneahead_metadata import canonicalize_setup_keys

    cfg, job = read_json(ROOT/'config.json'), read_json(path)
    if job['binding'] != digest(cfg) or torch.__version__ != '2.11.0+cu130':
        raise ValueError('DeepSeek worker configuration or image changed')
    checked_outputs(Path(__file__).parent, cfg['sources'])
    lease = job['lease_path']
    guard = partial(check_lease, lease)
    torch.set_num_threads(1)
    _apply_precision(torch)
    started = monotonic()
    model_job, (rows, metadata, refroot, _) = original_inputs('local', 'grouped13g_'+job['attempt_nonce'][:12], lease)
    if [row['id'] for row in rows] != cfg['full_ids'] or sha_file(refroot/'complete.json') != cfg['native_sha256']:
        raise ValueError('Request text or native route reference changed')
    all_rows = {row['id']: row for row in rows}
    records = {rid: paper1600_system_worker._reference_for(all_rows[rid], metadata[rid], refroot, 'demand', torch)[0]
               for rid in dict.fromkeys(cfg['smoke_ids'] + cfg['ids'])}
    files, counts = {}, {}

    def save(target, value):
        budget(128 << 10)
        atomic_json(target, value)
        files[str(target.relative_to(ROOT))] = sha_file(target)

    build = model_builder()
    loader = mixed.make_loader({'fixed': accepted.BankLayout([8]*len(TARGETS))})
    with (layout_scope(), cache_binding(),
          loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',), check_rank=True) as banks):
        sampler = SampledMemoryGuard(cache_transfer_probe.nvml_snapshot, cache_transfer_probe.enforce_device_limit,
                                     lease, interval=.5, stale_after=3., fault_path=ROOT/'memory_fault.json').start()
        ctx = None
        try:
            with execution('l1', torch):
                ctx, layout, memory, cap, move, _, _, setup = build(
                    model_job, sampler, arm='demand', records=records, metadata={rid: metadata[rid] for rid in records})
            if (cap.total_process_target_bytes != GPU_LIMIT or cap.allocator_limit_bytes != ALLOCATOR_LIMIT
                    or ctx.resident_initialization['experts'] or ctx.expert_slot_engine.slot_count != SLOT_COUNT):
                raise ValueError('DeepSeek experiment used the wrong memory layout')
            ctx.fate_gate = ScoredFateGate({l: ctx.modules[l][2].gate.weight.detach().to('cpu', torch.float32)
                                           for l in range(1, 27)})
            compute = SharedDuringCopies(torch, ctx.model, ctx.modules, ctx.model_stream)
            components = sampler, layout, memory, cap, move, compute, prefetch_native_h2d.load(), original.request_runner()
            buffers, capture = accepted.previous.existing.mixed_capture(accepted.previous.BASE)
            pool = buffers(torch, False)
            ctx.prediction_stream = pool.stream
            save(ROOT/'attempts'/job['attempt_nonce']/'setup.json', json_native_info(canonicalize_setup_keys(setup)))

            def stream(phase, method, ids, smoke=False):
                folder = ROOT/phase/method
                marker = folder/'complete.json'
                binding = digest((job['binding'], phase, method, ids))
                paths = [folder/f'{i:03d}.json' for i in range(len(ids))]
                if marker.is_file():
                    saved = read_json(marker)
                    if saved['binding'] != binding or saved['requests'] != len(ids):
                        raise ValueError('Stored DeepSeek stream differs')
                    checked_outputs(ROOT, saved['files'])
                    files.update(saved['files'])
                    files[str(marker.relative_to(ROOT))] = sha_file(marker)
                    return [read_json(p) for p in paths]
                ctx.expert_slot_engine.reset_stream()
                predictor = prepared = None
                if method == 'ours':
                    predictor = original.fresh(banks['fixed'])
                    predictor.plan = accepted.RequestLayout(cfg['prefetch_caps'])
                elif method != 'demand':
                    prepared = paper_baselines_live.prepare(ctx, method)
                    if prepared.targets != TARGETS:
                        raise ValueError('The baseline target layers differ from the common grid')
                output = []
                maximum = 9 if smoke else 65
                for i, (rid, output_path) in enumerate(zip(ids, paths, strict=True)):
                    guard()
                    atomic_json(ROOT/'progress.json', dict(phase=phase, method=method, completed=i,
                                                          total=len(ids), updated=now()))
                    if method == 'demand':
                        result = measure_demand(ctx, components, records[rid], metadata[rid], maximum=maximum)
                    elif method == 'ours':
                        result = accepted.measure(ctx, components, records[rid], metadata[rid], maximum=maximum,
                                                  buffers=(pool, capture), predictor=predictor, smoke=smoke, diagnose=False)
                    else:
                        result = measure_baseline(ctx, components, records[rid], metadata[rid], method, prepared,
                                                  maximum=maximum)
                    item = summarize(all_rows[rid], result, method, predictor)
                    if method == 'ours':
                        parent = accepted.ROOT/('smoke' if smoke else 'timing80')/'tail5'/f'{i:03d}.json'
                        old = read_json(parent)
                        comparison.verify_native(item, old)
                        if (item['forecast_sha256'] != old['forecast_sha256']
                                or item['history_sha256'] != old['history']['fine_sha256']
                                or smoke and item['match_sha256'] != old['match_sha256']):
                            raise ValueError(f'Accepted forecasts changed under 13 GB for {rid}')
                    save(output_path, item)
                    output.append(item)
                    print(f'{phase} {method} {i+1}/{len(ids)}', flush=True)
                saved = {str(p.relative_to(ROOT)): files[str(p.relative_to(ROOT))] for p in paths}
                save(marker, dict(binding=binding, requests=len(ids), files=saved))
                return output

            def compare(phase, orders, ids, smoke=False):
                streams = {method: stream(phase, method, ids, smoke) for method in orders}
                for method in orders:
                    for item, expected in zip(streams[method], streams['demand'], strict=True):
                        comparison.verify_native(item, expected)
                counts[phase] = len(orders) * len(ids)

            compare('smoke', METHODS, cfg['smoke_ids'], True)
            for i, order in enumerate(ORDERS):
                compare(f'timing/{i}', order, cfg['ids'])
            peak = sampler.max_device_used_bytes
        finally:
            close_resources(ctx, sampler, sys.exception(), close_slots=close_persistent_slots)
    guard()
    identity = {key: job[key] for key in ('stage', 'arm', 'policy', 'round', 'binding')}
    atomic_json(ROOT/'measurement.json', dict(**identity, passed=True, files=files, counts=counts,
                requests=sum(counts.values())-counts['smoke'], peak_sample_bytes=peak, seconds=monotonic()-started))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
        stage=job['hint_stage'], resources_closed=True, completed=sum(counts.values()), at=now()))


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == accepted.ENTRY else arg
            for arg in accepted.launch()]


def control():
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = ROOT/'complete.json'
        if done.is_file():
            checked_outputs(ROOT, read_json(done)['files'])
            return
        config = configuration()
        path = ROOT/'config.json'
        if path.is_file() and read_json(path) != config:
            raise ValueError('The frozen DeepSeek configuration changed')
        budget(8 << 20)
        atomic_json(path, config)
        snapshot = EXECUTION/'source'
        snapshot.mkdir(exist_ok=True)
        for source in SOURCES:
            shutil.copyfile(source, snapshot/source.name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n', encoding='utf-8')
        try:
            publish('waiting_for_idle_gpu')
            job = dict(stage='timing', arm='deepseek13g', policy='lru', round=0, binding=digest(config))
            run_stage('deepseek13g', ROOT/'measurement.json', None, gpu=True, job=job)
            files = comparison.report(ROOT, config)
            atomic_json(done, dict(passed=True, files=files, measurement_sha256=sha_file(ROOT/'measurement.json')))
            checked_outputs(ROOT, files)
            publish('complete', report=str(ROOT/'report/summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        print(json.dumps(configuration(), ensure_ascii=False, indent=2))
    elif args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
