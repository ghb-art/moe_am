"""Fused-CPU-residual lookahead/copy-budget grid with explicit cache layouts.

Each layout owns one model/arena in a separate worker. All forecast arms use
the existing native CPU residual accept() and the retained matching/route
definitions. Importing this module performs no build, model or CUDA work.
"""
from contextlib import ExitStack, nullcontext
from pathlib import Path
import gzip
import json
import random
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .prefetch_residual_gpu import (ResidualCallAudit, prepare_selected_requests,
                                    cpu_memory_after_request)
from .prefetch_multihop_gpu import native_payload_evidence
from .oneahead_top3_policy import ranked_history
from .prefetch_budget_policy import installed as policy
from .prefetch_serial_prefill import installed as serial_prefill
from .prefetch_light_producer import installed as light_producer
from .prefetch_native_h2d import installed as native_h2d, load as native_h2d_load
from .prefetch_transfer_finish import installed as transfer_finish
from .prefetch_residual_native import (installed as native_residual,
                                      load as residual_load, DEFAULT_BUILD)
from .prefetch_lean_observer import dedicated_input
from .prefetch_direct_inputs import installed as direct_inputs
from .prefetch_twohop_inputs import installed as source0_inputs
from .prefetch_multihop_live import installed as multihop
from .prefetch_hotpath import installed as hotpath
from .prefetch_runtime_capture import installed as native_export, decode_visits
from .prefetch_actor_cleanup import installed as actor_cleanup
from .prefetch_cache_fast import installed as cache_fast
from .prefetch_fused_live import run as fused_run

FRESH_IDS = ('gsm8k:test:425', 'gsm8k:test:1199', 'gsm8k:test:1094',
             'gsm8k:test:936', 'gsm8k:test:46')


def methods_for(depth):
    if type(depth) is not int or depth not in (1, 2, 3):
        raise ValueError('Expected one of the three explicit resident/lookahead depths')
    return (dict(name='demand', lead=0, k=0, candidate=False),) + tuple(
        dict(name=f'd{depth}k{k}', lead=depth, k=k, candidate=False) for k in (6, 4, 3))


def execution_plan(phase, plan=None):
    """Default nine cells, plus an explicit separately frozen candidate plan."""
    if plan is None:
        if phase not in ('layout1', 'layout2', 'layout3'):
            raise ValueError('The grid phase must be layout1/layout2/layout3')
        depth = int(phase[-1])
        return dict(depth=depth, methods=methods_for(depth), rounds=4,
                    smokes=True, warmups=True, profile=False, diagnose=True)
    result = dict(plan)
    depth, methods, rounds = result['depth'], result['methods'], result['rounds']
    methods_for(depth)
    if (type(rounds) is not int or not 1 <= rounds <= 4 or not methods
            or len({m['name'] for m in methods}) != len(methods)
            or not all(type(result.get(k)) is bool for k in ('smokes', 'warmups', 'profile'))
            or type(result.get('diagnose', False)) is not bool):
        raise ValueError('Invalid separately frozen request plan')
    for method in methods:
        if (not isinstance(method['name'], str) or not method['name']
                or type(method['candidate']) is not bool
                or (method['lead'], method['k']) not in ((0, 0), (depth, 3), (depth, 4), (depth, 6))
                or (method['lead'] == 0 and method['candidate'])):
            raise ValueError('Candidate plan changed the frozen prediction task')
    result['methods'] = tuple(dict(row) for row in methods)
    result.setdefault('diagnose', False)
    return result


def method_order(methods, repeat, request_index):
    order = list(methods)
    random.Random(17).shuffle(order)
    shift = (repeat + request_index) % len(order)
    return tuple(order[shift:] + order[:shift])


def request_plan(plan, items):
    if len(items) != 5 or tuple(item['id'] for item in items) != FRESH_IDS:
        raise ValueError('The same final five timing inputs must be reused')
    rows = []
    if plan['smokes']:
        rows.extend(dict(kind='smoke', item=item, method=method, maximum=9, audit=True, repeat=0)
                    for item in items[:2] for method in plan['methods'])
    if plan['warmups']:
        rows.extend(dict(kind='warmup', item=items[0], method=method, maximum=9, audit=True, repeat=0)
                    for method in plan['methods'])
    if plan['profile']:
        for repeat in range(plan['rounds']):
            rows.extend(dict(kind='profile', item=items[0], method=method,
                maximum=9, audit=False, repeat=repeat)
                for method in method_order(plan['methods'], repeat, 0))
    else:
        for repeat in range(plan['rounds']):
            for index, item in enumerate(items):
                rows.extend(dict(kind='timing', item=item, method=method,
                    maximum=65, audit=False, repeat=repeat)
                    for method in method_order(plan['methods'], repeat, index))
    if plan.get('diagnose', False):
        rows.extend(dict(kind='diagnose', item=items[0], method=method,
            maximum=65, audit=False, repeat=0) for method in plan['methods'] if method['lead'])
    return rows


def result_path(root, phase, row):
    name = f'{row["repeat"]}_{row["item"]["id"].split(":")[-1]}_{row["method"]["name"]}.json.gz'
    if row['kind'] == 'diagnose':
        name = f'{row["item"]["id"].split(":")[-1]}_{row["method"]["name"]}.json.gz'
    folder = 'requests' if row['kind'] == 'timing' else row['kind']
    return Path(root) / phase / folder / name


def validate_forecasts(result, method, reference):
    from .prefetch_multihop_gpu import validate_forecasts as retained
    lead, k = method['lead'], method['k']
    if (result.get('native_residual_enabled') is not bool(lead)
            or result.get('native_h2d_enabled') is not True
            or result.get('idempotent_transfer_finish') is not True
            or result.get('prediction_distance') != (lead or None)):
        raise ValueError('Actual residual/transport/lookahead binding differs')
    retained(result, 'demand' if not lead else f'd{lead}k{k}', reference)


def validate_saved(value, row, identity, depth, reference, slot_count):
    method = row['method']
    if (value.get('grid_identity') != identity or value.get('id') != row['item']['id']
            or value.get('method') != method['name'] or value.get('grid_kind') != row['kind']
            or value.get('round') != row['repeat'] or value.get('maximum_new_tokens') != row['maximum']
            or value.get('resident_depth') != depth or value.get('expert_slots') != slot_count
            or value.get('candidate_enabled') is not method['candidate']
            or type(value.get('decode_steps')) is not int
            or not 0 < value['decode_steps'] <= row['maximum'] - 1):
        raise ValueError('Foreign or incomplete fused-grid request')
    validate_forecasts(value, method, reference)
    expected = 25 * value['decode_steps'] if row['audit'] and method['lead'] else 0
    if (value.get('audit_checks') != expected
            or value.get('native_residual_audit_calls') != (expected if expected else None)):
        raise ValueError('Actual CPU residual/predicted-state audit coverage differs')
    if method['lead']:
        queue = value['queue']
        source = (queue.get('source_residual_checks') if method['lead'] >= 2
                  else queue.get('residual_audit_events'))
        if source != ((26 if method['lead'] >= 2 else 25) * value['decode_steps'] if row['audit'] else 0):
            raise ValueError('Real CPU source-state smoke audit is incomplete')
    if row['kind'] == 'diagnose':
        observed = value.get('prefetch_readiness')
        if (not isinstance(observed, dict) or observed.get('request_id') != value['id']
                or observed.get('steps') != value['decode_steps'] or not observed.get('coverage')):
            raise ValueError('Independent readiness observations are missing')
    elif value.get('prefetch_readiness') is not None:
        raise ValueError('Readiness probes leaked into ordinary request measurements')
    transfers = value['transfers']
    native = value.get('native_h2d', {})
    if (any(t['layer'] <= depth or t.get('completion_event_count') != 2 for t in transfers)
            or native.get('submissions') != len(transfers) or native.get('copier_handles') != 1):
        raise ValueError('Resident prefix/native H2D physical-copy coverage differs')
    return value


def run(phase, lease, *, plan=None, optimization_scopes=None, profile_scopes=None):
    """One model per cache layout; all methods share its native execution path.

    Optional optimization/profiler contexts are explicit candidate-only or
    profile-only hooks. The default nine-cell grid never enables either.
    Their source and plan must be frozen by the calling experiment entry.
    """
    from . import prefetch_fused_grid as experiment
    from .prefetch_fused_grid_cache import installed as resident_layout
    root, ex = experiment.ROOT, experiment.EX
    current_plan = execution_plan(phase, plan)
    depth = current_plan['depth']
    cfg = experiment.config()
    if sha_file(experiment.CONFIRMATION) != experiment.CONFIRMATION_SHA256:
        raise ValueError('Final five input manifest changed')
    fresh = read_json(experiment.CONFIRMATION)
    items = fresh['requests']
    if tuple(item['id'] for item in items) != FRESH_IDS or fresh['request_ids'] != list(FRESH_IDS):
        raise ValueError('This grid must use the same inputs as the final 6.243-second comparison')
    if any(m['candidate'] for m in current_plan['methods']) and optimization_scopes is None:
        raise ValueError('Candidate arm has no explicitly installed optimization')
    if current_plan['profile'] and profile_scopes is None:
        raise ValueError('A profile plan requires its independent profiler context')
    import torch
    from .cache_ablation_gpu import _apply_precision
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import enforce_device_limit
    from .rolling_shared_observation import gpu_snapshot
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .cpu_background_model import build
    from .cache_ablation_live import run_request, boundary_scope
    from .cpu_executor_system import native_counter_capture
    from .cpu_incremental_live_audit import installed as evaluator
    from .five_core_evaluation import load_request_record
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .local_prediction_current import prepare_context
    from .shared_during_copy import cache_binding, SharedDuringCopies

    _apply_precision(torch)
    native_module, residual_module = native_h2d_load(), residual_load()
    native_proof = native_payload_evidence()
    residual_build = read_json(DEFAULT_BUILD / 'build.json')
    destination = root / phase

    def sample():
        value = gpu_snapshot(lease)
        path = destination / 'device_samples.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as stream:
            stream.write(json.dumps(dict(at=now(), sample=value), separators=(',', ':')) + '\n')
        return value

    samples = DeviceSamples(sample, maximum=500000)
    guard = SampledMemoryGuard(samples, enforce_device_limit, lease,
        fault_path=destination / 'memory_fault.json').start()
    ctx = None
    try:
        with resident_layout(depth) as residency, cache_binding():
            try:
                started = time.perf_counter()
                with execution('l1', torch), shared():
                    ctx, layout, memory_plan, cap, move, records, _, setup = build(
                        dict(model_path=str(experiment.MODEL), mode='background', lease_path=lease), guard)
                prepared, input_binding = prepare_selected_requests(records, fresh)
                ctx.layout, ctx.records, ctx.prepared = layout, records, prepared
                prepare_context(ctx)
                ranked_history(ctx)
                expert_stream = ctx.expert_slot_engine._transport_factory.stream
                streams = dict(model_M=int(ctx.model_stream.cuda_stream),
                    prediction_P=int(ctx.prediction_stream.cuda_stream),
                    original_input_C=int(ctx.copy_stream.cuda_stream),
                    actual_expert_H2D=int(expert_stream.cuda_stream),
                    expert_is_original_input=expert_stream is ctx.copy_stream)
                setup.update(actual_memory_plan=vars(memory_plan), residency=dict(residency),
                    resident_initialization=ctx.resident_initialization,
                    setup_wall_seconds=time.perf_counter() - started,
                    resident_depth=depth, resident_layers=list(range(1, depth + 1)),
                    actual_slot_count=ctx.expert_slot_engine.slot_count,
                    stream_identities=streams, input_binding=input_binding,
                    confirmation_sha256=sha_file(experiment.CONFIRMATION), native_h2d_reused=native_proof,
                    cpu_residual_build_sha256=sha_file(DEFAULT_BUILD / 'build.json'),
                    cpu_residual_extension_sha256=residual_build['extension_sha256'],
                    execution_plan=current_plan,
                    scope='Same-layout native LRU and CPU-residual-fused lookahead/copy-budget comparison')
                atomic_json(destination / 'setup.json', setup)
                refs = {item['id']: experiment.prediction_reference(depth, item['id']) for item in items}
                engine = SharedDuringCopies(torch, ctx.model, ctx.modules, ctx.model_stream)

                def one(row):
                    check_lease(lease)
                    guard()
                    item, method, audit = row['item'], row['method'], row['audit']
                    lead, k = method['lead'], method['k']
                    descriptor, metadata = prepared[item['id']]
                    record = load_request_record(descriptor)
                    checker = ResidualCallAudit(residual_module) if audit and lead else None
                    profile = (profile_scopes(ctx, method) if row['kind'] == 'profile' else nullcontext(None))
                    with native_counter_capture(), execution('l1' if lead else 'demand', torch), shared(), ExitStack() as scopes:
                        profile_result = scopes.enter_context(profile)
                        h2d = scopes.enter_context(native_h2d(ctx, module=native_module))
                        scopes.enter_context(transfer_finish(True))
                        scopes.enter_context(cache_fast(True))
                        telemetry = scopes.enter_context(hotpath(True))
                        captured = scopes.enter_context(native_export())
                        scopes.enter_context(engine.installed(audit=audit))
                        observed = candidate = None
                        if not lead:
                            result = run_request(ctx, layout, memory_plan, cap, move, guard, record, metadata,
                                arm='lru_demand', maximum=row['maximum'], audit=audit)
                        else:
                            from .cpu_incremental_actor import RealResidual
                            original_accept = RealResidual.accept
                            ctx.multihop_audit_record = record if audit and lead >= 2 else None
                            try:
                                with ExitStack() as prediction:
                                    source0 = prediction.enter_context(source0_inputs(ctx)) if lead >= 2 else None
                                    prediction.enter_context(dedicated_input(ctx, True))
                                    prediction.enter_context(direct_inputs(ctx))
                                    pipeline = prediction.enter_context(policy(k))
                                    if lead == 1:
                                        prediction.enter_context(light_producer(ctx))
                                    candidate = (prediction.enter_context(optimization_scopes(ctx, lead))
                                                 if method['candidate'] else None)
                                    prefill = prediction.enter_context(serial_prefill(enabled=True))
                                    if lead >= 2:
                                        prediction.enter_context(multihop(ctx, lead))
                                    else:
                                        prediction.enter_context(evaluator(record, enabled=audit))
                                    prediction.enter_context(actor_cleanup())
                                    boundary = prediction.enter_context(boundary_scope(ctx, no_reuse=False))
                                    prediction.enter_context(native_residual(enabled=True,
                                        module=residual_module if checker is None else checker))
                                    active_accept = RealResidual.accept
                                    if active_accept is original_accept:
                                        raise ValueError('Native CPU residual fusion was not actually installed')
                                    if row['kind'] == 'diagnose':
                                        from .prefetch_fused_grid_probe import installed as readiness
                                        probe = prediction.enter_context(readiness(ctx, item['id'], k))
                                    else:
                                        probe = None
                                    result = fused_run(ctx, layout, memory_plan, cap, move, guard, record, metadata,
                                        mode='background', maximum=row['maximum'], reference=refs[item['id']], audit=audit)
                                    if (type(ctx.last_gpu_actor.residual).accept is not active_accept
                                            or ctx.last_gpu_actor.worker.is_alive()):
                                        raise ValueError('Native CPU residual actor binding/drain differs')
                                    if checker is not None and checker.calls != 25 * result['decode_steps']:
                                        raise ValueError('Native CPU residual helper did not cover every source')
                                    if probe is not None:
                                        observed = probe.finish_request(item['id'], result['decode_steps'])
                                    result.update(cache_boundaries=boundary.summary(result['decode_steps']),
                                        prefetch_pipeline=dict(pipeline), serial_prefill=dict(prefill),
                                        actual_input_D2H_stream=int(ctx.background_pool.stream.cuda_stream),
                                        light_producer_enabled=lead == 1,
                                        native_residual_binding_verified=True)
                                    if source0 is not None:
                                        result['source0_direct_inputs'] = dict(source0)
                            finally:
                                ctx.multihop_audit_record = None
                            if RealResidual.accept is not original_accept:
                                raise ValueError('Native residual implementation leaked across methods')
                        if 'ids' not in captured or result['demand_events']:
                            raise ValueError('Actual native export missing or formal demand diagnostics enabled')
                        result.update(native_expert_ids=captured['ids'], demand_events=decode_visits(captured['ids']),
                            demand_diagnostics_enabled=False, cache_fast_enabled=True, diagnostic_scope=telemetry,
                            shared_copy=engine.validate(result['decode_steps']), native_h2d_enabled=True,
                            idempotent_transfer_finish=True, native_h2d=dict(h2d), stream_identities=streams,
                            native_residual_enabled=bool(lead), native_residual_audit_calls=None if checker is None else checker.calls,
                            prediction_distance=lead or None, prefetch_score_order=bool(lead),
                            id=item['id'], method=method['name'], resident_layer1=True, resident_depth=depth,
                            resident_layers=list(range(1, depth + 1)),
                            expert_slots=ctx.expert_slot_engine.slot_count, grid_identity=cfg['identity'],
                            candidate_enabled=method['candidate'], grid_kind=row['kind'], round=row['repeat'],
                            maximum_new_tokens=row['maximum'],
                            performance_comparison=row['kind'] == 'timing',
                            prefetch_readiness=observed)
                    result['candidate_optimization'] = None if candidate is None else dict(candidate)
                    result['profiling'] = None if profile_result is None else dict(profile_result)
                    result['cpu_memory_after_request'] = cpu_memory_after_request()
                    validate_saved(result, row, cfg['identity'], depth,
                        refs[item['id']] if lead else {}, ctx.expert_slot_engine.slot_count)
                    return result

                schedule = request_plan(current_plan, items)
                outputs = []
                for row in schedule:
                    path = result_path(root, phase, row)
                    if path.exists():
                        with gzip.open(path, 'rt') as stream:
                            value = validate_saved(json.load(stream), row, cfg['identity'], depth,
                                refs[row['item']['id']] if row['method']['lead'] else {},
                                ctx.expert_slot_engine.slot_count)
                    else:
                        experiment.budget(1 << 20)
                        guard()
                        torch.cuda.reset_peak_memory_stats()
                        value = one(row)
                        experiment.save(path, value)
                        experiment.budget()
                    outputs.append(dict(path=str(path), sha256=sha_file(path), kind=row['kind'],
                        id=row['item']['id'], method=row['method']['name'], decode_steps=value['decode_steps']))
                    atomic_json(root / 'progress.json', dict(stage=phase, complete=len(outputs), total=len(schedule), at=now()))
                    print(json.dumps(dict(stage=phase, kind=row['kind'], method=row['method']['name'],
                        id=row['item']['id'], complete=len(outputs), total=len(schedule), passed=True)), flush=True)
                if experiment.config() != cfg:
                    raise ValueError('Fused-grid scientific source/configuration changed')
                return dict(passed=True, requests=len(schedule), formal_requests=sum(r['kind'] == 'timing' for r in schedule),
                    resident_depth=depth, slots=ctx.expert_slot_engine.slot_count, methods=current_plan['methods'],
                    rounds=current_plan['rounds'], request_ids=[r['id'] for r in items], outputs=outputs)
            finally:
                if ctx is not None:
                    close_persistent_slots(ctx)
    finally:
        guard.stop()
        atomic_json(destination / 'memory.json', dict(sampled_peak=guard.max_device_used_bytes, samples=samples.samples))
