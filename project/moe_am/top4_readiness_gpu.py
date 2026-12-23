"""Independent readiness observations for the sealed one-ahead Top4 method.

This driver runs the retained native CPU-residual method only.  It does not
repeat the three-arm performance experiment or treat diagnostic wall time as
a replacement performance result.  Importing the module does not load Torch,
compile an extension, start a controller, or allocate a CUDA resource.
"""
from contextlib import ExitStack
from pathlib import Path
import gzip
import json
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .top4_readiness import (ROOT, EX, MODEL, CONFIRMATION, CONFIRMATION_SHA256,
                            budget, save, config, prediction_reference)
from .prefetch_residual_gpu import (ResidualCallAudit, prepare_selected_requests,
                                    cpu_memory_after_request, validate_forecasts)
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
from .prefetch_hotpath import installed as hotpath
from .prefetch_runtime_capture import installed as native_export, decode_visits
from .prefetch_actor_cleanup import installed as actor_cleanup
from .prefetch_cache_fast import installed as cache_fast
from .prefetch_fused_live import run as fused_run


FRESH_IDS = ('gsm8k:test:425', 'gsm8k:test:1199', 'gsm8k:test:1094',
             'gsm8k:test:936', 'gsm8k:test:46')


def phase_plan(phase):
    """Freeze the original fresh-five identities before any model operation."""
    if phase not in ('smoke', 'diagnose'):
        raise ValueError('Readiness is a smoke/diagnose task, not a performance rerun')
    if sha_file(CONFIRMATION) != CONFIRMATION_SHA256:
        raise ValueError('Original fresh-five manifest changed')
    fresh = read_json(CONFIRMATION)
    items = fresh['requests']
    ids = [row['id'] for row in items]
    if (fresh['seed'] != 23 or fresh['planned_rounds'] != 3
            or len(ids) != 5 or len(set(ids)) != 5
            or ids != fresh['request_ids']
            or tuple(ids) != FRESH_IDS):
        raise ValueError('The previously frozen fresh-five request selection differs')
    return fresh, items


def request_plan(phase, items):
    """Two audited smokes, optionally one warmup and five one-pass probes."""
    if phase not in ('smoke', 'diagnose') or len(items) != 5:
        raise ValueError('Expected the fixed five requests and a diagnostic phase')
    rows = [dict(kind='smoke', item=item, maximum=9, audit=True, probe=True)
            for item in items[:2]]
    if phase == 'diagnose':
        rows.append(dict(kind='warmup', item=items[0], maximum=9,
                         audit=False, probe=False))
        rows.extend(dict(kind='diagnose', item=item, maximum=65,
                         audit=False, probe=True) for item in items)
    return rows


def result_path(row):
    name = row['item']['id'].split(':')[-1] + '_native.json.gz'
    if row['kind'] == 'smoke':
        return ROOT / 'smoke' / 'requests' / name
    if row['kind'] == 'warmup':
        return ROOT / 'diagnose' / 'warmup' / name
    if row['kind'] == 'diagnose':
        return ROOT / 'diagnose' / 'requests' / name
    raise ValueError('Unknown diagnostic request kind')


def validate_readiness(value):
    """Reconcile probe records with actual physical copies and native IDs."""
    from .top4_readiness_probe import CHECKPOINTS
    observed = value['top4_readiness']
    steps = value['decode_steps']
    expected = {(name, step, layer) for name in CHECKPOINTS
                for step in range(steps) for layer in range(2, 27)}
    checks = {(r['checkpoint'], r['step'], r['layer']): r for r in observed['checkpoints']}
    predictions = {(r['checkpoint'], r['step'], r['layer'], r['rank']): r
                   for r in observed['predictions']}
    if (observed.get('request_id') != value['id'] or observed.get('steps') != steps
            or observed.get('actual_selection_used_for_classification') is not False
            or observed.get('synchronization_used') is not False
            or set(checks) != expected or len(checks) != len(observed['checkpoints'])
            or set(predictions) != {(*key, rank) for key in expected for rank in range(1, 5)}
            or len(predictions) != len(observed['predictions'])):
        raise ValueError('Unified checkpoint/all-Top4 coverage differs')
    physical = {index: transfer for index, transfer in enumerate(value['transfers'])
                if transfer['kind'] == 'prefetch'}
    copies = {(r['checkpoint'], r['physical_copy_id']): r for r in observed['copies']}
    if (set(copies) != {(name, index) for name in CHECKPOINTS for index in physical}
            or len(copies) != len(observed['copies'])
            or observed['actual_prefetch_copies'] != len(physical)):
        raise ValueError('Actual prefetch physical-copy IDs and probe coverage disagree')
    for (name, index), row in copies.items():
        original = physical[index]
        if any(row[field] != original[field] for field in ('step', 'layer', 'expert', 'submit_ns')):
            raise ValueError('Readiness physical-copy source coordinate changed')
    for key, check in checks.items():
        name, step, layer = key
        if check['all_four_ready'] is not all(predictions[(*key, rank)]['status'] == 'cached_ready'
                                             for rank in range(1, 5)):
            raise ValueError('All-Top4 readiness does not match its four recorded statuses')
        if name == CHECKPOINTS[1]:
            actual = check['actual_ids']
            if (len(actual) != 6 or len(set(actual)) != 6
                    or set(actual) != set(value['native_expert_ids'][step][layer - 1])):
                raise ValueError('Primary readiness checkpoint is not its actual native Top6 batch')
    return dict(passed=True, checkpoints=len(checks), prediction_rows=len(predictions),
                actual_prefetch_copies=len(physical), copy_observations=len(copies),
                primary_checkpoint=CHECKPOINTS[1], secondary_checkpoint=CHECKPOINTS[0])


def validate_saved(value, row, identity, reference):
    """Resume only complete requests belonging to this new diagnostic run."""
    if (value.get('diagnostic_identity') != identity
            or value.get('diagnostic_kind') != row['kind']
            or value.get('id') != row['item']['id']
            or value.get('method') != 'native'
            or value.get('performance_comparison') is not False
            or value.get('maximum_new_tokens') != row['maximum']
            or type(value.get('decode_steps')) is not int
            or not 0 < value['decode_steps'] <= row['maximum'] - 1):
        raise ValueError('Incomplete or foreign readiness request result')
    validate_forecasts(value, 'native', reference)
    receipt = value.get('validation_receipt', {})
    if (receipt.get('passed') is not True
            or receipt.get('forecast_reference_events') != 25 * value['decode_steps']
            or receipt.get('native_raw_sha256') != value.get('native_expert_sha256')
            or not isinstance(value.get('native_expert_sha256'), str)
            or not receipt.get('generated_token_ids_exact')
            or not receipt.get('native_expert_ids_exact')
            or receipt.get('stop_reason_exact') is not (row['maximum'] == 65)):
        raise ValueError('Real generation/native-route/reference validation is incomplete')
    if row['audit']:
        if (value.get('audit_checks') != 25 * value['decode_steps']
                or value.get('native_residual_audit_calls') != 25 * value['decode_steps']):
            raise ValueError('The real smoke prediction/native-C++ audit is incomplete')
    evidence = value.get('top4_readiness')
    if row['probe']:
        if not isinstance(evidence, dict) or not evidence.get('coverage'):
            raise ValueError('Unified readiness observations are missing')
        validate_readiness(value)
    elif evidence is not None:
        raise ValueError('Warmup unexpectedly retained readiness observations')
    return value


def run(phase, lease):
    """Load once and run only the new readiness smoke/diagnostic requests."""
    fresh, items = phase_plan(phase)
    cfg = config()
    import os
    import torch
    from . import twoahead_resident_cache as cache_module, cpu_pooled_fences as pooled
    from .cache_ablation_gpu import _apply_precision
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import enforce_device_limit
    from .rolling_shared_observation import gpu_snapshot
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .cpu_background_model import build
    from .cache_ablation_live import boundary_scope
    from .cpu_executor_system import native_counter_capture
    from .cpu_incremental_live_audit import installed as evaluator
    from .five_core_evaluation import load_request_record
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .local_prediction_current import prepare_context
    from .shared_during_copy import cache_binding, SharedDuringCopies
    from .twoahead_resident_cache import installed as resident
    from .prefetch_multihop_gpu import native_payload_evidence
    from .top4_readiness_probe import installed as readiness

    _apply_precision(torch)
    h2d_module = native_h2d_load()
    residual_module = residual_load()
    residual_build = read_json(DEFAULT_BUILD / 'build.json')
    native_proof = native_payload_evidence()
    destination = ROOT / phase

    def sample():
        value = gpu_snapshot(lease)
        path = destination / 'device_samples.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as file:
            file.write(json.dumps(dict(at=now(), sample=value), separators=(',', ':')) + '\n')
        return value

    samples = DeviceSamples(sample, maximum=500000)
    guard = SampledMemoryGuard(samples, enforce_device_limit, lease,
                              fault_path=destination / 'memory_fault.json').start()
    ctx = None
    old_initialize = cache_module.initialize_persistent_slots
    old_max_slots = pooled.MAX_SLOTS
    cache_module.os = os
    pooled.MAX_SLOTS = 310

    def initialize(*args, **kwargs):
        with torch.inference_mode():
            return old_initialize(*args, **kwargs)

    cache_module.initialize_persistent_slots = initialize
    try:
        with resident(), cache_binding():
            try:
                started = time.perf_counter()
                with execution('l1', torch), shared():
                    ctx, layout, plan, cap, move, records, _, setup = build(
                        dict(model_path=str(MODEL), mode='background', lease_path=lease), guard)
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
                setup.update(actual_memory_plan=vars(plan), resident_initialization=ctx.resident_initialization,
                    setup_wall_seconds=time.perf_counter() - started, resident_layer=1, actual_slot_count=310,
                    stream_identities=streams, input_binding=input_binding,
                    confirmation_sha256=sha_file(CONFIRMATION), native_h2d_reused=native_proof,
                    cpu_residual_build_sha256=sha_file(DEFAULT_BUILD / 'build.json'),
                    cpu_residual_extension_sha256=residual_build['extension_sha256'],
                    residual_native_common_loaded=True, performance_comparison=False,
                    scope='Independent nonblocking Top4 readiness probe; sealed performance results are not remeasured')
                atomic_json(destination / 'setup.json', setup)
                refs = {item['id']: prediction_reference('native', item['id']) for item in items}
                engine = SharedDuringCopies(torch, ctx.model, ctx.modules, ctx.model_stream)

                def one(row):
                    item, maximum, audit = row['item'], row['maximum'], row['audit']
                    check_lease(lease)
                    guard()
                    descriptor, metadata = prepared[item['id']]
                    record = load_request_record(descriptor)
                    from .cpu_incremental_actor import RealResidual
                    original_accept = RealResidual.accept
                    checker = ResidualCallAudit(residual_module) if audit else None
                    with native_counter_capture(), execution('l1', torch), shared(), ExitStack() as scopes:
                        h2d = scopes.enter_context(native_h2d(ctx, module=h2d_module))
                        scopes.enter_context(transfer_finish(True))
                        scopes.enter_context(cache_fast(True))
                        telemetry = scopes.enter_context(hotpath(True))
                        captured = scopes.enter_context(native_export())
                        scopes.enter_context(engine.installed(audit=audit))
                        scopes.enter_context(dedicated_input(ctx, True))
                        scopes.enter_context(direct_inputs(ctx))
                        pipeline = scopes.enter_context(policy(4))
                        scopes.enter_context(light_producer(ctx))
                        prefill = scopes.enter_context(serial_prefill(enabled=True))
                        scopes.enter_context(evaluator(record, enabled=audit))
                        scopes.enter_context(actor_cleanup())
                        boundary = scopes.enter_context(boundary_scope(ctx, no_reuse=False))
                        scopes.enter_context(native_residual(enabled=True,
                            module=residual_module if checker is None else checker))
                        active_accept = RealResidual.accept
                        if active_accept is original_accept:
                            raise ValueError('The real native CPU residual implementation was not installed')
                        # Install last: the observational wrappers surround the
                        # actual policy/cache methods, without replacing science.
                        probe = scopes.enter_context(readiness(ctx, item['id'])) if row['probe'] else None
                        result = fused_run(ctx, layout, plan, cap, move, guard, record, metadata,
                            mode='background', maximum=maximum, reference=refs[item['id']], audit=audit)
                        if (type(ctx.last_gpu_actor.residual).accept is not active_accept
                                or ctx.last_gpu_actor.worker.is_alive()):
                            raise ValueError('The selected native residual actor did not finish normally')
                        if checker is not None and checker.calls != 25 * result['decode_steps']:
                            raise ValueError('The real C++ residual function did not cover every smoke event')
                        observed = (None if probe is None else
                                    probe.finish_request(item['id'], result['decode_steps']))
                        if 'ids' not in captured or result['demand_events']:
                            raise ValueError('Native ID export is missing or disabled demand tracing was enabled')
                        result.update(cache_boundaries=boundary.summary(result['decode_steps']),
                            prefetch_pipeline=dict(pipeline), serial_prefill=dict(prefill),
                            actual_input_D2H_stream=int(ctx.background_pool.stream.cuda_stream),
                            light_producer_enabled=True, native_residual_binding_verified=True,
                            native_residual_audit_calls=None if checker is None else checker.calls,
                            native_expert_ids=captured['ids'], demand_events=decode_visits(captured['ids']),
                            demand_diagnostics_enabled=False, cache_fast_enabled=True, diagnostic_scope=telemetry,
                            shared_copy=engine.validate(result['decode_steps']), native_h2d_enabled=True,
                            idempotent_transfer_finish=True, native_h2d=dict(h2d), stream_identities=streams,
                            native_residual_enabled=True, prediction_distance=1, prefetch_score_order=True,
                            id=item['id'], method='native', resident_layer1=True, expert_slots=310,
                            top4_readiness=observed, diagnostic_identity=cfg['identity'],
                            diagnostic_kind=row['kind'], maximum_new_tokens=maximum, performance_comparison=False,
                            validation_receipt=dict(passed=True,
                                forecast_reference_events=25 * result['decode_steps'],
                                predicted_state_audit_events=25 * result['decode_steps'] if audit else 0,
                                real_source_residual_audit_events=25 * result['decode_steps'] if audit else 0,
                                native_raw_sha256=result['native_expert_sha256'],
                                generated_token_ids_exact=True, native_expert_ids_exact=True,
                                stop_reason_exact=maximum == 65,
                                audit_scope='Retained fused_run native/gen checks and validate_forecasts; smoke also checks source-z and BF16 predicted states'))
                    if RealResidual.accept is not original_accept:
                        raise ValueError('The original CPU residual binding was not restored')
                    if (any(t['layer'] == 1 or t.get('completion_event_count') != 2 for t in result['transfers'])
                            or h2d['submissions'] != len(result['transfers']) or h2d['copier_handles'] != 1):
                        raise ValueError('Resident layer/native H2D physical-copy coverage differs')
                    validate_saved(result, row, cfg['identity'], refs[item['id']])
                    if row['probe']:
                        result['readiness_validation'] = validate_readiness(result)
                    result['cpu_memory_after_request'] = cpu_memory_after_request()
                    return result

                schedule = request_plan(phase, items)
                reused, executed = 0, 0
                outputs = []
                for row in schedule:
                    path = result_path(row)
                    if path.exists():
                        with gzip.open(path, 'rt') as file:
                            value = validate_saved(json.load(file), row, cfg['identity'], refs[row['item']['id']])
                        reused += 1
                    else:
                        budget(1 << 20)
                        guard()
                        torch.cuda.reset_peak_memory_stats()
                        value = one(row)
                        save(path, value)
                        budget()
                        executed += 1
                    outputs.append(dict(path=str(path), sha256=sha_file(path), kind=row['kind'],
                                        id=row['item']['id'], decode_steps=value['decode_steps']))
                    atomic_json(ROOT / 'progress.json', dict(stage=phase, complete=len(outputs), total=len(schedule),
                        executed=executed, reused=reused, at=now(), scope='Readiness diagnostic, not performance'))
                    print(json.dumps(dict(stage=phase, kind=row['kind'], id=row['item']['id'],
                                          complete=len(outputs), total=len(schedule), passed=True)), flush=True)
                if config() != cfg:
                    raise ValueError('Readiness source/configuration changed during its request sequence')
                return dict(passed=True, requests=len(schedule), executed=executed, reused=reused,
                            slots=310, resident_layer1=True, request_ids=[r['id'] for r in items],
                            arms=['native'], outputs=outputs, performance_comparison=False)
            finally:
                if ctx is not None:
                    close_persistent_slots(ctx)
    finally:
        cache_module.initialize_persistent_slots = old_initialize
        pooled.MAX_SLOTS = old_max_slots
        guard.stop()
        atomic_json(destination / 'memory.json', dict(sampled_peak=guard.max_device_used_bytes, samples=samples.samples))
