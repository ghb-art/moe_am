"""Fresh finite/Event versus finite/batch D2H comparison, inert on import.

The optional backend changes submission of the same independent input vectors.
It retains the original blocking completion, CPU actor, pinned store and model.
CUDA API calls are distinct from logical vector copies and physical DMA work.
"""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from types import FunctionType
import gc
import time

from .common import atomic_json, read_json, sha_file
from .prefetch_stable_runtime import Bindings, optimizations, request_plan
from .prefetch_postcopy_cost_runtime import validate_finite_evidence

METHODS = (('demand', 0, 0, False), ('finite_event', 1, 4, True),
           ('finite_batch', 1, 4, True))
POST_METHODS = tuple(row[0] for row in METHODS if row[1])


def require(ok, why):
    if not ok:raise RuntimeError(why)


def is_post(method):
    return method['name'] in POST_METHODS


def validate_plan(phase, plan):
    require(phase in ('confirm1', 'confirm2') and plan['depth'] == 1 and plan['rounds'] == 3
        and plan['smokes'] and plan['warmups'] and not plan['profile'] and not plan['diagnose']
        and plan['methods'] == [dict(name=n, lead=l, k=k, candidate=c) for n, l, k, c in METHODS],
        'Exactly three same-layout original-D1 Top4 arms and three rounds required')
    return plan


def validate_batch_evidence(value):
    require(value['passed'] and value['cuda_initialized'] is False
        and type(value['tests']) is int and value['tests'] > 0,
        'Actual CPU-compiled Batch contracts/no-CUDA proof required; production D2H remains a smoke check')


def adapted_runner(**overrides):
    from . import prefetch_postcopy_gpu as original
    execute = original.adapted_runner(**overrides)
    private = execute.__globals__
    private['is_post'] = is_post
    for name in ('validate_initial_residual', 'validate_residual_actor', 'residual_audit_calls'):
        function = getattr(original, name)
        environment = dict(function.__globals__, is_post=is_post)
        private[name] = FunctionType(function.__code__, environment, function.__name__, function.__defaults__, function.__closure__)
    return execute


@contextmanager
def input_scope(ctx, *, module, batch):
    """One installation, one pool-owned Event; no nested Event installation."""
    from .cpu_background_actor import InputSlots
    from . import prefetch_input_event as event
    from . import cpu_input_batch as optional
    from . import prefetch_direct_inputs as direct
    require(type(batch) is bool, 'Explicit input backend required')
    pool = ctx.background_pool
    old_event, old_prepare = pool.copied[0], InputSlots.prepare
    old_copier = getattr(pool, '_direct_input_copier', None)
    previous = getattr(pool, '_input_event_completion', None)
    capacity, started = len(pool.copied), time.perf_counter_ns()
    require(Path(old_prepare.__code__.co_filename).resolve() == Path(direct.__file__).resolve()
        and old_prepare.__name__ == 'direct', 'Input backend must install inside genuine direct prepare')
    proof = dict(enabled=True, successful_wait='blocking_event', CPU_ready_wait_preserved=True,
        completion_blocking=True, completion_timing=False, completion_events=1, event_slot_capacity=capacity,
        new_tensor_payload_bytes=0, new_streams=0,
        source_lifetime='Original GPU sources retained until native completion before CPU view publication',
        setup_and_teardown_in_service_wall=True, one_initialization_per_worker=True,
        initialization_this_scope=previous is None, drained=False)
    manager = optional.installed(ctx, module=module) if batch else event.installed(ctx, module=module)
    with manager as selected:
        completion = getattr(pool, '_input_event_completion', None)
        actual_prepare = InputSlots.prepare
        require(completion is not None, 'Actual Event initialization absent')
        handle = int(completion.cuda_event)
        require(Path(actual_prepare.__code__.co_filename).resolve() == Path(event.__file__).resolve()
            and actual_prepare.__name__ == 'prepare' and pool.copied[0] is completion
            and getattr(pool, '_input_event_completion_stream', None) is pool.stream
            and (previous is None or previous is completion) and handle
            and pool.stream is ctx.prediction_stream and len(pool.copied) == capacity,
            'Backend did not install actual blocking Event on original P D2H stream')
        proof.update(setup_wall_us=(time.perf_counter_ns()-started)/1000, actual_completion_handle=handle,
            actual_input_stream=int(pool.stream.cuda_stream), prepare_binding_verified=True, persistent_pool_completion=True)
        batch_proof = selected if batch else None
        yield proof, batch_proof
        require(InputSlots.prepare is actual_prepare and pool.copied[0] is completion
            and type(getattr(pool, '_direct_input_copier', None)) is module.Copier,
            'Actual completed request did not use selected native input Copier')
        proof['copier_type_verified'] = True
        teardown = time.perf_counter_ns()
    require(InputSlots.prepare is old_prepare and pool.copied[0] is old_event
        and getattr(pool, '_direct_input_copier', None) is old_copier and len(pool.copied) == capacity
        and getattr(pool, '_input_event_completion', None) is completion,
        'Input bindings/Event ownership did not restore after complete drain')
    proof.update(teardown_wall_us=(time.perf_counter_ns()-teardown)/1000,
        original_event_restored=True, original_copier_restored=True, drained=True)
    if batch:
        require(batch_proof['drained'] and batch_proof['actual_native_counts'] is not None,
            'Actual batch counters/drain proof absent')


@contextmanager
def prediction_scope(ctx, lead, audit_record, *, method, audit, modules, cpu, prepared, experiment):
    from .prefetch_postcopy_live import installed as postcopy_scope
    name = method['name']
    require(lead == 1 and name in POST_METHODS and (audit_record is not None) is audit,
        'Only original-D1 finite predictors with smoke-only truth audit')
    reference = ctx.cpu_history.native_module if audit else None
    with ExitStack() as stack:
        proof = stack.enter_context(optimizations(ctx, lead, execution=experiment.STABLE_EX, enabled=True,
            audit=False, compact_module=modules['compact'], finite_module=modules['finite']))
        proof['ranked_gate_smoke'] = None
        proof['first_complete'] = None
        event, batch = stack.enter_context(input_scope(ctx,
            module=modules['batch' if name == 'finite_batch' else 'event'], batch=name == 'finite_batch'))
        proof['input_event'], proof['input_batch'] = event, batch
        proof['postcopy'] = stack.enter_context(postcopy_scope(ctx, module=modules['route_finite'], cpu_evidence=cpu,
            audit=audit, source_record=audit_record, reference_module=reference, prepared=prepared))
        proof['finite_commit_backend'] = 'postcopy_native'
        proof['route_finite'] = dict(enabled=True, native_module=modules['route_finite'].__name__,
            checks='Original composed-state then logits predicates; no numerical/order/fallback change')
        proof['input_publication'] = 'original_CPU_vector_views'
        yield proof


def run(phase, lease, *, experiment, plan, manifest):
    from . import prefetch_fused_grid as old, prefetch_fused_grid_gpu as runner
    from . import cpu_executor_system as counter
    from .prefetch_fair_gc import RequestGC
    from .prefetch_postcopy_live import prepare, run as request_run
    from .cpu_postcopy_finite import load as route_load
    from .cpu_projection_compact import load as compact_load
    from .cpu_finite_commit import load as finite_load
    from .prefetch_input_event import load as event_load
    from .cpu_input_batch import load as batch_load
    from .prefetch_lossless_log import decode
    cfg = experiment.config()
    validate_plan(phase, plan)
    require(plan == experiment.plan_for(), 'Frozen actual plan differs')
    fresh = read_json(manifest)
    ids = tuple(fresh['request_ids'])
    require(ids == experiment.REQUEST_IDS == tuple(r['id'] for r in fresh['requests'])
        and len(ids) == len(set(ids)) == 10 and 'gsm8k:test:203' in ids, 'All original ten, including203, required')
    cpu = read_json(experiment.CPU_POST/'complete.json')
    finite = read_json(experiment.CPU_FINITE/'complete.json')
    batch = read_json(experiment.CPU_BATCH/'complete.json')
    validate_finite_evidence(finite)
    validate_batch_evidence(batch)
    require(sha_file(experiment.CPU_POST/'complete.json') == cfg['CPU_post_complete_sha256']
        and sha_file(experiment.CPU_FINITE/'complete.json') == cfg['CPU_finite_complete_sha256']
        and sha_file(experiment.CPU_BATCH/'complete.json') == cfg['CPU_batch_complete_sha256']
        and sha_file(experiment.BATCH_BUILD/'build.json') == cfg['CPU_batch_build_sha256'],
        'Sealed actual CPU numerical and Batch build evidence changed')
    started = time.perf_counter_ns()
    modules = dict(route_finite=route_load(experiment.CPU_FINITE_EX/'native'), compact=compact_load(),
        finite=finite_load(experiment.STABLE_EX/'cpu_finite/native'), event=event_load(experiment.EVENT_BUILD),
        batch=batch_load(experiment.BATCH_BUILD))
    prepared = prepare()
    preparation_ms = (time.perf_counter_ns()-started)/1e6
    modes = {name:False for name, _, _, _ in METHODS}
    current, bindings = {}, Bindings()
    controller = None
    before_counter = counter.native_counter_capture
    before_path, before_memory, before_validate = runner.result_path, runner.cpu_memory_after_request, runner.validate_saved
    def path(root, selected_phase, row):
        nonlocal controller
        current.clear()
        current.update(row)
        if row['kind'] == 'timing' and controller is None:
            require(gc.isenabled(), 'Default automatic GC required for all arms')
            controller = RequestGC(method_modes=modes)
            controller.__enter__()
        return before_path(root, selected_phase, row)
    @contextmanager
    def capture():
        if current.get('kind') != 'timing':
            with before_counter():yield
        else:
            require(controller is not None, 'Measured service controller missing')
            with controller.request_scope(method=current['method']['name'], request_id=current['item']['id']):
                with before_counter():yield
    def memory():
        value = before_memory()
        value['gc_policy'] = dict(name='original_auto_all', automatic_gc_enabled=gc.isenabled(),
            threshold=list(gc.get_threshold()), forced_collection_per_request=False,
            natural_gc_cost_included_in_wall=True, natural_gc_time_ms=None)
        if current.get('kind') == 'timing':
            timing = controller.last_timing
            require(timing and timing['method'] == current['method']['name'] and timing['request_id'] == current['item']['id'],
                'Measured service ownership crossed methods/requests')
            value['service_timing'] = dict(timing)
        return value
    def scopes(ctx, lead, audit_record):
        return prediction_scope(ctx, lead, audit_record, method=current['method'], audit=current.get('audit', False),
            modules=modules, cpu=cpu, prepared=prepared, experiment=experiment)
    def request(ctx, *args, **kwargs):
        return request_run(ctx, *args, postcopy=is_post(current['method']), prepared=prepared, **kwargs)
    def validate(value, *args, **kwargs):return before_validate(decode(value), *args, **kwargs)
    for name, value in (('ROOT', experiment.ROOT), ('EX', experiment.EX), ('MODEL', experiment.MODEL),
        ('CONFIRMATION', Path(manifest)), ('CONFIRMATION_SHA256', sha_file(manifest)), ('config', experiment.config),
        ('budget', experiment.budget), ('save', experiment.save), ('prediction_reference', experiment.prediction_reference)):
        bindings.set(old, name, value)
    bindings.set(counter, 'native_counter_capture', capture)
    started, error = time.perf_counter_ns(), None
    try:
        execute = adapted_runner(FRESH_IDS=ids, result_path=path, request_plan=request_plan,
            cpu_memory_after_request=memory, validate_saved=validate, fused_run=request)
        result = execute(phase, lease, plan=plan, optimization_scopes=scopes)
        require(controller is not None and result['requests'] == 99 and result['formal_requests'] == 90,
            'Actual three-arm99raw/90formal coverage differs')
        return result
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            if controller is not None:
                controller.__exit__(None if error is None else type(error), error, None if error is None else error.__traceback__)
                summary = controller.summary()
                require(summary['gc_state_restored'] and summary['managed_by_method'] == modes
                    and summary['tail_maintenance'] is None, 'Original automatic-GC restoration differs')
                atomic_json(experiment.ROOT/phase/'maintenance'/f'{time.time_ns()}.json', dict(passed=error is None,
                    identity=cfg['identity'], gc=summary, worker_wall_ms=(time.perf_counter_ns()-started)/1e6,
                    CPU_helper_setup_ms=preparation_ms, gc_policy='original_auto_all',
                    scope='Same automatic GC; service includes scope setup, CPU IDs, complete drain and retirement. No per-request/tail forced collection.'))
        finally:bindings.close()
