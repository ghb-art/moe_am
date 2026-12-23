"""Same real-model execution, with explicit postcopy CPU protocol checks.

The original request and native expert math are retained. Only the new CPU
arm bypasses the old Python residual/evaluator entry. Its own compiled calls
are checked honestly instead of incrementing an unused old wrapper counter.
"""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import ast
import gc
import inspect
import textwrap
import time

from .common import atomic_json, read_json, sha_file
from .prefetch_stable_runtime import Bindings, optimizations, request_plan

GRID_SHA = '7f67bd0a5941d40cfe6d71cf3959504efcc5c451d50ae6e20afe0caf8d36c7bf'
POST = 'postcopy_event'


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def is_post(method):
    return method['name'] == POST


def validate_initial_residual(method, active, original):
    require((active is original) is is_post(method),
            'Postcopy bypasses the old Python accept binding; baseline retains it')


def validate_residual_actor(actor, method, active, original, checker, result, audit):
    require(not actor.worker.is_alive() and actor.error is None, 'Actual predictor must finish before reuse')
    if not is_post(method):
        require(type(actor.residual).accept is active and active is not original,
                'Baseline stopped using its actual native residual wrapper')
        require(checker is None if not audit else checker.calls == 25*result['decode_steps'],
                'Baseline actual residual audit coverage changed')
        return
    from .prefetch_postcopy_live import ResidualPosition
    core = result['queue']['postcopy_core']
    require(type(actor.residual) is ResidualPosition and active is original and checker is None
            and actor.residual.last_step+1 == result['decode_steps']
            and actor.residual.step is actor.residual.current is actor.residual.next_target is None
            and core['mechanism'] == 'one_native_postcopy_entry' and core['native_binding_verified']
            and core['old_residual_accept_applicable'] is False and core['old_residual_accept_calls'] == 0
            and core['actual_delivered_predictions'] == 25*result['decode_steps']
            and core['actual_D2H_logical_vectors'] == 53*result['decode_steps'],
            'Postcopy actual CPU core/protocol differs; old accept counters must not be fabricated')
    require(core['actual_pinned_input_store'] and core['input_generation'] == actor.pool.generation
            and core['cpu_store_data_ptr'] == actor.pool.storage.untyped_storage().data_ptr()
            and core['cpu_store_bytes'] == actor.pool.storage.untyped_storage().nbytes(),
            'Postcopy result escaped its actual request generation or original input storage')
    require(core['audit_native_residual_calls'] == (25*result['decode_steps'] if audit else None),
            'Actual new native residual-call smoke coverage is incomplete')


def residual_audit_calls(result, method, checker, audit):
    if is_post(method):
        return result['queue']['postcopy_core']['audit_native_residual_calls']
    return None if checker is None else checker.calls


def adapted_runner(**overrides):
    """Explicit declaration; every other native request operation is unchanged."""
    from . import prefetch_fused_grid_gpu as sealed
    require(sha_file(sealed.__file__) == GRID_SHA, 'Frozen real-model runner changed')
    original = textwrap.dedent(inspect.getsource(sealed.run))
    replacements = (
        ('checker = ResidualCallAudit(residual_module) if audit and lead else None',
         "checker = ResidualCallAudit(residual_module) if audit and lead and not is_post(method) else None"),
        ('optimization_scopes(ctx, lead)',
         'optimization_scopes(ctx, lead, record if audit and is_post(method) else None)'),
        ('prediction.enter_context(evaluator(record, enabled=audit))',
         'prediction.enter_context(evaluator(record, enabled=audit and not is_post(method)))'),
        ('prediction.enter_context(native_residual(enabled=True,',
         'prediction.enter_context(native_residual(enabled=not is_post(method),'),
        ("if active_accept is original_accept:\n                                        raise ValueError('Native CPU residual fusion was not actually installed')",
         'validate_initial_residual(method, active_accept, original_accept)'),
        ("if (type(ctx.last_gpu_actor.residual).accept is not active_accept\n                                            or ctx.last_gpu_actor.worker.is_alive()):\n                                        raise ValueError('Native CPU residual actor binding/drain differs')\n                                    if checker is not None and checker.calls != 25 * result['decode_steps']:\n                                        raise ValueError('Native CPU residual helper did not cover every source')",
         'validate_residual_actor(ctx.last_gpu_actor, method, active_accept, original_accept, checker, result, audit)'),
        ('native_residual_enabled=bool(lead), native_residual_audit_calls=None if checker is None else checker.calls,',
         "native_residual_enabled=bool(lead), native_residual_audit_calls=residual_audit_calls(result, method, checker, audit),\n                            residual_mechanism='none' if not lead else ('postcopy_native' if is_post(method) else 'original_python_native_wrapper'),\n                            old_residual_python_binding_executed=bool(lead and not is_post(method)),"),
    )
    changed = original
    for before, after in replacements:
        require(changed.count(before) == 1, 'Expected one declared postcopy runner adaptation')
        changed = changed.replace(before, after, 1)
    restored = changed
    for before, after in reversed(replacements):
        require(restored.count(after) == 1, 'Ambiguous postcopy adaptation restoration')
        restored = restored.replace(after, before, 1)
    require(ast.dump(ast.parse(restored), include_attributes=False) ==
            ast.dump(ast.parse(original), include_attributes=False),
            'Postcopy changed native model/cache/transport work beyond explicit CPU protocol adaptation')
    namespace = dict(sealed.run.__globals__, is_post=is_post,
                     validate_initial_residual=validate_initial_residual,
                     validate_residual_actor=validate_residual_actor, residual_audit_calls=residual_audit_calls,
                     **overrides)
    exec(compile(changed, __file__+'<same-model-explicit-postcopy-checks>', 'exec'), namespace)
    return namespace['run']


@contextmanager
def prediction_scope(ctx, lead, audit_record, *, method, audit, modules, cpu, prepared, experiment):
    from .prefetch_fair_runtime import ranked_smoke
    from .prefetch_first_complete_runtime import complete_scope
    from .prefetch_input_event_runtime import event_scope
    from .prefetch_postcopy_live import installed as postcopy_scope
    require(lead == 1 and method['name'] in ('one_event', POST), 'Only original one-layer Top4 CPU methods')
    reference = ctx.cpu_history.native_module if audit else None
    post = is_post(method)
    # New C++ finish uses the exact finite helper internally. Never pretend
    # that the original Python finite checker was invoked in this arm.
    with ExitStack() as stack:
        proof = stack.enter_context(optimizations(ctx, lead, execution=experiment.STABLE_EX,
            enabled=True, audit=audit and not post, compact_module=modules['compact'], finite_module=modules['finite']))
        proof['ranked_gate_smoke'] = stack.enter_context(ranked_smoke(
            ctx, enabled=audit and not post, reference_module=reference))
        proof['first_complete'] = stack.enter_context(complete_scope(
            ctx, enabled=not post, module=modules['one'], audit=audit))
        proof['input_event'] = stack.enter_context(event_scope(ctx, enabled=True, module=modules['event']))
        proof['postcopy'] = stack.enter_context(postcopy_scope(ctx, enabled=post,
            module=modules['post'], cpu_evidence=cpu, audit=audit,
            source_record=audit_record if audit and post else None, reference_module=reference,
            prepared=prepared))
        proof['finite_commit_backend'] = 'postcopy_native' if post else 'original_python_finite_wrapper'
        yield proof


def run(phase, lease, *, experiment, plan, manifest):
    from . import prefetch_fused_grid as old, prefetch_fused_grid_gpu as runner
    from . import cpu_executor_system as counter
    from .prefetch_fair_gc import RequestGC
    from .prefetch_postcopy_live import prepare, run as request_run
    from .cpu_first_complete import load as one_load
    from .cpu_postcopy_complete import load as post_load
    from .cpu_projection_compact import load as compact_load
    from .cpu_finite_commit import load as finite_load
    from .prefetch_input_event import load as event_load
    from .prefetch_lossless_log import decode
    cfg = experiment.config()
    require(phase in ('confirm1', 'confirm2') and plan == experiment.plan_for(), 'Explicit fixed-ten plan required')
    fresh = read_json(manifest)
    ids = tuple(fresh['request_ids'])
    require(ids == experiment.REQUEST_IDS == tuple(r['id'] for r in fresh['requests']), 'All ten fixed IDs including203 required')
    cpu = read_json(experiment.CPU_POST/'complete.json')
    require(cpu['passed'] and sha_file(experiment.CPU_POST/'complete.json') == cfg['CPU_post_complete_sha256'],
            'Actual full50 CPU postcopy proof required before model work')
    started = time.perf_counter_ns()
    modules = dict(one=one_load(experiment.CPU_ONE_EX/'native'), post=post_load(experiment.CPU_POST_EX/'native'),
                   compact=compact_load(), finite=finite_load(experiment.STABLE_EX/'cpu_finite/native'),
                   event=event_load(experiment.EVENT_BUILD))
    prepared = prepare()
    preparation_ms = (time.perf_counter_ns()-started)/1e6
    modes = {m['name']: False for m in plan['methods']}
    current, bindings = {}, Bindings()
    controller = None
    original_counter = counter.native_counter_capture
    original_path, original_memory = runner.result_path, runner.cpu_memory_after_request
    original_validate = runner.validate_saved

    def path(root, selected_phase, row):
        nonlocal controller
        current.clear()
        current.update(row)
        if row['kind'] == 'timing' and controller is None:
            require(gc.isenabled(), 'All arms retain default automatic GC')
            controller = RequestGC(method_modes=modes)
            controller.__enter__()
        return original_path(root, selected_phase, row)

    @contextmanager
    def native_capture():
        if current.get('kind') != 'timing':
            with original_counter():
                yield
        else:
            require(controller is not None, 'Measured service controller missing')
            with controller.request_scope(method=current['method']['name'], request_id=current['item']['id']):
                with original_counter():
                    yield

    def memory():
        value = original_memory()
        value['gc_policy'] = dict(name='original_auto_all', automatic_gc_enabled=gc.isenabled(),
            threshold=list(gc.get_threshold()), forced_collection_per_request=False,
            natural_gc_cost_included_in_wall=True, natural_gc_time_ms=None)
        if current.get('kind') == 'timing':
            timing = controller.last_timing
            require(timing and timing['method'] == current['method']['name'] and
                    timing['request_id'] == current['item']['id'], 'Service ownership crossed requests')
            value['service_timing'] = dict(timing)
        return value

    def scopes(ctx, lead, audit_record):
        return prediction_scope(ctx, lead, audit_record, method=current['method'], audit=current.get('audit', False),
                                modules=modules, cpu=cpu, prepared=prepared, experiment=experiment)

    def fused_request(ctx, *args, **kwargs):
        return request_run(ctx, *args, postcopy=is_post(current['method']), prepared=prepared, **kwargs)

    def validate(value, *args, **kwargs):
        return original_validate(decode(value), *args, **kwargs)

    for name, value in (('ROOT', experiment.ROOT), ('EX', experiment.EX), ('MODEL', experiment.MODEL),
                        ('CONFIRMATION', Path(manifest)), ('CONFIRMATION_SHA256', sha_file(manifest)),
                        ('config', experiment.config), ('budget', experiment.budget),
                        ('save', experiment.save), ('prediction_reference', experiment.prediction_reference)):
        bindings.set(old, name, value)
    bindings.set(counter, 'native_counter_capture', native_capture)
    started = time.perf_counter_ns()
    error = None
    try:
        execute = adapted_runner(FRESH_IDS=ids, result_path=path, request_plan=request_plan,
            cpu_memory_after_request=memory, validate_saved=validate, fused_run=fused_request)
        result = execute(phase, lease, plan=plan, optimization_scopes=scopes)
        require(controller is not None, 'No measured service segment executed')
        return result
    except BaseException as exception:
        error = exception
        raise
    finally:
        try:
            if controller is not None:
                controller.__exit__(None if error is None else type(error), error,
                                    None if error is None else error.__traceback__)
                summary = controller.summary()
                require(summary['gc_state_restored'] and summary['managed_by_method'] == modes
                        and summary['tail_maintenance'] is None, 'Default automatic-GC restoration failed')
                atomic_json(experiment.ROOT/phase/'maintenance'/f'{time.time_ns()}.json',
                    dict(passed=error is None, identity=cfg['identity'], gc=summary,
                         worker_wall_ms=(time.perf_counter_ns()-started)/1e6,
                         CPU_helper_setup_ms=preparation_ms, gc_policy='original_auto_all',
                         scope='Actual same default GC. Service includes request setup, CPU IDs, drain and native/input retirement. No forced per-request/tail collection.'))
        finally:
            bindings.close()
