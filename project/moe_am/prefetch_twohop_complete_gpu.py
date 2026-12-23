"""Fresh same-layout D1/D2 comparison over the unchanged real-model runner.

Only request selection, per-lead reference lookup and explicit CPU helper
scopes change. Native generation, expert execution and transport stay in the
sealed runner. Importing this module starts no work and imports no Torch.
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
METHODS = (('demand', 0, 0, False), ('one_event', 1, 4, True),
           ('two_complete_event', 2, 4, True))


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def validate_plan(phase, plan=None):
    require(phase in ('confirm1', 'confirm2') and plan is not None,
            'Explicit fixed-ten D1/D2 request plan required')
    value = dict(plan)
    require(value == dict(depth=1, rounds=3, smokes=True, warmups=True,
                         profile=False, diagnose=False,
                         methods=[dict(name=n, lead=l, k=k, candidate=c)
                                  for n, l, k, c in METHODS]),
            'D1/D2 plan changed methods, prefix, layout or repeated scope')
    value['methods'] = tuple(dict(m) for m in value['methods'])
    return value


def adapted_runner(**overrides):
    """Change only reference lookup; preserve the whole native request body."""
    from . import prefetch_fused_grid_gpu as sealed
    require(sha_file(sealed.__file__) == GRID_SHA, 'Sealed model runner changed')
    source = textwrap.dedent(inspect.getsource(sealed.run))
    replacements = (
        ("refs = {item['id']: experiment.prediction_reference(depth, item['id']) for item in items}",
         "refs = {(lead, item['id']): experiment.prediction_reference(lead, item['id']) for lead in (1, 2) for item in items}"),
        ("refs[item['id']]", "refs[lead, item['id']]"),
        ("refs[row['item']['id']]", "refs[row['method']['lead'], row['item']['id']]"),
    )
    changed = source
    for (before, after), count in zip(replacements, (1, 2, 1)):
        require(changed.count(before) == count, 'Runner reference substitution count changed')
        changed = changed.replace(before, after)
    restored = changed
    for before, after in reversed(replacements):
        restored = restored.replace(after, before)
    require(ast.dump(ast.parse(restored), include_attributes=False) ==
            ast.dump(ast.parse(source), include_attributes=False),
            'Native request body changed beyond per-lead reference indexing')
    namespace = dict(sealed.run.__globals__, **overrides)
    exec(compile(changed, __file__ + '<same-native-runner>', 'exec'), namespace)
    return namespace['run']


@contextmanager
def prediction_scope(ctx, lead, *, method, audit, modules, experiment):
    from .prefetch_fair_runtime import ranked_smoke
    from .prefetch_first_complete_runtime import complete_scope
    from .prefetch_input_event_runtime import event_scope
    reference = ctx.cpu_history.native_module if audit and lead == 1 else None
    with ExitStack() as stack:
        proof = stack.enter_context(optimizations(
            ctx, lead, execution=experiment.STABLE_EX, enabled=True, audit=audit,
            compact_module=modules['compact'], finite_module=modules['finite']))
        proof['ranked_gate_smoke'] = stack.enter_context(ranked_smoke(
            ctx, enabled=audit and lead == 1, reference_module=reference))
        proof['first_complete'] = stack.enter_context(complete_scope(
            ctx, enabled=lead == 1, module=modules['one'], audit=audit))
        proof['input_event'] = stack.enter_context(event_scope(
            ctx, enabled=True, module=modules['event']))
        proof['twohop_complete'] = None
        require((method['name'], lead) in (('one_event', 1), ('two_complete_event', 2)),
                'Unknown candidate path')
        yield proof


def run(phase, lease, *, experiment, plan, manifest):
    from . import prefetch_fused_grid as old, prefetch_fused_grid_gpu as runner
    from . import cpu_executor_system as counter
    from .prefetch_fair_gc import RequestGC
    from .prefetch_first_complete import quiet_eligibility
    from .cpu_first_complete import load as one_load
    from .cpu_twohop_complete import load as two_load
    from .cpu_projection_compact import load as compact_load
    from .cpu_finite_commit import load as finite_load
    from .prefetch_input_event import load as event_load
    from .prefetch_twohop_complete_runtime import installed as two_scope
    from .prefetch_lossless_log import decode
    cfg = experiment.config()
    validate_plan(phase, plan)
    fresh = read_json(manifest)
    ids = tuple(fresh['request_ids'])
    require(ids == experiment.REQUEST_IDS and ids == tuple(r['id'] for r in fresh['requests']),
            'All ten fixed requests, including low-copy request203, are required')
    cpu = read_json(experiment.CPU_TWO / 'complete.json')
    require(cpu['passed'] and cfg['CPU_two_complete_sha256'] == sha_file(experiment.CPU_TWO / 'complete.json')
            and quiet_eligibility(read_json(experiment.CPU_ONE / 'complete.json'))['candidate_eligible_for_system_test'],
            'Actual completed CPU proof required before model work')
    helper_start = time.perf_counter_ns()
    modules = dict(one=one_load(experiment.CPU_ONE_EX / 'native'),
                   two=two_load(experiment.CPU_TWO_EX / 'native'), compact=compact_load(),
                   finite=finite_load(experiment.STABLE_EX / 'cpu_finite/native'),
                   event=event_load(experiment.EVENT_BUILD))
    helper_ms = (time.perf_counter_ns() - helper_start) / 1e6
    modes = {name: False for name, _, _, _ in METHODS}
    current, bindings = {}, Bindings()
    controller = None
    original_counter = counter.native_counter_capture
    original_path, original_memory = runner.result_path, runner.cpu_memory_after_request
    original_validate, original_multihop = runner.validate_saved, runner.multihop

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
            require(controller is not None, 'Service wall controller missing')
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

    @contextmanager
    def multihop(ctx, lead):
        require(lead == 2 and current['method']['name'] == 'two_complete_event',
                'Only genuine D2 uses the source0/multi-hop actor')
        with original_multihop(ctx, lead):
            with two_scope(ctx, module=modules['two'], cpu_evidence=cpu,
                           audit=current.get('audit', False), enabled=True) as proof:
                active_proof['value']['twohop_complete'] = proof
                yield

    active_proof = {}

    @contextmanager
    def optimizations_for(ctx, lead):
        with prediction_scope(ctx, lead, method=current['method'], audit=current.get('audit', False),
                              modules=modules, experiment=experiment) as proof:
            active_proof['value'] = proof
            try:
                yield proof
            finally:
                active_proof.clear()

    def validate(value, *args, **kwargs):
        return original_validate(decode(value), *args, **kwargs)

    started = time.perf_counter_ns()
    error = None
    for name, value in (('ROOT', experiment.ROOT), ('EX', experiment.EX), ('MODEL', experiment.MODEL),
                        ('CONFIRMATION', Path(manifest)), ('CONFIRMATION_SHA256', sha_file(manifest)),
                        ('config', experiment.config), ('budget', experiment.budget),
                        ('save', experiment.save), ('prediction_reference', experiment.prediction_reference)):
        bindings.set(old, name, value)
    bindings.set(counter, 'native_counter_capture', native_capture)
    try:
        execute = adapted_runner(execution_plan=validate_plan, FRESH_IDS=ids, result_path=path,
            request_plan=request_plan, cpu_memory_after_request=memory, validate_saved=validate,
            multihop=multihop)
        result = execute(phase, lease, plan=plan, optimization_scopes=optimizations_for)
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
                        and summary['tail_maintenance'] is None, 'Default GC restoration failed')
                atomic_json(experiment.ROOT / phase / 'maintenance' / f'{time.time_ns()}.json',
                    dict(passed=error is None, identity=cfg['identity'], gc=summary,
                         worker_wall_ms=(time.perf_counter_ns() - started) / 1e6,
                         CPU_helper_setup_ms=helper_ms, gc_policy='original_auto_all',
                         scope='Same default automatic GC. Service includes setup, native request, drain and cleanup; no forced per-request/tail collection.'))
        finally:
            bindings.close()
