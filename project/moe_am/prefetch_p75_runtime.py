"""Three-layer Top6/p75 comparison over the retained native model runner."""
from contextlib import contextmanager
from pathlib import Path
import ast
import gc
import inspect
import textwrap
import time

from .common import atomic_json, read_json, sha_file
from .prefetch_stable_runtime import Bindings, request_plan
from .prefetch_fair_gc import RequestGC
from .prefetch_lossless_log import decode
from .prefetch_direct_bench_runtime import preparation_hooks
from .prefetch_compose_finite_runtime import ForcedHistory, FiniteCalls, audit_summary, strict_reference


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def validate_forecasts(raw, method, reference):
    steps, lead, k = raw['decode_steps'], method['lead'], method['k']
    predictions = {(p['step'], p['layer']): p for p in raw['prediction_events']}
    gates = {(g['step'], g['target']): g for g in raw['gate_events']}
    require(len(predictions) == len(raw['prediction_events']) and len(gates) == len(raw['gate_events']),
            'Duplicate predictions or gates')
    if not lead:
        require(not predictions and not gates, 'Demand LRU ran a predictor')
        return
    require(lead == 3 and k in (6, 16) and set(predictions) == set(gates)
            == {(t, l) for t in range(steps) for l in range(2, 27)}, 'Incomplete p75/Top6 prediction coverage')
    strict_reference(raw, method, reference)
    pipe = raw['prefetch_pipeline']
    require(pipe['capacity'] == 2 and pipe['requests'] == 1
            and 0 <= pipe['observed_max_inflight'] <= 2
            and pipe['all_candidates_eligible'] and pipe['time_budget_clipping'] is False,
            'Actual all-candidate/two-copy policy differs')
    from .prefetch_p75_policy import selection
    for key, row in predictions.items():
        gate = gates[key]
        require(list(gate['forecast_ids']) == row['ids'], 'CPU forecast IDs changed during admission')
        metadata = dict(p75_ids=list(gate['ranked_prediction_ids']) if k == 16 else None,
                        p75_scores=gate['p75_scores'], p75_threshold=gate['p75_threshold'])
        eligible, kind = selection(row['ids'], metadata)
        require(gate['candidate_policy'] == kind and gate['candidate_count'] == len(eligible)
                and list(gate['ranked_prediction_ids']) == eligible
                and list(gate['predicted_ids']) == sorted(eligible)
                and gate['prefetch_top_k'] == k, 'Candidate identity/ranking differs')
        started = {int(e) for e, action in gate['actions'].items() if action == 'started'}
        require(started <= set(eligible), 'Copy outside actual eligible candidates')


_VALIDATOR = None


def validate_saved(raw, *, steps, method, depth, reference, truth, audit):
    """Retain every native-generation/copy check; distinguish forecast6 from p75."""
    global _VALIDATOR
    if _VALIDATOR is None:
        from . import prefetch_fused_grid_report as original
        source = textwrap.dedent(inspect.getsource(original.validate_request))
        changes = (
            ('from .prefetch_fused_grid_cache import slots', 'from .prefetch_p75_cache import slots'),
            ('from .prefetch_fused_grid_gpu import validate_forecasts',
             'from .prefetch_p75_runtime import validate_forecasts'),
            ("actual==[e for e in value['ids'] if e in started]", "actual==[e for e in gate['ranked_prediction_ids'] if e in started]"),
            ("started<=set(value['ids'][:k])", "started<=set(gate['ranked_prediction_ids'])"),
        )
        changed = source
        for before, after in changes:
            require(changed.count(before) == 1, 'Native validator adaptation boundary changed')
            changed = changed.replace(before, after, 1)
        restored = changed
        for before, after in reversed(changes):
            restored = restored.replace(after, before, 1)
        require(ast.dump(ast.parse(restored)) == ast.dump(ast.parse(source)), 'Unexpected native validation change')
        namespace = dict(original.validate_request.__globals__)
        exec(compile(changed, __file__+'<560-and-variable-candidates>', 'exec'), namespace)
        _VALIDATOR = namespace['validate_request']
    value = decode(raw)
    count = _VALIDATOR(value, steps=steps, method=method, depth=depth,
                        reference=reference, truth=truth, audit=audit)
    require(value.get('native_entry_coverage', {}).get('coverage_passed') is True,
            'Native ordered-I64 validation was not completed')
    return count


def run(phase, lease, *, experiment, plan, manifest):
    from . import prefetch_fused_grid as old, prefetch_fused_grid_gpu as runner
    from . import prefetch_fused_grid_cache as old_cache
    from . import cpu_executor_system as counter, local_prediction_current as local_prediction
    from .cpu_projection_compact import load as compact_load
    from .cpu_finite_commit import load as finite_load
    from .cpu_direct_lookahead import load as composer_load, make_history
    from .cpu_direct_complete import DirectCompleteHistory
    from .cpu_direct_compose_finite import load as complete_load
    from .cpu_direct_p75 import load as p75_load
    from .cpu_klook_core import _ConfiguredModule
    from .cpu_direct_lookahead_stage import _storage
    from .prefetch_compose_finite_live import installed as live
    from .prefetch_input_event import load as event_load
    from .prefetch_input_event_runtime import event_scope
    from .prefetch_entry_coverage import prepare as entry_prepare, installed as entry_scope
    from .prefetch_p75_policy import installed as policy, delivery
    from .prefetch_p75_cache import installed as resident_layout, memory_target

    started_worker = time.perf_counter_ns(); cfg = experiment.config()
    require(phase == 'timing' and plan == experiment.plan_for() and gc.isenabled(), 'Frozen p75/default-GC plan changed')
    fresh = read_json(manifest); ids = tuple(fresh['request_ids']); depth = 3
    from .prefetch_multihop_report import _truth
    truths = {item['id']: _truth(item, {}) for item in fresh['requests']}
    compact = compact_load(); finite = finite_load(experiment.STABLE_EX/'cpu_finite/native')
    composer = composer_load(experiment.CPU_EX/'native')
    modules = dict(top6=complete_load(experiment.CPU_COMPLETE_EX/'native'), p75=p75_load(experiment.EX/'native'))
    event = event_load(experiment.EVENT_BUILD); entry = entry_prepare()
    destination = experiment.ROOT/phase; bindings = Bindings(); current = {}; controller = None
    original_path, original_memory = runner.result_path, runner.cpu_memory_after_request
    original_export, original_capture = runner.native_export, counter.native_counter_capture
    prepared, prepare, ranked_original = preparation_hooks(local_prediction.prepare_context, runner.ranked_history,
        depth=depth, compact=compact, finite=finite, composer=composer, make_history=make_history,
        configured_module=_ConfiguredModule, storage=_storage, identity=cfg['identity'], save_proof=lambda proof: None)

    def ranked(ctx):
        ranked_original(ctx); before = _storage(prepared['base'])
        for name, module in modules.items():
            prepared[name] = DirectCompleteHistory(prepared['history'], module)
        require(_storage(prepared['base']) == before, 'p75 duplicated the history bank')
        atomic_json(destination/'direct_preparation.json', prepared['proof'])

    @contextmanager
    def candidate(ctx, lead):
        require(lead == 3 and current['method']['name'] in modules, 'Unknown p75 method')
        info = dict(mechanism='same_row_direct_path', policy=current['method']['name'], lead=3,
            history_requests=50, history_rows=3150, additional_GPU_history_storage_bytes=0,
            native_module=modules[current['method']['name']].__name__, actual_native_audit=None)
        current['info'] = info
        try:
            yield info
            require(info.get('live_bridge', {}).get('drained'), 'p75 bridge did not retire')
        finally:
            current.pop('info', None)

    @contextmanager
    def direct_scope(ctx, lead):
        name, audit = current['method']['name'], current['audit']
        wrapped = ForcedHistory(prepared[name], audit=audit, variant='native')
        counted = FiniteCalls(finite, 52) if audit else None
        if counted is not None:
            prepared['history'].finite = counted
        try:
            with event_scope(ctx, enabled=True, module=event) as transport, delivery():
                current['info']['input_event'] = transport
                with live(ctx, wrapped) as bridge:
                    yield bridge
                current['info']['live_bridge'] = dict(bridge)
            if audit:
                steps = ctx.last_gpu_actor.residual.last_step+1
                current['info']['actual_native_audit'] = audit_summary(wrapped, steps=steps, finite=counted)
        finally:
            prepared['history'].finite = finite
            wrapped.calls.clear()

    def path(root, selected, row):
        nonlocal controller
        current.clear(); current.update(row)
        if row['kind'] == 'timing' and controller is None:
            controller = RequestGC(method_modes={m['name']: False for m in plan['methods']})
            controller.__enter__()
        return original_path(root, selected, row)

    @contextmanager
    def capture():
        if current.get('kind') == 'timing':
            with controller.request_scope(method=current['method']['name'], request_id=current['item']['id']):
                with original_capture():
                    yield
        else:
            with original_capture():
                yield

    @contextmanager
    def export():
        with original_export() as value, entry_scope(kind=current['kind'], prepared=entry) as proof:
            yield value
        current['coverage'] = dict(proof)

    def memory():
        value = original_memory()
        value['gc_policy'] = dict(name='original_auto_all', automatic_gc_enabled=gc.isenabled(),
            threshold=list(gc.get_threshold()), forced_collection_per_request=False,
            natural_gc_cost_included_in_wall=True, natural_gc_time_ms=None)
        if current.get('kind') == 'timing':
            value['service_timing'] = dict(controller.last_timing)
        return value

    def validate(raw, row, identity, actual_depth, reference, slot_count):
        value = decode(raw)
        require(value['grid_identity'] == identity and value['method'] == row['method']['name']
            and value['grid_kind'] == row['kind'] and value['id'] == row['item']['id']
            and value['round'] == row['repeat'] and slot_count == 560, 'Foreign p75 result')
        if 'native_entry_coverage' not in value and current.get('coverage') is not None:
            value['native_entry_coverage'] = dict(current['coverage'])
        validate_saved(value, steps=value['decode_steps'], method=row['method'], depth=actual_depth,
                       reference=reference, truth=truths[row['item']['id']], audit=row['audit'])
        return value

    def execution_plan(selected, explicit):
        require(selected == phase and explicit == plan, 'p75 runner plan changed')
        return dict(plan, methods=tuple(dict(m) for m in plan['methods']))

    for name, value in (('ROOT', experiment.ROOT), ('EX', experiment.EX), ('MODEL', experiment.MODEL),
        ('CONFIRMATION', Path(manifest)), ('CONFIRMATION_SHA256', sha_file(manifest)), ('config', experiment.config),
        ('budget', experiment.budget), ('save', experiment.save), ('prediction_reference', experiment.prediction_reference)):
        bindings.set(old, name, value)
    for name, value in (('FRESH_IDS', ids), ('execution_plan', execution_plan), ('request_plan', request_plan),
        ('result_path', path), ('cpu_memory_after_request', memory), ('validate_saved', validate),
        ('native_export', export), ('ranked_history', ranked), ('multihop', direct_scope), ('policy', policy)):
        bindings.set(runner, name, value)
    bindings.set(old_cache, 'installed', resident_layout)
    bindings.set(local_prediction, 'prepare_context', prepare)
    bindings.set(counter, 'native_counter_capture', capture)
    error = None
    try:
        with memory_target():
            result = runner.run(phase, lease, plan=plan, optimization_scopes=candidate)
        require(controller is not None, 'No formal p75 requests completed')
        return result
    except BaseException as caught:
        error = caught
        raise
    finally:
        try:
            if controller is not None:
                controller.__exit__(None if error is None else type(error), error,
                                    None if error is None else error.__traceback__)
                atomic_json(destination/'maintenance.json', dict(passed=error is None,
                    gc=controller.summary(), worker_wall_ms=(time.perf_counter_ns()-started_worker)/1e6))
        finally:
            bindings.close()
