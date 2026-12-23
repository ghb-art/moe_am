"""Same-bank Direct reference/native comparison over the retained model runner.

Diagnostic-only reuse of the latest native Direct lead3 path. Top6 changes
only the eligible prefetch prefix. The original blocking-Event D2H, source0
shim, single-search CPU math, cache and native model remain unchanged.
Importing this module performs no compilation, model load or CUDA work.
"""
from contextlib import contextmanager
from pathlib import Path
import gc
import time

from .common import atomic_json, read_json, sha_file
from .prefetch_stable_runtime import Bindings
from .direct_top6_readiness_bench import request_plan
from .prefetch_fair_gc import RequestGC
from .prefetch_lossless_log import decode
from .prefetch_direct_bench_runtime import preparation_hooks, ComposeAudit


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def readiness_entry_scope():
    """Allow only this CPU-checkpoint diagnostic in the same native coverage scope.

    This does not enable a GPU-clock diagnostic or change its native hook.
    The scope keeps its original source proof and explicitly binds this adapter.
    """
    import ast, inspect, textwrap
    from contextlib import contextmanager
    from . import prefetch_entry_coverage as original
    source=textwrap.dedent(inspect.getsource(original.installed))
    old="kind in ('smoke','warmup','timing')"
    new="kind in ('smoke','warmup','timing','diagnose')"
    require(source.count(old)==1, 'Original entry kind validation changed')
    changed=source.replace(old,new,1)
    require(ast.dump(ast.parse(changed.replace(new,old,1)))==ast.dump(ast.parse(source)),
        'Readiness kind adapter changed native coverage')
    namespace=dict(original.installed.__wrapped__.__globals__)
    exec(compile(changed,__file__+'<readiness-kind-only>','exec'),namespace)
    copied=namespace['installed']
    @contextmanager
    def scope(*,kind,enabled=True,prepared=None):
        with copied(kind=kind,enabled=enabled,prepared=prepared) as proof:
            if proof is not None:
                proof.update(readiness_CPU_checkpoint_kind_adapter=True,
                    readiness_kind_adapter_source_path=__file__,
                    readiness_kind_adapter_source_sha256=sha_file(__file__),
                    readiness_kind_only_AST_reversion_verified=True)
            yield proof
    return scope


def default_modes(plan):
    require(plan['depth'] == 3 and plan['rounds'] == 1
        and plan['methods'] == [dict(name='native',lead=3,k=6,candidate=True)]
        and plan['diagnose'] and not plan['profile'], 'Only latest Direct lead3/Top6 readiness diagnostics')
    return {'native': False}


class NativeCalls:
    """Smoke-only actual entry counts; no extra prediction or Gate call."""
    def __init__(self, native, variant):
        self.native, self.variant = native, variant
        self.counts = dict(match=0, route=0, direct_complete=0, publish_completed=0, close_values=0)
        self.before_retirement = self.after_retirement = None

    def __getattr__(self, name):
        return getattr(self.native, name)

    def match(self, *args):
        require(self.variant == 'reference', 'Native Direct must not call match from Python')
        result = self.native.match(*args); self.counts['match'] += 1
        return result

    def route(self, *args):
        require(self.variant == 'reference', 'Native Direct must not call route from Python')
        result = self.native.route(*args); self.counts['route'] += 1
        return result

    def direct_complete(self, *args):
        require(self.variant == 'native', 'Reference Direct cannot invoke the new native entry')
        result = self.native.direct_complete(*args); self.counts['direct_complete'] += 1
        return result

    def publish_completed(self, *args):
        require(self.variant == 'native', 'Reference Direct cannot publish native value handles')
        result = self.native.publish_completed(*args); self.counts['publish_completed'] += 1
        return result

    def close_values(self, *args):
        require(self.variant == 'native', 'Reference Direct cannot close native value handles')
        self.before_retirement = dict(self.native.metadata_summary())
        result = self.native.close_values(*args); self.counts['close_values'] += 1
        self.after_retirement = dict(self.native.metadata_summary())
        return result


class ForcedHistory:
    """Forward the real smoke flag despite the retained runner's default arg.

    Formal requests acquire no counter proxy or native metadata snapshots.
    This wrapper and PacketHistory borrow one bank; neither copies its values.
    """
    def __init__(self, history, *, audit, variant):
        self.history, self.audit, self.variant = history, audit, variant
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.history, name)

    def for_request(self, record, *, audit=False):
        request = self.history.for_request(record, audit=self.audit)
        if self.audit:
            counted = NativeCalls(request.native, self.variant)
            request.native = counted; self.calls.append(counted)
        return request


class FiniteCalls:
    def __init__(self, module, expected_vectors=52):
        self.module, self.calls, self.vectors = module, 0, {}
        self.expected_vectors = expected_vectors

    def finite_batch(self, values):
        result = self.module.finite_batch(values)
        self.calls += 1; self.vectors[len(values)] = self.vectors.get(len(values), 0) + 1
        return result


def audit_summary(wrapped, *, steps, composer=None, finite=None):
    """Read actual smoke counters only after original actor/request retirement."""
    require(wrapped.audit and len(wrapped.calls) == 1, 'Expected one audited real Direct request')
    counter = wrapped.calls[0]; counts = dict(counter.counts); forecasts = 25 * steps
    if wrapped.variant == 'reference':
        require(counts == dict(match=forecasts, route=forecasts, direct_complete=0,
            publish_completed=0, close_values=0), 'Reference actual call counts differ')
        require(composer is not None, 'Reference composition calls were not measured')
        result = dict(match=counts['match'], route=counts['route'], compose=composer.calls,
            composition_path_lengths=dict(composer.lengths))
    else:
        require(counts == dict(match=0, route=0, direct_complete=forecasts,
            publish_completed=steps, close_values=1), 'Native actual external entry counts differ')
        before, after = counter.before_retirement, counter.after_retirement
        require(isinstance(before, dict) and isinstance(after, dict)
            and not before['closed'] and before['published_tokens'] == steps
            and before['online_tensor_handles'] == 52 * steps
            and after['closed'] and after['online_tensor_handles'] == after['offline_tensor_handles'] == 0,
            'Native real value handles were not published/retired exactly once')
        require(all(after[name] == expected for name, expected in (
            ('actual_audit_direct_calls', forecasts), ('actual_audit_match_calls', forecasts),
            ('actual_audit_route_calls', forecasts), ('actual_audit_publish_calls', steps),
            ('actual_audit_close_calls', 1))), 'Internal actual audited native calls differ')
        result = dict(direct_complete=counts['direct_complete'], publish_completed=counts['publish_completed'],
            close_values=counts['close_values'], metadata_before_retirement=before, metadata_after_retirement=after)
    require(finite is not None and finite.calls == max(0, steps - 1)
        and finite.vectors == ({finite.expected_vectors: steps - 1} if steps > 1 else {}),
        'Direct real-history finite batch width differs from its explicit D1/D2/D3 plan')
    result.update(forecasts=forecasts, intermediate_gate_calls=0, actual_native_calls_counted=True,
        finite_commit_calls=finite.calls, finite_commit_vectors=dict(finite.vectors))
    return result


def variant_proof(raw, *, method, steps, audit):
    """Additional implementation evidence; native/generation checks are retained."""
    info = raw.get('candidate_optimization')
    if not method['lead']:
        require(info is None, 'Pure LRU acquired a prediction implementation')
        return
    name = method['name']
    require(name in ('reference', 'native') and isinstance(info, dict)
        and info['mechanism'] == 'same_row_direct_path' and info['direct_variant'] == name
        and info['compact_projection'] and info['finite_commit']
        and info['native_composer'] and info['additional_GPU_history_storage_bytes'] == 0,
        'Direct implementation identity or shared math differs')
    require(info['native_module'] == ('moe_cpu_direct_complete_v1' if name == 'reference' else 'moe_cpu_direct_compose_finite_v1')
        and info['composed_state_finite_backend'] == ('ATen_isfinite_all_item' if name == 'reference' else 'native_bit_scan')
        and isinstance(info['module_build_sha256'], str) and len(info['module_build_sha256']) == 64,
        'Actual one-entry finite module identity missing')
    preparation = info['preparation']
    require(preparation['rekey_calls'] == preparation['prepare_context_calls'] == 1
        and preparation['resident_depth'] == method['lead'] and preparation['history_requests'] == 50
        and preparation['history_rows'] == 3150 and preparation['storage_unchanged']
        and preparation['post_ranked_compact_binding'] and preparation['first_history_shared_and_unused']
        and preparation['native_history_view_shared'] and preparation['new_GPU_history_storage_bytes'] == 0,
        'Direct implementations do not share the once-prepared full50 bank')
    inventory = preparation['native_history_inventory']
    require(inventory['original_key_and_value_bank_shared'] and inventory['original_history_rows'] == 3150
        and inventory['lead'] == method['lead'] and inventory['online_handle_capacity'] == 64 * 52
        and all(inventory[key] == 0 for key in ('additional_history_payload_bytes',
            'additional_weight_payload_bytes', 'additional_GPU_storage_bytes')),
        'Native Direct allocated a second history/weight/GPU bank')
    bridge = info['live_bridge']
    require(bridge['lead'] == method['lead'] and bridge['requests'] == bridge['retired'] == 1
        and bridge['drained'] and bridge['matcher_calls_per_prediction'] == 1
        and bridge['intermediate_gate_calls'] == 0, 'Original Direct packet bridge did not retire')
    if audit:
        actual = info['actual_native_audit']; require(isinstance(actual, dict), 'Smoke lacks actual native calls')
        vectors = {int(key): value for key, value in actual['finite_commit_vectors'].items()}
        require(actual['forecasts'] == 25 * steps and actual['actual_native_calls_counted']
            and actual['intermediate_gate_calls'] == 0
            and actual['finite_commit_calls'] == max(0, steps - 1)
            and vectors == ({50 if method['lead'] == 1 else 52: steps - 1} if steps > 1 else {}),
            'Smoke finite/forecast coverage differs')
        if name in ('reference', 'native'):
            require(actual['direct_complete'] == 25 * steps and actual['publish_completed'] == steps
                and actual['close_values'] == 1, 'Native one-entry lifecycle differs')
            before, after = actual['metadata_before_retirement'], actual['metadata_after_retirement']
            require(before['published_tokens'] == steps and before['online_tensor_handles'] == 52 * steps
                and not before['closed'] and after['closed']
                and after['online_tensor_handles'] == after['offline_tensor_handles'] == 0,
                'Native borrowed true values remained live')
            require(all(after[key] == count for key, count in (
                ('actual_audit_direct_calls', 25 * steps), ('actual_audit_match_calls', 25 * steps),
                ('actual_audit_route_calls', 25 * steps), ('actual_audit_publish_calls', steps),
                ('actual_audit_close_calls', 1))), 'Saved native internal call evidence differs')
    else:
        require(info['actual_native_audit'] is None, 'Formal request contains native counter/metadata probes')
    # The old public validator fixes its selector to stream/event. This is an
    # explicit validation-only alias; actual method names remain untouched.
    from .prefetch_input_event_report import input_proof
    input_proof(dict(raw, method='event'), enabled=True)


def strict_reference(value, method, reference):
    """Outside timing: D1 must also retain ranked IDs and its actual one-row score."""
    if not method['lead']:
        return
    rows = value['prediction_events']
    seen = set()
    for row in rows:
        key = row['step'], row['layer']
        require(key not in seen and key in reference, 'Missing/duplicate Direct event reference')
        seen.add(key); want = reference[key]
        require(row['candidate'] == want['candidate'] and row['fallback_reason'] == want['fallback_reason']
            and row['ids'] == want['predicted_experts'] and row['source_layer'] == want['source_layer']
            and row['distance'] == want['distance'] and row['max_lead'] == want['max_lead']
            and list(row['hop_records']) == list(want.get('hops', want.get('hop_records', ()))),
            'Actual Direct candidate/score/ranked IDs/source differs from old CPU event')
    require(len(seen) == 25 * value['decode_steps'], 'Incomplete Direct event identity coverage')


def validate_saved(raw, *, steps, method, depth, reference, truth, audit):
    from .prefetch_fused_grid_report import validate_request
    value = decode(raw)
    result = validate_request(value, steps=steps, method=method, depth=depth,
        reference=reference, truth=truth, audit=audit)
    variant_proof(value, method=method, steps=steps, audit=audit)
    strict_reference(value, method, reference)
    return result


def run(phase, lease, *, experiment, plan, manifest):
    from . import prefetch_fused_grid as old, prefetch_fused_grid_gpu as runner
    from . import cpu_executor_system as counter, local_prediction_current as local_prediction
    from .cpu_projection_compact import load as compact_load
    from .cpu_finite_commit import load as finite_load
    from .cpu_direct_lookahead import load as composer_load, make_history
    from .cpu_direct_complete import DirectCompleteHistory
    from .cpu_direct_compose_finite import load as finite_complete_load
    from .cpu_klook_core import _ConfiguredModule
    from .cpu_direct_lookahead_stage import _storage
    from .prefetch_compose_finite_live import installed as live, prepare as live_prepare
    from .prefetch_input_event import load as event_load
    from .prefetch_input_event_runtime import event_scope
    from .prefetch_entry_coverage import prepare as entry_prepare

    worker_started = time.perf_counter_ns(); cfg = experiment.config(); modes = default_modes(plan)
    require(gc.isenabled(), 'All three arms require the original automatic GC policy')
    fresh = read_json(manifest); ids = tuple(fresh['request_ids']); depth = plan['depth']
    require(len(ids) == len(set(ids)) == 10 and ids == tuple(row['id'] for row in fresh['requests'])
        and 'gsm8k:test:203' in ids, 'Same fixed10 including203 required')
    started = time.perf_counter_ns(); compact = compact_load()
    finite = finite_load(experiment.STABLE_EX / 'cpu_finite/native')
    composer = composer_load(experiment.CPU_EX / 'native')
    complete = finite_complete_load(experiment.CPU_COMPLETE_EX / 'native')
    event = event_load(experiment.EVENT_BUILD); entry = entry_prepare()
    live_prepare()  # Worker-only Python result-log preparation, outside all request timers.
    entry_scope = readiness_entry_scope()
    helper_setup_ms = (time.perf_counter_ns() - started) / 1e6
    destination = experiment.ROOT / phase; bindings = Bindings(); current = {}; controller = None
    previous_counter, previous_path = counter.native_counter_capture, runner.result_path
    previous_memory, previous_validate, previous_export = runner.cpu_memory_after_request, runner.validate_saved, runner.native_export
    prepared, prepare, ranked_original = preparation_hooks(local_prediction.prepare_context, runner.ranked_history,
        depth=depth, compact=compact, finite=finite, composer=composer, make_history=make_history,
        configured_module=_ConfiguredModule, storage=_storage, identity=cfg['identity'],
        save_proof=lambda proof: None)

    def ranked(ctx):
        ranked_original(ctx)
        require('native' not in prepared, 'Native Direct view was prepared twice')
        before = _storage(prepared['base'])
        prepared['native'] = DirectCompleteHistory(prepared['history'], complete)
        require(prepared['native'].base is prepared['base'] and _storage(prepared['base']) == before,
            'Native Direct constructed a second history bank')
        prepared['proof'].update(native_history_view_shared=True,
            native_history_inventory=prepared['native'].inventory())
        atomic_json(destination / 'direct_preparation.json', prepared['proof'])

    @contextmanager
    def candidate(ctx, lead):
        name = current['method']['name']
        require(lead == depth and name in ('reference', 'native') and ctx.cpu_history is prepared['base'],
            'Direct candidate crossed method/bank/layout')
        info = dict(mechanism='same_row_direct_path', direct_variant=name, compact_projection=True,
            finite_commit=True, native_composer=True, preparation=dict(prepared['proof']),
            additional_GPU_history_storage_bytes=0, actual_native_audit=None, input_event=None,
            native_module='moe_cpu_direct_complete_v1' if name == 'reference' else 'moe_cpu_direct_compose_finite_v1',
            module_build_sha256=cfg['reference_cpu_build_sha256'] if name == 'reference' else cfg['cpu_build_sha256'],
            composed_state_finite_backend='ATen_isfinite_all_item' if name == 'reference' else 'native_bit_scan')
        current['direct_info'] = info
        try:
            # The retained grid calls multihop only for lead>=2. D1 must enter
            # the actual history/actor scope here, after Borrowed/direct inputs.
            if lead == 1:
                with direct_scope(ctx, lead):
                    yield info
            else:
                yield info
            require(info.get('live_bridge', {}).get('drained'), 'Direct bridge did not drain')
        finally:
            current.pop('direct_info', None)

    @contextmanager
    def direct_scope(ctx, lead):
        name, audit = current['method']['name'], bool(current['audit'])
        require(lead == depth and name in ('reference', 'native') and 'direct_info' in current,
            'Direct packet adapter crossed its current request')
        history = prepared[name]
        wrapped = ForcedHistory(history, audit=audit, variant='native')
        counted = None
        finite_counted = FiniteCalls(finite, 50 if depth == 1 else 52) if audit else None
        if audit:
            prepared['history'].finite = finite_counted
            if counted is not None: prepared['history'].composer = counted
        info = current['direct_info']; bridge = None
        try:
            # Event must see genuine BorrowedArena, before the source0 adapter
            # temporarily installs its FirstArenaView. Reverse exit restores it.
            with event_scope(ctx, enabled=True, module=event) as transport:
                info['input_event'] = transport
                with live(ctx, wrapped) as bridge:
                    yield bridge
                info['live_bridge'] = dict(bridge)
            if audit:
                steps = ctx.last_gpu_actor.residual.last_step + 1
                info['actual_native_audit'] = audit_summary(wrapped, steps=steps, composer=counted, finite=finite_counted)
        finally:
            prepared['history'].finite, prepared['history'].composer = finite, composer
            wrapped.calls.clear()
            if bridge is not None: info['live_bridge'] = dict(bridge)

    def path(root, selected_phase, row):
        nonlocal controller
        current.clear(); current.update(row)
        if row['kind'] == 'timing' and controller is None:
            controller = RequestGC(method_modes=modes); controller.__enter__()
        return previous_path(root, selected_phase, row)

    @contextmanager
    def native_capture():
        if current.get('kind') != 'timing':
            with previous_counter(): yield
        else:
            with controller.request_scope(method=current['method']['name'], request_id=current['item']['id']):
                with previous_counter(): yield

    @contextmanager
    def native_export():
        with previous_export() as capture:
            with entry_scope(kind=current['kind'], prepared=entry) as proof:
                yield capture
        current['native_entry_coverage'] = dict(proof)

    def memory():
        value = previous_memory()
        value['gc_policy'] = dict(name='original_auto_all', automatic_gc_enabled=gc.isenabled(),
            threshold=list(gc.get_threshold()), forced_collection_per_request=False,
            natural_gc_cost_included_in_wall=True, natural_gc_time_ms=None)
        if current.get('kind') == 'timing':
            timing = controller.last_timing
            require(timing and timing['method'] == current['method']['name']
                and timing['request_id'] == current['item']['id'] and timing['managed'] is False,
                'Default-GC service timing crossed request ownership')
            value['service_timing'] = dict(timing)
        return value

    def validate(value, row, identity, actual_depth, reference, slot_count):
        value = decode(value)
        # Only the live result receives the actually completed common scope.
        # Previously saved archives must already contain their original proof.
        if ('native_entry_coverage' not in value and current.get('native_entry_coverage') is not None
                and (value.get('id'), value.get('method'), value.get('grid_kind'), value.get('round')) ==
                    (current['item']['id'], current['method']['name'], current['kind'], current['repeat'])):
            value['native_entry_coverage'] = current['native_entry_coverage']
        result = previous_validate(value, row, identity, actual_depth, reference, slot_count)
        variant_proof(value, method=row['method'], steps=value['decode_steps'], audit=row['audit'])
        strict_reference(value, row['method'], reference)
        require(value.get('native_entry_coverage', {}).get('coverage_passed') is True,
            'Common native entry/I64 coverage evidence missing')
        return result

    for name, value in (('ROOT', experiment.ROOT), ('EX', experiment.EX), ('MODEL', experiment.MODEL),
        ('CONFIRMATION', Path(manifest)), ('CONFIRMATION_SHA256', sha_file(manifest)), ('config', experiment.config),
        ('budget', experiment.budget), ('save', experiment.save), ('prediction_reference', experiment.prediction_reference)):
        bindings.set(old, name, value)
    for name, value in (('FRESH_IDS', ids), ('request_plan', request_plan), ('result_path', path),
        ('cpu_memory_after_request', memory), ('validate_saved', validate), ('native_export', native_export),
        ('ranked_history', ranked), ('multihop', direct_scope)):
        bindings.set(runner, name, value)
    bindings.set(local_prediction, 'prepare_context', prepare)
    bindings.set(counter, 'native_counter_capture', native_capture)
    exception = None
    try:
        result = runner.run(phase, lease, plan=plan, optimization_scopes=candidate)
        require(controller is None and result['formal_requests'] == 0, 'Diagnostics must not run a formal timing segment')
        return result
    except BaseException as error:
        exception = error; raise
    finally:
        try:
            if controller is not None:
                controller.__exit__(None if exception is None else type(exception), exception,
                    None if exception is None else exception.__traceback__)
                summary = controller.summary()
                require(summary['gc_state_restored'] and summary['managed_by_method'] == modes
                    and summary['tail_maintenance'] is None, 'Default GC policy did not restore')
                atomic_json(destination / 'maintenance' / (str(time.time_ns()) + '.json'),
                    dict(passed=exception is None, identity=cfg['identity'], gc=summary,
                        worker_wall_ms=(time.perf_counter_ns() - worker_started) / 1e6,
                        CPU_helper_setup_ms=helper_setup_ms, gc_policy='original_auto_all',
                        scope='All three methods retain original automatic GC. One common post-warmup full collection; no per-request forced collection. Actual bindings, request drain and cleanup remain in service. One-time model/helper/key preparation and writing are outside service.'))
        finally:
            bindings.close()
