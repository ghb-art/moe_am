"""Current-path five-arm diagnostic; importing never builds or runs a model.

The capture arms produce real input packets, never fabricated predictions.
The math arm delivers genuine CPU IDs but omits the scheduler handoff.
"""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import ast
import gc
import hashlib
import inspect
import struct
import textwrap
import time

from .common import atomic_json, read_json, sha_file
from .prefetch_stable_runtime import Bindings, optimizations

METHODS = (('demand',0,0,False), ('hooks',1,4,True), ('copy',1,4,True),
           ('math',1,4,True), ('prefetch',1,4,True))
CAPTURE = ('hooks','copy')
MATH = ('math','prefetch')
REQUEST_IDS = ('gsm8k:test:464','gsm8k:test:203')


def require(ok, why):
    if not ok:raise RuntimeError(why)


def has_math(method):return method['name'] in MATH


def validate_plan(phase, plan):
    require(phase == 'diagnose' and plan['depth'] == 1 and plan['rounds'] == 3
        and plan['smokes'] and plan['warmups'] and not plan['profile'] and not plan['diagnose']
        and plan['methods'] == [dict(name=n,lead=l,k=k,candidate=c) for n,l,k,c in METHODS],
        'Exactly five diagnostic arms, two requests and three rounds required')
    return plan


def request_plan(plan, items):
    import random
    require(tuple(item['id'] for item in items) == REQUEST_IDS, 'Keep both fixed requests including203')
    rows = [dict(kind='smoke',item=item,method=method,maximum=9,audit=True,repeat=0)
        for item in items for method in plan['methods']]
    rows += [dict(kind='warmup',item=items[0],method=method,maximum=9,audit=True,repeat=0)
        for method in plan['methods']]
    order = list(plan['methods'])
    random.Random(17).shuffle(order)
    for repeat in range(3):
        for index,item in enumerate(items):
            shift = (2*repeat+index)%5
            rows += [dict(kind='timing',item=item,method=method,maximum=65,audit=False,repeat=repeat)
                for method in order[shift:]+order[:shift]]
    return rows


def _derive(function, replacements, filename, namespace):
    original = textwrap.dedent(inspect.getsource(function))
    changed = original
    for before,after in replacements:
        require(changed.count(before) == 1, 'Expected one declared diagnostic adaptation: '+before[:70])
        changed = changed.replace(before,after,1)
    restored = changed
    for before,after in reversed(replacements):
        require(restored.count(after) == 1, 'Ambiguous diagnostic adaptation')
        restored = restored.replace(after,before,1)
    require(ast.dump(ast.parse(restored),include_attributes=False) == ast.dump(ast.parse(original),include_attributes=False),
        'Undeclared request/model/cache change')
    exec(compile(changed,filename,'exec'),namespace)
    return namespace[function.__name__]


def prepare_capture_request():
    """Four declared omissions from the short original request, no fake core."""
    from . import prefetch_fused_live as original
    from .prefetch_postcopy_live import REQUEST_SHA256
    require(sha_file(original.__file__) == REQUEST_SHA256, 'Frozen real request changed')
    edits = (
        ('request=ctx.cpu_history.for_request(record)\n        predictor=CpuSinkRequest(request,ctx.sink,rid,audit_callback=compare if audit else None)',
         'predictor=None  # Diagnostic capture has no CPU request, forecast or ID sink.'),
        ('request.end_request();ctx.release();arb=ctx.sink.arbiter', 'ctx.release();arb=ctx.sink.arbiter'),
        ('gate_events=ctx.sink.release(expected_predictions=steps*25)', 'gate_events=ctx.sink.release(expected_predictions=0)'),
        ('native_audit.smoke_checks!=wanted or audit_count!=steps*25', 'native_audit.smoke_checks!=wanted or audit_count!=0'),
    )
    return _derive(original._run,edits,__file__+'<capture-request>',dict(original._run.__globals__))


@contextmanager
def math_without_handoff(ctx):
    """Retain real ID consumption; never call Arbiter.submit or form intents."""
    from .local_prefetch_13g_runtime_v2 import EngineBridgeSink
    target = ctx.sink
    require(isinstance(target,EngineBridgeSink), 'Actual persistent bridge required')
    before_call,before_release = EngineBridgeSink.__call__,EngineBridgeSink.release
    proof = dict(enabled=True,mechanism='real_CPU_ID_sink_without_scheduler_handoff',
        arbiter_submit_executed=False,scheduled_prediction_events=None,prefetch_intents=None,
        delivered_CPU_ID_sets=None,drained=False)
    def deliver(sink,metadata,ids):
        if sink is not target:return before_call(sink,metadata,ids)
        request = sink._bound()
        require(request.mode == 'prefetch' and not request.model_retired
            and metadata.get('request_id') == request.request_id, 'Stale/foreign real CPU delivery')
        sink.inner(metadata,ids)
    def release(sink,expected_predictions):
        if sink is not target:return before_release(sink,expected_predictions)
        require(type(expected_predictions) is int and expected_predictions > 0 and expected_predictions%25 == 0,
            'Real predicted CPU IDs require complete target coverage')
        sink.inner.check_complete(expected_predictions//25,expected=expected_predictions)
        proof['delivered_CPU_ID_sets'] = sink.inner.count
        result = before_release(sink,0)
        require(not result, 'Omitted scheduler handoff fabricated gate prediction records')
        proof['drained'] = True
        return result
    EngineBridgeSink.__call__,EngineBridgeSink.release = deliver,release
    try:
        yield proof
        require(proof['drained'], 'Real CPU ID sink did not completely retire')
    finally:EngineBridgeSink.__call__,EngineBridgeSink.release = before_call,before_release


@contextmanager
def hooks_event_binding(ctx, module):
    """Install the same prepare binding; no Copier or producer wait is used."""
    from . import prefetch_input_event as event
    pool = ctx.background_pool
    previous = getattr(pool,'_input_event_completion',None)
    proof = dict(enabled=True,installed_for_common_binding=True,used_for_D2H=False,
        actual_D2H_completion_waits=0,actual_Copier_constructed=False,
        one_initialization_per_worker=True,initialization_this_scope=previous is None,drained=False)
    with event.installed(ctx,module=module) as completion:
        proof['actual_completion_handle'] = int(completion.cuda_event)
        proof['actual_input_stream'] = int(pool.stream.cuda_stream)
        yield proof
        require(not hasattr(pool,'_direct_input_copier'), 'Hooks-only performed native D2H')
    require(getattr(pool,'_input_event_completion',None) is completion, 'Worker Event owner lost')
    proof['drained'] = True


@contextmanager
def copy_source_audit(ctx, record):
    """Smoke-only bit audit of actually completed CPU rows; no prediction."""
    from .cpu_background_actor import InputSlots
    original = InputSlots.prepare
    proof = dict(enabled=record is not None,actual_vectors=0 if record is not None else None,drained=False)
    if record is None:
        yield proof
        proof['drained'] = True
        return
    pool = ctx.background_pool
    def prepare(current,packet):
        original(current,packet)
        if current is not pool or packet.kind == 'begin':return
        import torch
        target = packet.layer if packet.kind == 'predict' else 27
        expected = (('m',record['ffn'][packet.step,target-2]),('a',record['a'][packet.step,target-1]))
        if target == 2:expected += (('z',record['router_residual'][packet.step,0]),)
        for name,want in expected:
            got = getattr(packet,name)
            require(got.device.type == want.device.type == 'cpu' and got.dtype == want.dtype == torch.bfloat16
                and torch.equal(got.reshape(-1).view(torch.int16),want.reshape(-1).view(torch.int16)),
                'Completed diagnostic D2H input differs from actual native source')
            proof['actual_vectors'] += 1
    InputSlots.prepare = prepare
    try:
        yield proof
        proof['drained'] = True
    finally:InputSlots.prepare = original


@contextmanager
def prediction_scope(ctx,lead,audit_record,*,method,audit,modules,cpu,prepared,experiment):
    from .prefetch_input_event_runtime import event_scope
    from .prefetch_path_capture import installed as capture_scope
    from .prefetch_postcopy_live import installed as post_scope
    name = method['name']
    require(lead == 1 and name != 'demand' and (audit_record is not None) is audit,
        'Explicit diagnostic role and smoke-only evaluator required')
    with ExitStack() as stack:
        if name in CAPTURE:
            event = stack.enter_context(hooks_event_binding(ctx,modules['event']) if name == 'hooks'
                else event_scope(ctx,enabled=True,module=modules['event']))
            capture = stack.enter_context(capture_scope(ctx,mode=name,prepared=prepared['capture']))
            source = stack.enter_context(copy_source_audit(ctx,audit_record)) if name == 'copy' else None
            yield dict(capture=capture,input_event=event,copy_source_audit=source,
                postcopy=None,math_without_handoff=None,original_CPU_vector_views=True)
            return
        require(name in MATH, 'Unknown isolation role')
        reference = ctx.cpu_history.native_module if audit else None
        proof = stack.enter_context(optimizations(ctx,lead,execution=experiment.STABLE_EX,enabled=True,
            audit=False,compact_module=modules['compact'],finite_module=modules['finite']))
        proof['ranked_gate_smoke'] = proof['first_complete'] = None
        proof['input_event'] = stack.enter_context(event_scope(ctx,enabled=True,module=modules['event']))
        proof['postcopy'] = stack.enter_context(post_scope(ctx,module=modules['route_finite'],cpu_evidence=cpu,
            audit=audit,source_record=audit_record,reference_module=reference,prepared=prepared['post']))
        proof['finite_commit_backend'] = 'postcopy_native'
        proof['route_finite'] = dict(enabled=True,native_module=modules['route_finite'].__name__,
            checks='Original composed-state then logits predicates; no numerical/order/fallback change')
        proof['input_publication'] = 'original_CPU_vector_views'
        proof['math_without_handoff'] = stack.enter_context(math_without_handoff(ctx)) if name == 'math' else None
        yield proof


def validate_actor(actor,method,active,original,checker,result,audit):
    require(active is original and checker is None, 'No old Python residual wrapper executes in these roles')
    if method['name'] in CAPTURE:
        capture = result['queue']['capture']
        require(actor.closed and not actor.worker.is_alive() and actor.error is None
            and not result['prediction_events'] and capture['no_prediction'] and capture['forecasts'] is None
            and capture['native_core_calls'] is None and capture['actual_tokens'] == result['decode_steps'],
            'Capture consumer/protocol did not retire; never fabricate prediction success')
        return
    from .prefetch_postcopy_gpu import validate_residual_actor
    # Only this predicate is rebound: actual native type/counters remain exact.
    from types import FunctionType
    check = FunctionType(validate_residual_actor.__code__,dict(validate_residual_actor.__globals__,is_post=has_math))
    check(actor,method,active,original,checker,result,audit)


def residual_calls(result,method,checker,audit):
    return result['queue']['postcopy_core']['audit_native_residual_calls'] if has_math(method) else None


def isolation_summary(result,method):
    name, steps = method['name'],result['decode_steps']
    return dict(schema='moe_current_path_isolation_v1',diagnostic_only=True,role=name,
        observer_publish_executed=name != 'demand',D2H_executed=name in ('copy',)+MATH,
        CPU_math_executed=has_math(method),scheduler_handoff_executed=name == 'prefetch',
        prediction_reference_checks=25*steps if has_math(method) else None,
        CPU_ID_ready_endpoint_applicable=has_math(method),predicted_expert_quality_applicable=has_math(method),
        gate_slack_applicable=name == 'prefetch',no_future_truth_read_for_prediction=True)


def adapted_runner(**overrides):
    from . import prefetch_fused_grid_gpu as original
    from .prefetch_postcopy_gpu import GRID_SHA
    require(sha_file(original.__file__) == GRID_SHA, 'Frozen shared native runner changed')
    edits = (
        ('checker = ResidualCallAudit(residual_module) if audit and lead else None', 'checker = None  # No old residual entry in finite/capture diagnostics.'),
        ('optimization_scopes(ctx, lead)', 'optimization_scopes(ctx, lead, record if audit else None)'),
        ('prediction.enter_context(evaluator(record, enabled=audit))', 'prediction.enter_context(evaluator(record, enabled=False))'),
        ('prediction.enter_context(native_residual(enabled=True,', 'prediction.enter_context(native_residual(enabled=False,'),
        ('prediction.enter_context(actor_cleanup())', 'prediction.enter_context(actor_cleanup(enabled=has_math(method)))'),
        ("if active_accept is original_accept:\n                                        raise ValueError('Native CPU residual fusion was not actually installed')",
         "require(active_accept is original_accept, 'Diagnostic unexpectedly installed old accept wrapper')"),
        ("if (type(ctx.last_gpu_actor.residual).accept is not active_accept\n                                            or ctx.last_gpu_actor.worker.is_alive()):\n                                        raise ValueError('Native CPU residual actor binding/drain differs')\n                                    if checker is not None and checker.calls != 25 * result['decode_steps']:\n                                        raise ValueError('Native CPU residual helper did not cover every source')",
         'validate_actor(ctx.last_gpu_actor, method, active_accept, original_accept, checker, result, audit)'),
        ('native_residual_binding_verified=True)', 'native_residual_binding_verified=has_math(method))'),
        ('native_residual_enabled=bool(lead), native_residual_audit_calls=None if checker is None else checker.calls,',
         "native_residual_enabled=has_math(method), native_residual_audit_calls=residual_calls(result,method,checker,audit),\n                            residual_mechanism='postcopy_native' if has_math(method) else 'not_executed',\n                            old_residual_python_binding_executed=False,"),
        ('prediction_distance=lead or None, prefetch_score_order=bool(lead),',
         "prediction_distance=1 if has_math(method) else None, prefetch_score_order=method['name']=='prefetch',"),
        ("performance_comparison=row['kind'] == 'timing',", "performance_comparison=False, isolation_measurement=row['kind']=='timing',"),
        ("result['profiling'] = None if profile_result is None else dict(profile_result)",
         "result['profiling'] = None if profile_result is None else dict(profile_result)\n                    result['path_isolation'] = isolation_summary(result,method)"),
    )
    namespace = dict(original.run.__globals__,require=require,has_math=has_math,validate_actor=validate_actor,
        residual_calls=residual_calls,isolation_summary=isolation_summary,**overrides)
    return _derive(original.run,edits,__file__+'<same-native-isolation>',namespace)


def validate_saved(raw,row,identity,depth,reference,slot_count):
    """Immediate protocol checks; report independently checks raw native truth."""
    name, steps = row['method']['name'],raw['decode_steps']
    require(raw['grid_identity'] == identity and raw['id'] == row['item']['id'] and raw['method'] == name
        and raw['grid_kind'] == row['kind'] and raw['round'] == row['repeat'] and depth == 1 and slot_count == 310
        and raw['expert_slots'] == 310 and raw['resident_layers'] == [1] and raw['resident_layer1']
        and 0 < steps <= row['maximum']-1 and raw['profiling'] is raw['prefetch_readiness'] is None
        and raw['performance_comparison'] is False and raw['isolation_measurement'] is (row['kind'] == 'timing')
        and raw['path_isolation'] == isolation_summary(raw,row['method']), 'Foreign diagnostic request or scope')
    ids = raw['native_expert_ids']
    require(len(ids) == steps and all(len(token) == 26 and all(len(layer) == len(set(layer)) == 6
        and all(type(e) is int and 0 <= e < 64 for e in layer) for layer in token) for token in ids),
        'Full native26-layer I64 geometry required')
    data = struct.pack('<'+'q'*(steps*156),*(e for token in ids for layer in token for e in layer))
    require(hashlib.sha256(data).hexdigest() == raw['native_expert_sha256'], 'Actual raw I64 SHA changed')
    transfers = raw['transfers'];native = raw['native_h2d']
    require(native['submissions'] == len(transfers) and native['copier_handles'] == 1
        and all(r['layer'] > 1 and r['completion_event_count'] == 2 for r in transfers),
        'Actual resident/native-copy coverage changed')
    if name != 'prefetch':
        require(not raw['gate_events'] and all(t['kind'] == 'demand' for t in transfers),
            'Omitted scheduler unexpectedly recorded predictions or submitted speculative copies')
    if name in CAPTURE:
        proof = raw['candidate_optimization']['capture']
        require(not raw['prediction_events'] and raw['audit_checks'] == 0 and not raw['native_residual_enabled']
            and proof['mode'] == name and proof['no_prediction'] and proof['forecasts'] is None
            and proof['native_core_calls'] is None and proof['drained'] and proof['actor_closed']
            and proof['actual_tokens'] == steps and proof['packets'] == 27*steps
            and proof['predict_input_packets'] == 25*steps and proof['finish_packets'] == steps
            and proof['logical_source_vectors'] == 53*steps, 'Capture counted omitted math as real predictions')
        if name == 'copy':
            source = raw['candidate_optimization']['copy_source_audit']
            require(source['drained'] and source['enabled'] is row['audit']
                and source['actual_vectors'] == (53*steps if row['audit'] else None), 'Actual copy source smoke incomplete')
        else:
            require(proof['actual_D2H_logical_vectors'] == 0 and proof['no_GPU_input_consumer']
                and proof['no_CPU_tensor_read'] and proof['no_producer_wait'], 'Hooks-only secretly waited/copied/read input data')
    elif has_math(row['method']):
        from .prefetch_postcopy_report import postcopy_proof
        postcopy_proof(raw,steps=steps,audit=row['audit'])
        rows = {(r['step'],r['layer']):r for r in raw['prediction_events']}
        require(len(rows) == len(raw['prediction_events']) == steps*25
            and set(rows) == {(t,l) for t in range(steps) for l in range(2,27)}, 'Real forecast coverage differs')
        for key,value in rows.items():
            expected = reference[key]
            require(value['candidate'] == expected['candidate'] and value['fallback_reason'] == expected['fallback_reason']
                and set(value['ids']) == set(expected['predicted_experts']), 'Actual CPU forecast differs from sealed reference')
        require(raw['audit_checks'] == (25*steps if row['audit'] else 0), 'Actual BF16/state smoke incomplete')
        if name == 'math':
            omitted = raw['candidate_optimization']['math_without_handoff']
            require(omitted['drained'] and omitted['delivered_CPU_ID_sets'] == 25*steps
                and omitted['arbiter_submit_executed'] is False and omitted['scheduled_prediction_events'] is None,
                'Math path did not consume genuine IDs independently of omitted scheduler')
        else:
            from .prefetch_multihop_gpu import validate_forecasts
            validate_forecasts(raw,'d1k4',reference)
    else:
        require(not raw['prediction_events'] and raw['queue'] is None and raw['candidate_optimization'] is None,
            'Demand baseline performed prediction work')
    return raw


def physical_sequence(raw):
    return [(t['phase'],t.get('step'),t['layer'],t['expert']) for t in raw['transfers']]


def run(phase,lease,*,experiment,plan,manifest):
    from . import prefetch_fused_grid as old, prefetch_fused_grid_gpu as runner
    from . import cpu_executor_system as counter
    from .prefetch_fair_gc import RequestGC
    from .prefetch_postcopy_live import prepare,run as post_request
    from .prefetch_path_capture import prepare as capture_prepare
    from .prefetch_fused_observer import installed as fused_observer
    from .cpu_postcopy_finite import load as route_load
    from .cpu_projection_compact import load as compact_load
    from .cpu_finite_commit import load as finite_load
    from .prefetch_input_event import load as event_load
    from .prefetch_lossless_log import decode
    from .prefetch_postcopy_cost_runtime import validate_finite_evidence
    cfg = experiment.config();validate_plan(phase,plan)
    require(plan == experiment.plan_for(), 'Diagnostic frozen plan differs')
    fresh = read_json(manifest);ids = tuple(fresh['request_ids'])
    require(ids == REQUEST_IDS == tuple(r['id'] for r in fresh['requests']), 'Both original requests required')
    cpu = read_json(experiment.CPU_POST/'complete.json')
    validate_finite_evidence(read_json(experiment.CPU_FINITE/'complete.json'))
    require(sha_file(experiment.CPU_POST/'complete.json') == cfg['CPU_post_complete_sha256']
        and sha_file(experiment.CPU_FINITE/'complete.json') == cfg['CPU_finite_complete_sha256'], 'Actual sealed math evidence changed')
    started = time.perf_counter_ns()
    modules = dict(route_finite=route_load(experiment.CPU_FINITE_EX/'native'),compact=compact_load(),
        finite=finite_load(experiment.STABLE_EX/'cpu_finite/native'),event=event_load(experiment.EVENT_BUILD))
    prepared = dict(post=prepare(),capture=capture_prepare(),request=prepare_capture_request())
    preparation_ms = (time.perf_counter_ns()-started)/1e6
    modes = {name:False for name,_,_,_ in METHODS}
    current,bindings,sequences = {},Bindings(),{}
    controller = None
    before_counter,before_path,before_memory = counter.native_counter_capture,runner.result_path,runner.cpu_memory_after_request
    def path(root,selected_phase,row):
        nonlocal controller
        current.clear();current.update(row)
        if row['kind'] == 'timing' and controller is None:
            require(gc.isenabled(), 'Common default automatic GC required')
            controller = RequestGC(method_modes=modes);controller.__enter__()
        return before_path(root,selected_phase,row)
    @contextmanager
    def capture_counter():
        if current.get('kind') != 'timing':
            with before_counter():yield
        else:
            with controller.request_scope(method=current['method']['name'],request_id=current['item']['id']):
                with before_counter():yield
    def memory():
        value = before_memory()
        value['gc_policy'] = dict(name='original_auto_all',automatic_gc_enabled=gc.isenabled(),threshold=list(gc.get_threshold()),
            forced_collection_per_request=False,natural_gc_cost_included_in_wall=True,natural_gc_time_ms=None)
        if current.get('kind') == 'timing':value['service_timing'] = dict(controller.last_timing)
        return value
    def scopes(ctx,lead,audit_record):
        return prediction_scope(ctx,lead,audit_record,method=current['method'],audit=current['audit'],modules=modules,
            cpu=cpu,prepared=prepared,experiment=experiment)
    def request(ctx,*args,**kwargs):
        name = current['method']['name']
        if name in CAPTURE:
            with fused_observer():return prepared['request'](ctx,*args,**kwargs)
        return post_request(ctx,*args,postcopy=True,prepared=prepared['post'],**kwargs)
    def validate(value,row,*args):
        raw = validate_saved(decode(value),row,*args)
        if raw['method'] != 'prefetch':
            key = raw['id'],raw['decode_steps']
            actual = physical_sequence(raw)
            require(key not in sequences or actual == sequences[key], 'Four no-prefetch arms changed actual physical demand order')
            sequences[key] = actual
        return raw
    for name,value in (('ROOT',experiment.ROOT),('EX',experiment.EX),('MODEL',experiment.MODEL),
        ('CONFIRMATION',Path(manifest)),('CONFIRMATION_SHA256',sha_file(manifest)),('config',experiment.config),
        ('budget',experiment.budget),('save',experiment.save),('prediction_reference',experiment.prediction_reference)):
        bindings.set(old,name,value)
    bindings.set(counter,'native_counter_capture',capture_counter)
    started,error = time.perf_counter_ns(),None
    try:
        execute = adapted_runner(FRESH_IDS=ids,result_path=path,request_plan=request_plan,
            cpu_memory_after_request=memory,validate_saved=validate,fused_run=request)
        result = execute(phase,lease,plan=plan,optimization_scopes=scopes)
        require(controller is not None and result['requests'] == 45 and result['formal_requests'] == 30,
            'All45 diagnostic raw requests required')
        return result
    except BaseException as exc:error=exc;raise
    finally:
        try:
            if controller is not None:
                controller.__exit__(None if error is None else type(error),error,None if error is None else error.__traceback__)
                summary = controller.summary()
                require(summary['gc_state_restored'] and summary['managed_by_method'] == modes
                    and summary['tail_maintenance'] is None, 'Diagnostic altered common default GC')
                atomic_json(experiment.ROOT/phase/'maintenance'/f'{time.time_ns()}.json',dict(passed=error is None,
                    identity=cfg['identity'],gc=summary,worker_wall_ms=(time.perf_counter_ns()-started)/1e6,
                    CPU_helper_setup_ms=preparation_ms,gc_policy='original_auto_all',diagnostic_only=True))
        finally:bindings.close()
