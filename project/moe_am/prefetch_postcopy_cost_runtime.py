"""Explicit four-arm CPU-cost comparison over the sealed native GPU runner.

No launch/build/configuration on import. All prediction arms remain original
one-layer Top6 math with ranked-prefix4 prefetch; only the route finite scan
and completed-input Python publication can vary. Actual method names persist.
"""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from types import FunctionType
import gc
import time

from .common import atomic_json, read_json, sha_file
from .prefetch_stable_runtime import Bindings, optimizations, request_plan

METHODS = (('demand',0,0,False),('old_postcopy',1,4,True),
           ('finite_postcopy',1,4,True),('finite_inputs',1,4,True))
POST_METHODS = tuple(row[0] for row in METHODS if row[1])


def require(ok, why):
    if not ok:raise RuntimeError(why)


def is_post(method):
    return method['name'] in POST_METHODS


def validate_plan(phase, plan):
    require(phase in ('confirm1','confirm2') and plan['depth']==1 and plan['rounds']==3
        and plan['smokes'] and plan['warmups'] and not plan['profile'] and not plan['diagnose']
        and plan['methods']==[dict(name=n,lead=l,k=k,candidate=c) for n,l,k,c in METHODS],
        'Exactly four same-layout original-D1 Top4 arms and three rounds are required')
    return plan


def validate_finite_evidence(value):
    require(value['passed'] and value['cuda_initialized'] is False and value['requests']==50 and value['events']==80000
        and value['reference_ledgers_reused'] and not value['old_full50_replayed']
        and value['true_sources_unchanged'] and value['storage_unchanged'] and value['gate_unchanged']
        and value['common_input_store_geometry_only'] and not value['pinned_D2H_actor_model_verified'],
        'Actual finite-only full50 CPU numerical proof required before new native arms')
    pairs=value['benchmark']['finite_minus_postcopy']
    require(all(pairs[k]['requests']==5 and pairs[k]['bootstrap_repeats']==2000 and pairs[k]['seed']==17
        and pairs[k]['high']<0 for k in ('cpu_ready_mean_us','token_wall_mean_ms','predictor_request_wall_ms')),
        'All three actual CPU quiet intervals must improve before live finite variants')


def adapted_runner(**overrides):
    """Change only private function environments, never the frozen module."""
    from . import prefetch_postcopy_gpu as original
    execute=original.adapted_runner(**overrides)
    private=execute.__globals__
    private['is_post']=is_post
    for name in ('validate_initial_residual','validate_residual_actor','residual_audit_calls'):
        function=getattr(original,name)
        environment=dict(function.__globals__,is_post=is_post)
        private[name]=FunctionType(function.__code__,environment,function.__name__,function.__defaults__,function.__closure__)
    return execute


@contextmanager
def prediction_scope(ctx,lead,audit_record,*,method,audit,modules,cpu,prepared,experiment):
    from .prefetch_input_event_runtime import event_scope
    from .prefetch_postcopy_live import installed as postcopy_scope
    from .prefetch_postcopy_inputs import installed as input_scope
    name=method['name']
    require(lead==1 and name in POST_METHODS and (audit_record is not None) is audit,
            'One-layer actual postcopy arm and smoke-only source record required')
    reference=ctx.cpu_history.native_module if audit else None
    inputs=name=='finite_inputs'
    native=modules['post'] if name=='old_postcopy' else modules['route_finite']
    selected=prepared['inputs'] if inputs else prepared['post']
    with ExitStack() as stack:
        proof=stack.enter_context(optimizations(ctx,lead,execution=experiment.STABLE_EX,
            enabled=True,audit=False,compact_module=modules['compact'],finite_module=modules['finite']))
        proof['ranked_gate_smoke']=None
        proof['first_complete']=None
        proof['input_event']=stack.enter_context(event_scope(ctx,enabled=True,module=modules['event']))
        if inputs:
            proof['input_event']['source_lifetime']='Original GPU sources retained until native completion; completed original CPU store then marked ready without Python CPU-view publication'
        proof['postcopy']=stack.enter_context((input_scope if inputs else postcopy_scope)(ctx,
            module=native,cpu_evidence=cpu,audit=audit,source_record=audit_record,
            reference_module=reference,prepared=selected))
        proof['finite_commit_backend']='postcopy_native'
        proof['route_finite']=dict(enabled=name!='old_postcopy',native_module=native.__name__,
            checks='Original composed-state then logits predicates; no numerical/order/fallback change')
        proof['input_publication']='completed_store_ready' if inputs else 'original_CPU_vector_views'
        yield proof


def run(phase,lease,*,experiment,plan,manifest):
    from . import prefetch_fused_grid as old,prefetch_fused_grid_gpu as runner
    from . import cpu_executor_system as counter
    from .prefetch_fair_gc import RequestGC
    from .prefetch_postcopy_live import prepare,run as request_run
    from .prefetch_postcopy_inputs import prepare as prepare_inputs
    from .cpu_postcopy_complete import load as post_load
    from .cpu_postcopy_finite import load as route_load
    from .cpu_projection_compact import load as compact_load
    from .cpu_finite_commit import load as finite_load
    from .prefetch_input_event import load as event_load
    from .prefetch_lossless_log import decode
    cfg=experiment.config();validate_plan(phase,plan)
    require(plan==experiment.plan_for(),'Actual frozen plan differs')
    fresh=read_json(manifest);ids=tuple(fresh['request_ids'])
    require(ids==experiment.REQUEST_IDS==tuple(r['id'] for r in fresh['requests'])
        and len(ids)==len(set(ids))==10 and 'gsm8k:test:203' in ids,'All original fixed ten including203 required')
    cpu=read_json(experiment.CPU_POST/'complete.json')
    finite=read_json(experiment.CPU_FINITE/'complete.json');validate_finite_evidence(finite)
    require(sha_file(experiment.CPU_POST/'complete.json')==cfg['CPU_post_complete_sha256']
        and sha_file(experiment.CPU_FINITE/'complete.json')==cfg['CPU_finite_complete_sha256'],
        'Actual sealed CPU numerical evidence changed')
    started=time.perf_counter_ns()
    modules=dict(post=post_load(experiment.CPU_POST_EX/'native'),route_finite=route_load(experiment.CPU_FINITE_EX/'native'),
        compact=compact_load(),finite=finite_load(experiment.STABLE_EX/'cpu_finite/native'),event=event_load(experiment.EVENT_BUILD))
    prepared=dict(post=prepare(),inputs=prepare_inputs())
    preparation_ms=(time.perf_counter_ns()-started)/1e6
    modes={name:False for name,_,_,_ in METHODS}
    current,bindings={},Bindings();controller=None
    before_counter=counter.native_counter_capture
    before_path,before_memory,before_validate=runner.result_path,runner.cpu_memory_after_request,runner.validate_saved
    def path(root,selected_phase,row):
        nonlocal controller
        current.clear();current.update(row)
        if row['kind']=='timing' and controller is None:
            require(gc.isenabled(),'Default automatic GC required for every arm')
            controller=RequestGC(method_modes=modes);controller.__enter__()
        return before_path(root,selected_phase,row)
    @contextmanager
    def capture():
        if current.get('kind')!='timing':
            with before_counter():yield
        else:
            require(controller is not None,'Measured service controller missing')
            with controller.request_scope(method=current['method']['name'],request_id=current['item']['id']):
                with before_counter():yield
    def memory():
        value=before_memory()
        value['gc_policy']=dict(name='original_auto_all',automatic_gc_enabled=gc.isenabled(),threshold=list(gc.get_threshold()),
            forced_collection_per_request=False,natural_gc_cost_included_in_wall=True,natural_gc_time_ms=None)
        if current.get('kind')=='timing':
            timing=controller.last_timing
            require(timing and timing['method']==current['method']['name'] and timing['request_id']==current['item']['id'],
                    'Actual service ownership crossed methods or requests')
            value['service_timing']=dict(timing)
        return value
    def scopes(ctx,lead,audit_record):
        return prediction_scope(ctx,lead,audit_record,method=current['method'],audit=current.get('audit',False),
            modules=modules,cpu=cpu,prepared=prepared,experiment=experiment)
    def request(ctx,*args,**kwargs):
        selected=prepared['inputs'] if current['method']['name']=='finite_inputs' else prepared['post']
        return request_run(ctx,*args,postcopy=is_post(current['method']),prepared=selected,**kwargs)
    def validate(value,*args,**kwargs):return before_validate(decode(value),*args,**kwargs)
    for name,value in (('ROOT',experiment.ROOT),('EX',experiment.EX),('MODEL',experiment.MODEL),
        ('CONFIRMATION',Path(manifest)),('CONFIRMATION_SHA256',sha_file(manifest)),('config',experiment.config),
        ('budget',experiment.budget),('save',experiment.save),('prediction_reference',experiment.prediction_reference)):
        bindings.set(old,name,value)
    bindings.set(counter,'native_counter_capture',capture)
    started=time.perf_counter_ns();error=None
    try:
        execute=adapted_runner(FRESH_IDS=ids,result_path=path,request_plan=request_plan,
            cpu_memory_after_request=memory,validate_saved=validate,fused_run=request)
        result=execute(phase,lease,plan=plan,optimization_scopes=scopes)
        require(controller is not None and result['requests']==132 and result['formal_requests']==120,
                'Actual four-arm132raw/120formal request coverage differs')
        return result
    except BaseException as exc:
        error=exc;raise
    finally:
        try:
            if controller is not None:
                controller.__exit__(None if error is None else type(error),error,None if error is None else error.__traceback__)
                summary=controller.summary()
                require(summary['gc_state_restored'] and summary['managed_by_method']==modes
                    and summary['tail_maintenance'] is None,'Original default-GC restoration differs')
                atomic_json(experiment.ROOT/phase/'maintenance'/f'{time.time_ns()}.json',dict(passed=error is None,
                    identity=cfg['identity'],gc=summary,worker_wall_ms=(time.perf_counter_ns()-started)/1e6,
                    CPU_helper_setup_ms=preparation_ms,gc_policy='original_auto_all',
                    scope='Same actual automatic GC; service includes scope setup, real CPU IDs, drain, native/input retirement. No per-request/tail forced collection.'))
        finally:bindings.close()
