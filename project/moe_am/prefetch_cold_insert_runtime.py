"""Only speculative committed-slot promotion differs in the cold arm."""
from contextlib import contextmanager
import time

from .prefetch_stable_runtime import Bindings


def require(ok,why):
    if not ok:raise RuntimeError(why)


def default_modes(plan):
    methods=plan['methods']
    require([m['name'] for m in methods]==['demand','event','cold']
        and all((m['lead'],m['k'],m['candidate'])==((0,0,False) if m['name']=='demand' else (1,4,True))
            for m in methods),'Cold insertion fixes fair LRU and identical Event/FirstComplete Top4 predictors')
    return {m['name']:False for m in methods}


@contextmanager
def cold_scope(ctx,*,enabled,prepared):
    if not enabled:yield None;return
    from . import prefetch_cold_insert as helper
    engine=ctx.expert_slot_engine
    require(not ctx.active and not ctx.background_pool.active and engine.active_request is None,
            'Install cold insertion only before one drained actual request')
    require('begin_request' not in vars(engine),'Foreign engine begin override before cold insertion')
    started=time.perf_counter_ns()
    with helper.persistent_installed(engine,prepared=prepared) as proof:
        proof.update(setup_wall_us=(time.perf_counter_ns()-started)/1000,
            setup_and_teardown_in_service_wall=True,formal_per_copy_diagnostic_probe=False)
        require('begin_request' in vars(engine),'Actual persistent request entry alias missing')
        proof['actual_engine_begin_alias_verified']=True
        yield proof
        teardown=time.perf_counter_ns()
    require(not ctx.active and not ctx.background_pool.active and engine.active_request is None
        and 'begin_request' not in vars(engine),'Cold insertion did not retire/restore actual engine request')
    require(proof['cache_metadata_instances_created']==1 and proof['retired_and_drained'],
            'Cold insertion did not own exactly one successfully retired cache metadata instance')
    proof.update(teardown_wall_us=(time.perf_counter_ns()-teardown)/1000,engine_begin_restored=True)


@contextmanager
def candidate_scope(ctx,lead,*,method,event_candidate,prepared,**kwargs):
    require(method['name'] in ('event','cold'),'Foreign cold-insertion predictor arm')
    # Forward FirstComplete's original_candidate unchanged inside kwargs. The
    # outer Event function is separately named event_candidate, avoiding the
    # duplicate original_candidate keyword from nested runtime closures.
    installation=dict(method,name='event')
    with event_candidate(ctx,lead,method=installation,**kwargs) as proof:
        with cold_scope(ctx,enabled=method['name']=='cold',prepared=prepared) as cold:
            proof['cold_insert']=cold
            yield proof


def run(phase,lease,*,experiment,plan,manifest):
    from . import prefetch_input_event_runtime as event
    from .prefetch_cold_insert import prepare
    started=time.perf_counter_ns();prepared=prepare();prepare_ms=(time.perf_counter_ns()-started)/1e6
    event_candidate=event.candidate_scope
    def candidate(ctx,lead,**kwargs):
        return candidate_scope(ctx,lead,event_candidate=event_candidate,prepared=prepared,**kwargs)
    bindings=Bindings();bindings.set(event,'default_modes',default_modes);bindings.set(event,'candidate_scope',candidate)
    try:
        result=event.run(phase,lease,experiment=experiment,plan=plan,manifest=manifest)
        result.update(cold_prepare_calls=1,cold_prepare_wall_ms=prepare_ms,
            cold_prepare_scope='Once per GPU worker before model request loops; charged in worker wall, not a free per-request preparation')
        return result
    finally:bindings.close()
