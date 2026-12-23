"""Thin fresh Event-vs-stream test over the sealed one-entry CPU predictor."""
from contextlib import contextmanager
from pathlib import Path
import time

from .prefetch_stable_runtime import Bindings


def require(ok,why):
    if not ok:raise RuntimeError(why)


def default_modes(plan):
    methods=plan['methods']
    require([m['name'] for m in methods]==['demand','stream','event']
        and all((m['lead'],m['k'],m['candidate'])==((0,0,False) if m['name']=='demand' else (1,4,True))
            for m in methods),'Event comparison fixes genuine LRU and two full6/Top4 one-layer predictors')
    return {m['name']:False for m in methods}


@contextmanager
def event_scope(ctx,*,enabled,module):
    if not enabled:yield None;return
    from .cpu_background_actor import InputSlots
    from . import prefetch_input_event as variant
    from . import prefetch_direct_inputs as direct
    pool=ctx.background_pool;old_event=pool.copied[0];old_copier=getattr(pool,'_direct_input_copier',None)
    previous_completion=getattr(pool,'_input_event_completion',None)
    old_prepare=InputSlots.prepare;capacity=len(pool.copied);started=time.perf_counter_ns()
    require(Path(old_prepare.__code__.co_filename).resolve()==Path(direct.__file__).resolve()
        and old_prepare.__name__=='direct','Install Event comparison inside the actual direct-input prepare binding')
    proof=dict(enabled=True,successful_wait='blocking_event',CPU_ready_wait_preserved=True,
        completion_blocking=True,completion_timing=False,completion_events=1,
        event_slot_capacity=capacity,new_tensor_payload_bytes=0,new_streams=0,
        source_lifetime='Original GPU sources retained until native completion before CPU view publication',
        setup_and_teardown_in_service_wall=True,one_initialization_per_worker=True,
        initialization_this_scope=previous_completion is None,drained=False)
    with variant.installed(ctx,module=module) as completion:
        actual_prepare=InputSlots.prepare;actual_handle=int(completion.cuda_event)
        require(Path(actual_prepare.__code__.co_filename).resolve()==Path(variant.__file__).resolve()
            and actual_prepare.__name__=='prepare' and pool.copied[0] is completion
            and getattr(pool,'_input_event_completion',None) is completion
            and getattr(pool,'_input_event_completion_stream',None) is pool.stream
            and (previous_completion is None or previous_completion is completion)
            and actual_handle and pool.stream is ctx.prediction_stream and len(pool.copied)==capacity,
            'Event variant is not installed on the genuine direct D2H P stream')
        proof.update(setup_wall_us=(time.perf_counter_ns()-started)/1000,actual_completion_handle=actual_handle,
            actual_input_stream=int(pool.stream.cuda_stream),prepare_binding_verified=True,
            persistent_pool_completion=True)
        yield proof
        require(InputSlots.prepare is actual_prepare and pool.copied[0] is completion
            and type(getattr(pool,'_direct_input_copier',None)) is module.Copier,
            'Actual completed requests did not use the Event native Copier')
        proof['copier_type_verified']=True;teardown=time.perf_counter_ns()
    require(InputSlots.prepare is old_prepare and pool.copied[0] is old_event
        and getattr(pool,'_direct_input_copier',None) is old_copier and len(pool.copied)==capacity,
        'Event/direct Copier binding did not restore after drain')
    require(getattr(pool,'_input_event_completion',None) is completion,
            'Worker-lifetime completion Event lost its persistent pool owner')
    proof.update(teardown_wall_us=(time.perf_counter_ns()-teardown)/1000,
        original_event_restored=True,original_copier_restored=True,drained=True)


@contextmanager
def candidate_scope(ctx,lead,*,experiment,method,audit,compact_module,finite_module,complete_module,
                    event_module,original_candidate):
    require(method['name'] in ('stream','event'),'Foreign Event predictor method')
    # Only the installation selector uses this explicit alias. The actual raw
    # method name, timings, routes and predictions always remain stream/event.
    installation=dict(method,name='first_complete')
    with original_candidate(ctx,lead,experiment=experiment,method=installation,audit=audit,
            compact_module=compact_module,finite_module=finite_module,complete_module=complete_module) as proof:
        with event_scope(ctx,enabled=method['name']=='event',module=event_module) as event:
            proof['input_event']=event
            yield proof


def run(phase,lease,*,experiment,plan,manifest):
    from . import prefetch_first_complete_runtime as sealed
    from .prefetch_input_event import load
    cfg=experiment.config()
    require(cfg['Event_CPU_evidence']['passed'] and cfg['Event_CPU_evidence']['cuda_initialized'] is False,
            'Actual CPU-compiled Event extension/release proof required')
    module=load(experiment.EVENT_BUILD);original_candidate=sealed.candidate_scope
    def candidate(ctx,lead,**kwargs):
        return candidate_scope(ctx,lead,event_module=module,original_candidate=original_candidate,**kwargs)
    bindings=Bindings();bindings.set(sealed,'default_modes',default_modes);bindings.set(sealed,'candidate_scope',candidate)
    try:return sealed.run(phase,lease,experiment=experiment,plan=plan,manifest=manifest)
    finally:bindings.close()
