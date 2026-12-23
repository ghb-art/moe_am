"""Only add canonical CPU borrowing to the sealed Event request path."""
from contextlib import contextmanager
from pathlib import Path

from .prefetch_stable_runtime import Bindings


def require(ok,why):
    if not ok:raise RuntimeError(why)


def default_modes(plan):
    require([m['name'] for m in plan['methods']]==['demand','event','canonical']
        and all((m['lead'],m['k'],m['candidate'])==((0,0,False) if m['name']=='demand' else (1,4,True))
            for m in plan['methods']),'Canonical comparison fixes genuine LRU and two identical Event/Top4 predictors')
    return {m['name']:False for m in plan['methods']}


@contextmanager
def borrow_scope(ctx,*,enabled,audit):
    if not enabled:yield None;return
    from . import cpu_canonical_borrow as canonical
    from .cpu_borrowed_inputs import BorrowedNativeCpuRequest
    previous=BorrowedNativeCpuRequest._borrow;state={'stats':None}
    proof=dict(enabled=True,changes_only='_borrow',new_tensor_payload_bytes=0,new_GPU_history_bytes=0,
        new_history_keys=False,new_queue=False,audit_only_probe=audit,audit_calls=None,
        same_object_returns=None,input_counters=None,drained=False)
    with canonical.installed(torch_module=ctx.torch) as helper:
        actual=BorrowedNativeCpuRequest._borrow
        require(Path(actual.__code__.co_filename).resolve()==Path(canonical.__file__).resolve(),
                'Actual canonical inherited _borrow binding missing')
        proof['helper_contract']=dict(helper);proof['actual_binding_verified']=True
        if audit:
            proof['audit_calls']=proof['same_object_returns']=0
            def checked(owner,value,kind):
                if state['stats'] is None:
                    state['stats']=owner.input_stats;state['before']=dict(owner.input_stats)
                require(state['stats'] is owner.input_stats,'Borrow smoke crossed request identity')
                result=actual(owner,value,kind)
                proof['audit_calls']+=1;proof['same_object_returns']+=result is value
                return result
            BorrowedNativeCpuRequest._borrow=checked
        try:
            yield proof
            actor=ctx.last_gpu_actor
            require(not ctx.active and not ctx.background_pool.active and not actor.worker.is_alive()
                and actor.error is None,'Canonical borrowing scope must leave after actual queue drain')
            if audit:
                steps=actor.residual.last_step+1;after=dict(state['stats'])
                expected=dict(borrowed_reveal_vectors=52*steps,borrowed_residual_vectors=25*steps,
                    noncontiguous_reveal_copies=0,noncontiguous_residual_copies=0,
                    logical_view_reveal_copies=0,logical_view_residual_copies=0)
                delta={name:after[name]-state['before'][name] for name in expected}
                require(proof['audit_calls']==proof['same_object_returns']==77*steps and delta==expected,
                        'Actual pinned inputs/residual did not hit the canonical same-object path with original counters')
                proof['input_counters']=delta
            else:require(BorrowedNativeCpuRequest._borrow is actual,'Formal borrowing acquired a diagnostic wrapper')
            proof['drained']=True
        finally:
            BorrowedNativeCpuRequest._borrow=actual;state.clear()
    require(BorrowedNativeCpuRequest._borrow is previous,'Canonical borrowing did not restore original inherited binding')
    proof['original_binding_restored']=True


@contextmanager
def candidate_scope(ctx,lead,*,method,event_candidate,**kwargs):
    require(method['name'] in ('event','canonical'),'Foreign canonical predictor')
    # Explicit installation role only; actual raw method names stay unchanged.
    installation=dict(method,name='event')
    with event_candidate(ctx,lead,method=installation,**kwargs) as proof:
        with borrow_scope(ctx,enabled=method['name']=='canonical',audit=kwargs['audit']) as borrowed:
            proof['canonical_borrow']=borrowed
            yield proof


def run(phase,lease,*,experiment,plan,manifest):
    from . import prefetch_input_event_runtime as event
    require(experiment.config()['Canonical_CPU_evidence']['candidate_eligible_for_system_test'],
            'Actual canonical CPU equivalence and Token/request quiet benefit required')
    original=event.candidate_scope
    def candidate(ctx,lead,**kwargs):return candidate_scope(ctx,lead,event_candidate=original,**kwargs)
    bindings=Bindings();bindings.set(event,'default_modes',default_modes);bindings.set(event,'candidate_scope',candidate)
    try:return event.run(phase,lease,experiment=experiment,plan=plan,manifest=manifest)
    finally:bindings.close()
