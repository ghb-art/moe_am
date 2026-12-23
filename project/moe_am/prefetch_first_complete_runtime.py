"""Thin fresh real-model comparison; all three arms retain automatic GC."""
from contextlib import contextmanager
import gc

from .prefetch_stable_runtime import Bindings,optimizations


def require(ok,why):
    if not ok:raise RuntimeError(why)


def default_modes(plan):
    methods=plan['methods']
    require([m['name'] for m in methods]==['demand','base','first_complete']
        and all((m['lead'],m['k'],m['candidate'])==((0,0,False) if m['name']=='demand' else (1,4,True))
                for m in methods),'First-complete fixes genuine default LRU and two one-layer Top4 predictors')
    return {m['name']:False for m in methods}


class NativeCallAudit:
    """Smoke only: actual Python/native entry, not inferred prediction counts."""
    def __init__(self,native):self.native=native;self.calls=0
    def __getattr__(self,name):return getattr(self.native,name)
    def first_complete(self,*args,**kwargs):
        self.calls+=1;return self.native.first_complete(*args,**kwargs)


@contextmanager
def complete_scope(ctx,*,enabled,module,audit):
    if not enabled:yield None;return
    from .cpu_first_complete import FirstCompleteHistory,FirstCompleteRequest
    require(not ctx.active and not ctx.background_pool.active,'Install complete-first between drained requests')
    original=ctx.cpu_history
    proof=dict(enabled=True,mechanism='same_local_gamma_one_native_entry',prediction_ids=6,prefetch_prefix=4,
        requests=0,retired_requests=0,actual_native_calls=None,metadata=None,
        additional_GPU_history_storage_bytes=0,additional_tensor_payload_bytes=0,
        metadata_sampling='Smoke only; formal no metadata sampler or per-event call-count wrapper')
    class Request(FirstCompleteRequest):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);proof['requests']+=1
            if audit:
                self.native=NativeCallAudit(self.native)
                proof['metadata']=dict(before=self.metadata_summary())
        def end_request(self):
            if audit:proof['metadata']['before_retirement']=self.metadata_summary()
            super().end_request();proof['retired_requests']+=1
            if audit:
                proof['metadata']['after_retirement']=self.metadata_summary()
                proof['actual_native_calls']=self.native.calls
    class History(FirstCompleteHistory):
        def for_request(self,record,*,audit=False):return Request(self,record,audit=audit)
    wrapped=History(original,module);proof['inventory']=wrapped.inventory();ctx.cpu_history=wrapped
    try:
        yield proof
        actor=ctx.last_gpu_actor
        require(not ctx.active and not ctx.background_pool.active and actor is not None
            and not actor.worker.is_alive() and actor.error is None,'Complete-first actor did not drain')
        require(proof['requests']==proof['retired_requests']==1,'Complete-first request ownership/retirement differs')
        if audit:
            require(proof['actual_native_calls']==25*(actor.residual.last_step+1),
                    'Smoke did not call the actual native entry once per target')
        proof['drained']=True
    finally:ctx.cpu_history=original


@contextmanager
def candidate_scope(ctx,lead,*,experiment,method,audit,compact_module,finite_module,complete_module):
    from .prefetch_fair_runtime import ranked_smoke
    require(lead==1 and method['name'] in ('base','first_complete'),'Foreign predictor arm')
    reference=ctx.cpu_history.native_module if audit else None
    # Compact must first prepare the unchanged original bank. Ranked smoke is
    # also constructed on that bank; its old sink calls the genuine new math.
    with optimizations(ctx,lead,execution=experiment.STABLE_EX,enabled=True,audit=audit,
            compact_module=compact_module,finite_module=finite_module) as result:
        with ranked_smoke(ctx,enabled=audit,reference_module=reference) as ranked:
            with complete_scope(ctx,enabled=method['name']=='first_complete',module=complete_module,audit=audit) as complete:
                result['first_complete']=complete;result['ranked_gate_smoke']=ranked
                yield result


def run(phase,lease,*,experiment,plan,manifest):
    from . import prefetch_fair_runtime as fair,prefetch_fused_grid_gpu as runner
    from .cpu_first_complete import load
    cfg=experiment.config()
    require(cfg['CPU_evidence']['candidate_eligible_for_system_test'] is True,'Positive CPU proof/quiet receipt required')
    module=load(experiment.CPU_EX/'native');modes=default_modes(plan)
    old_gc,old_atomic,old_memory=fair.RequestGC,fair.atomic_json,runner.cpu_memory_after_request
    class DefaultGC(old_gc):
        def __enter__(self):
            require(self.gc.isenabled(),'Automatic GC must originally be enabled')
            require(dict(self.method_modes)==modes,'All three arms must use the same default GC')
            return super().__enter__()
    def candidate(ctx,lead,**kwargs):return candidate_scope(ctx,lead,complete_module=module,**kwargs)
    def memory():
        value=old_memory();value['gc_policy']=dict(name='original_auto_all',automatic_gc_enabled=gc.isenabled(),
            threshold=list(gc.get_threshold()),forced_collection_per_request=False,
            natural_gc_cost_included_in_wall=True,natural_gc_time_ms=None)
        return value
    def atomic(path,value):
        if path.parent==experiment.ROOT/phase/'maintenance':
            own=value['gc']
            require(own['managed_by_method']==modes and own['original_gc_enabled'] is True
                and own['tail_maintenance'] is None and own['request_maintenance_wall_ms_sum']==0,
                'Forced maintenance leaked into automatic-GC comparison')
            value=dict(value,gc_policy='original_auto_all',
                scope='All arms preserve original automatic GC and thresholds; common post-warmup full collection is setup; no forced request or tail collection. Natural GC remains inside actual callback/service wall.')
        return old_atomic(path,value)
    bindings=Bindings()
    for owner,name,value in ((fair,'gc_modes',default_modes),(fair,'RequestGC',DefaultGC),
            (fair,'candidate_scope',candidate),(fair,'atomic_json',atomic),(runner,'cpu_memory_after_request',memory)):
        bindings.set(owner,name,value)
    try:return fair.run(phase,lease,experiment=experiment,plan=plan,manifest=manifest)
    finally:bindings.close()
