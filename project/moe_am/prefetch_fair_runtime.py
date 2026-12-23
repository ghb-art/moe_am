"""Private reversible adapter over the unchanged native real-model runner."""
from contextlib import contextmanager
from pathlib import Path
import time

from .common import atomic_json,read_json,sha_file
from .prefetch_stable_runtime import Bindings,optimizations,request_plan
from .prefetch_fair_gc import RequestGC
from .prefetch_lossless_log import decode


def gc_modes(plan):
    methods=plan['methods']
    if not methods or methods[0]['name']!='demand':raise ValueError('Untouched default LRU must be present')
    return {m['name']:m['name']!='demand' for m in methods}


def validated_archive(validator,value,*args,**kwargs):
    """Restore full actual raw before the original complete validation."""
    return validator(decode(value),*args,**kwargs)


@contextmanager
def ranked_smoke(ctx,*,enabled,reference_module):
    """Audit-only original ranked Gate, using the CPU proof's empty views.

    The sealed D1 reference has unordered expert IDs. Its existing callback
    checks candidate/state SHA/set; this separately checks score order using
    the original ranked native route and existing parameter references.
    No match is executed and no historical vector/key/weight is copied.
    """
    if not enabled:
        yield None
        return
    from .cpu_native_core import _area
    from .gamma_async_trial import CpuSinkRequest
    history=ctx.cpu_history;matcher=reference_module.Matcher(*history.numpy_blas)
    for layer in history.layers:
        keys=history.keys[layer]
        empty={name:tuple(v[:0] for v in keys[name]) for name in ('a','old')}
        empty.update(value_a=keys['value_a'][:0],value_m=keys['value_m'][:0])
        area=_area(empty,empty['value_a'])
        matcher.add_layer(layer,*history.gate.layers[layer],area,area)
    audit=dict(enabled=True,calls=0,coverage_passed=False,
        source='Original frozen ranked Matcher.route with existing gamma/weight references; same zero-row setup as sealed240k CPU proof',
        old_D1_reference_order='Unordered; candidate/BF16 state SHA/set still checked by the original smoke callback',
        additional_history_key_value_or_weight_storage_bytes=0)
    original=CpuSinkRequest.first
    def checked(owner,layer,z):
        if owner.audit_callback is None:raise RuntimeError('Ranked smoke requires original state/candidate audit')
        result=original(owner,layer,z);state=result['state']
        _,ids,finite=matcher.route(layer,state,state,state,False)
        if not finite or result['ids']!=ids.tolist():raise ValueError('Actual full6 order differs from original ranked CPU Gate')
        audit['calls']+=1
        return result
    CpuSinkRequest.first=checked
    try:
        yield audit
        if audit['calls']!=25*(ctx.last_gpu_actor.residual.last_step+1):
            raise ValueError('Original ranked Gate did not audit every smoke forecast')
        audit['coverage_passed']=True
    finally:CpuSinkRequest.first=original


@contextmanager
def candidate_scope(ctx,lead,*,experiment,method,audit,compact_module,finite_module):
    from .prefetch_lazy_admission import installed
    reference=ctx.cpu_history.native_module if audit else None
    with optimizations(ctx,lead,execution=experiment.STABLE_EX,enabled=True,audit=audit,
                       compact_module=compact_module,finite_module=finite_module) as result:
        with ranked_smoke(ctx,enabled=audit,reference_module=reference) as ranked:
            with installed(method['name']=='optimized') as lazy:
                result['lazy_admission']=None if lazy is None else dict(lazy)
                result['ranked_gate_smoke']=ranked
                yield result


def run(phase,lease,*,experiment,plan,manifest):
    worker_started=time.perf_counter_ns()
    from . import prefetch_fused_grid as old,prefetch_fused_grid_gpu as runner
    from . import cpu_executor_system as counter
    from .cpu_projection_compact import load as compact_load
    from .cpu_finite_commit import load as finite_load
    cfg=experiment.config();fresh=read_json(manifest);ids=tuple(fresh['request_ids'])
    if not ids or ids!=tuple(r['id'] for r in fresh['requests']) or len(ids)!=len(set(ids)):
        raise ValueError('Invalid supplemental request manifest')
    if plan['depth']!=1 or any((m['lead'],m['k']) not in ((0,0),(1,4)) for m in plan['methods']):
        raise ValueError('Supplement fixes one-layer Top4 scheduling')
    started=time.perf_counter_ns();compact_module=compact_load()
    finite_module=finite_load(experiment.STABLE_EX/'cpu_finite/native')
    helper_setup_ms=(time.perf_counter_ns()-started)/1e6
    bindings=Bindings();controller=None;current={};destination=experiment.ROOT/phase
    previous_counter=counter.native_counter_capture
    previous_path=runner.result_path;previous_memory=runner.cpu_memory_after_request
    previous_validate=runner.validate_saved;modes=gc_modes(plan)

    def path(root,selected_phase,row):
        nonlocal controller
        current.clear();current.update(row)
        if row['kind']=='timing' and controller is None:
            controller=RequestGC(method_modes=modes);controller.__enter__()
        return previous_path(root,selected_phase,row)

    @contextmanager
    def native_capture():
        if current.get('kind')!='timing':
            with previous_counter():yield
        else:
            if controller is None:raise RuntimeError('Fair service controller is missing')
            with controller.request_scope(method=current['method']['name'],request_id=current['item']['id']):
                with previous_counter():yield

    def memory():
        value=previous_memory()
        if current.get('kind')=='timing':
            timing=controller.last_timing
            if not timing or timing['method']!=current['method']['name'] or timing['request_id']!=current['item']['id']:
                raise RuntimeError('Fair service timing crossed request ownership')
            value['service_timing']=dict(timing)
        return value

    def validate(value,*args,**kwargs):return validated_archive(previous_validate,value,*args,**kwargs)

    for name,value in (('ROOT',experiment.ROOT),('EX',experiment.EX),('MODEL',experiment.MODEL),
        ('CONFIRMATION',Path(manifest)),('CONFIRMATION_SHA256',sha_file(manifest)),
        ('config',experiment.config),('budget',experiment.budget),('save',experiment.save),
        ('prediction_reference',experiment.prediction_reference)):
        bindings.set(old,name,value)
    bindings.set(runner,'FRESH_IDS',ids);bindings.set(runner,'request_plan',request_plan)
    bindings.set(runner,'result_path',path);bindings.set(runner,'cpu_memory_after_request',memory)
    bindings.set(runner,'validate_saved',validate);bindings.set(counter,'native_counter_capture',native_capture)
    exception=None
    try:
        result=runner.run(phase,lease,plan=plan,
            optimization_scopes=lambda ctx,lead:candidate_scope(ctx,lead,experiment=experiment,
                method=current['method'],audit=current.get('audit',False),
                compact_module=compact_module,finite_module=finite_module))
        if controller is None:raise RuntimeError('No actual fair service segment was entered')
        return result
    except BaseException as error:
        exception=error;raise
    finally:
        try:
            if controller is not None:
                controller.__exit__(None if exception is None else type(exception),exception,
                                    None if exception is None else exception.__traceback__)
                gc=controller.summary()
                if not gc['gc_state_restored'] or not gc['trace_complete']:
                    raise RuntimeError('Fair GC restoration failed')
                atomic_json(destination/'maintenance'/f'{time.time_ns()}.json',
                    dict(passed=exception is None,identity=cfg['identity'],gc=gc,
                         worker_wall_ms=(time.perf_counter_ns()-worker_started)/1e6,CPU_helper_setup_ms=helper_setup_ms,
                         scope='Actual method setup, CPU-ready native request, drained cleanup and own managed fullGC are inside service; scientific validation and lossless writing remain outside'))
        finally:bindings.close()
