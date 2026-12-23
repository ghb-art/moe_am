"""Thin, reversible bindings over the frozen real-model measurement runner.

The existing request, native route, cache and transfer implementations remain
unchanged. Only a process-owned GC window and verified CPU helpers are added.
Scientific validation and writing remain outside the service timing window.
"""
from contextlib import contextmanager,ExitStack
from pathlib import Path
import json,time,random

from .common import atomic_json,read_json,sha_file


def request_plan(plan,items):
    def method_order(methods,repeat,index):
        order=list(methods);random.Random(17).shuffle(order)
        shift=(repeat+index)%len(order)
        return order[shift:]+order[:shift]
    rows=[]
    if plan['smokes']:
        rows += [dict(kind='smoke',item=item,method=m,maximum=9,audit=True,repeat=0)
                 for item in items[:2] for m in plan['methods']]
    if plan['warmups']:
        rows += [dict(kind='warmup',item=items[0],method=m,maximum=9,audit=True,repeat=0)
                 for m in plan['methods']]
    if plan.get('trace',False):
        for repeat in range(2):
            for index,item in enumerate(items[:2]):
                rows += [dict(kind='trace',item=item,method=m,maximum=65,audit=False,repeat=repeat)
                         for m in method_order(plan['methods'],repeat,index)]
    else:
        for repeat in range(plan['rounds']):
            for index,item in enumerate(items):
                rows += [dict(kind='timing',item=item,method=m,maximum=65,audit=False,repeat=repeat)
                         for m in method_order(plan['methods'],repeat,index)]
    return rows


class Bindings:
    def __init__(self):self.before=[]
    def set(self,module,name,value):
        self.before.append((module,name,getattr(module,name)));setattr(module,name,value)
    def close(self):
        for module,name,value in reversed(self.before):setattr(module,name,value)


@contextmanager
def optimizations(ctx,lead,*,execution,enabled,audit=False,compact_module=None,finite_module=None):
    """No new history/GPU data: only exact CPU projection and finite masks."""
    before=ctx.cpu_history.native_module
    checker=None
    result=dict(compact_projection=enabled,finite_commit=enabled,
                additional_GPU_history_storage_bytes=0,finite_audit_enabled=bool(enabled and audit))
    with ExitStack() as stack:
        if enabled:
            from .cpu_projection_compact import install
            from .cpu_finite_commit import installed
            if compact_module is None or finite_module is None:
                raise RuntimeError('CPU helpers must be verified and loaded once before requests')
            install(ctx.cpu_history,compact_module)
            finite=finite_module
            if audit:
                from .prefetch_stable_cpu import FiniteCallAudit
                checker=FiniteCallAudit(finite);finite=checker
            stack.enter_context(installed(module=finite,first_layer=lead>=2))
        try:
            yield result
            if checker is not None:
                steps=ctx.last_gpu_actor.residual.last_step+1
                expected={50:max(0,steps-1)}
                if lead>=2:expected[2]=max(0,steps-1)
                if dict(checker.vector_counts)!={n:c for n,c in expected.items() if c}:
                    raise RuntimeError('Live finite helper did not handle each real commit')
                result.update(finite_audit_calls=checker.calls,finite_audit_vectors=dict(checker.vector_counts))
            else:result.update(finite_audit_calls=None,finite_audit_vectors=None)
        finally:ctx.cpu_history.native_module=before


def run(phase,lease,*,experiment,plan,manifest):
    from . import prefetch_fused_grid as old, prefetch_fused_grid_gpu as runner
    from . import cpu_executor_system as counter
    from .prefetch_stable_gc import RequestGC
    cfg=experiment.config();fresh=read_json(manifest)
    helper_started=time.perf_counter_ns()
    eligible=read_json(experiment.ROOT/'cpu/finite_complete.json')['candidate_eligible_for_system_test']
    compact_module=finite_module=None
    if eligible and any(m['candidate'] for m in plan['methods']):
        from .cpu_projection_compact import load as compact_load
        from .cpu_finite_commit import load as finite_load
        compact_module=compact_load();finite_module=finite_load(experiment.EX/'cpu_finite/native')
    helper_setup_ms=(time.perf_counter_ns()-helper_started)/1e6
    ids=tuple(r['id'] for r in fresh['requests'])
    if not ids or len(set(ids))!=len(ids) or fresh['request_ids']!=list(ids):
        raise ValueError('Invalid frozen stable request manifest')
    if any(m['k'] not in (0,4,6) or m['lead'] not in (0,1,2,3) for m in plan['methods']):
        raise ValueError('User requires at most3 layers and at leastTop4 prefetch')
    trace=plan.get('trace',False);bindings=Bindings();controller=None;current={}
    previous_counter=counter.native_counter_capture
    previous_path=runner.result_path;previous_memory=runner.cpu_memory_after_request
    destination=experiment.ROOT/phase

    def path(root,selected_phase,row):
        nonlocal controller
        current.clear();current.update(row)
        if row['kind'] in ('trace','timing') and controller is None:
            controller=RequestGC(managed=not trace,trace=trace,capture_stacks=trace)
            controller.__enter__()
        return previous_path(root,selected_phase,row)

    @contextmanager
    def native_capture():
        if current.get('kind') not in ('trace','timing'):
            with previous_counter():yield
        else:
            if controller is None:raise RuntimeError('Service GC controller was not initialized')
            with controller.request_scope(method=current['method']['name'],request_id=current['item']['id']):
                with previous_counter():yield

    def memory():
        value=previous_memory()
        if current.get('kind') in ('trace','timing'):
            timing=controller.last_timing
            if not timing or timing['method']!=current['method']['name'] or timing['request_id']!=current['item']['id']:
                raise RuntimeError('Service timing crossed request ownership')
            value['service_timing']=dict(timing)
        return value

    for name,value in (('ROOT',experiment.ROOT),('EX',experiment.EX),('MODEL',experiment.MODEL),
        ('CONFIRMATION',Path(manifest)),('CONFIRMATION_SHA256',sha_file(manifest)),
        ('config',experiment.config),('budget',experiment.budget),('save',experiment.save),
        ('prediction_reference',experiment.prediction_reference)):
        bindings.set(old,name,value)
    bindings.set(runner,'FRESH_IDS',ids);bindings.set(runner,'request_plan',request_plan)
    bindings.set(runner,'result_path',path);bindings.set(runner,'cpu_memory_after_request',memory)
    bindings.set(counter,'native_counter_capture',native_capture)
    exception=None;started=time.perf_counter_ns()
    try:
        result=runner.run(phase,lease,plan=plan,
            optimization_scopes=lambda ctx,lead:optimizations(ctx,lead,execution=experiment.EX,
                enabled=eligible,audit=current.get('audit',False),
                compact_module=compact_module,finite_module=finite_module))
        if controller is None:raise RuntimeError('No formal service segment was actually run')
        return result
    except BaseException as error:
        exception=error;raise
    finally:
        try:
            if controller is not None:
                controller.__exit__(None if exception is None else type(exception),exception,
                                    None if exception is None else exception.__traceback__)
                gc=controller.summary()
                if not gc['gc_state_restored'] or (trace and not gc['trace_complete']):
                    raise RuntimeError('GC restoration or diagnostic trace incomplete')
                atomic_json(destination/'maintenance'/f'{time.time_ns()}.json',
                    dict(passed=exception is None,identity=cfg['identity'],gc=gc,
                        worker_wall_ms=(time.perf_counter_ns()-started)/1e6,CPU_helper_setup_ms=helper_setup_ms,
                        scope='Service windows include actual method setup, native request, drain/cleanup and per-request fullGC; scientific validation and file writing are outside windows. Continuous segment also includes experimental inter-request work.'))
        finally:bindings.close()
