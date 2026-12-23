"""One-time direct-history preparation over the retained real-model runner."""
from contextlib import contextmanager
from pathlib import Path
import time

from .common import atomic_json,digest,read_json,sha_file
from .prefetch_stable_runtime import Bindings,request_plan
from .prefetch_fair_gc import RequestGC
from .prefetch_lossless_log import decode


class NativeAudit:
    """Smoke only: count actual native calls without extra matching/routing."""
    def __init__(self,native):self.native=native;self.matches=self.routes=0
    def match(self,*args):self.matches+=1;return self.native.match(*args)
    def route(self,*args):self.routes+=1;return self.native.route(*args)


class ComposeAudit:
    def __init__(self,native):self.native=native;self.calls=0;self.lengths={}
    def compose(self,z,values):
        result=self.native.compose(z,values);self.calls+=1
        self.lengths[len(values)]=self.lengths.get(len(values),0)+1
        return result


class AuditHistory:
    """Shared view; counters retain native handles only until drained smoke."""
    def __init__(self,history):self.history=history;self.calls=[]
    def __getattr__(self,name):return getattr(self.history,name)
    def for_request(self,record,*,audit=False):
        request=self.history.for_request(record,audit=audit)
        counter=NativeAudit(request.native);request.native=counter;self.calls.append(counter)
        return request


def gc_modes(plan):return {m['name']:m['name']!='demand' for m in plan['methods']}


def preparation_hooks(previous_prepare,previous_ranked,*,depth,compact,finite,composer,
                      make_history,configured_module,storage,identity,save_proof):
    """Same production hooks can be checked with metadata-only fake banks."""
    prepared={}
    def prepare(ctx):
        previous_prepare(ctx)
        if not prepared:
            base=ctx.cpu_history
            before=storage(base);started=time.perf_counter_ns()
            # __getattr__ on DirectHistory does not forward assignments.
            # Always set the actual base, before wrapping and after ranking.
            base.native_module=configured_module(compact,6)
            history=make_history(base,depth,composer=composer,finite=finite)
            after=storage(base)
            if after!=before:raise ValueError('Direct preparation replaced or enlarged history/key storage')
            prepared.update(history=history,base=base,proof=dict(identity=identity,rekey_calls=1,prepare_context_calls=1,
                resident_depth=depth,history_requests=len(base.records),history_rows=len(base.coordinates),
                rekey_wall_ms=(time.perf_counter_ns()-started)/1e6,storage_unchanged=True,
                storage_identity_sha256=digest(after),native_composer=True,finite_native=True,
                compact_native=True,new_GPU_history_storage_bytes=0,
                first_history_shared_and_unused=ctx.first_history.base is base,
                base_module_assignment='Actual base.native_module, never a shadow on DirectHistory'))
        else:
            if ctx.cpu_history is not prepared['base'] or ctx.first_history.base is not prepared['base']:
                raise ValueError('Direct preparation crossed a history bank')
            prepared['proof']['prepare_context_calls']+=1
        return ctx

    def ranked(ctx):
        previous_ranked(ctx)
        if not prepared or ctx.cpu_history is not prepared['base']:
            raise ValueError('Direct preparation did not precede ranked setup')
        prepared['base'].native_module=configured_module(compact,6)
        if ('native_module' in vars(prepared['history'])
                or prepared['history'].native_module is not prepared['base'].native_module):
            raise ValueError('Direct view shadowed the verified base matcher')
        prepared['proof']['post_ranked_compact_binding']=True
        save_proof(prepared['proof'])
    return prepared,prepare,ranked


def run(phase,lease,*,experiment,plan,manifest):
    worker_started=time.perf_counter_ns()
    from . import prefetch_fused_grid as old,prefetch_fused_grid_gpu as runner
    from . import cpu_executor_system as counter
    from . import local_prediction_current as local_prediction
    from .cpu_projection_compact import load as compact_load
    from .cpu_finite_commit import load as finite_load
    from .cpu_direct_lookahead import load as composer_load,make_history
    from .cpu_klook_core import _ConfiguredModule
    from .cpu_direct_lookahead_stage import _storage
    from .prefetch_direct_lookahead_live import installed as live
    cfg=experiment.config();fresh=read_json(manifest);ids=tuple(fresh['request_ids']);depth=plan['depth']
    if depth not in (2,3) or ids!=tuple(row['id'] for row in fresh['requests']) or len(ids)!=len(set(ids)):
        raise ValueError('Invalid direct resident depth/input list')
    started=time.perf_counter_ns();compact=compact_load()
    finite=finite_load(experiment.STABLE_EX/'cpu_finite/native');composer=composer_load(experiment.CPU_EX/'native')
    helper_setup_ms=(time.perf_counter_ns()-started)/1e6
    bindings=Bindings();controller=None;current={};destination=experiment.ROOT/phase
    previous_counter=counter.native_counter_capture;previous_path=runner.result_path
    previous_memory=runner.cpu_memory_after_request;previous_validate=runner.validate_saved
    prepared,prepare,ranked=preparation_hooks(local_prediction.prepare_context,runner.ranked_history,
        depth=depth,compact=compact,finite=finite,composer=composer,make_history=make_history,
        configured_module=_ConfiguredModule,storage=_storage,identity=cfg['identity'],
        save_proof=lambda proof:atomic_json(destination/'direct_preparation.json',proof))

    @contextmanager
    def candidate(ctx,lead):
        if (lead!=depth or not prepared or ctx.cpu_history is not prepared['base']
                or prepared['history'].composer is not composer or prepared['history'].finite is not finite):
            raise ValueError('Direct candidate does not own the single prepared native bank')
        info=dict(mechanism='same_row_direct_path',compact_projection=True,finite_commit=True,
            native_composer=True,preparation=dict(prepared['proof']),
            additional_GPU_history_storage_bytes=0,actual_native_audit=None)
        current['direct_info']=info
        try:
            yield info
            if not info.get('live_bridge',{}).get('drained'):
                raise RuntimeError('Direct live bridge was not actually drained')
        finally:current.pop('direct_info',None)

    @contextmanager
    def direct_scope(ctx,lead):
        if lead!=depth or current['method']['name']!='direct' or 'direct_info' not in current:
            raise ValueError('Direct bridge crossed its prepared method/layout')
        history=prepared['history'];audit=bool(current.get('audit'));wrapped=AuditHistory(history) if audit else history
        counted=ComposeAudit(composer) if audit else None
        if audit:history.composer=counted
        bridge=None
        try:
            with live(ctx,wrapped) as bridge:yield bridge
            info=current['direct_info'];info['live_bridge']=dict(bridge)
            if audit:
                expected=25*(ctx.last_gpu_actor.residual.last_step+1)
                matches=sum(c.matches for c in wrapped.calls);routes=sum(c.routes for c in wrapped.calls)
                if matches!=expected or routes!=expected:
                    raise ValueError('Live direct native matching/Gate did not run exactly25 times per Token')
                info['actual_native_audit']=dict(match=matches,route=routes,forecasts=expected,
                    compose=counted.calls,composition_path_lengths=dict(counted.lengths),intermediate_gate_calls=0,
                    actual_native_calls_counted=True)
        finally:
            if audit:history.composer=composer;wrapped.calls.clear()
            if bridge is not None and 'direct_info' in current:current['direct_info']['live_bridge']=dict(bridge)

    def path(root,selected_phase,row):
        nonlocal controller
        current.clear();current.update(row)
        if row['kind']=='timing' and controller is None:
            controller=RequestGC(method_modes=gc_modes(plan));controller.__enter__()
        return previous_path(root,selected_phase,row)

    @contextmanager
    def native_capture():
        if current.get('kind')!='timing':
            with previous_counter():yield
        else:
            with controller.request_scope(method=current['method']['name'],request_id=current['item']['id']):
                with previous_counter():yield

    def memory():
        value=previous_memory()
        if current.get('kind')=='timing':
            timing=controller.last_timing
            if not timing or timing['method']!=current['method']['name'] or timing['request_id']!=current['item']['id']:
                raise ValueError('Direct service timing crossed request ownership')
            value['service_timing']=dict(timing)
        return value

    def validate(value,*args,**kwargs):return previous_validate(decode(value),*args,**kwargs)

    for name,value in (('ROOT',experiment.ROOT),('EX',experiment.EX),('MODEL',experiment.MODEL),
        ('CONFIRMATION',Path(manifest)),('CONFIRMATION_SHA256',sha_file(manifest)),('config',experiment.config),
        ('budget',experiment.budget),('save',experiment.save),('prediction_reference',experiment.prediction_reference)):
        bindings.set(old,name,value)
    for name,value in (('FRESH_IDS',ids),('request_plan',request_plan),('result_path',path),
        ('cpu_memory_after_request',memory),('validate_saved',validate),
        ('ranked_history',ranked),('multihop',direct_scope)):
        bindings.set(runner,name,value)
    # runner.run imports this symbol locally when called, so a nonexistent
    # runner.prepare_context global would not intercept its actual call.
    bindings.set(local_prediction,'prepare_context',prepare)
    bindings.set(counter,'native_counter_capture',native_capture)
    exception=None
    try:
        result=runner.run(phase,lease,plan=plan,optimization_scopes=candidate)
        if controller is None:raise RuntimeError('No direct service segment actually ran')
        return result
    except BaseException as error:exception=error;raise
    finally:
        try:
            if controller is not None:
                controller.__exit__(None if exception is None else type(exception),exception,
                                    None if exception is None else exception.__traceback__)
                gc=controller.summary()
                if not gc['gc_state_restored'] or not gc['trace_complete']:raise RuntimeError('Direct GC restoration failed')
                atomic_json(destination/'maintenance'/f'{time.time_ns()}.json',
                    dict(passed=exception is None,identity=cfg['identity'],gc=gc,
                        worker_wall_ms=(time.perf_counter_ns()-worker_started)/1e6,CPU_helper_setup_ms=helper_setup_ms,
                        scope='One-time direct rekeying, model/history loading and full raw writing are outside service; own managed GC and drained cleanup are inside service'))
        finally:bindings.close()
