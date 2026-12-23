"""Thin cache-hold adapter over the retained fair native-model runner."""
from contextlib import contextmanager,ExitStack

from .prefetch_stable_runtime import Bindings,optimizations
from .prefetch_cache_hold_live import validate_prediction_event


def require(ok,why):
    if not ok:raise ValueError(why)


def validate_hybrid_forecasts(result,method,reference,*,original):
    """Preserve real held forecasts; never substitute a reference/shadow row."""
    if method['name']!='hold':return original(result,method,reference)
    require(method['lead']==1 and method['k']==4 and method['candidate']
        and result['native_residual_enabled'] and result['native_h2d_enabled']
        and result['idempotent_transfer_finish'] and result['prediction_distance']==1,
        'Wrong genuine hybrid prediction/transport path')
    steps=result['decode_steps']
    rows={(r['step'],r['layer']):r for r in result['prediction_events']}
    gates={(r['step'],r['target']):r for r in result['gate_events']}
    require(len(rows)==len(result['prediction_events']) and len(gates)==len(result['gate_events'])
        and set(rows)==set(gates)=={(t,l) for t in range(steps) for l in range(2,27)},'Incomplete hybrid event grid')
    pipeline=result['prefetch_pipeline']
    require(pipeline['requests']==1 and pipeline['capacity']==2 and 0<=pipeline['observed_max_inflight']<=2,
            'Hybrid changed prefetch capacity')
    held=0
    for key,row in rows.items():
        held+=validate_prediction_event(row,result['id'],result['native_expert_ids'],reference)
        gate=gates[key]
        require(tuple(gate['ranked_prediction_ids'])==tuple(row['ids']) and gate['prefetch_top_k']==4,
                'Actual hybrid Top4 prefix differs')
        copied={int(e) for e,action in gate['actions'].items() if action=='started'}
        require(len(copied)<=4 and copied<=set(row['ids'][:4]) and all(
            gate['actions'].get(e,gate['actions'].get(str(e)))=='outside_budget' for e in row['ids'][4:]),
            'Hybrid changed prefix budget or backfilled a rank')
    return held


@contextmanager
def hybrid_validation():
    from . import prefetch_fused_grid_gpu as runner
    original=runner.validate_forecasts
    def validate(result,method,reference):
        return validate_hybrid_forecasts(result,method,reference,original=original)
    runner.validate_forecasts=validate
    try:yield
    finally:runner.validate_forecasts=original


@contextmanager
def normal_ranked_smoke(ctx,*,enabled,reference_module):
    """Only normal events call the old ranked Gate; held events do not."""
    if not enabled:yield None;return
    from .cpu_native_core import _area
    from . import gamma_async_trial as trial
    from .prefetch_fused_grid_profile import patched
    history=ctx.cpu_history;matcher=reference_module.Matcher(*history.numpy_blas)
    for target in history.layers:
        part=history.keys[target]
        empty={name:tuple(value[:0] for value in part[name]) for name in ('a','old')}
        empty.update(value_a=part['value_a'][:0],value_m=part['value_m'][:0])
        zero=_area(empty,empty['value_a']);matcher.add_layer(target,*history.gate.layers[target],zero,zero)
    proof=dict(enabled=True,normal_ranked_calls=0,held_skipped_calls=0,coverage_passed=False,
        no_matching_or_Gate_for_held=True,additional_history_key_value_or_weight_storage_bytes=0)
    cls=trial.CpuSinkRequest;original=cls.first
    def checked(owner,target,z):
        require(owner.audit_callback is not None,'Hybrid smoke requires the genuine independent evaluator')
        value=original(owner,target,z)
        if value.get('cache_hold') is True:proof['held_skipped_calls']+=1
        else:
            state=value['state'];_,ids,finite=matcher.route(target,state,state,state,False)
            require(finite and value['ids']==ids.tolist(),'Normal hybrid event changed original ranked Gate')
            proof['normal_ranked_calls']+=1
        return value
    with patched(cls,'first',checked):
        yield proof
        require(proof['normal_ranked_calls']+proof['held_skipped_calls']==25*(ctx.last_gpu_actor.residual.last_step+1),
                'Hybrid smoke did not classify every actual prediction')
        proof['coverage_passed']=True


@contextmanager
def candidate_scope(ctx,lead,*,experiment,method,audit,compact_module,finite_module,request_id):
    """Prepare compact on the original bank BEFORE making the hold view."""
    from .prefetch_cache_hold_live import installed
    require(lead==1 and method['name'] in ('base','hold'),'Unexpected cache-hold candidate')
    reference=ctx.cpu_history.native_module if audit else None
    with optimizations(ctx,lead,execution=experiment.STABLE_EX,enabled=True,audit=audit,
            compact_module=compact_module,finite_module=finite_module) as result:
        with ExitStack() as scopes:
            held=scopes.enter_context(installed(ctx,request_id,audit=audit)) if method['name']=='hold' else None
            ranked=scopes.enter_context(normal_ranked_smoke(ctx,enabled=audit,reference_module=reference))
            result['cache_hold']=held;result['hybrid_ranked_smoke']=ranked
            yield result


def run(phase,lease,*,experiment,plan,manifest):
    """Reuse fair GC, lossless logs, original default-LRU and full runner."""
    from . import prefetch_fair_runtime as fair,prefetch_fused_grid_gpu as runner
    current={};previous=runner.result_path
    def path(root,name,row):
        current.clear();current.update(row)
        return previous(root,name,row)
    def candidate(ctx,lead,*,experiment,method,audit,compact_module,finite_module):
        require(current['item']['id'] and current['method']==method,'Per-request candidate binding crossed identities')
        return candidate_scope(ctx,lead,experiment=experiment,method=method,audit=audit,
            compact_module=compact_module,finite_module=finite_module,request_id=current['item']['id'])
    bindings=Bindings();bindings.set(runner,'result_path',path);bindings.set(fair,'candidate_scope',candidate)
    try:
        with hybrid_validation():
            return fair.run(phase,lease,experiment=experiment,plan=plan,manifest=manifest)
    finally:bindings.close()
