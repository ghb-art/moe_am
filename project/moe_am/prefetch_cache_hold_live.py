"""Scoped one-layer cache-hold bridge, with genuine hybrid smoke semantics.

Enter after assigning the verified compact matcher on the original CPU bank
and before constructing this request's observer/actor. Keep existing finite,
residual, dispatch, transfer and fused-observer scopes. No worker, root hook,
queue, Tensor, GPU event or copy is created here. Normal predictions retain
the old math; held IDs are a NEW previous-native-route heuristic, not gamma
results or an assertion of zero copy opportunity.
"""
import ast
import copy
import hashlib
import inspect
from pathlib import Path
import textwrap
import weakref
from contextlib import contextmanager

from .cpu_cache_hold import TARGETS,make_history
from .prefetch_cache_hold_board import HoldBoard

SOURCE_SHA256={
    'prefetch_fused_live.py':'cdfce1ff65b9c558ec73f29979631e321b6ecf7a393fa93798eca911729e868c',
    'local_single_packet.py':'dd24e4af36ffcb89cc5634f9653b42f008bf1fe75a65109cf9bb723606c51179',
}
LOG_FIELDS=('mode','cache_hold','previous_native_step','matching_performed','route_performed')


def _layer_contract(cache):
    from .layer_lru_13g_cache import LayerScopedLRU
    expected={l:64 if l==1 else 10 if l<=22 else 9 for l in range(1,27)}
    return (isinstance(cache,LayerScopedLRU) and getattr(cache,'cache_policy',None)=='layer'
            and getattr(cache,'_layer_slot_counts',None)==expected and len(cache._slots)==310)


class RuntimeCoordinator:
    """Owns only a weak model reference, primitives and the bounded board."""
    def __init__(self,model,request_id,*,audit=False):
        self._model=weakref.ref(model);self.request_id=request_id;self.audit=audit
        self.board=None;self.step=-1;self.cache_identity=None;self.closed=False
        self.verify_calls=self.verify_accepted=self.eligible_targets=self.held_smoke_checks=0

    def cache(self):
        model=None if self._model is None else self._model()
        dispatch=None if model is None else vars(model).get('_gamma_13g_lru_context')
        return None if dispatch is None else getattr(dispatch,'cache',None)

    def begin(self,step):
        if self.closed:raise RuntimeError('A retired cache-hold coordinator cannot publish')
        cache=self.cache()
        if cache is None:raise RuntimeError('Native cache must exist before the decode begin packet')
        if self.board is None:
            contract=_layer_contract(cache)
            self.board=HoldBoard(self.request_id,cache=cache,layer_scoped_lru=contract,
                                 no_cross_layer_eviction=contract)
            self.cache_identity=id(cache)
        elif id(cache)!=self.cache_identity:raise RuntimeError('Native cache changed within the request')
        snapshot=self.board.begin_token(step);self.step=step
        if snapshot is not None:self.eligible_targets+=len(snapshot.ids_by_layer)

    def snapshot(self,step):
        if self.closed or self.board is None:raise RuntimeError('Snapshot was not published before CPU begin')
        return self.board.snapshot(step)

    def observe(self,keys,leases):
        if not keys or type(keys[0]) is not tuple:raise ValueError('Expected real native lease keys')
        layer=keys[0][0]
        if layer not in TARGETS:return
        if self.closed or self.board is None:raise RuntimeError('Native batch preceded the decode begin publication')
        if len(keys)!=6 or len(leases)!=6 or tuple(lease.key for lease in leases)!=tuple(keys):
            raise ValueError('Native prepared leases changed their real six-expert batch')
        self.board.observe(self.step,layer,
            ((lease.key,lease._index,lease._generation) for lease in leases))

    def verify(self,step,target,ids):
        self.verify_calls+=1;cache=self.cache();board=self.board
        valid=bool(not self.closed and board is not None and cache is not None
                   and board.verify(step,target,ids,cache))
        self.verify_accepted+=valid
        return valid

    def evaluate_hold(self,step,layer,stage,value,record):
        """Evaluator-only truth access, after the predictor returned a result."""
        from .five_core_evaluation import _tensor_sha
        snapshot=self.snapshot(step)
        expected=tuple(sorted(record['expert_ids'][step-1,layer-1].tolist())) if step>=2 else None
        source=record['router_residual'][step,layer-2]
        if (stage!='first' or record['id']!=self.request_id or step<2 or snapshot is None
                or snapshot.request_id!=self.request_id or snapshot.source_step!=step-1
                or dict(snapshot.ids_by_layer).get(layer)!=expected or tuple(value['ids'])!=expected
                or value.get('previous_native_step')!=step-1 or value.get('mode')!='cache_hold'
                or value.get('cache_hold') is not True or value.get('candidate') is not None
                or value.get('fallback_reason') is not None or value.get('projection_performed') is not True
                or value.get('matching_performed') is not False or value.get('route_performed') is not False
                or value.get('state_kind')!='real_source_residual_no_compensation'
                or _tensor_sha(value['state'])!=_tensor_sha(source)):
            raise ValueError('Held forecast differs from its actual prior route, legal snapshot or real source state')
        self.held_smoke_checks+=1

    def finish(self):
        if self.closed:raise RuntimeError('Cache-hold request was already retired')
        before=None
        if self.board is not None:
            if self.board.completed_tokens!=self.step+1:self.board.complete_token(self.step)
            if self.audit:before=self.board.metadata()
            counts=dict(completed_tokens=self.board.completed_tokens,observed_batches=self.board.observed_batches,
                        published_snapshots=self.board.published_snapshots,contract_asserted=self.board.contract)
            self.board.end_request()
        else:counts=dict(completed_tokens=0,observed_batches=0,published_snapshots=0,contract_asserted=None)
        self.board=None;self._model=None;self.cache_identity=None;self.closed=True
        return dict(**counts,eligible_targets=self.eligible_targets,verify_calls=self.verify_calls,
            residency_verified=self.verify_accepted,residency_rejected=self.verify_calls-self.verify_accepted,
            held_smoke_checks=self.held_smoke_checks,metadata_before_retire=before,
            metadata_scope='Owned Python metadata sampled only during audit; formal byte/peak metrics are unmeasured here',
            cleared=True,rule='Conservative repeated-native-six plus unchanged slot/generation, not O=0 equivalence')


class HoldObserverMixin:
    def _submit(self,kind,**fields):
        if kind=='begin':self._cache_hold_coordinator.begin(self.step)
        return super()._submit(kind,**fields)


class HoldSinkMixin:
    def begin_token(self,step):
        self.inner.begin_token(step,self._cache_hold_coordinator.snapshot(step));self.step=step


def _dump(tree):return ast.dump(tree,include_attributes=False)


def _source(function,name):
    path=Path(__file__).with_name(name)
    if (hashlib.sha256(path.read_bytes()).hexdigest()!=SOURCE_SHA256[name]
            or Path(function.__code__.co_filename).resolve()!=path.resolve()):
        raise RuntimeError('Frozen cache-hold reference function changed: '+name)
    return ast.parse(textwrap.dedent(inspect.getsource(function)))


def _compile(tree,function,tag,extra=None):
    namespace=dict(function.__globals__);namespace.update(extra or {})
    exec(compile(ast.fix_missing_locations(tree),str(Path(__file__))+tag,'exec'),namespace)
    return namespace.pop(function.__name__)


def adapted_fused_run(function,evaluator):
    original=_source(function,'prefetch_fused_live.py');changed=copy.deepcopy(original)
    comparisons=[n for n in ast.walk(changed) if isinstance(n,ast.FunctionDef) and n.name=='compare']
    if len(comparisons)!=1 or len(comparisons[0].body)!=4:raise RuntimeError('Expected one frozen smoke comparison')
    node=comparisons[0];old_body=copy.deepcopy(node.body)
    branch=ast.parse("if value.get('cache_hold') is True:\n    _cache_hold_evaluate(step,layer,stage,value,record)\nelse:\n    pass").body[0]
    branch.orelse=copy.deepcopy(old_body[1:-1])
    node.body=[copy.deepcopy(old_body[0]),branch,copy.deepcopy(old_body[-1])]
    undo=copy.deepcopy(changed);restored=next(n for n in ast.walk(undo) if isinstance(n,ast.FunctionDef) and n.name=='compare')
    restored.body=[restored.body[0],*restored.body[1].orelse,restored.body[-1]]
    if _dump(undo)!=_dump(original):raise RuntimeError('Cache-hold changed more than the nested comparison')
    return _compile(changed,function,'<hybrid-smoke>',dict(_cache_hold_evaluate=evaluator)),dict(
        source_sha256=SOURCE_SHA256['prefetch_fused_live.py'],nested_comparisons_changed=1,
        all_other_AST_equal=True,normal_comparison_unchanged=True)


def adapted_packet_run(function):
    original=_source(function,'local_single_packet.py');changed=copy.deepcopy(original)
    calls=[n for n in ast.walk(changed) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
        and n.func.attr=='append' and isinstance(n.func.value,ast.Attribute)
        and isinstance(n.func.value.value,ast.Name) and n.func.value.value.id=='self' and n.func.value.attr=='results']
    if len(calls)!=1 or len(calls[0].args)!=1 or not isinstance(calls[0].args[0],ast.Dict):
        raise RuntimeError('Expected one original prediction-result dictionary')
    result=calls[0].args[0];count=len(result.keys)
    if any(isinstance(key,ast.Constant) and key.value in LOG_FIELDS for key in result.keys):
        raise RuntimeError('Prediction mode fields were already installed')
    defaults=dict(mode=None,cache_hold=False,previous_native_step=None,matching_performed=True,route_performed=True)
    for name in LOG_FIELDS:
        result.keys.append(ast.Constant(name));result.values.append(ast.Call(
            func=ast.Attribute(value=ast.Name(id='value',ctx=ast.Load()),attr='get',ctx=ast.Load()),
            args=[ast.Constant(name),ast.Constant(defaults[name])],keywords=[]))
    undo=copy.deepcopy(changed)
    target=next(n for n in ast.walk(undo) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
        and n.func.attr=='append' and isinstance(n.func.value,ast.Attribute) and n.func.value.attr=='results').args[0]
    target.keys=target.keys[:count];target.values=target.values[:count]
    if _dump(undo)!=_dump(original):raise RuntimeError('Cache-hold changed packet execution, timing or lifecycle')
    return _compile(changed,function,'<actual-mode-log>'),dict(source_sha256=SOURCE_SHA256['local_single_packet.py'],
        result_fields_added=list(LOG_FIELDS),all_other_AST_equal=True,new_queues_or_messages=0)


def validate_prediction_event(row,request_id,native_ids,reference):
    """Post-timing hybrid semantics; never fabricate old-reference forecasts."""
    step,layer=row['step'],row['layer'];held=row.get('cache_hold') is True
    if (not isinstance(request_id,str) or not request_id or row.get('request_id',request_id)!=request_id
            or row.get('stage')!='first' or type(step) is not int or not 0<=step<len(native_ids)
            or type(layer) is not int or layer not in TARGETS
            or len(row['ids'])!=6 or len(set(row['ids']))!=6
            or any(type(e) is not int or not 0<=e<64 for e in row['ids'])):
        raise ValueError('Invalid actual hybrid prediction coordinate')
    if held:
        if (step<2 or row.get('mode')!='cache_hold' or row.get('previous_native_step')!=step-1
                or row.get('matching_performed') is not False or row.get('route_performed') is not False
                or row.get('candidate') is not None or row.get('fallback_reason') is not None
                or row['ids']!=sorted(native_ids[step-1][layer-1])):
            raise ValueError('Held event is not the actual previous native six')
    else:
        wanted=reference[step,layer]
        if (row.get('mode')!='local_cpu_gamma' or row.get('matching_performed') is not True
                or row.get('route_performed') is not True or row.get('candidate')!=wanted['candidate']
                or row.get('fallback_reason')!=wanted['fallback_reason']
                or set(row['ids'])!=set(wanted['predicted_experts'])):
            raise ValueError('Normal hybrid event changed the original local predictor')
    return held


def _require_original_sink(first):
    """An old unconditional gamma/ranked-smoke wrapper cannot audit holds."""
    code=getattr(first,'__code__',None)
    expected=Path(__file__).with_name('gamma_async_trial.py').resolve()
    if code is None or Path(code.co_filename).resolve()!=expected or first.__name__!='first':
        raise RuntimeError('Cache hold requires the original CPU sink first; do not install unconditional ranked_smoke around held results')


@contextmanager
def installed(ctx,request_id,*,audit=False):
    """Per-request, one-layer/Top4/310-slot private-worker installation."""
    from . import cpu_background_actor as background,gamma_async_trial as trial,shared_during_copy as shared
    from .local_single_packet import PacketActor
    from . import prefetch_fused_live as fused
    if ctx.active or ctx.background_pool.active:raise RuntimeError('Install cache hold between drained requests')
    coordinator=RuntimeCoordinator(ctx.model,request_id,audit=audit)
    before=(ctx.cpu_history,background.PublishObserver,trial.CpuSinkRequest,shared.PreparedLeases,PacketActor._run,fused._run)
    _require_original_sink(before[2].first)
    history=make_history(before[0],verify_hold=coordinator.verify)
    adapted,smoke_proof=adapted_fused_run(before[5],coordinator.evaluate_hold)
    logger,log_proof=adapted_packet_run(before[4])
    class Observer(HoldObserverMixin,before[1]):pass
    class Sink(HoldSinkMixin,before[2]):pass
    class Prepared(before[3]):
        def __init__(self,view,keys,leases):
            super().__init__(view,keys,leases)
            self._cache_hold_coordinator.observe(keys,leases)
    Observer._cache_hold_coordinator=Sink._cache_hold_coordinator=Prepared._cache_hold_coordinator=coordinator
    ctx.cpu_history=history;background.PublishObserver=Observer;trial.CpuSinkRequest=Sink
    shared.PreparedLeases=Prepared;PacketActor._run=logger;fused._run=adapted
    proof=dict(enabled=True,mechanism='causal_stable_cache_hold',lead=1,prefetch_k=4,slots=310,
        smoke_adapter=smoke_proof,actor_log_adapter=log_proof,new_GPU_or_pinned_storage_bytes=0,
        new_history_key_or_value_storage_bytes=0,new_root_hooks=0,new_queues=0,drained=False)
    error=None;drained=False
    try:
        yield proof
        actor=ctx.last_gpu_actor
        drained=(not ctx.active and not ctx.background_pool.active
                 and (actor is None or (not actor.worker.is_alive() and actor.error is None)))
        if not drained:raise RuntimeError('Cache-hold CPU/GPU request drain is uncertain; discard worker')
        proof.update(coordinator.finish());proof['drained']=True
    except BaseException as caught:error=caught;raise
    finally:
        ctx.cpu_history,background.PublishObserver,trial.CpuSinkRequest,shared.PreparedLeases,PacketActor._run,fused._run=before
        if drained:
            history.verify_hold=None
            Observer._cache_hold_coordinator=Sink._cache_hold_coordinator=Prepared._cache_hold_coordinator=None
            adapted.__globals__['_cache_hold_evaluate']=None
        elif error is not None:
            error.add_note('Cache-hold state was not retired without a proven consumer drain; failed worker must exit')
