"""Strict per-forward audit for reviewed demand-only LRU and async observers.

Two owned root prehooks surround the existing observers. The first verifies
all 26 active LRU wrappers, temporarily exposes the unmodified native methods,
and invokes the original complete dispatch checker. The last restores and
revalidates all wrappers before the model performs any computation. The model
owner is the only thread allowed to execute these hooks or own the LRU cache;
validated prediction actors only consume detached snapshots and separate Gate
weights. Any exception restores methods before propagating; otherwise the model
is poisoned and the worker must be discarded.
"""
from __future__ import annotations
import threading
import time


def _checked_context(model,owner):
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    from .expert_cache_runtime import ExpertSlotCache
    context=vars(model).get('_gamma_13g_lru_context')
    if (threading.get_ident()!=owner or getattr(model,'_expert_cache_poisoned',False)
            or type(context) is not CachedExpertForwardContext
            or context.model is not model or context.entered is not True
            or context.runner is not grouped_cached_experts_forward or type(context.cache) is not ExpertSlotCache
            or context.cache._owner_thread!=owner or context.cache.closed or context.cache.poisoned
            or len(context.cache._slots)!=256 or context.layers!=tuple(range(1,27))
            or len(context.patched)!=26 or set(context.bound_by_layer)!=set(range(1,27))):
        raise RuntimeError('Unreviewed 13G LRU context, cache owner, runner, or layer coverage')
    rows=[]
    for layer,module,bound in context.patched:
        if context.bound_by_layer.get(layer) is not bound or vars(module).get('forward') is not bound:
            raise RuntimeError('LRU expert binding changed before dispatch audit')
        context._check_layer(layer,module)
        rows.append((layer,module,bound))
    if {r[0] for r in rows}!=set(range(1,27)) or len({id(r[1]) for r in rows})!=26:
        raise RuntimeError('Duplicate or missing 13G expert module')
    return context,rows


def _check_actor(observer,method,owner):
    if method=='B-A':
        from .local_single_packet import PacketActor
        from .gamma_async_lifecycle import PinnedGraphRequest
        actor=getattr(observer,'actor',None)
        if (type(actor) is not PacketActor or type(actor.predictor) is not PinnedGraphRequest
                or not actor.worker.is_alive() or actor.worker.ident in (None,owner)):
            raise RuntimeError('GPU prediction actor is not the reviewed detached-snapshot worker')
    elif method=='B-C':
        from .gamma_async_lifecycle import FullRequestCpuActor
        from .gamma_async_cpu_index import SharedCpuGammaRequest
        from .gamma_13g_trial_v2 import CpuSinkRequest
        actor=getattr(observer,'actor',None)
        if (type(actor) is not FullRequestCpuActor or type(actor.early_predictor.inner) is not CpuSinkRequest
                or type(actor.early_predictor.inner.inner) is not SharedCpuGammaRequest
                or not actor.worker.is_alive() or actor.worker.ident in (None,owner)):
            raise RuntimeError('CPU prediction actor is not the reviewed detached-snapshot worker')
    elif method not in ('Pure','A-S','B-S'):
        raise ValueError('Unknown five-arm method')


class LruDispatchHooks:
    def __init__(self,model,proof,observer,method,*,check=None,context_check=None,actor_check=None):
        from .local_single_no_clone_v2 import check_dispatch_unchanged
        self.model,self.proof,self.observer,self.method=model,proof,observer,method
        self.check=check or check_dispatch_unchanged
        self.context_check=context_check or _checked_context
        self.actor_check=actor_check or _check_actor
        self.owner=threading.get_ident();self.handles=[];self.removed=[];self.active=None
        self.original_snapshot=None;self.before_ns=[];self.after_ns=[];self.calls=0
        self.before_callback=self._before;self.after_callback=self._after

    def __enter__(self):
        from .local_single_no_clone import _hook_snapshot
        if '_gamma_13g_dispatch_hooks' in vars(self.model):
            raise RuntimeError('A dispatch audit is already installed')
        self.actor_check(self.observer,self.method,self.owner)
        expected=getattr(self.observer,'_expected_hooks',None)
        if expected is not None:
            before=_hook_snapshot(self.model)
            if before!=expected:raise RuntimeError('Observer hooks changed before LRU audit installation')
            self.original_snapshot=before
        try:
            h1=self.model.register_forward_pre_hook(self.before_callback,prepend=True,with_kwargs=True)
            self.handles.append(h1)
            h2=self.model.register_forward_pre_hook(self.after_callback,with_kwargs=True)
            self.handles.append(h2)
            if self.original_snapshot is not None:
                after=_hook_snapshot(self.model)
                keys={(id(self.model),'_forward_pre_hooks',h1.id),(id(self.model),'_forward_pre_hooks',h2.id)}
                if (set(after)-set(self.original_snapshot)!=keys
                        or any(after.get(k)!=v for k,v in self.original_snapshot.items())
                        or after[(id(self.model),'_forward_pre_hooks',h1.id)]!=id(self.before_callback)
                        or after[(id(self.model),'_forward_pre_hooks',h2.id)]!=id(self.after_callback)):
                    raise RuntimeError('Unreviewed root hooks appeared during LRU audit installation')
                self.observer._expected_hooks=after
            self.model._gamma_13g_dispatch_hooks=self
            return self
        except BaseException:
            for h in self.handles:h.remove()
            self.handles.clear()
            if self.original_snapshot is not None:
                self.observer._expected_hooks=self.original_snapshot
            raise

    def _before(self,module,args,kwargs):
        started=time.perf_counter_ns()
        if module is not self.model or self.removed or self.active is not None or threading.get_ident()!=self.owner:
            raise RuntimeError('Reentrant or foreign-thread LRU audit')
        self.actor_check(self.observer,self.method,self.owner)
        context,rows=self.context_check(self.model,self.owner)
        self.active=context
        try:
            for _,obj,bound in rows:
                if vars(obj).get('forward') is not bound:raise RuntimeError('LRU binding changed while suspending')
                delattr(obj,'forward');self.removed.append((obj,bound))
            # This is the original full check, unchanged. B-A's original
            # PacketObserver performs it again while native methods are exposed.
            self.check(self.model,self.proof)
        except BaseException:
            self.recover();raise
        self.before_ns.append(time.perf_counter_ns()-started);self.calls+=1
        return None

    def _after(self,module,args,kwargs):
        started=time.perf_counter_ns()
        if (module is not self.model or threading.get_ident()!=self.owner
                or self.active is None or len(self.removed)!=26):
            raise RuntimeError('Missing or incomplete suspended dispatch audit')
        self.recover();self.after_ns.append(time.perf_counter_ns()-started)
        return None

    def recover(self):
        """Restore only owned methods, even if a model prehook raises."""
        failure=None
        for obj,bound in reversed(self.removed):
            try:
                if 'forward' in vars(obj):raise RuntimeError('Unexpected replacement during LRU audit')
                setattr(obj,'forward',bound)
            except BaseException as exc:
                if failure is None:failure=exc
        self.removed=[]
        if failure is None and self.active is not None:
            try:
                current,rows=self.context_check(self.model,self.owner)
                if current is not self.active or len(rows)!=26:raise RuntimeError('LRU context changed during audit')
            except BaseException as exc:failure=exc
        self.active=None
        if failure is not None:
            self.model._expert_cache_poisoned=True
            raise RuntimeError('Could not safely restore all LRU expert bindings') from failure

    def __exit__(self,*args):
        from .local_single_no_clone import _hook_snapshot
        error=None
        if self.removed or self.active is not None:
            try:self.recover()
            except BaseException as exc:error=exc
        for handle in self.handles:handle.remove()
        self.handles.clear()
        if vars(self.model).get('_gamma_13g_dispatch_hooks') is not self:
            raise RuntimeError('Dispatch audit ownership changed')
        delattr(self.model,'_gamma_13g_dispatch_hooks')
        if self.original_snapshot is not None:
            if _hook_snapshot(self.model)!=self.original_snapshot:
                raise RuntimeError('Root dispatch audit hook cleanup differs')
            self.observer._expected_hooks=self.original_snapshot
        if error is not None:raise error

    def summary(self):
        if self.removed or self.active is not None or len(self.before_ns)!=self.calls or len(self.after_ns)!=self.calls:
            raise RuntimeError('Dispatch audit timing or lifecycle incomplete')
        return {'model_forwards_checked':self.calls,'before_ns':list(self.before_ns),'after_ns':list(self.after_ns),
          'scope':'all groups: native full check, 26-LRU unbind/rebind and revalidation; B-A additionally retains its original PacketObserver full check',
          'exception_recovery_mechanism_enabled':True}
