"""Submit native expert copies, run shared MLP, then issue expert waits.

One existing compute stream and one existing H2D stream. Native Gate IDs,
expert traversal/reduction and final routed+shared addition are unchanged.
"""
from contextlib import contextmanager
import threading
import types


class DeferDemandWaits:
    """Cache adapter: acquire/pin/submit is unchanged; only handoff is delayed."""
    @contextmanager
    def defer_demand_waits(self):
        if threading.get_ident()!=self._owner_thread or getattr(self,'_defer_shared_waits',False):
            raise RuntimeError('Deferred demand preparation must have one model owner')
        self._defer_shared_waits=True
        try:yield
        finally:self._defer_shared_waits=False

    def _retain_or_finish_transfer(self, token):
        if getattr(self,'_defer_shared_waits',False):
            if token.finished:return False
            if token.query():token.synchronize();return False
            # Keep its source/slot/token alive. The same native handoff runs
            # immediately before this lease is used by real expert math.
            return True
        return super()._retain_or_finish_transfer(token)


@contextmanager
def cache_binding():
    """Select the adapter through existing reviewed cache-class factories."""
    from . import cpu_ordered_runtime as ordered
    names=('OrderedStreamExpertSlotCache','OrderedSubmittedStreamConcurrentCache','OrderedSubmittedStreamManagedCache')
    previous={name:getattr(ordered,name) for name in names}
    for name,base in previous.items():
        setattr(ordered,name,type('SharedPrepared'+name,(DeferDemandWaits,base),{'__module__':__name__}))
    try:yield
    finally:
        for name,value in previous.items():setattr(ordered,name,value)


class PreparedLeases:
    """Replay exactly the original ascending leases, without a second acquire."""
    def __init__(self, view, keys, leases):
        self.view,self.base,self.keys,self.leases=view,view.cache,keys,leases
        self.offset=self.dependency_events=0

    @property
    def poisoned(self):return self.view.poisoned
    @poisoned.setter
    def poisoned(self,value):self.view.poisoned=value

    def acquire(self,key):
        if self.offset>=len(self.keys) or key!=self.keys[self.offset]:
            raise RuntimeError('Prepared lease order differs from native expert traversal')
        lease=self.leases[self.offset];self.offset+=1
        slot=self.base._slots[lease._index]
        if slot.key!=key or slot.generation!=lease._generation or lease._released:
            raise RuntimeError('Prepared expert lease was overwritten')
        if slot.transfer is not None:
            self.dependency_events+=bool(self.base._retain_or_finish_transfer(slot.transfer))
        return lease

    def release(self,lease,completion):return self.view.release(lease,completion)


class SharedDuringCopies:
    def __init__(self,torch,model,modules,model_stream):
        self.torch,self.model,self.modules,self.M=torch,model,modules,model_stream
        self.calls=0;self.pending={};self.oneshots={};self.handles=[]
        self.audit=self.profile=False
        self.stats={}

    def _root(self,module,args,kwargs):
        self.calls+=1
        if self.calls>65:raise RuntimeError('Shared overlap supports at most64 real decode forwards')
        if self.calls>1:
            ids=kwargs.get('input_ids',args[0] if args else None)
            if ids is None or ids.shape[-1]!=1:raise RuntimeError('Expected single-token decode after prefill')

    def _moe(self,layer):
        def hook(module,args):
            if self.calls<=1:return
            if layer in self.pending or layer in self.oneshots:raise RuntimeError('Unconsumed shared result')
            self.pending[layer]=args[0]
        return hook

    @staticmethod
    def _restore(module,before):
        if before is None:module.__dict__.pop('forward',None)
        else:module.forward=before

    def _return_once(self,layer,module,x,value):
        if vars(module).get('forward') is not None:
            raise RuntimeError('Shared MLP already has an instance forward override')
        before=vars(module).get('forward')
        state={'module':module,'before':before,'input':x,'value':value}
        self.oneshots[layer]=state
        def consume(shared,actual):
            try:
                if (self.oneshots.get(layer) is not state or actual.data_ptr()!=x.data_ptr()
                        or actual.shape!=x.shape or actual.dtype!=x.dtype):
                    raise RuntimeError('Native MoE requested a different shared input')
                if self.audit:
                    # Smoke only: compare against native timing/order, not a
                    # predictor approximation. Do not execute in performance.
                    expected=type(shared).forward(shared,actual)
                    if not self.torch.equal(expected.view(self.torch.int16),value.view(self.torch.int16)):
                        raise RuntimeError('Moving shared MLP changed its BF16 output')
                    self.stats['bitwise_shared_checks']+=1
                self.stats['shared_results_consumed']+=1
                return value
            finally:
                self._restore(shared,before);self.oneshots.pop(layer,None)
        module.forward=types.MethodType(consume,module)

    def _decode(self,original,experts,layer,hidden,ids,weights,view,cpu_ids,**kwargs):
        if self.calls<=1 or layer not in self.pending:
            return original(experts,layer,hidden,ids,weights,view,cpu_ids,**kwargs)
        if hidden.ndim!=2 or hidden.shape[0]!=1:
            raise RuntimeError('Unexpected decode expert geometry')
        from .cpu_pooled_runner import completion,record_compute_completion
        base=view.cache
        if not isinstance(base,DeferDemandWaits):raise RuntimeError('Missing deferred-handoff cache adapter')
        keys=tuple((layer,e) for e in sorted(cpu_ids));leases=[];prepared=None
        self.stats['prepared_batches']+=1
        x=self.pending.pop(layer)
        module=self.modules[layer][2].shared_experts
        if module._forward_hooks or module._forward_pre_hooks:
            raise RuntimeError('Shared MLP must have no unrelated hooks for one-shot reuse')
        try:
            # Existing acquire still owns misses, LRU, reservations, copy
            # deduplication and generation pins. No GPU wait is queued here.
            with base.defer_demand_waits():
                for key in keys:leases.append(view.acquire(key))
            self.stats['prepared_leases']+=len(leases)
            outstanding=any(base._slots[lease._index].transfer is not None and
                            not base._slots[lease._index].transfer.query() for lease in leases)
            if outstanding:
                if self.profile:
                    with self.torch.profiler.record_function('copy_overlap_shared_layer_'+str(layer)):
                        value=module(x)
                else:value=module(x)
                self._return_once(layer,module,x,value)
                self.stats['shared_moved_before_wait']+=1
            else:self.stats['already_ready_batches']+=1
            prepared=PreparedLeases(view,keys,leases)
            result=original(experts,layer,hidden,ids,weights,prepared,cpu_ids,**kwargs)
            if prepared.offset!=len(keys):raise RuntimeError('Not all native experts executed')
            self.stats['post_shared_dependency_events']+=prepared.dependency_events
            return result
        except BaseException:
            base.poisoned=True
            state=self.oneshots.pop(layer,None)
            if state is not None:self._restore(module,state['before'])
            raise
        finally:
            # Original expert runner releases consumed leases. On an error,
            # release any as-yet unused pins, retaining real completion fences
            # and copy tokens; the poisoned worker is then discarded.
            factory=kwargs.get('completion_factory',record_compute_completion)
            for lease in leases:
                if not lease._released:
                    fence=completion(factory,hidden.device,lease)
                    if base.poisoned:base.release_after_poison(lease,fence)
                    else:view.release(lease,fence)

    @contextmanager
    def installed(self,*,audit=False,profile=False):
        from . import cpu_pooled_runner as runner
        self.calls=0;self.audit,self.profile=audit,profile
        self.stats={k:0 for k in ('prepared_batches','prepared_leases','shared_moved_before_wait',
            'already_ready_batches','shared_results_consumed','post_shared_dependency_events','bitwise_shared_checks')}
        original=runner.decode_experts_forward
        def decode(*args,**kwargs):return self._decode(original,*args,**kwargs)
        self.handles.append(self.model.register_forward_pre_hook(self._root,with_kwargs=True))
        for layer in range(1,27):self.handles.append(self.modules[layer][2].register_forward_pre_hook(self._moe(layer)))
        runner.decode_experts_forward=decode
        try:yield self
        finally:
            runner.decode_experts_forward=original
            for handle in self.handles:handle.remove()
            self.handles.clear()
            for state in self.oneshots.values():self._restore(state['module'],state['before'])
            if self.oneshots or self.pending:
                self.stats['incomplete_shared_states']=len(self.oneshots)+len(self.pending)
            self.oneshots.clear();self.pending.clear()

    def validate(self,steps):
        if (self.stats.get('incomplete_shared_states') or self.stats['prepared_batches']!=steps*26
                or self.stats['prepared_leases']!=steps*156
                or self.stats['shared_results_consumed']!=self.stats['shared_moved_before_wait']):
            raise RuntimeError('Incomplete submit/shared/wait/compute lifecycle')
        if self.audit and self.stats['bitwise_shared_checks']!=self.stats['shared_results_consumed']:
            raise RuntimeError('Incomplete bitwise shared checks')
        return dict(self.stats,compute_streams=1,H2D_streams=1,
            shared_computed_once=True,original_expert_order=True,original_final_addition=True,
            cache_status_scope='Native cache acquisition is hoisted; do not compare its ready/inflight snapshot as an identical use-time checkpoint')
