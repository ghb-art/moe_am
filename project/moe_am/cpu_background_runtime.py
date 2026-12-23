"""Background-owned prefetch submission over one persistent expert-slot pool."""
from contextlib import contextmanager,nullcontext
from functools import partial
import threading
import time
import weakref

from .cpu_background_cache import ConcurrentExpertSlotCache
from .local_prefetch_13g_runtime_v2 import SlotRequestRuntime


class BackgroundArbiter:
    """The model only publishes deadlines; a bounded worker submits H2D.

    Actual demand still acquires the cache directly. The cache gives that
    demand priority, and no model operation waits for a predicted result.
    """
    def __init__(self,request_id,cache,*,max_steps=64,targets=tuple(range(2,27)),execution_context=None):
        self.request_id,self.cache=request_id,cache;self.targets=frozenset(targets)
        self.max_steps=max_steps;self.owner=threading.get_ident()
        self.condition=threading.Condition(threading.RLock())
        self.events={};self.closed_gates=set();self.expected_cache_gate=set();self.gate_ns={}
        self.demand_events=[];self.origins={};self.used_origins=set();self.prefetch_evictions=[]
        self.pending={};self.inflight=None;self.closed=False;self.stopping=False;self.error=None
        self._admitted=None
        self.execution_context=execution_context or nullcontext
        self.worker=threading.Thread(target=self._run_in_context,name='cpu-prefetch-copy',daemon=True)
        self.worker.start()

    def _run_in_context(self):
        # Inference mode is thread-local. Expert slots allocated by the model
        # loader must be copied under the same mode on this background thread.
        with self.execution_context():self._run()

    @staticmethod
    def _resident(cache,key):return cache.resident(key)

    def submit(self,metadata,ids):
        step,target=metadata.get('decode_step'),metadata.get('target_layer');experts=tuple(sorted(ids))
        if (metadata.get('request_id')!=self.request_id or type(step) is not int
                or not 0<=step<self.max_steps or target not in self.targets or len(experts)!=6
                or len(set(experts))!=6 or any(type(e) is not int or not 0<=e<64 for e in experts)):
            raise ValueError('Invalid CPU prediction result')
        key=step,target
        with self.condition:
            if self.closed or key in self.events:raise RuntimeError('Duplicate or closed prediction')
            if self.error is not None:raise RuntimeError('Prefetch worker failed') from self.error
            record={'request_id':self.request_id,'step':step,'target':target,'predicted_ids':experts,
                'cpu_ready_ns':time.perf_counter_ns(),'owner_ingest_ns':None,
                'deadline_passed':key in self.closed_gates or self.stopping,
                'actions':{},'states_at_owner_ingest':{}}
            self.events[key]=record
            if record['deadline_passed']:record['actions']={e:'late_prediction' for e in experts}
            else:
                for expert in experts:self.pending[step,target,expert]=record
            self.condition.notify()

    def _run(self):
        try:
            while True:
                with self.condition:
                    if self.stopping:return
                    if self.inflight is not None and not self.inflight.query():
                        self.condition.wait(.0005);continue
                    self.inflight=None
                    if not self.pending:
                        self.condition.wait();continue
                    intent=min(self.pending);step,target,expert=intent;record=self.pending[intent]
                    if (step,target) in self.closed_gates:
                        record['actions'][expert]='deadline_before_start';del self.pending[intent];continue
                # Never make the model thread's brief accounting publications
                # wait for CUDA copy enqueue or a cache metadata acquisition.
                key=target,expert;state=self.cache.resident(key)
                with self.condition:
                    if self.stopping:return
                    record['owner_ingest_ns']=record['owner_ingest_ns'] or time.perf_counter_ns()
                    record['states_at_owner_ingest'][expert]=state
                    if (step,target) in self.closed_gates:
                        record['actions'][expert]='deadline_before_start';del self.pending[intent];continue
                    if state!='missing':
                        record['actions'][expert]='merged_'+state;del self.pending[intent];continue
                    # This short admission is the copy's deadline boundary.
                    # A later Gate notification cannot undo admitted H2D work.
                    record.setdefault('admitted_ns',{})[expert]=time.perf_counter_ns()
                    self._admitted=intent
                started=self.cache.prefetch(key,protected=tuple((target,e) for e in record['predicted_ids']))
                submission=self.cache.last_prefetch_submission if started else None
                if started and (submission is None or submission[0]!=key):
                    raise RuntimeError('Background copy submission identity changed')
                generation=None if submission is None else submission[1]
                token=None if submission is None else submission[2]
                with self.condition:
                    if started:
                        record['actions'][expert]='started'
                        record.setdefault('started_generations',{})[expert]=generation
                        self.inflight=token
                        if generation is not None:self.origins[key,generation]=(step,target,0)
                        del self.pending[intent]
                    self._admitted=None
                    if not started and not self.stopping:self.condition.wait(.0005)
        except BaseException as error:
            import traceback
            traceback.print_exception(error)
            with self.condition:self.error=error;self.stopping=True;self.condition.notify_all()

    def close_early(self,step,layer):
        if threading.get_ident()!=self.owner or layer not in self.targets:raise RuntimeError('Invalid native deadline')
        key=step,layer
        if key in self.closed_gates:raise ValueError('Native Gate closed twice')
        # A model-owned publication, without waiting for the prefetch worker.
        self.gate_ns[key]=time.perf_counter_ns()
        self.closed_gates.add(key);self.expected_cache_gate.add(key)

    def close_gate(self,step,layer):
        if threading.get_ident()!=self.owner:raise RuntimeError('Native Gate belongs to model thread')
        if layer not in self.targets:return
        key=step,layer
        if key not in self.expected_cache_gate:raise ValueError('Missing earliest Gate notification')
        self.expected_cache_gate.remove(key)

    def _origin_locked(self,key,generation):
        marker=key,generation;origin=self.origins.get(marker)
        # A native access/eviction may win the tiny interval between cache
        # commit and background accounting. The immutable publication keeps
        # its generation attributable even if the slot was already evicted.
        submission=self.cache.last_prefetch_submission
        admitted=self._admitted
        if (origin is None and admitted is not None and submission is not None
                and submission[:2]==marker and (admitted[1],admitted[2])==key):
            origin=(admitted[0],admitted[1],0);self.origins[marker]=origin
        return origin

    def prefetch_origin(self,key):
        with self.condition:
            with self.cache._metadata_lock:
                slot=self.cache._by_key.get(key)
                return None if slot is None else self._origin_locked(key,slot.generation)

    def record_demand(self,step,layer,expert,state,elapsed_ns,*,origin=None):
        with self.condition:
            self.demand_events.append({'phase':'prefill' if step is None else 'decode','step':step,
                'layer':layer,'expert':expert,'state_before_acquire':state,'acquire_wall_ns':elapsed_ns,
                'prefetch_origin':origin})
            if origin is not None:
                with self.cache._metadata_lock:
                    slot=self.cache._by_key.get((layer,expert))
                    if slot is not None:self.used_origins.add(((layer,expert),slot.generation))
            if self.pending:self.condition.notify()

    def record_eviction(self,key,generation):
        with self.condition:
            origin=self._origin_locked(key,generation)
            if origin is not None:self.prefetch_evictions.append({'layer':key[0],'expert':key[1],
                'generation':generation,'prefetch_origin':origin,
                'used_before_eviction':(key,generation) in self.used_origins})

    def pump(self,*,protected=()):
        # Compatibility notification only: no model-thread prefetch work.
        with self.condition:self.condition.notify()

    def stop_background(self,*,raise_error=True):
        with self.condition:self.stopping=True;self.condition.notify_all()
        self.worker.join(timeout=15.)
        if self.worker.is_alive():raise RuntimeError('Prefetch worker did not stop')
        if raise_error and self.error is not None:raise RuntimeError('Background prefetch failed') from self.error

    def finish(self,*,expected_predictions):
        self.stop_background()
        with self.condition:
            if self.expected_cache_gate or len(self.events)!=expected_predictions:
                raise RuntimeError('Incomplete native Gate or prediction delivery')
            for (step,target,expert),record in self.pending.items():record['actions'][expert]='deadline_before_start'
            for key,record in self.events.items():record['native_gate_cpu_ns']=self.gate_ns.get(key)
            self.pending.clear();self.closed=True
            return tuple(self.events[key] for key in sorted(self.events))


class ManagedCache(ConcurrentExpertSlotCache):
    def close(self):
        if getattr(self,'coordinator',None) is not None:self.coordinator.stop_background()
        return super().close()

    def abort(self):
        # A joined worker error must not suppress the required transfer drain.
        # The error remains recorded and is rethrown by finish/close; a live
        # worker still prevents us from draining resources it may access.
        if getattr(self,'coordinator',None) is not None:self.coordinator.stop_background(raise_error=False)
        return super().abort()


def checked_background_context(model,owner):
    """Keep the native dispatch audit, with this exact concurrent cache type."""
    from .deepseek_13gb_assembly_v2 import CachedExpertForwardContext
    from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
    context=vars(model).get('_gamma_13g_lru_context')
    if (threading.get_ident()!=owner or getattr(model,'_expert_cache_poisoned',False)
            or type(context) is not CachedExpertForwardContext
            or context.model is not model or context.entered is not True
            or context.runner is not grouped_cached_experts_forward or type(context.cache) is not ManagedCache
            or context.cache._owner_thread!=owner or context.cache.closed or context.cache.poisoned
            or len(context.cache._slots)!=256 or context.layers!=tuple(range(1,27))
            or len(context.patched)!=26 or set(context.bound_by_layer)!=set(range(1,27))):
        raise RuntimeError('Unreviewed background LRU context, cache owner, runner, or layer coverage')
    rows=[]
    for layer,module,bound in context.patched:
        if context.bound_by_layer.get(layer) is not bound or vars(module).get('forward') is not bound:
            raise RuntimeError('Background LRU expert binding changed before dispatch audit')
        context._check_layer(layer,module)
        rows.append((layer,module,bound))
    if {r[0] for r in rows}!=set(range(1,27)) or len({id(r[1]) for r in rows})!=26:
        raise RuntimeError('Duplicate or missing background expert module')
    return context,rows


def _acquire(request_ref,key,*,protected=()):
    from .local_prefetch_13g_runtime import _step
    request=request_ref()
    if request is None or request.retired or threading.get_ident()!=request.owner:
        raise RuntimeError('Expired model cache callback')
    cache=request.cache;step=_step(request.observer)
    before=cache.resident(key)
    started=time.perf_counter_ns();lease=ConcurrentExpertSlotCache.acquire(cache,key,protected=protected)
    # acquire pins the returned generation before we associate its origin.
    origin=request.arbiter.prefetch_origin(key)
    request.arbiter.record_demand(step,key[0],key[1],before,time.perf_counter_ns()-started,origin=origin)
    return lease


class BackgroundRequest(SlotRequestRuntime):
    def begin(self):
        result=super().begin()
        previous=self.transport.metadata
        self.transport.metadata=partial(_transfer_metadata,previous)
        return result

    def install_callbacks(self):
        cache=self.cache;cache.coordinator=self.arbiter
        self._request_cache_ref=weakref.ref(cache)
        self.cache_acquire=partial(_acquire,weakref.ref(self))
        # The old hook checks binding integrity. New concurrent submissions use
        # reservations instead of this legacy helper; keep only its identity.
        self.cache_start=_legacy_start
        cache.acquire=self.cache_acquire
        cache._start=self.cache_start
        cache.eviction_callback=self.arbiter.record_eviction

    def _detach(self):
        # The engine has already cleared handle._cache at this point. A weak
        # reference reaches any externally retained closed cache for cleanup
        # without extending the lifetime of its physical storage.
        cache=self._request_cache_ref()
        if cache is not None:cache.eviction_callback=None;cache.coordinator=None
        self._request_cache_ref=None
        super()._detach()


def _transfer_metadata(previous):
    return dict(previous(),submission_thread=threading.get_ident())


def _legacy_start(*args,**kwargs):
    raise RuntimeError('Concurrent expert copies must use a slot reservation')


@contextmanager
def installed(*,execution_context=None):
    from . import persistent_expert_slots as slots,local_prefetch_13g_runtime_v2 as runtime
    from . import deepseek_segmented_cache_adapter as adapter
    previous=(slots.ExpertSlotCache,runtime.SlotRequestRuntime,runtime.PrefetchArbiter,
              adapter.grouped_cached_experts_forward)
    def runner(experts,layer,hidden_states,ids,weights,cache,**kwargs):
        from .deepseek_expert_cache_adapter import cached_experts_forward
        # One native ID delivery, as in the old grouped runner. Protect its
        # complete batch without repeating that D2H in a wrapper.
        keys=tuple((layer,e) for e in sorted(set(ids.detach().reshape(-1).to('cpu').tolist())))
        if not keys or len(keys)>len(cache._slots):raise ValueError('Invalid native demand batch')
        cache.begin_demand(keys)
        view=adapter._GroupedDemandView(cache,keys)
        try:
            result=cached_experts_forward(experts,layer,hidden_states,ids,weights,view,**kwargs)
            if view.offset!=len(keys):raise RuntimeError('Incomplete actual expert execution')
            return result
        except BaseException:
            cache.poisoned=True;raise
        finally:cache.end_demand()
    slots.ExpertSlotCache=ManagedCache;runtime.SlotRequestRuntime=BackgroundRequest
    runtime.PrefetchArbiter=partial(BackgroundArbiter,execution_context=execution_context)
    adapter.grouped_cached_experts_forward=runner
    try:yield
    finally:
        (slots.ExpertSlotCache,runtime.SlotRequestRuntime,runtime.PrefetchArbiter,
         adapter.grouped_cached_experts_forward)=previous
