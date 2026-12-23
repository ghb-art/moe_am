"""Diagnostic-only all-prefetch readiness at native demand-batch entry.

No Top-K membership enters the classification. Queries are nonblocking and
each copy is identified by its actual slot, generation and completion token.
"""
from contextlib import contextmanager
import threading
import time


class ReadinessRecorder:
    def __init__(self):
        self.lock=threading.RLock();self.rows=[];self.by_target={};self.checks={}
        self.pending={};self.owner=threading.get_ident()

    def register(self,step,layer,expert,token,slot,cache):
        key=step,layer,expert
        with self.lock:
            if key in self.pending:raise RuntimeError('Duplicate physical prefetch for one event')
            row=dict(step=step,layer=layer,expert=expert,ready=None,copy_complete=None,
                     reason=None,registered_ns=time.perf_counter_ns())
            self.rows.append(row);self.by_target.setdefault((step,layer),[]).append(key)
            self.pending[key]=(row,token,slot,slot.generation+1,cache)
            if (step,layer) in self.checks:
                row.update(ready=False,copy_complete=None,reason='not_published_at_checkpoint',
                           checkpoint_ns=self.checks[step,layer]['started_ns'])

    def checkpoint(self,step,layer,cache):
        if threading.get_ident()!=self.owner:raise RuntimeError('Demand snapshot must be model-owned')
        with self.lock:
            target=step,layer
            if target in self.checks:raise RuntimeError('Repeated demand checkpoint')
            started=time.perf_counter_ns()
            with cache._metadata_lock:
                for key in self.by_target.get(target,()):
                    row,token,slot,generation,bound=self.pending[key]
                    if bound is not cache:raise RuntimeError('Request cache ownership changed')
                    copied=bool(token.query())
                    same=(cache._by_key.get(key[1:]) is slot and slot.generation==generation)
                    available=same and id(slot) not in cache._busy_slots
                    row.update(ready=copied and available,copy_complete=copied,
                        reason=('ready' if copied and available else
                                'not_committed_or_not_resident' if not available else 'copy_inflight'),
                        checkpoint_ns=started,query_finished_ns=time.perf_counter_ns())
            self.checks[target]=dict(step=step,layer=layer,started_ns=started,
                                    finished_ns=time.perf_counter_ns())

    def finish(self,steps):
        expected={(t,l) for t in range(steps) for l in range(2,27)}
        if set(self.checks)!=expected:raise RuntimeError('Incomplete common demand checkpoints')
        if any(r['ready'] is None for r in self.rows):raise RuntimeError('Unobserved prefetch readiness')
        result=dict(events=self.rows,checkpoints=list(self.checks.values()),
                    ready=sum(r['ready'] for r in self.rows),
                    not_ready=sum(not r['ready'] for r in self.rows),total=len(self.rows),
                    selection_used_for_classification=False)
        self.pending.clear();self.by_target.clear()
        return result


@contextmanager
def installed(ctx):
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .local_prefetch_13g_pinned import DirectPinnedTransfer
    from .local_prefetch_13g_runtime import _step
    original_begin=ConcurrentExpertSlotCache.begin_demand
    original_submit=DirectPinnedTransfer._submit
    recorder=ReadinessRecorder();slot_lookup={};bound_cache=[None]

    def submit(transport,values,key,kind):
        token=original_submit(transport,values,key,kind)
        if kind=='prefetch':
            # RequestHandle.cache is model-thread-only. The model binds this
            # shared concurrent cache during its prefill demand entry.
            cache=bound_cache[0]
            if cache is None:raise RuntimeError('Model has not bound the request cache')
            if transport is not cache.transport:raise RuntimeError('Foreign prefetch transport')
            with cache.coordinator.condition:
                intent=cache.coordinator._admitted
            if intent is None or tuple(intent[1:])!=tuple(key):
                raise RuntimeError('Missing exact logical prefetch identity')
            slot=slot_lookup.get(id(values))
            if slot is None:raise RuntimeError('Prefetch destination is not a physical expert slot')
            recorder.register(*intent,token,slot,cache)
        return token

    def begin(cache,keys):
        result=original_begin(cache,keys)
        request=ctx.sink._bound()
        if request.cache is not cache:raise RuntimeError('Foreign native expert batch')
        if bound_cache[0] is None:
            bound_cache[0]=cache;slot_lookup.update((id(s.value),s) for s in cache._slots)
        elif bound_cache[0] is not cache:raise RuntimeError('Request cache changed')
        step=_step(request.observer)
        layer=next(iter(keys))[0]
        if step is not None and layer>=2:
            # All native IDs have arrived at CPU; no demand expert has yet
            # been acquired. Examine every started prefetch, selected or not.
            recorder.checkpoint(step,layer,cache)
        return result

    ConcurrentExpertSlotCache.begin_demand=begin;DirectPinnedTransfer._submit=submit
    try:yield recorder
    finally:
        ConcurrentExpertSlotCache.begin_demand=original_begin
        DirectPinnedTransfer._submit=original_submit
        recorder.pending.clear();slot_lookup.clear();bound_cache[0]=None
