"""Separate diagnostic: exact host admission reasons and existing H2D Events."""
from contextlib import contextmanager
import collections,time
from .expert_cache_runtime import _key


class Probe:
    def __init__(self,torch,ctx):
        self.torch,self.ctx=torch,ctx;self.copies=[];self.active={};self.blocked=[];self.last={};self.predictions=[]
    def reason(self,cache,key,reason):
        coordinator=getattr(cache,'coordinator',None);intent=None if coordinator is None else coordinator._admitted
        if intent is None:return
        now=time.perf_counter_ns();index=tuple(intent),reason
        previous=self.last.get(index)
        if previous is not None and now-previous['end_ns']<5000000:
            previous['end_ns']=now;previous['attempts']+=1
        else:
            row=dict(step=intent[0],target=intent[1],expert=intent[2],reason=reason,start_ns=now,end_ns=now,attempts=1)
            self.blocked.append(row);self.last[index]=row
    def submit(self,metadata):
        outstanding=[]
        for i,(row,token) in list(self.active.items()):
            if token.query():self.active.pop(i,None)
            elif row['kind']=='demand':outstanding.append(dict(copy_id=i,layer=row['layer'],expert=row['expert']))
        self.predictions.append(dict(step=metadata['decode_step'],target=metadata['target_layer'],
            observed_ns=time.perf_counter_ns(),unfinished_demand_count=len(outstanding),unfinished_demands=outstanding))
    def finish(self,first,last,middle):
        from .history_live_clock import clock_origin_bounds
        calibration=clock_origin_bounds(first,last,intermediate=middle,tolerance_ns=50000)
        rows=[]
        for i,(row,token) in enumerate(self.copies):
            item=dict(row,copy_id=i,gpu_start_offset_ns=round(first['event'].elapsed_time(token.start)*1e6),
                gpu_end_offset_ns=round(first['event'].elapsed_time(token.end)*1e6))
            if calibration['valid']:
                item.update(gpu_start_cpu_low_ns=calibration['origin_low_ns']+item['gpu_start_offset_ns'],
                    gpu_start_cpu_high_ns=calibration['origin_high_ns']+item['gpu_start_offset_ns'],
                    gpu_end_cpu_low_ns=calibration['origin_low_ns']+item['gpu_end_offset_ns'],
                    gpu_end_cpu_high_ns=calibration['origin_high_ns']+item['gpu_end_offset_ns'])
            rows.append(item)
        return dict(copies=rows,admission_block_intervals=self.blocked,prediction_backlog=self.predictions,
            clock=calibration,scope='Diagnostic only; GPU Event copy brackets,not pure DMA; host reasons recorded at actual rejection branches')


@contextmanager
def installed(torch,ctx):
    from .cpu_background_cache import ConcurrentExpertSlotCache as Cache
    from .cpu_background_runtime import BackgroundArbiter
    from .local_prefetch_13g_pinned import DirectPinnedTransfer
    from .history_live_clock import take_cuda_anchor,GPUClockProbe
    probe=Probe(torch,ctx);old_prefetch,old_reserved,old_copy,old_submit=Cache.prefetch,Cache._submit_reserved,DirectPinnedTransfer._submit,BackgroundArbiter.submit
    def copy(transport,slot,key,kind):
        token=old_copy(transport,slot,key,kind);i=len(probe.copies)
        row=dict(token.record);probe.copies.append((row,token));probe.active[i]=(row,token)
        return token
    def submit(arbiter,metadata,experts):
        value=old_submit(arbiter,metadata,experts);probe.submit(metadata);return value
    def prefetch(cache,key,*,protected=()):
        key=_key(key);protected=frozenset(_key(x) for x in protected)
        if not cache._metadata_lock.acquire(blocking=False):probe.reason(cache,key,'cache_metadata_busy');return False
        ticket=None
        try:
            cache._check_open_locked()
            if cache._demand_waiters:probe.reason(cache,key,'demand_submitter_active');return False
            if not cache._batch_ready_locked():probe.reason(cache,key,'demand_batch_not_submitted');return False
            if key in cache._starting or key in cache._by_key:return False
            if cache._speculative_token is not None and not cache._speculative_token.query():
                probe.reason(cache,key,'previous_prefetch_inflight');return False
            ticket=cache._reserve_locked(key,protected|cache._active_demand,True)
            if ticket is None:
                cache.stats['prefetch_skipped']+=1;probe.reason(cache,key,'no_available_slot');return False
        finally:cache._metadata_lock.release()
        try:
            cache._drain_victim(ticket);return cache._submit_reserved(ticket)
        except BaseException as error:
            with cache._metadata_lock:
                cache.poisoned=True
                if cache._starting.get(key) is ticket:cache._rollback_locked(ticket,error)
            raise
    def reserved(cache,ticket):
        acquired=cache._submission_lock.acquire(blocking=not ticket.speculative)
        if not acquired:
            probe.reason(cache,ticket.key,'submission_lock_busy')
            with cache._metadata_lock:cache._rollback_locked(ticket)
            return False
        previous=None
        try:
            with cache._metadata_lock:
                cache._check_open_locked()
                if ticket.speculative and (cache._demand_waiters or not cache._batch_ready_locked()):
                    probe.reason(cache,ticket.key,'demand_submission_priority');cache._rollback_locked(ticket);return False
            starter=cache.transport.try_start if ticket.speculative else cache.transport.start
            token=starter(ticket.slot.value,ticket.key)
            if token is None and ticket.speculative:
                probe.reason(cache,ticket.key,'transport_prefetch_inflight')
                with cache._metadata_lock:cache._rollback_locked(ticket)
                return False
            cache._fence(token)
            with cache._metadata_lock:
                slot=ticket.slot;previous=(slot.key,slot.generation) if slot.key is not None else None
                if slot.key is not None:
                    if cache._by_key.get(slot.key) is not slot:raise RuntimeError('Victim changed')
                    del cache._by_key[slot.key];cache.stats['evictions']+=1
                slot.key=ticket.key;slot.generation+=1;slot.transfer=token;cache._by_key[slot.key]=slot;cache._touch(slot)
                if ticket.speculative:
                    cache._speculative_token=token;cache.last_prefetch_submission=ticket.key,slot.generation,token;cache.stats['prefetch_started']+=1
                cache._rollback_locked(ticket)
        except BaseException as error:
            with cache._metadata_lock:
                cache.poisoned=cache._untracked_transfer=True
                if cache._starting.get(ticket.key) is ticket:cache._rollback_locked(ticket,error)
            raise
        finally:cache._submission_lock.release()
        if previous is not None and cache.eviction_callback is not None:cache.eviction_callback(*previous)
        return True
    first=take_cuda_anchor(torch,ctx.model_stream);clock=GPUClockProbe(torch,ctx.model_stream.device,interval_seconds=.5);clock.start()
    Cache.prefetch,Cache._submit_reserved,DirectPinnedTransfer._submit,BackgroundArbiter.submit=prefetch,reserved,copy,submit
    try:yield probe
    finally:
        Cache.prefetch,Cache._submit_reserved,DirectPinnedTransfer._submit,BackgroundArbiter.submit=old_prefetch,old_reserved,old_copy,old_submit
        middle=clock.close();last=take_cuda_anchor(torch,ctx.model_stream)
        if clock.error is not None:raise RuntimeError('Diagnostic clock failed') from clock.error
        probe.result=probe.finish(first,last,middle)
        probe.copies.clear();probe.active.clear()
