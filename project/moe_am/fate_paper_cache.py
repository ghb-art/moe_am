"""Packed quantized cache over the existing fenced concurrent slot engine."""
import threading
import time
from .fate_paper_policy import ARC
from .cpu_fast_cache import FastConcurrentExpertSlotCache
from .local_prefetch_13g_pinned import TimedTransferToken


class PackedTransfer:
    def __init__(self,masters,stream,state):
        self.masters,self.stream,self.state=masters,stream,state
        self.records=[];self.prefetch_token=None;self.lock=threading.Lock()

    def start(self,slot,key):return self._start(slot,key,'demand')
    def try_start(self,slot,key):
        if self.prefetch_token is not None and not self.prefetch_token.query():return None
        token=self._start(slot,key,'prefetch');self.prefetch_token=token;return token

    def _start(self,slot,key,kind):
        import torch
        from .expert_cache_runtime import TorchTransferToken
        source=self.masters.source(key)
        record=dict(layer=key[0],expert=key[1]%64,bits=2 if key[1]>=64 else 4,kind=kind,
            phase=self.state.phase,step=self.state.step,submit_ns=time.perf_counter_ns(),bytes=source.numel(),
            gpu_stream_ms=None,request_id=self.state.rid,completion_event_count=2)
        with self.lock,torch.cuda.stream(self.stream):
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record(self.stream);slot[0][:source.numel()].copy_(source,non_blocking=True);end.record(self.stream)
        token=TimedTransferToken(TorchTransferToken(end,(source,)),start,end,record)
        self.records.append((record,token));return token

    def close(self):self.stream.synchronize()
    def abort(self):self.stream.synchronize()


class PackedCache(FastConcurrentExpertSlotCache):
    def __init__(self,*args,arc=False,**kwargs):
        super().__init__(*args,**kwargs);self.arc=ARC(len(self._slots)) if arc else None
        self._incoming=None

    def _reserve_locked(self,key,protected,speculative):
        self._incoming=key
        try:return super()._reserve_locked(key,protected,speculative)
        finally:self._incoming=None

    def _best_victims(self,protected,busy):
        if self.arc is None:return super()._best_victims(protected,busy)
        eligible=[s for s in self._slots if not s.pins and id(s) not in busy and s.key not in protected]
        empty=next((s for s in eligible if s.key is None),None)
        if empty is not None:return (empty if self._ready_slot(empty) else None),empty
        order=self.arc.order(self._incoming);allowed={id(s) for s in eligible}
        slot=next((self._by_key[k] for k in order if k in self._by_key and id(self._by_key[k]) in allowed),None)
        return (slot if slot is not None and self._ready_slot(slot) else None),slot

    def _touch(self,slot):
        super()._touch(slot)
        if self.arc is None:return
        policy=self.arc;key=slot.key
        if key not in policy.t1 and key not in policy.t2:
            gone=[k for k in (*policy.t1,*policy.t2) if k not in self._by_key]
            if len(gone)>1:raise RuntimeError('ARC physical mapping diverged')
            policy.replace(key,gone[0] if gone else None)
            slot.first_actual=True
        elif getattr(slot,'first_actual',False):
            slot.first_actual=False
            (policy.t1 if key in policy.t1 else policy.t2).move_to_end(key)
        else:policy.hit(key)

    def forget_int2(self):
        self._model()
        # Called only after all source predictions and model/copy streams drained.
        with self._metadata_lock:
            for key,slot in list(self._by_key.items()):
                if key[1]<64:continue
                if slot.pins or id(slot) in self._busy_slots:raise RuntimeError('INT2 still leased')
                if slot.transfer is not None:slot.transfer.synchronize();slot.transfer=None
                for fence in slot.fences:fence.synchronize()
                slot.fences.clear();del self._by_key[key];slot.key=None
                if self.arc is not None:
                    for q in (self.arc.t1,self.arc.t2,self.arc.b1,self.arc.b2):q.pop(key,None)
            if self.arc is not None:
                for q in (self.arc.b1,self.arc.b2):
                    for key in list(q):
                        if key[1]>=64:q.pop(key,None)

    def forget_key(self,key):
        self._model()
        slot=self._by_key.get(key)
        if slot is None:return
        if slot.transfer is not None:slot.transfer.synchronize();slot.transfer=None
        for f in slot.fences:f.synchronize()
        with self._metadata_lock:
            if slot.pins:raise RuntimeError('Cannot discard a live expert')
            slot.fences.clear();del self._by_key[key];slot.key=None
            if self.arc is not None:
                for q in (self.arc.t1,self.arc.t2,self.arc.b1,self.arc.b2):q.pop(key,None)

    def expire_logical(self):
        self._model()
        with self._metadata_lock:
            if self._starting or self._busy_slots:raise RuntimeError('Cannot expire a reserved expert')
            for key,slot in list(self._by_key.items()):
                if slot.pins:raise RuntimeError('Cannot expire a leased expert')
                # Keep compute completion fences: clearing a mapping is not CUDA completion.
                del self._by_key[key];slot.key=None
            if self.arc is not None:raise RuntimeError('LoD expiration is not an ARC operation')


def create_caches(torch,masters,counts,transport,*,arc,arena=None):
    width=masters.per_expert[4];total=sum(counts.values())
    if arena is None:arena=torch.empty((total,width),dtype=torch.uint8,device='cuda:0')
    if arena.shape[0]<total or arena.shape[1]!=width:raise ValueError('Packed arena capacity mismatch')
    caches={};offset=0
    for l,n in counts.items():
        if not n:raise RuntimeError('This small adaptation requires at least one slot per layer')
        slots=[(arena[offset+i],) for i in range(n)];offset+=n
        caches[l]=PackedCache(slots,slot_bytes=width,cache_budget_bytes=n*width,transport=transport,arc=arc)
    return arena,caches
