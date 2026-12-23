"""Fixed two-cycle bounded-wait SLRU victim, reusing physical slots/fences.

No model/GPU allocation here. Native batch masks arrive only after actual
Gate; unfinished current-token demand is buffered and published only by the
owner after a successful full forward and accepted generated token.
"""
from collections import deque
import math
import sys
import time
from .expert_cache_segmented192 import SegmentedExpertSlotCache
from .expert_cache_runtime import _key


class BoundedExpertSlotCache(SegmentedExpertSlotCache):
    def __init__(self,slots,*,slot_bytes,cache_budget_bytes,transport,protected_limit=192,prior0):
        if (not isinstance(prior0,(tuple,list)) or len(prior0)!=26
                or any(not isinstance(row,(tuple,list)) or len(row)!=64 or
                       any(type(x) not in (int,float) or not math.isfinite(x) or not 0<x<1 for x in row) for row in prior0)):
            raise ValueError('Need fixed CPU prior for all 26x64 experts')
        super().__init__(slots,slot_bytes=slot_bytes,cache_budget_bytes=cache_budget_bytes,
                         transport=transport,protected_limit=protected_limit)
        self.prior0=prior0
        self.phase_layer=None;self.gate_known=None;self.cursor=None
        self.decode_step=None;self.completed_tokens=0;self.expected_layer=1
        self.pending_native={};self._pending_batch=None
        self.history=deque();self.counts=bytearray(26*64)
        self.profile_diagnostics=False;self.boundary_min_abs=None;self.temp_peak_bytes=None
        self.stats.update(bounded_choose_calls=0,bounded_choose_ns=0,
                          bounded_chosen_different_victim_attempts=0,bounded_scored_candidates=0)

    def begin_decode_token(self,step):
        self._check()
        if (type(step) is not int or step!=self.completed_tokens or self.decode_step is not None
                or self._batch_keys is not None or self.pending_native or self._pending_batch is not None):
            raise ValueError('Native decode token must start once in order')
        self.decode_step=step;self.expected_layer=1
        self.phase_layer=None;self.gate_known=None;self.cursor=None

    def set_phase(self,layer,*,gate_known):
        self._check()
        if (type(layer) is not int or not 1<=layer<=26 or type(gate_known) is not bool
                or self._batch_keys is not None):raise ValueError('Invalid native phase')
        if self.decode_step is not None:
            if layer!=self.expected_layer:raise ValueError('Native decode layer order differs')
            if gate_known and (self.phase_layer!=layer or self.gate_known is not False):
                raise ValueError('Gate completion must follow this layer E0')
            if not gate_known and self.phase_layer==layer and self.gate_known is False:
                raise ValueError('Duplicate E0 phase')
        self.phase_layer=layer;self.gate_known=gate_known
        self.cursor=layer%26+1 if gate_known else layer

    def begin_demand(self,keys):
        ordered=tuple(_key(key) for key in keys)
        if self.decode_step is not None:
            if (len(ordered)!=6 or len(set(ordered))!=6 or self.gate_known is not True
                    or self.phase_layer!=self.expected_layer or any(k[0]!=self.expected_layer or k[1]>=64 for k in ordered)):
                raise ValueError('Decode requires complete actual native Top6 after Gate')
        super().begin_demand(ordered)
        if self.decode_step is not None:self._pending_batch=ordered

    def end_demand(self):
        super().end_demand()
        if self.decode_step is not None:
            if self._pending_batch is None or self.expected_layer in self.pending_native:
                self.poisoned=True;raise RuntimeError('Native batch history missing or duplicate')
            mask=0
            for _,expert in self._pending_batch:mask|=1<<expert
            self.pending_native[self.expected_layer]=mask;self._pending_batch=None;self.expected_layer+=1

    def commit_native_token(self):
        self._check()
        if (self.decode_step is None or self._batch_keys is not None or self._pending_batch is not None
                or self.expected_layer!=27 or set(self.pending_native)!=set(range(1,27))):
            raise RuntimeError('Cannot publish incomplete native token')
        masks=tuple(self.pending_native[layer] for layer in range(1,27))
        if len(self.history)==16:
            old=self.history.popleft()
            for layer,mask in enumerate(old):
                while mask:
                    bit=mask & -mask;idx=layer*64+bit.bit_length()-1
                    self.counts[idx]-=1;mask-=bit
        for layer,mask in enumerate(masks):
            while mask:
                bit=mask & -mask;idx=layer*64+bit.bit_length()-1
                self.counts[idx]+=1;mask-=bit
        self.history.append(masks);self.completed_tokens+=1;self.decode_step=None
        self.pending_native={};self.expected_layer=1;self.phase_layer=None;self.gate_known=None;self.cursor=None

    def _choose(self,protected,*,blocking):
        started=time.perf_counter_ns() if self.profile_diagnostics else None
        try:
            if self.decode_step is None or self.completed_tokens<16:
                return super()._choose(protected,blocking=blocking)
            if self.cursor is None or self.gate_known is None:raise RuntimeError('Missing causal phase')
            for slot in self._slots:self._reap(slot)
            free=next((slot for slot in self._slots if slot.key is None and slot.pins==0),None)
            if free is not None:
                if free.transfer is not None or free.fences:
                    raise RuntimeError('Free slot unexpectedly has in-flight work')
                return free
            candidates=[]
            for key in self.probation:
                slot=self._by_key[key]
                if key not in protected and slot.pins==0:
                    candidates.append((key,slot))
                    if len(candidates)==16:break
            if not candidates:return super()._choose(protected,blocking=blocking)
            scores=[]
            for (layer,expert),_slot in candidates:
                p=(self.counts[(layer-1)*64+expert]+16*self.prior0[layer-1][expert])/32
                scores.append(((layer-self.cursor)%26)+26*((1-p)+(1-p)**2))
            # Containers are newly allocated Python temporaries; referenced slot
            # payload/key objects are shared and deliberately not recounted.
            if self.profile_diagnostics:
                size=sys.getsizeof(candidates)+sum(sys.getsizeof(pair) for pair in candidates)+sys.getsizeof(scores)+sum(sys.getsizeof(x) for x in scores)
                self.temp_peak_bytes=size if self.temp_peak_bytes is None else max(self.temp_peak_bytes,size)
                self.stats['bounded_scored_candidates']+=len(candidates)
            best=max(range(len(scores)),key=scores.__getitem__);chosen=0
            margin=scores[best]-scores[0]-13
            if self.profile_diagnostics:
                self.boundary_min_abs=abs(margin) if self.boundary_min_abs is None else min(self.boundary_min_abs,abs(margin))
            if margin>=0:chosen=best
            # This records a different victim selection attempt, not a
            # completed replacement: nonblocking busy/staging can still skip.
            if chosen:self.stats['bounded_chosen_different_victim_attempts']+=1
            slot=candidates[chosen][1]
            # Match original segmented semantics: chosen busy victim causes a
            # speculative skip; native demand waits rather than picking another.
            if slot.transfer is None and not slot.fences:return slot
            if not blocking:return None
            if slot.transfer is not None:
                slot.transfer.synchronize();slot.transfer=None;self.stats['transfer_waits']+=1
            for fence in slot.fences:fence.synchronize()
            slot.fences.clear();return slot
        finally:
            if started is not None:
                self.stats['bounded_choose_calls']+=1;self.stats['bounded_choose_ns']+=time.perf_counter_ns()-started

    def set_profile_diagnostics(self,enabled):
        """Optional separate profiling only; never enable for formal timing."""
        self._check()
        if type(enabled) is not bool or self.decode_step is not None:raise ValueError('Set diagnostics between forwards')
        self.profile_diagnostics=enabled

    def history_memory_bytes(self):
        """Measure live Python state; shared prior is reported separately."""
        def deep(value,seen):
            ident=id(value)
            if ident in seen:return 0
            seen.add(ident);size=sys.getsizeof(value)
            if isinstance(value,dict):size+=sum(deep(k,seen)+deep(v,seen) for k,v in value.items())
            elif isinstance(value,(tuple,list,deque)):size+=sum(deep(x,seen) for x in value)
            return size
        history_bytes=deep(self.history,set());counts_bytes=deep(self.counts,set())
        pending_bytes=deep(self.pending_native,set())+deep(self._pending_batch,set())
        return {'owned_history_bytes':history_bytes,'owned_counts_bytes':counts_bytes,
            'owned_pending_bytes':pending_bytes,'owned_total_bytes':history_bytes+counts_bytes+pending_bytes,
            'shared_prior_referenced_bytes':deep(self.prior0,set()),'observed_temp_peak_bytes':self.temp_peak_bytes,
            'score_boundary_min_abs':self.boundary_min_abs,
            'scope':'live Python objects; prior is shared and reported separately; temporary peak is observed, not allocator peak'}

    def close(self):
        if self.decode_step is not None or self.pending_native or self._pending_batch is not None:
            raise RuntimeError('Cannot close during an unpublished native token')
        return super().close()
