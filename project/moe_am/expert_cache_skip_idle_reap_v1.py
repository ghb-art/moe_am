"""Opt-in bounded cache that skips no-op idle-slot reap calls.

No change is made to upstream classes or their installation.  The only intended
change in `_choose` is the guard around `_reap`; slot iteration, candidates,
scoring, pin protection, waits, diagnostics and failures match the pinned
bounded/segmented implementation.  In particular a completed event still gets
queried and synchronized; no live or pending event is skipped.

Empty `slot.fences` lists keep their identity instead of being replaced with a
new empty list.  Those lists are private slot metadata and must not be aliased
by external code.  The optimisation does not establish any real speedup or GPU
memory limit by itself.
"""
from . import expert_cache_bounded_wait_v1 as upstream

BOUNDED_SOURCE_SHA256='c1f6a61b12655b1e9ff4d2667caa45487fe0245f78913d6961f96d3e9e14f6ae'
SEGMENTED_SOURCE_SHA256='8977785408c5387f2b2433f49bd2fa4f349cc01b796681fac352de78970a02ae'


class SkipIdleReapBoundedCache(upstream.BoundedExpertSlotCache):
    """Opt-in method, same 320-slot ownership and native causal state."""

    def _choose(self,protected,*,blocking):
        started=upstream.time.perf_counter_ns() if self.profile_diagnostics else None
        try:
            if self.decode_step is None or self.completed_tokens<16:
                # Same ordered pass as upstream, skipping no-op idle slots.
                for slot in self._slots:
                    if slot.transfer is not None or slot.fences:self._reap(slot)
                # Remainder of SegmentedExpertSlotCache._choose, unchanged.
                free=[slot for slot in self._slots if slot.key is None and slot.pins==0]
                if free:
                    slot=free[0]
                else:
                    slot=None
                    for region in (self.probation,self.protected):
                        for key in region:
                            candidate=self._by_key[key]
                            if key not in protected and candidate.pins==0:
                                slot=candidate
                                break
                        if slot is not None:
                            break
                if slot is None:return None
                if slot.transfer is None and not slot.fences:return slot
                if not blocking:return None
                if slot.transfer is not None:
                    slot.transfer.synchronize()
                    slot.transfer=None
                    self.stats['transfer_waits']+=1
                for fence in slot.fences:fence.synchronize()
                slot.fences.clear()
                return slot
            if self.cursor is None or self.gate_known is None:raise RuntimeError('Missing causal phase')
            for slot in self._slots:
                if slot.transfer is not None or slot.fences:self._reap(slot)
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
            # Upstream delegates to segmented _choose, which repeats the full
            # reap pass. Preserve that second ordered pass and every subsequent
            # choice/wait; skip only idle-slot calls in the delegated path.
            if not candidates:
                for slot in self._slots:
                    if slot.transfer is not None or slot.fences:self._reap(slot)
                free=[slot for slot in self._slots if slot.key is None and slot.pins==0]
                if free:
                    slot=free[0]
                else:
                    slot=None
                    for region in (self.probation,self.protected):
                        for key in region:
                            candidate=self._by_key[key]
                            if key not in protected and candidate.pins==0:
                                slot=candidate
                                break
                        if slot is not None:break
                if slot is None:return None
                if slot.transfer is None and not slot.fences:return slot
                if not blocking:return None
                if slot.transfer is not None:
                    slot.transfer.synchronize();slot.transfer=None;self.stats['transfer_waits']+=1
                for fence in slot.fences:fence.synchronize()
                slot.fences.clear();return slot
            scores=[]
            for (layer,expert),_slot in candidates:
                p=(self.counts[(layer-1)*64+expert]+16*self.prior0[layer-1][expert])/32
                scores.append(((layer-self.cursor)%26)+26*((1-p)+(1-p)**2))
            if self.profile_diagnostics:
                size=upstream.sys.getsizeof(candidates)+sum(upstream.sys.getsizeof(pair) for pair in candidates)+upstream.sys.getsizeof(scores)+sum(upstream.sys.getsizeof(x) for x in scores)
                self.temp_peak_bytes=size if self.temp_peak_bytes is None else max(self.temp_peak_bytes,size)
                self.stats['bounded_scored_candidates']+=len(candidates)
            best=max(range(len(scores)),key=scores.__getitem__);chosen=0
            margin=scores[best]-scores[0]-13
            if self.profile_diagnostics:
                self.boundary_min_abs=abs(margin) if self.boundary_min_abs is None else min(self.boundary_min_abs,abs(margin))
            if margin>=0:chosen=best
            if chosen:self.stats['bounded_chosen_different_victim_attempts']+=1
            slot=candidates[chosen][1]
            if slot.transfer is None and not slot.fences:return slot
            if not blocking:return None
            if slot.transfer is not None:
                slot.transfer.synchronize();slot.transfer=None;self.stats['transfer_waits']+=1
            for fence in slot.fences:fence.synchronize()
            slot.fences.clear();return slot
        finally:
            if started is not None:
                self.stats['bounded_choose_calls']+=1
                self.stats['bounded_choose_ns']+=upstream.time.perf_counter_ns()-started
