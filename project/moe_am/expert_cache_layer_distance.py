"""Distance-based eviction for the existing fixed expert slots.

Only the owner thread may use this cache. The caller sets the E0 phase at a
real layer before submitting that layer's next-layer prediction. After the
actual native Gate, the entire physical-layer demand is passed to
``begin_demand``; all batch keys remain protected until ``end_demand``. The
model adapter must still execute the native expert order and BF16 math.

This file owns no tensor payload, pinned staging, GPU stream or model hook.
It reuses the caller-supplied slots/transport and the existing lease/fence and
failure-drain contract. A busy selected victim makes speculative admission
fail; true demand waits. No future routing IDs enter the replacement rule.
"""
from __future__ import annotations
from collections import OrderedDict
from .expert_cache_runtime import ExpertSlotCache, _key


class LayerDistanceExpertSlotCache(ExpertSlotCache):
    """Evict the furthest next possible physical layer; LRU within that layer."""
    def __init__(self, slots, *, slot_bytes, cache_budget_bytes, transport, layer_count=26):
        super().__init__(slots,slot_bytes=slot_bytes,cache_budget_bytes=cache_budget_bytes,
                         transport=transport)
        if type(layer_count) is not int or layer_count<2:
            raise ValueError('Expected at least two physical MoE layers')
        self.layer_count=layer_count
        # Only lightweight metadata. Slot tensors and transfer stages remain
        # exactly the caller's existing objects, with no additional payload.
        self.buckets={layer:OrderedDict() for layer in range(1,layer_count+1)}
        self.cursor=None;self.phase_layer=None;self.gate_known=None
        self._batch_keys=None;self._batch_order=();self._batch_offset=0
        self._starting_key=None

    def _valid_key(self,key):
        key=_key(key)
        if not 1<=key[0]<=self.layer_count or not 0<=key[1]<64:
            raise ValueError('Expert must be a valid physical MoE layer and ID')
        return key

    def set_phase(self,layer,*,gate_known):
        """Mark E0 before real Gate, or the current layer after its Gate."""
        self._check()
        if self._batch_keys is not None:
            raise RuntimeError('Cannot change cursor during native demand batch')
        if type(layer) is not int or not 1<=layer<=self.layer_count or type(gate_known) is not bool:
            raise ValueError('Invalid physical layer or phase')
        self.phase_layer=layer;self.gate_known=gate_known
        self.cursor=(layer % self.layer_count)+1 if gate_known else layer

    def begin_demand(self,keys):
        """Protect all actual Gate selections and advance to after-Gate phase."""
        self._check()
        if self._batch_keys is not None:raise RuntimeError('Native batch already active')
        order=tuple(sorted(self._valid_key(key) for key in keys))
        if (not order or len(set(order))!=len(order) or len(order)>len(self._slots)
                or len({key[0] for key in order})!=1):
            raise ValueError('Expected unique same-layer native Gate experts fitting the cache')
        layer=order[0][0]
        if self.gate_known is False and self.phase_layer != layer:
            raise ValueError('E0 phase does not match the actual native Gate layer')
        self.set_phase(layer,gate_known=True)
        self._batch_keys=frozenset(order);self._batch_order=order;self._batch_offset=0

    def end_demand(self):
        self._check()
        if self._batch_keys is None or self._batch_offset!=len(self._batch_order):
            raise RuntimeError('Native demand batch not fully consumed')
        self._batch_keys=None;self._batch_order=();self._batch_offset=0

    def _touch(self,slot):
        super()._touch(slot)
        if slot.key is not None:
            bucket=self.buckets[slot.key[0]]
            if slot.key in bucket:
                bucket.move_to_end(slot.key)
            elif slot.key != self._starting_key:
                raise RuntimeError('Resident missing from layer metadata')

    def _choose(self,protected,*,blocking):
        if self.cursor is None:raise RuntimeError('Layer phase is required')
        # Empty slots are preferred in original allocation order. A partially
        # occupied keyless slot is an unsafe invariant violation.
        for slot in self._slots:
            if slot.key is None and slot.pins==0:
                if slot.transfer is not None or slot.fences:
                    raise RuntimeError('Free slot unexpectedly has in-flight work')
                return slot
        victim=None
        for distance in range(self.layer_count-1,-1,-1):
            layer=(self.cursor-1+distance)%self.layer_count+1
            for key in self.buckets[layer]:
                slot=self._by_key.get(key)
                if slot is None or slot.key!=key:raise RuntimeError('Distance metadata mismatch')
                if key not in protected and slot.pins==0:
                    victim=slot;break
            if victim is not None:break
        if victim is None:return None
        self._reap(victim)
        if victim.transfer is None and not victim.fences:return victim
        if not blocking:return None
        if victim.transfer is not None:
            victim.transfer.synchronize();victim.transfer=None
            self.stats['transfer_waits']+=1
        for fence in victim.fences:fence.synchronize()
        victim.fences.clear()
        return victim

    def _start(self,key,slot,*,speculative=False):
        previous=slot.key
        if previous is not None and previous not in self.buckets[previous[0]]:
            self.poisoned=True;raise RuntimeError('Victim missing from layer metadata')
        self._starting_key=key
        try:
            started=super()._start(key,slot,speculative=speculative)
        finally:
            self._starting_key=None
        if not started:return False
        try:
            if previous is not None:del self.buckets[previous[0]][previous]
            if key in self.buckets[key[0]]:raise RuntimeError('Duplicate layer resident')
            self.buckets[key[0]][key]=None
        except BaseException:
            self.poisoned=True;raise
        return True

    def prefetch(self,key,*,protected=()):
        self._check();key=self._valid_key(key)
        protected=tuple(self._valid_key(x) for x in protected)
        if self._batch_keys is not None:raise RuntimeError('No prefetch during actual demand batch')
        if (self.gate_known is not False or self.phase_layer==self.layer_count
                or key[0]!=self.phase_layer+1 or any(x[0]!=key[0] for x in protected)):
            raise ValueError('Prefetch must target only the current E0 next physical layer')
        return super().prefetch(key,protected=protected)

    def acquire(self,key,*,protected=()):
        self._check();key=self._valid_key(key)
        protected=frozenset(self._valid_key(x) for x in protected)
        if self._batch_keys is None:raise RuntimeError('Native Gate demand batch is required')
        if self._batch_offset>=len(self._batch_order) or key!=self._batch_order[self._batch_offset]:
            raise ValueError('Native expert demand must use sorted batch order')
        lease=super().acquire(key,protected=protected|self._batch_keys)
        self._batch_offset+=1
        return lease

    def assert_consistent(self):
        self._check()
        keys=[key for bucket in self.buckets.values() for key in bucket]
        if (len(keys)!=len(set(keys)) or set(keys)!=set(self._by_key)
                or len(keys)>len(self._slots)
                or any(key[0]!=layer for layer,bucket in self.buckets.items() for key in bucket)):
            raise RuntimeError('Distance metadata and physical slots disagree')
        return True

    def close(self):
        if self._batch_keys is not None:raise RuntimeError('End native batch before closing')
        return super().close()
