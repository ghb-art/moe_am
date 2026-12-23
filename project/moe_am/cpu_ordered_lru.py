"""Exact LRU traversal over the existing CPU slot descriptors.

This candidate changes no expert payload, transfer capacity, cache policy,
history or device residency. It adds two linked-list references to every
existing ``_Slot`` and a head/tail pair to the cache. Those are additional CPU
metadata, not zero-cost storage. The physical ``_slots`` order is unchanged,
including the indices used by outstanding leases.

No Torch import, model load, CUDA allocation or execution occurs here.
"""
from __future__ import annotations

import struct
import sys

from .cpu_fast_cache import FastConcurrentExpertSlotCache, FastExpertSlotCache


class OrderedLRUTraversal:
    """Preserve touched order while visiting the oldest eligible slots first.

    Initial empty slots retain their physical-index tie order. A successful
    touch receives the inherited strictly increasing clock and moves that node
    to the tail. Thus list order equals ``(occupied, touched, physical index)``
    for the cache's existing lifecycle: only initial empty slots are untouched.
    Plain caches retain owner-thread access; concurrent caches retain the
    inherited metadata lock around touches and victim selection.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        previous=None
        for slot in self._slots:
            slot._ordered_lru_prev=previous
            slot._ordered_lru_next=None
            if previous is not None:previous._ordered_lru_next=slot
            previous=slot
        self._ordered_lru_head=self._slots[0]
        self._ordered_lru_tail=previous

    def _touch(self,slot):
        super()._touch(slot)
        if slot is self._ordered_lru_tail:
            return
        previous,following=slot._ordered_lru_prev,slot._ordered_lru_next
        if previous is None:self._ordered_lru_head=following
        else:previous._ordered_lru_next=following
        following._ordered_lru_prev=previous
        tail=self._ordered_lru_tail
        tail._ordered_lru_next=slot
        slot._ordered_lru_prev=tail
        slot._ordered_lru_next=None
        self._ordered_lru_tail=slot

    def _best_victims(self,protected,busy):
        fallback=None
        slot=self._ordered_lru_head
        while slot is not None:
            if not slot.pins and id(slot) not in busy and slot.key not in protected:
                if fallback is None:fallback=slot
                if self._ready_slot(slot):return slot,fallback
            slot=slot._ordered_lru_next
        return None,fallback

    def _clear_ordered_links(self):
        # Adjacent next/prev pointers form Python reference cycles. Detach only
        # after the inherited drain has succeeded; an unsuccessful close must
        # retain the live cache structure for its required abort path.
        for slot in self._slots:
            slot._ordered_lru_prev=None
            slot._ordered_lru_next=None
        self._ordered_lru_head=self._ordered_lru_tail=None

    def close(self):
        result=super().close()
        self._clear_ordered_links()
        return result

    def abort(self):
        result=super().abort()
        self._clear_ordered_links()
        return result


class OrderedLRUExpertSlotCache(OrderedLRUTraversal,FastExpertSlotCache):
    pass


class OrderedLRUConcurrentExpertSlotCache(OrderedLRUTraversal,FastConcurrentExpertSlotCache):
    pass


def metadata_inventory(cache,reference=None):
    """Report added link capacity and shallow CPU containers, without guessing RSS.

    Logical reference bytes are *not* an allocator measurement. Python instance
    dictionaries may have spare capacity or shared key tables. Their shallow
    size excludes shared key storage and referenced payloads; do not add the two
    byte figures together or treat them as a complete memory peak.
    """
    if not isinstance(cache,OrderedLRUTraversal):
        raise TypeError('Expected an ordered-LRU candidate cache')
    def shallow(value):
        return sys.getsizeof(value.__dict__)+sum(sys.getsizeof(slot.__dict__) for slot in value._slots)
    count=len(cache._slots)
    result={'slot_count':count,'per_slot_link_fields':2,'cache_link_fields':2,
            'logical_link_reference_count':2*count+2,
            'logical_link_reference_bytes':(2*count+2)*struct.calcsize('P'),
            'instance_dictionary_shallow_bytes':shallow(cache),
            'new_gpu_payload_bytes':0,'new_pinned_payload_bytes':0,
            'new_history_payload_bytes':0,
            'scope':'Logical references and shallow instance dictionaries only; RSS/PSS and temporary peaks require separate measurement.'}
    if reference is not None:
        if len(reference._slots)!=count:raise ValueError('Reference slot capacity differs')
        result['reference_dictionary_shallow_bytes']=shallow(reference)
        result['dictionary_shallow_delta_bytes']=shallow(cache)-shallow(reference)
    return result
