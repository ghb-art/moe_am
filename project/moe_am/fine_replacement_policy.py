"""Bounded fine-history eviction policies over the unchanged native matcher.

FIFO remains the original ``FineState``. LRU and CLOCK only change the victim
order of ``coarse_recent``; neither performs similarity-based admission nor
reads model labels. The caller must publish only completed true decode tokens,
as required by the existing ``CpuFineRequest`` adapter.
"""
from __future__ import annotations

from collections import OrderedDict
import weakref

import numpy as np

from .fine_sim_lru_state import FineState

POLICIES = ('fifo', 'lru', 'clock')
DEFAULT_CAPACITY = 500


class _ClockOrder(OrderedDict):
    """FIFO order with a lazy second chance at eviction, not on prediction.

    ``_prediction_uses`` is already updated by the original matcher. Comparing
    it with the count at the previous scan implements a reference bit without
    clearing usage statistics or adding work to each prediction event.
    """

    def __init__(self, state):
        super().__init__()
        self._state_ref = weakref.ref(state)

    def popitem(self, last=True):
        if last:
            return super().popitem(last=True)
        state = self._state_ref()
        if state is None:
            raise RuntimeError('Fine-history owner is no longer alive')
        if not self:
            raise KeyError('dictionary is empty')
        # Every referenced slot is cleared on its first visit. Thus at most
        # one complete revolution plus one step is needed for each eviction.
        for _ in range(len(self) + 1):
            slot = next(iter(self))
            uses = int(state._prediction_uses[slot])
            observed = int(state._clock_seen_uses[slot])
            if uses < observed:
                raise RuntimeError('CLOCK usage counter regressed within a slot generation')
            state.policy_scans += 1
            if uses > observed:
                state._clock_seen_uses[slot] = uses
                state.policy_second_chances += 1
                self.move_to_end(slot)
                continue
            state._clock_seen_uses[slot] = 0
            return super().popitem(last=False)
        raise RuntimeError('CLOCK did not find a bounded eviction victim')


class ReplacementFineState(FineState):
    """Existing ``coarse_recent`` state with LRU or CLOCK victim ordering.

    A 'hit' means a fine row selected by the existing layer matcher, as counted
    by ``FineState._prediction_uses``; it does not imply a correct expert ID or
    a successful subsequent composed-state routing operation. LRU changes the
    eviction order on such a hit, while CLOCK records the same hit lazily.
    """

    def __init__(self, arrays, coordinates, *, policy, capacity=DEFAULT_CAPACITY, **kwargs):
        if policy not in ('lru', 'clock'):
            raise ValueError('ReplacementFineState supports only lru or clock')
        if 'mode' in kwargs or 'tau' in kwargs:
            raise ValueError('Replacement policies always use unconditional coarse_recent admission')
        super().__init__(arrays, coordinates, mode='coarse_recent', capacity=capacity, **kwargs)
        self.replacement_policy = policy
        self.policy_scans = 0
        self.policy_second_chances = 0
        self._clock_seen_uses = np.zeros(capacity, dtype=np.int64) if policy == 'clock' else None
        if policy == 'clock':
            self._lru = _ClockOrder(self)

    def match(self, li, qa, qm, *, request_id, group, step, cutoff=None):
        result = super().match(li, qa, qm, request_id=request_id, group=group,
                               step=step, cutoff=cutoff)
        if self.replacement_policy == 'lru' and result['source'] == 'fine':
            self._lru.move_to_end(int(result['row']))
        return result

    def snapshot(self, *, stream_position, random_state):
        out = super().snapshot(stream_position=stream_position, random_state=random_state)
        out['replacement_policy'] = self.replacement_policy
        out['policy_scans'] = self.policy_scans
        out['policy_second_chances'] = self.policy_second_chances
        if self.replacement_policy == 'clock':
            out['clock_seen_uses'] = self._clock_seen_uses.tolist()
        return out

    def restore(self, snapshot, loader):
        if snapshot.get('replacement_policy') != self.replacement_policy:
            raise ValueError('Checkpoint replacement policy changed')
        scans = snapshot.get('policy_scans')
        chances = snapshot.get('policy_second_chances')
        if any(type(x) is not int or x < 0 for x in (scans, chances)) or chances > scans:
            raise ValueError('Checkpoint replacement counters are invalid')
        observed = None
        if self.replacement_policy == 'clock':
            observed = snapshot.get('clock_seen_uses')
            if (not isinstance(observed, list) or len(observed) != self.capacity
                    or any(type(x) is not int or x < 0 for x in observed)):
                raise ValueError('CLOCK checkpoint reference counters are invalid')
            active = {row['slot']: row for row in snapshot.get('slots', [])}
            for slot, seen in enumerate(observed):
                if ((slot not in active and seen != 0)
                        or (slot in active and seen > active[slot]['prediction_uses'])):
                    raise ValueError('CLOCK checkpoint counter is inconsistent with active slots')
        out = super().restore(snapshot, loader)
        self.policy_scans, self.policy_second_chances = scans, chances
        if observed is not None:
            self._clock_seen_uses[:] = observed
        return out

    def policy_memory_bytes(self):
        """Explicit incremental metadata; payload/accounting stays in parent."""
        return {'policy': self.replacement_policy,
                'clock_counter_bytes': 0 if self._clock_seen_uses is None else int(self._clock_seen_uses.nbytes),
                'policy_scans': self.policy_scans,
                'policy_second_chances': self.policy_second_chances}


def make_fine_state(arrays, coordinates, *, policy='fifo', capacity=DEFAULT_CAPACITY, **kwargs):
    """Construct the unmodified FIFO baseline or an independent candidate."""
    if policy not in POLICIES:
        raise ValueError('Unknown fine-history eviction policy')
    if policy == 'fifo':
        if 'mode' in kwargs or 'tau' in kwargs:
            raise ValueError('FIFO baseline requires unconditional coarse_recent admission')
        return FineState(arrays, coordinates, mode='coarse_recent', capacity=capacity, **kwargs)
    return ReplacementFineState(arrays, coordinates, policy=policy, capacity=capacity, **kwargs)
