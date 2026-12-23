"""Experimental lazy refresh using assumed, externally validated bounds.

Nothing here is connected to a scientific run.  Numerical correctness is
conditional on ``error_bound`` covering *every* remaining candidate, not
just those evaluated exactly.  The old single-row calculation remains the
decision oracle; initial version-zero entries retain their original status.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Callable

import numpy as np

from .certified import upper_from_approximation


def import_old_heap(entries):
    """Wrap original (-gain,row,version) heap entries without altering them."""
    heap = []
    for neg_gain, row, version in entries:
        if (not math.isfinite(float(neg_gain)) or float(neg_gain) > 0 or
                isinstance(row, bool) or isinstance(version, bool) or
                int(row) != row or int(row) < 0 or int(version) != version or int(version) < 0):
            raise ValueError('Invalid original heap entry')
        heap.append((float(neg_gain), int(row), int(version), 'exact'))
    heapq.heapify(heap)
    return heap


def conditional_refresh_best(heap, iteration, *, batch_gain: Callable,
                             exact_gain: Callable, error_bound: float,
                             batch_size: int = 64):
    """Refresh stale bounds; never accept a batch result as the winner.

    A current batch upper bound which becomes competitive is recomputed by
    the original single-row oracle.  Strict row-ID ordering breaks ties.
    Existing version-zero heap entries represent the old initial batched
    values and are *not* recomputed for the first selection.
    """
    if (type(iteration) is not int or iteration < 0 or
            type(batch_size) is not int or batch_size < 1 or
            not math.isfinite(error_bound) or error_bound < 0):
        raise ValueError('Invalid batch geometry or error bound')
    while heap:
        neg_upper, row, version, kind = heap[0]
        if version > iteration or kind not in ('exact', 'upper'):
            raise ValueError('Invalid heap version or entry kind')
        if version == iteration and kind == 'exact':
            return -neg_upper, row
        if version == iteration and kind == 'upper':
            entry = heapq.heappop(heap)
            try:
                gain = float(exact_gain(row))
                if not math.isfinite(gain) or gain > -neg_upper:
                    raise ArithmeticError('Certified upper bound violated')
            except BaseException:
                heapq.heappush(heap, entry)
                raise
            heapq.heappush(heap, (-gain, row, iteration, 'exact'))
            continue
        pending = []
        while heap and len(pending) < batch_size and heap[0][2] != iteration:
            pending.append(heapq.heappop(heap))
        try:
            approximate = np.asarray(batch_gain([x[1] for x in pending]), dtype=np.float64)
            if (approximate.shape != (len(pending),) or not np.isfinite(approximate).all()
                    or (approximate < 0).any()):
                raise ValueError('Invalid batched gains')
            refreshed = []
            for (neg_upper, row, _, _), value in zip(pending, approximate):
                upper = min(-neg_upper, upper_from_approximation(float(value), error_bound))
                refreshed.append((-upper, row, iteration, 'upper'))
        except BaseException:
            for entry in pending:
                heapq.heappush(heap, entry)
            raise
        for entry in refreshed:
            heapq.heappush(heap, entry)
    return None
