"""Branch-and-bound over *externally certified* upper bounds.

The caller must establish upper[i] >= the original single-row gain(i).
This prototype does not derive or validate such bounds for NumPy, and it is
therefore not a production implementation of the WildChat selector.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterable


def initial_batch_best(batch_gains: Iterable[tuple[int, float]]):
    """Select the first row from the original batch gains in its eligible class.

    Initial version-zero heap entries are not refreshed by the existing
    selector's single-row arithmetic before the first greedy selection.
    """
    seen = set()
    best = None
    for row, gain in batch_gains:
        if type(row) is not int or row < 0 or row in seen:
            raise ValueError("row IDs must be unique nonnegative integers")
        seen.add(row)
        gain = float(gain)
        if not math.isfinite(gain) or gain < 0:
            raise ValueError("initial batch gains must be finite and nonnegative")
        if best is None or gain > best[0] or (gain == best[0] and row < best[1]):
            best = gain, row
    return best


def certified_best(bounds: Iterable[tuple[int, float]], exact_gain: Callable[[int], float]):
    """Return (gain, row, n_exact), preferring lower row on equal gain.

    Bounds may be +inf to force exact evaluation. NaNs, -inf and repeated row
    IDs fail closed. The returned candidate is always evaluated exactly. When
    equality with an upper bound is possible, a smaller row is still evaluated
    so that the original coordinate tie-breaking rule is preserved.
    """
    heap = []
    seen = set()
    for row, upper in bounds:
        if type(row) is not int or row < 0 or row in seen:
            raise ValueError("row IDs must be unique nonnegative integers")
        upper = float(upper)
        if math.isnan(upper) or upper == -math.inf:
            raise ValueError("invalid upper bound")
        seen.add(row)
        heapq.heappush(heap, (-upper, row))
    if not heap:
        return None
    best = None
    count = 0
    while heap:
        neg_upper, row = heapq.heappop(heap)
        upper = -neg_upper
        if best is not None:
            best_gain, best_row = best
            if upper < best_gain or (upper == best_gain and row > best_row):
                break
        gain = float(exact_gain(row))
        count += 1
        if not math.isfinite(gain) or gain > upper:
            raise ArithmeticError("invalid exact gain or violated bound")
        if best is None or gain > best[0] or (gain == best[0] and row < best[1]):
            best = gain, row
    return best[0], best[1], count


def upper_from_approximation(approximate: float, absolute_error_bound: float) -> float:
    """Round the sum upward by one binary64 step, provided the bound is valid.

    This only protects rounding of the addition; it does not prove that the
    caller's supplied absolute error bound covers the underlying calculation.
    """
    approximate, absolute_error_bound = float(approximate), float(absolute_error_bound)
    if (not math.isfinite(approximate) or not math.isfinite(absolute_error_bound)
            or absolute_error_bound < 0):
        raise ValueError("finite approximate value and nonnegative bound required")
    return math.nextafter(approximate + absolute_error_bound, math.inf)
