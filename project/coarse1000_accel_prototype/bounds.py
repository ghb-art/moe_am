"""Conditional forward-error envelope for a simplified gains calculation.

This is a research prototype, not a verified bound for the installed NumPy
implementation. See README.md for assumptions that must be established before
using the result. No production experiment imports this module.
"""
from __future__ import annotations

import math
from fractions import Fraction


def conditional_gain_difference_bound(*, layers: int, rows: int, width: int,
                                      max_weight: float, max_best: float) -> float:
    """Conservative two-path absolute envelope under the README assumptions.

    Both paths must evaluate the same nonnegative weighted objective, differing
    only in the summation tree of the two dot products. The same fixed `best`,
    mask, weights and candidate must be used. No values outside the verified
    input restrictions are accepted.
    """
    if any(type(x) is not int or x < 1 for x in (layers, rows, width)):
        raise ValueError('positive integer geometry required')
    cells = layers * rows
    if cells > 2**30 or width > 4096:
        raise ValueError('geometry outside conditional derivation')
    max_weight, max_best = float(max_weight), float(max_best)
    if not math.isfinite(max_weight) or not 0 <= max_weight <= 1:
        raise ValueError('weights must be finite and in [0, 1]')
    if not math.isfinite(max_best) or not 0 <= max_best <= 1024:
        raise ValueError('best values must be finite and in [0, 1024]')
    # u is the unit roundoff for binary64 under round-to-nearest. All FP32
    # inputs are assumed finite with abs(key) <= 2. Upper bounds include room
    # for transformed score, per-cell dot/add/clip/mask/weight, both possible
    # reduction paths, and ordinary binary64 rounding in this calculation.
    unit = 2.0**-53
    weight_sum_upper = math.nextafter(cells * max_weight, math.inf)
    score_upper = 4 * width + max_best + 16
    cell_ops = 8 * width + 128
    reduction_ops = 2 * cells + 128
    if unit * (cell_ops + reduction_ops) >= 0.5:
        raise ValueError('roundoff bound is outside its valid domain')
    # Underflow allowances: absolute error per elementary result is below
    # 2**-1074; 1e-280 per cell is deliberately vastly larger for the domain.
    answer = (16 * weight_sum_upper * score_upper *
              (cell_ops + reduction_ops) * unit + cells * 1e-280)
    return math.nextafter(answer, math.inf)


def conditional_weight_sum_bound(*, layers: int, rows: int, width: int,
                                 query_block: int, weight_sum_upper: int = 2,
                                 max_abs_key: int = 2,
                                 max_best: int = 1024) -> float:
    """Conditional bound exploiting the sum, rather than max, of weights.

    This remains an experimental bound: its stated floating-point and
    NumPy-kernel assumptions must be checked before any production use.
    Fractions avoid rounding the bound down during its own calculation.
    """
    geometry = (layers, rows, width, query_block, weight_sum_upper,
                max_abs_key, max_best)
    if any(type(v) is not int or v < 1 for v in geometry):
        raise ValueError('positive integer geometry and bounds required')
    if layers > 128 or rows > 100_000 or width > 4096:
        raise ValueError('geometry outside conditional model')
    u = Fraction(1, 2**53)

    def gamma(n):
        if n * u >= 1:
            raise ValueError('roundoff model outside its valid domain')
        return n * u / (1 - n * u)

    # Both the single-column and batched paths must consist of conventional
    # binary64 products/sums, using each dot term once, with finite keys,
    # nonnegative weights, the same per-cell best/mask, and no overflow.
    # The cell budget bounds both dot branches and score transformations;
    # the reduction budget covers each query-block prefix sum followed by
    # the layer/block accumulation, including a factor-two safety margin.
    magnitude = max_abs_key * max_abs_key * width + max_best + 16
    cell = gamma(8 * width + 128) * magnitude
    blocks = (rows + query_block - 1) // query_block
    reduction = gamma(2 * (min(query_block, rows) + layers * blocks) + 128)
    one_path = weight_sum_upper * ((1 + reduction) * (cell + u * (magnitude + cell))
                                   + reduction * magnitude)
    # 1e-280 dominates accumulated binary64 subnormal/FTZ error in the
    # bounded geometry. It is not intended as a bound for other dtypes.
    answer = 2 * one_path + Fraction(1, 10**280)
    return math.nextafter(float(answer), math.inf)
