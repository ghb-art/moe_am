"""Experimental blocked refresh retaining the original one-row arithmetic.

This module is not imported by the active selector.  It is deliberately
limited to offline tests until exact replay, checkpoint handling, guard
latency, scientific review, and actual-scale performance have been verified.
"""
from __future__ import annotations

import heapq
import math

import numpy as np


def original_row_gains_with_shared_queries(engine, candidates):
    """Compute original one-candidate gains, reusing only each query tile.

    The contraction, shapes, score transformations, and accumulation for
    each row match ``CoverageEngine.gains([row])``.  No dot product is
    batched across candidate rows.  The numerical identity is still subject
    to verification against the actual NumPy build and source inputs.
    """
    rows = np.asarray(candidates, dtype=np.int64)
    if rows.ndim != 1 or ((rows < 0) | (rows >= engine.n)).any():
        raise ValueError('Candidates must be in-range rows')
    result = np.zeros(len(rows), dtype=np.float64)
    engine.candidate_evaluations += len(rows)
    for layer in range(engine.l):
        engine.guard()
        for start in range(0, engine.n, engine.qblock):
            engine.guard()
            queries = np.arange(start, min(start + engine.qblock, engine.n))
            qa = np.asarray(engine.a[layer, queries], np.float64)
            qm = np.asarray(engine.m[layer, queries], np.float64)
            for cs in range(0, len(rows), engine.cblock):
                engine.guard()
                for pos in range(cs, min(cs + engine.cblock, len(rows))):
                    candidate = rows[pos:pos + 1]
                    ca = np.asarray(engine.a[layer, candidate], np.float64)
                    score = np.einsum('ie,je->ij', qa, ca,
                                      dtype=np.float64, optimize=False)
                    cm = np.asarray(engine.m[layer, candidate], np.float64)
                    score += np.einsum('ie,je->ij', qm, cm,
                                       dtype=np.float64, optimize=False)
                    score *= .5
                    if not np.isfinite(score).all():
                        raise ValueError('Finite valid keys produced a nonfinite joint score')
                    score += 1.; score *= .5
                    score -= engine.best[layer, queries, None]
                    np.maximum(score, 0., out=score)
                    score *= engine._eligible_matrix(queries, candidate)
                    score *= engine.weights[layer, queries, None]
                    np.add.accumulate(score, axis=0, out=score)
                    result[pos:pos + 1] += score[-1]
    return result


def refresh_heap_best(heap, iteration, evaluate, batch_size=64):
    """Eagerly refresh stale heap leaders using *exact single-row* gains.

    With valid stale marginal upper bounds, extra eager refreshes cannot
    change the selected gain/row.  This helper tests that assumption for
    every refreshed item, preserving the original smallest-row tie-break.
    It does not supply checkpoint or live-process integration.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be positive')
    while heap:
        if heap[0][2] == iteration:
            upper, row, _ = heap[0]
            return -upper, row
        pending = []
        while heap and len(pending) < batch_size and heap[0][2] != iteration:
            pending.append(heapq.heappop(heap))
        try:
            gains = np.asarray(evaluate([row for _, row, _ in pending]),
                               dtype=np.float64)
            if gains.shape != (len(pending),):
                raise ValueError('Unexpected gain vector shape')
            for (upper, _, _), gain in zip(pending, gains):
                if not math.isfinite(float(gain)) or gain > -upper:
                    raise ArithmeticError('Exact lazy marginal bound increased')
        except BaseException:
            for item in pending:
                heapq.heappush(heap, item)
            raise
        for (_, row, _), gain in zip(pending, gains):
            heapq.heappush(heap, (-float(gain), row, iteration))
    return None
