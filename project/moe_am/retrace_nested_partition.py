"""Nested partitions for three ordered confidence bands on a shared set of heads."""
from functools import lru_cache
from math import isfinite


def optimize(utility, frequencies, lookup_ms, unused_key_ms, budget_ms):
    """Maximize hits subject to a mean CPU proxy. No fixed number of lookups.

    utility[tier][i][j] is the sum of hits on calibration steps in that
    tier from using one history lookup to serve [i,j), zero-based. All
    tiers share the finest tier's bank of keys. A high-confidence group
    consists of one or more medium groups, each made up of fine groups.
    """
    length = len(utility[0])
    if (len(utility) != 3 or len(frequencies) != 3 or not length
            or any(len(u) != length or any(len(row) != length+1 for row in u) for u in utility)
            or not all(isfinite(x) and x > 0 for x in frequencies) or abs(sum(frequencies)-1) > 1e-8
            or not (0 <= unused_key_ms <= lookup_ms <= budget_ms and isfinite(budget_ms))):
        raise ValueError('Invalid population, costs or interval scores')

    @lru_cache(None)
    def solve(start, end, counts):
        # Split at the first end of the coarsest selected tier; allocate
        # its finer groups recursively. Counts are non-increasing.
        if counts[-1] == 1:
            finer = solve(start, end, counts[:-1]) if len(counts)>1 else (0, ())
            return (utility[len(counts)-1][start][end]+finer[0], finer[1]+((end,),))
        best = None
        for mid in range(start+1, end-counts[-1]+2):
            # Non-increasing prefix counts and remaining counts, with
            # at least one layer per group in both subintervals.
            allocations = [(1,)]
            for k in reversed(range(len(counts)-1)):
                allocations = [(n,)+tail for tail in allocations for n in range(
                    max(tail[0],counts[k]-(end-mid)),
                    min(mid-start,counts[k]-counts[k+1]+tail[0])+1)]
            for take in allocations:
                remain = tuple(n-used for n,used in zip(counts,take))
                a = solve(start,mid,take)
                b = solve(mid,end,remain)
                score = a[0]+b[0]
                if best is None or score>best[0]:
                    best = score,tuple(left+right for left,right in zip(a[1],b[1]))
        if best is None:
            raise ValueError((start,end,counts))
        return best

    best, options = None, []
    for x in range(1,length+1):
        for y in range(1,x+1):
            for z in range(1,y+1):
                counts = (x,y,z)
                calls = sum(f*n for f,n in zip(frequencies,counts))
                cost = calls*lookup_ms + (x-calls)*unused_key_ms
                if cost > budget_ms + 1e-12:
                    break
                score, layouts = solve(0,length,counts)
                options.append((counts,calls,cost,score))
                key = (score,-cost,-x)
                if best is None or key > best[0]:
                    best = key,layouts
    solve.cache_clear()
    return best[1], options
