# Conditional numerical argument for exploratory batching

This document explains an attempted error envelope; it is not a verified
property of the scientific run. The production selector does not use it.

Let `u = 2^-53` and `gamma(k) = k*u/(1-k*u)`. For the same saved `best`,
eligibility mask and nonnegative weights, suppose both gain paths evaluate the
same dot-product terms with ordinary correctly rounded binary64 arithmetic,
using each term once. A fused multiply-add or a different reduction tree is
allowed, but each dot and transformed cell must fit in the conservative
`8*width + 128` operation allowance. There must be no overflow and no
unaccounted floating-point mode. FP32 keys are finite and their absolute
components are at most 2; `best` is finite, nonnegative and at most 1024.

Each exact product has magnitude at most 4. With `width` terms, the sum of
absolute products is at most `4*width`. Both dot branches, the additions,
scale factors and subtraction of `best` are overbounded by
`C = 4*width + 1024 + 16`. Since clipping at zero is 1-Lipschitz, one
unweighted cell's error against exact real arithmetic is conservatively
budgeted as `cell = gamma(8*width+128)*C`. Boolean masking cannot amplify it.
Multiplication by a nonnegative weight adds at most
`u*weight*(C+cell)` under the model.

The original method accumulates within a query block and then across layer
and block outputs. For `L` layers, `N` rows and query block `b`, a deliberately
overstated operation count is `2*(min(b,N)+L*ceil(N/b))+128`. Call its
`gamma` value `g`. If the exact sum of all stored weights is at most `W=2`,
the accumulated error of one path is conservatively budgeted as

```
W * ((1+g) * (cell + u*(C+cell)) + g*C).
```

The difference of two paths is bounded by twice that quantity. The prototype
adds `10^-280` as an absolute allowance for binary64 subnormal/flush-to-zero
effects in its bounded geometry, and uses exact rational arithmetic plus an
upward `nextafter` for the final bound. ReLU and nonnegative summation are
important to this argument; it does not apply unchanged to arbitrary scores.

The real probe checks finite nonnegative weights, a floating sum below 1.5,
and finite `best` within range; the selection engine separately checks every
key is finite and close to unit norm. Before using the `W=2` premise in a
production proof, an independent audit must account for floating error in
that sum, all `einsum`/`accumulate` implementation paths, compiler/CPU modes,
and the exact number of elementary operations. The assumptions must cover
*all* candidates, including candidates that are never recomputed exactly.
The small tests and 64-candidate real probe do not prove this.

If the bound were established, batched gains could be treated as upper bounds
only. Any candidate reaching the top is then recomputed with the original
single-row path; near ties are evaluated as needed, with original row order
breaking ties. Existing version-zero initial scores must retain the original
batch semantics. A checkpoint transition would require separate source and
result provenance rather than silently impersonating the old selector.
