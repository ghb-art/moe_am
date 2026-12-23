# Synthetic certified selection prototype

This standalone prototype is not connected to the live selector or its
checkpoints. It demonstrates only a sufficient branch-and-bound rule: if every
candidate is supplied with an upper bound that provably dominates the gain
returned by the existing single-row path, exact evaluation of contenders cannot
change the selected row or the smallest-row tie break. It keeps the current
single-row computation as the decision oracle.

The first greedy selection is an explicit exception: the current implementation
selects directly from its precomputed batch gains, without reevaluating the
initial heap with single-row arithmetic. `initial_batch_best` preserves this
behavior; using the single-row oracle at that step can change the winner at a
floating-point boundary. Later stale heap entries require their original
single-row gains. Inputs to either helper must be restricted to the category
currently eligible under the original selection sequence.

The code does **not** provide a numerical error bound for NumPy's `einsum`,
FP64 summation, clipping, masking, or accumulation. A batch approximation and
its bound would require a separate, verified derivation for the fixed image,
including subnormals, floating-point modes, arithmetic sequence and all
rounding. Tests that fabricate valid upper bounds do not prove those bounds for
real data and do not demonstrate a performance improvement.

`bounds.conditional_gain_difference_bound` explores a deliberately loose
absolute envelope. Its **conditional** model is binary64 round-to-nearest,
finite FP32 keys with absolute value at most 2, identical nonnegative weights
bounded by `max_weight`, identical nonnegative `best` bounded by `max_best`,
and dot products made from at most a conventional linear/pairwise tree of
`width` multiplications and additions (or fused multiply-add equivalents).
The transformed score, subtraction, clipping and weighted accumulation must
match `CoverageEngine.gains`, and each input term must enter at most once.
The model budgets `8*width+128` elementary operations per cell and
`2*layers*rows+128` accumulation operations. With unit roundoff `u=2^-53`,
`(1+u)^n-1 <= 2*n*u` when `n*u<0.5`. A score magnitude ceiling is
`4*width+max_best+16`; the weight sum is conservatively bounded by
`layers*rows*max_weight`. The envelope is
`16*weight_sum_ceiling*score_ceiling*(cell_ops+reduction_ops)*u` plus a
generous absolute subnormal allowance. It permits a changed dot-reduction tree
and then requires a fresh original single-candidate gain for every contender
not eliminated by that envelope. Near ties consequently fall back to exact
evaluation, including the row-ID tie-break.

This derivation has **not** been independently proved for every elementary
operation and every NumPy `einsum`/`accumulate` build or floating-point mode.
The host Python lacks NumPy. Exploratory fixed-image tests have run inside the
already running selection container, without a separate acceptance receipt.
It is not established that the full pool's `weights` and `best` satisfy the
provided ceilings, or that this loose envelope prunes enough candidates. A
production integration would require all those checks, a verified error proof,
fixed-image adversarial tests and performance evidence; until then the live
selector remains unchanged.

One NumPy batched-dot test deliberately uses small dyadic values, for which
the dot-product sums are exactly representable and a zero error bound is
valid. This does not generalize to the experiment's normalized FP32 keys. It
is skipped when NumPy is absent from the selected Python environment.

The synthetic suite also exercises the existing 26-layer `CoverageEngine`
after three updates, comparing batched and single-row gains and the chosen row.
It uses generated inputs and cannot establish the bound for the real dataset.
An exploratory run inside the existing CPU-only selection container passed
all 11 tests; it did not use the independent guarded owner/receipt workflow
and is not a formal experiment acceptance or speed measurement.

`real_sample.py` additionally compares batched, query-sharing single-row,
and original single-row gains on up to 504 real, eligible positions from
eight build requests. It validates the sealed
manifest and relevant source and sidecar hashes and checks the active lease.
It does not use the validation set, write data, change the live selector, or
prove correctness on the full 50,076-row pool. Its printed timings include
only this small exploratory calculation, not production construction time.
Set `COARSE1000_SAMPLE_POSITIONS` to 1–63 positions per request; the default
is two. It must run only under the existing CPU resource constraints.

`exact_blocked.py` explores a more conservative alternative: it shares the
query tile but invokes the existing shape of the single-candidate dot
contraction separately for each row.  A helper refreshes stale heap entries
in groups, preserving candidate tie order and rejecting increasing stale
bounds. `exact_selection.py` packages that idea in a standalone checkpoint-
compatible selector. Neither is wired into the live selector. Exploratory
synthetic tests (including full 26-layer selection and synthetic checkpoint
resume) passed within the live CPU container; they are not formal acceptance. Exact
full-run resume against a real checkpoint, guard/cancellation latency, memory
limits, and production-scale performance remain unverified. A 50,076-query
read-only real-data probe replayed the 32 already selected gains bitwise and
compared the next 64 stale candidates bitwise. Both the conservative and
conditional approaches returned the same next winner in one real-heap
selection after refreshing 2,423 candidates each; they did not evaluate every
candidate in that heap, and nothing was published as formal selection.
One separate 504-position real subset produced identical 16 selections.
All probes ran inside the existing selection container, without an
independent acceptance receipt, while the formal selector was also running.

`conditional_batch.py` explores batched gains used solely as conditional
upper bounds; any candidate selected is recomputed using the old single-row
oracle, while the first old version-zero entry is preserved. The tighter
conditional bound in `bounds.py` uses total nonnegative weight <= 2, rather
than the maximum weight multiplied by every cell. It assumes round-to-nearest
binary64, finite bounded FP32 keys, the same original best/mask/weight values,
non-overflowing ordinary multiply/add reductions that use each dot term once,
and no unaccounted effect larger than its subnormal allowance. These
assumptions and the stated operation budgets have not been independently
validated on the installed NumPy binary for every case, so it is **not** a
verified error proof and must not be attached to the formal selection. Small
synthetic tests and one 504-position real-key sample passed; neither proves
the condition for every one of the 50,076 candidates.

Run small CPU-only synthetic tests:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -m unittest coarse1000_accel_prototype.test_certified
```
