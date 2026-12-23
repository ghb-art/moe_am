# Coarse 1000 layer-1 stage worker contract

The independent controller invokes the not-yet-implemented worker as
`python3 -m moe_am.coarse1000_layer1_worker --job JOB.json`. The job contains
`stage`, `identity`, `lease_path`, `output_dir`, `execution_dir`, and the
frozen `protocol`. The worker must validate the job, check the live lease and
budget as required, and preserve already completed request receipts.

Stages are ordered `contracts`, `smoke`, `supplement`, `select`, `values`,
`validation_evaluate`, `report`. The smoke and key/value supplement stages
run in the guarded GPU container; selection and reporting use the CPU guard.
`validation_evaluate` is **one combined stage** with a GPU producer and a
separately limited CPU consumer communicating through bounded in-memory IPC.
The production dual supervisor is not implemented; the controller explicitly
refuses this stage rather than running or marking its halves separately.
The worker itself must
enforce the exact scientific details and per-request resume requirements of
the approved plan; existence of this protocol does not implement those stages.

On successful completion only, publish
`output_dir/phases/STAGE/complete.json` with `passed: true`, exact `stage`,
exact `identity`, and nonempty `outputs`, mapping each path relative to
`output_dir` to its SHA-256 hex digest. Publish the marker after all outputs
are finalized. The controller verifies its identity, paths and hashes, the
original guard result, container termination, and resource release before
sealing its own stage receipt. An existing marker without the controller
receipt requires recovery audit and will not automatically be rerun.

The complete worker does **not** currently exist. No scientific status should
be inferred from the individual selector, supplement or evaluator functions.
