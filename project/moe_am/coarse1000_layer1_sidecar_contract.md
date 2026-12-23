# Layer-1 sidecar contract (worker integration draft)

This describes the proposed lossless first-pass schema; it is not a completion
receipt and the worker is not yet implemented. All tensors use native CPU
storage and are bound to the request, source trace SHA and run identity by
`coarse1000_layer1_supplement.commit_request`.

For build request `request_id`, store under
`ROOT/supplement/build_keys/<sha256(request_id)[:24]>.safetensors`:

* `decode_steps`: I64 `[D]`; `input_token_ids`: I64 `[D]`.
* `keys_a1`: F32 `[D,64]`; `flags_1`: U8 `[D]`.
* `embedding_new_ids`: I64 `[U]` for token IDs first seen in this committed
  request; `embedding_new_keys`: F32 `[U,64]`; `embedding_sha256`: U8 `[U,32]`.

The run processes the sealed build manifest in its stored deterministic order.
Every occurrence must be checked: the actual BF16 embedding bytes must equal
the fixed model embedding row, and actual `keys_e1` FP32 bytes must equal the
first observed key for that token. Any difference is fatal, including
differences caused by batch shape. Hashes bind persisted identity; within a
live process raw BF16 bytes and raw key bytes are compared directly.

After an interruption, read only sealed request sidecars, in manifest order;
verify receipt identity and SHA, reconstruct each catalog entry from its saved
key and fixed model embedding row, and verify the saved embedding SHA before
resuming. A source/identity mismatch or an orphan file stops recovery.
Publish a complete catalog only after all build requests are committed:
`ROOT/supplement/embedding_keys.safetensors` with `token_ids` I64 `[V]`,
`keys_e1` F32 `[V,64]` sorted by token ID; its SHA and all request receipt
SHAs are bound by the supplement stage marker. Per-request records retain the
embedding hashes. The global file repeats compact keys, not BF16 embeddings.

For selected old/new representatives, union coordinates by request; store only
`decode_steps` I64 `[K]`, `input_token_ids` I64 `[K]` and
`dense_m0` BF16 `[K,2048]` under
`ROOT/supplement/selected_m0/<sha256(request_id)[:24]>.safetensors`, with the
same identity-bound atomic receipt. Requests are drawn from the original build
manifest; selected steps must satisfy `1 <= u < n_decode`.

For the eighty original WildChat validation requests, supplement `a0` one
request at a time and pass it to the isolated CPU evaluation worker through
bounded in-memory IPC; score the request and release its raw tensor before the
next one. Only the preselected audit subset may persist its raw `a0`. Every
request and message must bind request ID, trace SHA and run identity. The GPU
producer and the CPU evaluator must independently obey their 4-CPU/64-GiB and
2-CPU/4-GiB limits and the platform admission policy. Neither this in-memory IPC
nor the full multi-stage worker exists yet. Do not persist all eighty `a0`
sidecars or count an unimplemented validation phase as complete.
