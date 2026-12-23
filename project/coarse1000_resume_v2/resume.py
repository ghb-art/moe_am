"""Unintegrated layer-1 resumption core; does not launch a model or container.

An owner must supply a real platform lease, checkpoint, stage/receipt verifier,
budget, source loader, native replay and exclusive atomic publisher. The caller
must bind this source's SHA and all old input/model/code SHAs to a new run
identity. This module never publishes the old supplement's stage-complete flag.
"""
from __future__ import annotations

import hashlib
import math
import struct

PREFIX_COUNT = 711
TOTAL_COUNT = 800
EMBED_BYTES = 4096
KEY_BYTES = 256
FAILURE_ID = 'wildchat:sample-0002'


class EmbeddingMismatch(ValueError):
    def __init__(self, request_id, step, token_id, diagnostics):
        super().__init__('Native embedding differs from checkpoint/legacy')
        self.request_id = request_id
        self.step = step
        self.token_id = token_id
        self.diagnostics = tuple(diagnostics)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(data):
    return hashlib.sha256(data).digest()


def _key_diff(old, new):
    _require(isinstance(old, bytes) and len(old) == KEY_BYTES and
             isinstance(new, bytes) and len(new) == KEY_BYTES, 'Invalid key bytes')
    left, right = struct.unpack('<64f', old), struct.unpack('<64f', new)
    finite = [abs(a-b) for a, b in zip(left, right) if math.isfinite(a) and math.isfinite(b)]
    return {'fp32_bitwise_equal': old == new,
            'different_fp32_words': sum(old[i:i+4] != new[i:i+4] for i in range(0, KEY_BYTES, 4)),
            'finite_pairs': len(finite), 'max_abs_finite_difference': max(finite, default=None),
            'old_key_sha256': hashlib.sha256(old).hexdigest(),
            'new_key_sha256': hashlib.sha256(new).hexdigest()}


def _manifest(rows):
    _require(isinstance(rows, list) and len(rows) == TOTAL_COUNT, 'Expected exact 800 source requests')
    ids = [r['id'] for r in rows]
    _require(len(set(ids)) == TOTAL_COUNT and ids[PREFIX_COUNT] == FAILURE_ID,
             'Build order or failed request changed')
    for row in rows:
        _require(isinstance(row.get('id'), str) and isinstance(row.get('trace_sha256'), str)
                 and len(row['trace_sha256']) == 64 and type(row.get('n_decode')) is int
                 and 0 <= row['n_decode'] <= 64, 'Malformed source identity')


def _coordinates(row, payload):
    steps, ids = payload['decode_steps'], payload['input_token_ids']
    _require(isinstance(steps, (list, tuple)) and isinstance(ids, (list, tuple))
             and list(steps) == list(range(row['n_decode'])) and len(ids) == row['n_decode']
             and all(type(t) is int and t >= 0 for t in ids), 'Invalid token positions')
    return list(ids)


def restore_prefix(rows, load_legacy_verified, checkpoint_embedding, guard):
    """Restore old first-occurrence entries; old receipts remain immutable.

    ``load_legacy_verified(row)`` MUST use old identity-bound receipt, source
    and tensor SHA verification; it returns input coordinates and triples
    (token ID, checkpoint-embedding SHA256 bytes, original FP32 key bytes).
    The adapter is responsible for proving the old source/code/model identity.
    """
    _manifest(rows)
    catalog = {}
    for row in rows[:PREFIX_COUNT]:
        guard()
        payload = load_legacy_verified(row)
        ids = _coordinates(row, payload)
        additions = payload['embedding_first_occurrences']
        _require(isinstance(additions, (tuple, list)), 'Missing legacy dictionary fragment')
        for tid, embedding_sha, key in additions:
            _require(type(tid) is int and tid in ids and tid not in catalog,
                     'Duplicate or foreign legacy first occurrence')
            embedding = checkpoint_embedding(tid)
            _require(isinstance(embedding, bytes) and len(embedding) == EMBED_BYTES
                     and isinstance(embedding_sha, bytes) and len(embedding_sha) == 32
                     and _digest(embedding) == embedding_sha,
                     'Legacy embedding checkpoint identity differs')
            _require(isinstance(key, bytes) and len(key) == KEY_BYTES, 'Legacy key geometry differs')
            catalog[tid] = (embedding_sha, key)
        _require(all(t in catalog for t in ids), 'A legacy occurrence has no checked first entry')
    return catalog


def late_request(row, replay, checkpoint_embedding, catalog, guard):
    """Build an exact per-position payload; never merge keys by token ID.

    ``replay`` returns current consumed IDs/steps and raw BF16 embedding,
    FP32 a0 keys and FP32 embedding keys for *each* step, plus original flags.
    A mismatch with checkpoint embedding aborts; a different key is retained.
    """
    guard()
    out = replay(row)
    ids = _coordinates(row, out)
    n = len(ids)
    embeddings, akeys, ekeys, flags = (out[k] for k in
                                      ('embeddings', 'keys_a1', 'keys_e1', 'flags_1'))
    _require(all(len(x) == n for x in (embeddings, akeys, ekeys, flags)), 'Per-step arrays differ')
    diagnostics = []
    seen = {}
    for step, tid in enumerate(ids):
        guard()
        emb, ak, ek = embeddings[step], akeys[step], ekeys[step]
        _require(isinstance(emb, bytes) and len(emb) == EMBED_BYTES and
                 isinstance(ak, bytes) and len(ak) == KEY_BYTES and
                 isinstance(ek, bytes) and len(ek) == KEY_BYTES and
                 type(flags[step]) is int and 0 <= flags[step] <= 255, 'Invalid per-step bits')
        checkpoint = checkpoint_embedding(tid)
        _require(isinstance(checkpoint, bytes) and len(checkpoint) == EMBED_BYTES,
                 'Invalid checkpoint embedding')
        emb_equal = emb == checkpoint
        old = catalog.get(tid)
        if tid == 185:
            diag = {'token_id':tid, 'decode_step':step, 'embedding_bitwise_equal':emb_equal,
                    'embedding_sha256':hashlib.sha256(emb).hexdigest(),
                    'checkpoint_embedding_sha256':hashlib.sha256(checkpoint).hexdigest(),
                    'has_legacy_key':old is not None}
            if old is not None:
                diag.update(_key_diff(old[1], ek))
            diagnostics.append(diag)
        if not emb_equal or (old is not None and _digest(emb) != old[0]):
            raise EmbeddingMismatch(row['id'], step, tid, diagnostics)
        if tid in seen:
            _require(seen[tid] == _digest(emb), 'Repeated embedding bits differ')
        seen[tid] = _digest(emb)
    # Values are bytes on purpose: no dequantization, averaging or FP32 recast.
    payload = {'decode_steps':tuple(out['decode_steps']), 'input_token_ids':tuple(ids),
               'keys_a1':tuple(akeys), 'keys_e1':tuple(ekeys), 'flags_1':tuple(flags)}
    return payload, diagnostics


def run_remaining(rows, *, verify_old_identity, load_legacy_verified, checkpoint_embedding,
                  replay, load_committed, publish_exclusive, guard, budget, bind):
    """Run/resume the last 89 requests using explicitly supplied real adapters.

    ``bind`` must contain new-source identity and old frozen-config/manifest
    identities. Caller must validate all bytes, model revision, stage proofs,
    lock/lease and exact source SHA before entry; this function is deliberately
    not a production launcher. ``publish_exclusive`` must write safetensors,
    fsync, link-exclusively and seal a SHA-bound request receipt last. On an
    embedding mismatch no tensor is committed; diagnosis travels in exception
    context and the caller must record it without changing source evidence.
    """
    _manifest(rows)
    _require(callable(verify_old_identity) and verify_old_identity(bind) is True,
             'Old source identity is not verified')
    _require(callable(guard) and callable(budget) and callable(publish_exclusive),
             'Guard, budget and publisher are mandatory')
    guard(); budget(0)
    catalog = restore_prefix(rows, load_legacy_verified, checkpoint_embedding, guard)
    completed = []
    for row in rows[PREFIX_COUNT:]:
        guard()
        prior = load_committed(row, bind)
        if prior is not None:
            _require(prior.get('verified') is True and prior.get('id') == row['id']
                     and prior.get('source_sha256') == row['trace_sha256']
                     and prior.get('binding') == bind, 'Existing continuation receipt differs')
            completed.append(prior)
            print('continuation requests:', len(completed), '/', TOTAL_COUNT-PREFIX_COUNT, '(already sealed)', flush=True)
            continue
        payload, diagnostic = late_request(row, replay, checkpoint_embedding, catalog, guard)
        size = row['n_decode'] * (KEY_BYTES*2 + 8 + 8 + 1)
        budget(size + (64 << 10))
        guard()
        result = publish_exclusive(row, bind, payload, diagnostic)
        _require(result.get('verified') is True and result.get('id') == row['id']
                 and result.get('source_sha256') == row['trace_sha256']
                 and result.get('binding') == bind, 'Published continuation receipt differs')
        completed.append(result)
        print('continuation requests:', len(completed), '/', TOTAL_COUNT-PREFIX_COUNT, flush=True)
    _require(len(completed) == TOTAL_COUNT-PREFIX_COUNT, 'Continuation request count differs')
    for row, item in zip(rows[PREFIX_COUNT:], completed, strict=True):
        checksum = item.get('receipt_sha256')
        _require(item.get('id') == row['id'] and item.get('source_sha256') == row['trace_sha256'] and
                 isinstance(checksum, str) and len(checksum) == 64 and
                 all(c in '0123456789abcdef' for c in checksum),
                 'Continuation receipt SHA or ordering differs')
    return {'schema':'coarse1000-layer1-continuation-draft-v1', 'passed':True,
            'prefix_count':PREFIX_COUNT, 'new_count':len(completed),
            'receipt_ids':[r['id'] for r in completed],
            'receipt_index':[{'id':r['id'],'source_sha256':r['source_sha256'],
                              'receipt_sha256':r['receipt_sha256']} for r in completed], 'binding':bind,
            'old_supplement_stage_complete':False,
            'requires_separate_owner_release_and_stage_seal':True}


if __name__ == '__main__':
    raise SystemExit('Library skeleton only: real guarded adapters and owner required; no experiment was started.')
