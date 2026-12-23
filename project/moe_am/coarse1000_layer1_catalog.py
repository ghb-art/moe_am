"""Lossless token-ID keyed layer-1 embedding/key catalog.

Call ``prepare`` without mutating state, atomically persist the returned new
records with the request sidecar, then ``commit``. On resume, reconstruct each
embedding from the fixed checkpoint, verify its saved SHA and restore its key.
No numeric conversion or quantization occurs in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

EMBEDDING_BYTES = 2048 * 2
KEY_BYTES = 64 * 4


@dataclass(frozen=True)
class Entry:
    token_id: int
    embedding: bytes
    key: bytes

    @property
    def embedding_sha256(self):
        return sha256(self.embedding).digest()


def _entry(token_id, embedding, key):
    if type(token_id) is not int or token_id < 0:
        raise ValueError('Invalid token ID')
    if not isinstance(embedding, bytes) or len(embedding) != EMBEDDING_BYTES:
        raise ValueError('Embedding must be the complete native BF16 byte representation')
    if not isinstance(key, bytes) or len(key) != KEY_BYTES:
        raise ValueError('Key must be the complete FP32 byte representation')
    return Entry(token_id, embedding, key)


class EmbeddingCatalog:
    def __init__(self):
        self._entries = {}

    def __len__(self):
        return len(self._entries)

    def prepare(self, token_ids, embeddings, keys):
        """Check *every* occurrence and return a transaction of new entries.

        The catalog remains unchanged if any embedding or key differs, or if
        iteration stops early. Tokens repeated within the same request are
        checked just as strictly as tokens seen in a previous request.
        """
        pending = {}
        for tid, embedding, key in zip(token_ids, embeddings, keys, strict=True):
            item = _entry(tid, embedding, key)
            old = pending.get(tid, self._entries.get(tid))
            if old is not None and old != item:
                raise ValueError('Repeated token differs in native BF16 embedding or FP32 key: ' + str(tid))
            if old is None:
                pending[tid] = item
        return tuple(pending.values())

    def commit(self, pending):
        """Commit only after the bound per-request sidecar was sealed."""
        checked = {}
        for item in pending:
            if not isinstance(item, Entry):
                raise ValueError('Expected validated catalog entry')
            item = _entry(item.token_id, item.embedding, item.key)
            if item.token_id in checked or item.token_id in self._entries:
                raise ValueError('Duplicate or stale catalog transaction')
            checked[item.token_id] = item
        self._entries.update(checked)

    def restore(self, token_id, embedding, key, embedding_sha256):
        """Restore a sealed entry against bytes read from the fixed model."""
        item = _entry(token_id, embedding, key)
        if not isinstance(embedding_sha256, bytes) or embedding_sha256 != item.embedding_sha256:
            raise ValueError('Persisted embedding identity does not match fixed checkpoint')
        self.commit((item,))

    def entries_sorted(self):
        return tuple(self._entries[k] for k in sorted(self._entries))


def request_payload(output, catalog):
    """Prepare one exact-dtype sidecar and an uncommitted catalog transaction.

    Only a0 keys, coordinates, validity, and new dictionary entries are kept;
    no full a0, m0, z0 or embedding vectors are saved. The caller must persist
    the sidecar and receipt successfully before committing the transaction.
    """
    import torch
    fields = ('embedding', 'keys_a1', 'keys_e1', 'flags_1', 'decode_steps', 'input_token_ids')
    if not all(k in output for k in fields):
        raise ValueError('Native per-request supplement is incomplete')
    e, ka, ke, flags = (output[k] for k in fields[:4])
    steps, ids = output['decode_steps'], output['input_token_ids']
    if not all(isinstance(t, torch.Tensor) and t.device.type == 'cpu'
               for t in (e, ka, ke, flags, steps, ids)):
        raise ValueError('All supplement values must be CPU tensors')
    n = int(ids.numel())
    if (ids.dtype != torch.int64 or tuple(ids.shape) != (n,)
            or steps.dtype != torch.int64 or tuple(steps.shape) != (n,)
            or e.dtype != torch.bfloat16 or tuple(e.shape) != (n, 2048)
            or ka.dtype != torch.float32 or tuple(ka.shape) != (n, 64)
            or ke.dtype != torch.float32 or tuple(ke.shape) != (n, 64)
            or flags.dtype != torch.uint8 or tuple(flags.shape) != (n,)):
        raise ValueError('Layer-1 supplement tensor shape/dtype differs')
    if steps.tolist() != list(range(n)):
        raise ValueError('Decode steps are not contiguous')
    raw = lambda t: t.contiguous().view(torch.uint8).numpy().tobytes()
    pending = catalog.prepare(ids.tolist(), (raw(e[i]) for i in range(n)),
                              (raw(ke[i]) for i in range(n)))
    def keys_tensor(entries):
        if not entries:
            return torch.empty((0, 64), dtype=torch.float32)
        return torch.stack([torch.frombuffer(bytearray(x.key), dtype=torch.float32).clone() for x in entries])
    def hashes_tensor(entries):
        if not entries:
            return torch.empty((0, 32), dtype=torch.uint8)
        return torch.tensor([list(x.embedding_sha256) for x in entries], dtype=torch.uint8)
    return {'decode_steps': steps.contiguous(), 'input_token_ids': ids.contiguous(),
            'keys_a1': ka.contiguous(), 'flags_1': flags.contiguous(),
            'embedding_new_ids': torch.tensor([x.token_id for x in pending], dtype=torch.int64),
            'embedding_new_keys': keys_tensor(pending),
            'embedding_sha256': hashes_tensor(pending)}, pending


def restore_payload(payload, catalog, embedding_row):
    """Restore persisted entries after identity/SHA validation by the caller.

    ``embedding_row`` returns the native BF16 bytes from the fixed model table
    for a token. Saved SHA binds those bytes across interrupted runs.
    """
    import torch
    names = ('embedding_new_ids', 'embedding_new_keys', 'embedding_sha256')
    if not all(k in payload for k in names):
        raise ValueError('Missing deduplicated embedding fields')
    ids, keys, hashes = (payload[k] for k in names)
    if not all(isinstance(t, torch.Tensor) and t.device.type == 'cpu' for t in (ids, keys, hashes)):
        raise ValueError('Catalog payload must be CPU tensors')
    n = int(ids.numel())
    if (ids.dtype != torch.int64 or tuple(ids.shape) != (n,)
            or keys.dtype != torch.float32 or tuple(keys.shape) != (n, 64)
            or hashes.dtype != torch.uint8 or tuple(hashes.shape) != (n, 32)):
        raise ValueError('Catalog payload shape/dtype differs')
    raw = lambda t: t.contiguous().view(torch.uint8).numpy().tobytes()
    tokens = ids.tolist()
    embeddings = [embedding_row(token) for token in tokens]
    raw_keys = [raw(keys[i]) for i in range(n)]
    if any(sha256(embedding).digest() != raw(hashes[i]) for i, embedding in enumerate(embeddings)):
        raise ValueError('Persisted embedding identity does not match fixed checkpoint')
    pending = catalog.prepare(tokens, embeddings, raw_keys)
    if len(pending) != n:
        raise ValueError('Duplicate or previously restored token')
    catalog.commit(pending)


def catalog_payload(catalog):
    """Export a sorted compact catalog suitable for safetensors persistence."""
    import torch
    entries = catalog.entries_sorted()
    if not entries:
        return {'token_ids': torch.empty((0,), dtype=torch.int64),
                'keys_e1': torch.empty((0, 64), dtype=torch.float32)}
    return {'token_ids': torch.tensor([x.token_id for x in entries], dtype=torch.int64),
            'keys_e1': torch.stack([torch.frombuffer(bytearray(x.key), dtype=torch.float32).clone() for x in entries])}
