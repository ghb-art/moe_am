"""Read native WildChat decode expert selections from the frozen study inputs.

Axis 1 corresponds to physical MoE layers 1..26. A row of probabilities becomes
available at its native gate; it must not be exposed to a pre-gate decision.
Prefill expert access order is not recorded in these tensors.
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from moe_am.history_bank_capacity import cohorts


REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'


@dataclass(frozen=True)
class Request:
    id: str
    category: str
    document_group: str
    ids: np.ndarray
    probabilities: np.ndarray
    trace_sha256: str

    @property
    def n_decode(self):
        return len(self.ids)


def _checked_bytes(path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Source SHA mismatch: {path}')
    return data


def _arrays(raw, n):
    header_stop = 8 + struct.unpack_from('<Q', raw)[0]
    if not 10 <= header_stop <= min(len(raw), 4 * 1024**2):
        raise ValueError('Invalid safetensors header')
    header = json.loads(raw[8:header_stop])
    payload = memoryview(raw)[header_stop:]

    def field(name, label, dtype, shape):
        entry = header[name]
        start, stop = entry['data_offsets']
        if (entry['dtype'] != label or tuple(entry['shape']) != shape
                or not 0 <= start <= stop <= len(payload)
                or stop - start != np.dtype(dtype).itemsize * int(np.prod(shape))):
            raise ValueError(f'Invalid {name} in the native trace')
        return np.frombuffer(payload[start:stop], dtype=dtype).reshape(shape)

    if not np.array_equal(field('decode_steps', 'I64', '<i8', (n,)), np.arange(n)):
        raise ValueError('Non-contiguous native decode positions')
    ids = field('expert_ids', 'I64', '<i8', (n, 26, 6))
    weights = field('expert_weights', 'F32', '<f4', (n, 26, 6))
    logits = field('router_logits', 'F32', '<f4', (n, 26, 64))
    if (np.any(ids < 0) or np.any(ids >= 64)
            or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)):
        raise ValueError('Invalid native Top-6 expert identities')
    if not np.isfinite(logits).all():
        raise ValueError('Non-finite native gate logits')
    # The recorded gate has norm_topk_prob=False and routed_scaling_factor=1.
    # Verify the restored full distribution against all recorded selected weights.
    probabilities = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    if not np.allclose(np.take_along_axis(probabilities, ids, axis=-1),
                       weights, rtol=2e-5, atol=1e-7):
        raise ValueError('Full softmax does not reproduce stored selected weights')
    selected_min = np.take_along_axis(logits, ids, axis=-1).min(axis=-1)
    if np.any((logits > selected_min[..., None]).sum(axis=-1) >= 6):
        raise ValueError('Native selection is inconsistent with saved logits')
    # Own only the compact arrays; retaining a view of raw would retain all a/m.
    compact_ids = ids.astype(np.uint8)
    compact_ids.flags.writeable = probabilities.flags.writeable = False
    return compact_ids, probabilities


def read_request(row):
    n = row['n_decode']
    meta = json.loads(_checked_bytes(row['metadata_path'], row['metadata_sha256']))
    if (not 0 <= n <= 64 or not meta['passed']
            or not meta['native_router_expert_arguments_equal']
            or meta['identity']['binding']['model_revision'] != REVISION
            or meta['physical_value_layers'] != list(range(1, 27))
            or any(meta[k] != row[k] for k in
                   ('id', 'category', 'document_group', 'n_decode', 'trace_sha256'))):
        raise ValueError(f"Native source identity mismatch for {row['id']}")
    raw = _checked_bytes(row['trace_path'], row['trace_sha256'])
    if row.get('storage'):
        storage = row['storage']
        if storage['codec'] != 'gzip-safetensors-v1' or len(raw) != storage['archive_bytes']:
            raise ValueError('Unexpected trace codec or compressed size')
        raw = gzip.decompress(raw)
        if len(raw) != storage['raw_bytes'] or hashlib.sha256(raw).hexdigest() != storage['raw_sha256']:
            raise ValueError('Uncompressed trace mismatch')
    ids, probabilities = _arrays(raw, n)
    return Request(row['id'], row['category'], row['document_group'], ids,
                   probabilities, row['trace_sha256'])


def load(scope):
    """Yield requests in sealed 'development', '17', or '23' order, including step 0."""
    for row in cohorts()[str(scope)]:
        yield read_request(row)
