"""Join original and resumed layer-1 keys without altering their bit patterns.

The caller must verify all source/sidecar receipts and exact run identities
before returning them from the supplied loaders. This module performs no I/O,
never changes old archives, and does not mark a scientific phase complete.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from moe_am.coarse_selection import _key_views
from moe_am.fine_sim_lru_state import _flags_valid

FAILURE_ID = 'wildchat:sample-0002'
LAYERS = tuple(range(1, 27))


def legacy_arrays_from_catalog(catalog):
    """Materialize a previously verified prefix dictionary without recasting.

    ``catalog`` comes from the resume core's SHA-verified prefix restore and
    maps token ID to (32-byte embedding SHA, 256-byte FP32 key). The SHA is
    retained for audit; this helper does not itself verify checkpoint weights.
    """
    if not isinstance(catalog, dict):
        raise ValueError('Expected verified legacy token catalog')
    if any(type(token) is not int or token < 0 or token >= (1 << 63) for token in catalog):
        raise ValueError('Invalid legacy token ID')
    ids = sorted(catalog)
    keys = np.empty((len(ids), 64), np.float32)
    embedding_sha = np.empty((len(ids), 32), np.uint8)
    for i, token in enumerate(ids):
        entry = catalog[token]
        if (not isinstance(entry, tuple) or len(entry) != 2
                or not isinstance(entry[0], bytes) or len(entry[0]) != 32
                or not isinstance(entry[1], bytes) or len(entry[1]) != 256):
            raise ValueError('Invalid verified legacy catalog bytes')
        embedding_sha[i] = np.frombuffer(entry[0], dtype=np.uint8)
        keys[i] = np.frombuffer(entry[1], dtype=np.float32)
    return {'token_ids': np.asarray(ids, np.int64), 'keys_e1': keys,
            'embedding_sha256': embedding_sha}


def prepare_join_mixed(keys25, rows, source_items, *, load_legacy, load_resumed,
                       load_source_coordinates, legacy_dictionary, guard=None,
                       prefix_count=711, expected_failure_id=FAILURE_ID):
    """Join sealed 2..26 keys and exact layer-1 keys for each legal row.

    Source order binds the legacy prefix: its occurrences were checked bitwise
    against one token-ID dictionary at initial production. For the resumed
    suffix, *every position* uses its own saved FP32 key. It never falls back
    to a dictionary for the suffix or silently deduplicates differing values.

    Loaders receive the original manifest row and must independently check the
    exact per-request receipt, source hash, and corresponding source identity.
    Embedding identity checks for the legacy dictionary and resumed sidecars
    are the caller's responsibility. ``valid`` is later fed to the unchanged
    selector's complete-key norm/value filter.
    """
    guard = guard or (lambda: None)
    if not all(callable(x) for x in (guard, load_legacy, load_resumed, load_source_coordinates)):
        raise ValueError('Explicit verified loaders and guard are required')
    if type(prefix_count) is not int or not 0 <= prefix_count <= len(source_items):
        raise ValueError('Invalid original request boundary')
    if expected_failure_id is not None:
        if prefix_count >= len(source_items) or source_items[prefix_count].get('id') != expected_failure_id:
            raise ValueError('Manifest no longer binds the original failed request')
    if any(not isinstance(item.get('id'), str) or not item['id'] for item in source_items):
        raise ValueError('Every source request needs a nonempty string ID')
    items = {item['id']: item for item in source_items}
    if len(items) != len(source_items):
        raise ValueError('Duplicate original request IDs')
    legacy_ids = {str(item['id']) for item in source_items[:prefix_count]}
    a, m = _key_views(keys25)
    n = len(rows)
    if a.shape != (25, n, 64) or m.shape != a.shape or a.dtype != np.float32 or m.dtype != np.float32:
        raise ValueError('Original FP32 keys must have target 2..26 shape [25,N,64]')
    ids = np.asarray(legacy_dictionary['token_ids'])
    values = np.asarray(legacy_dictionary['keys_e1'])
    if (ids.dtype != np.int64 or ids.ndim != 1 or (ids < 0).any()
            or (len(ids) > 1 and (np.diff(ids) <= 0).any())
            or values.dtype != np.float32 or values.shape != (len(ids), 64)):
        raise ValueError('Legacy dictionary requires unique sorted I64 IDs and FP32 keys')
    if any(not isinstance(row.get('request_id'), str) or type(row.get('decode_step')) is not int
           for row in rows):
        raise ValueError('Invalid candidate request ID or decode step')
    coords = [(row['request_id'], row['decode_step']) for row in rows]
    if any(left >= right for left, right in zip(coords, coords[1:])):
        raise ValueError('Candidate coordinates must be canonical, sorted, and unique')
    by_request = defaultdict(list)
    for index, row in enumerate(rows):
        rid, step = coords[index]
        item = items.get(rid)
        if (item is None or type(item.get('n_decode')) is not int
                or step < 1 or step >= item['n_decode']
                or any(row.get(key) != item.get(key) for key in
                       ('category', 'document_group', 'trace_path', 'trace_sha256'))):
            raise ValueError('Candidate differs from sealed source manifest')
        by_request[rid].append((index, step))
    keys_a = np.empty((26, n, 64), np.float32)
    keys_m = np.empty_like(keys_a)
    keys_a[1:], keys_m[1:] = a, m
    valid = np.ones(n, dtype=bool)
    populated = np.zeros(n, dtype=bool)
    counts = {'legacy': 0, 'resumed': 0}
    for rid, item in sorted(items.items()):
        guard()
        old = rid in legacy_ids
        sidecar = (load_legacy if old else load_resumed)(item)
        source = load_source_coordinates(item)
        count = item['n_decode']
        if type(count) is not int or not 0 <= count <= 64:
            raise ValueError('Invalid recorded decode count')
        a1 = np.asarray(sidecar['keys_a1'])
        flags = np.asarray(sidecar['flags_1'])
        steps = np.asarray(sidecar['decode_steps'])
        token_ids = np.asarray(sidecar['input_token_ids'])
        if (a1.dtype != np.float32 or a1.shape != (count, 64)
                or flags.dtype != np.uint8 or flags.shape != (count,)
                or steps.dtype != np.int64 or token_ids.dtype != np.int64
                or steps.shape != (count,) or token_ids.shape != (count,)
                or (token_ids < 0).any()
                or not np.array_equal(steps, np.arange(count, dtype=np.int64))
                or not np.array_equal(steps, np.asarray(source['decode_steps']))
                or not np.array_equal(token_ids, np.asarray(source['input_token_ids']))):
            raise ValueError('Layer-1 geometry or original token coordinates differ')
        ekeys = None
        if not old:
            if 'keys_e1' not in sidecar:
                raise ValueError('Resumed request requires per-position FP32 keys')
            ekeys = np.asarray(sidecar['keys_e1'])
            if ekeys.dtype != np.float32 or ekeys.shape != (count, 64):
                raise ValueError('Resumed embedding keys must be FP32 [D,64]')
        pairs = by_request.get(rid, ())
        if not pairs:
            continue
        row_indices = np.asarray([pair[0] for pair in pairs], np.int64)
        source_steps = np.asarray([pair[1] for pair in pairs], np.int64)
        keys_a[0, row_indices] = a1[source_steps]
        if old:
            token_subset = token_ids[source_steps]
            positions = np.searchsorted(ids, token_subset)
            if (positions >= len(ids)).any() or not np.array_equal(ids[positions], token_subset):
                raise ValueError('Legacy dictionary lacks an actually consumed token ID')
            keys_m[0, row_indices] = values[positions]
        else:
            keys_m[0, row_indices] = ekeys[source_steps]
        valid[row_indices] = _flags_valid(flags[source_steps])
        populated[row_indices] = True
        counts['legacy' if old else 'resumed'] += len(pairs)
    if not populated.all():
        raise ValueError('Some candidate layer-1 keys were not joined')
    return {'a': keys_a, 'm': keys_m}, valid, {
        'source_requests_checked': len(items), 'joined_rows': n,
        'legacy_candidates': counts['legacy'], 'resumed_candidates': counts['resumed'],
        'legacy_prefix_requests': len(legacy_ids),
        'layer1_flag_invalid_rows': int((~valid).sum()),
        'target_axis': list(LAYERS), 'dictionary_entries': len(ids),
        'key_bytes': int(keys_a.nbytes + keys_m.nbytes),
        'resumed_key_semantics': 'exact per-request decode position'}
