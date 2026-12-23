"""Index and reconstruct a diverse fixed bank from immutable real traces.

The index contains references, not a second copy of historical tensors.
The 800-request archive is an external dependency and must be retained.
At load time exactly one canonical, contiguous FineState bank is assembled.
"""
from __future__ import annotations

from collections import Counter
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from .common import atomic_json, check_lease, now, read_json, sha_file
from .fine_sim_lru_replay import as_numpy_bank, stable_coordinate
from .wildchat_bank import _selected_arrays

SCHEMA = 'wildchat-maxdiv-reference-bank-v1'
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
SOURCE_ROOT = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
SOURCE_MANIFEST = SOURCE_ROOT / 'collection/build/trace_manifest_0800.json'
EXPECTED_REQUESTS = 800
CAPACITY = 2000
PAYLOAD_ROW_BYTES = 225_817
BANK_LIMIT = 500_000_000
DISK_RESERVE = 20 << 30
DEFAULT_ROOT = Path('/opt/moe/data/results/deepseek_coarse_maxdiv_2000_v1')


def _regular_trace(item):
    """Resolve only an actual regular trace under the fixed experiment archive."""
    import stat
    source = Path(item['trace_path'])
    if source.is_symlink() or not stat.S_ISREG(source.lstat().st_mode):
        raise ValueError('Source trace must be a nonsymlink regular file')
    resolved = source.resolve(strict=True)
    allowed = (SOURCE_ROOT / 'collection/build/traces').resolve(strict=True)
    if not resolved.is_relative_to(allowed):
        raise ValueError('Source trace is outside the frozen build archive')
    return resolved


def _source_catalog(selection, source_manifest):
    """Validate the source split, revision and selector's immutable binding."""
    source_manifest = Path(source_manifest).resolve(strict=True)
    if source_manifest != SOURCE_MANIFEST.resolve(strict=True):
        raise ValueError('Only the frozen 800-request source manifest is accepted')
    if selection.get('source_manifest_sha256') != sha_file(source_manifest):
        raise ValueError('Selection source manifest SHA differs')
    source = read_json(source_manifest)
    if (not source.get('passed') or source.get('model_revision') != REVISION
            or source.get('request_count') != EXPECTED_REQUESTS
            or len(source.get('traces', [])) != EXPECTED_REQUESTS):
        raise ValueError('Unexpected source archive, model revision, or request count')
    items = {str(x['id']): x for x in source['traces']}
    if len(items) != EXPECTED_REQUESTS:
        raise ValueError('Duplicate source request IDs')
    return source, items


def _validated_rows(selection, source_manifest):
    if (not selection.get('passed') or selection.get('model_revision') != REVISION
            or selection.get('threshold_strict') != .9):
        raise ValueError('Selection revision, threshold, or validity differs')
    rows = selection.get('representatives')
    if (not isinstance(rows, list) or not 2 <= len(rows) <= CAPACITY
            or selection.get('selected_count') != len(rows)
            or len(rows) * PAYLOAD_ROW_BYTES > BANK_LIMIT):
        raise ValueError('Selection capacity or payload limit differs')
    source, items = _source_catalog(selection, source_manifest)
    seen, result = set(), []
    for rank, row in enumerate(rows):
        if not isinstance(row, dict) or row.get('selection_rank') != rank:
            raise ValueError('Selection rank is not consecutive')
        rid, step = row.get('request_id'), row.get('decode_step')
        if not isinstance(rid, str) or not rid or type(step) is not int or step < 1:
            raise ValueError('Invalid request or decode token identity')
        item = items.get(rid)
        if item is None or step >= item['n_decode'] or (rid, step) in seen:
            raise ValueError('Duplicate or out-of-range trace coordinate')
        for name in ('category', 'document_group', 'trace_path', 'trace_sha256'):
            if not row.get(name) or row[name] != item.get(name):
                raise ValueError('Selection provenance differs: ' + name)
        _regular_trace(item)
        seen.add((rid, step))
        result.append({k: row[k] for k in ('request_id', 'decode_step', 'category',
                      'document_group', 'trace_path', 'trace_sha256', 'selection_rank')})
    return source, sorted(result, key=stable_coordinate)


def create_index(folder, selection_path, *, guard=lambda: None):
    """Write a small immutable index, binding original trace IDs and SHA values.

    No source trace or preexisting result is modified. The caller supplies its
    existing resource lease through guard; selected traces are SHA-checked on
    actual load and audit, not blindly trusted by the consumer.
    """
    import shutil
    folder, selection_path = Path(folder), Path(selection_path).resolve(strict=True)
    if folder.exists():
        raise FileExistsError(folder)
    if folder.resolve().is_relative_to(SOURCE_ROOT.resolve()):
        raise ValueError('Cannot write inside the original source archive')
    guard()
    selection = read_json(selection_path)
    source, rows = _validated_rows(selection, SOURCE_MANIFEST)
    unique = {}
    for row in rows:
        item = Path(row['trace_path'])
        unique[str(item)] = {'sha256': row['trace_sha256'], 'bytes': item.stat().st_size}
    archive_bytes = sum(_regular_trace(item).stat().st_size for item in source['traces'])
    payload = {'schema': SCHEMA, 'passed': True, 'model_revision': REVISION,
               'records': len(rows), 'target_layers': list(range(2, 27)),
               'value_layers': list(range(1, 27)), 'values_dtype': 'BF16',
               'keys_dtype': 'FP32', 'logical_payload_bytes': len(rows) * PAYLOAD_ROW_BYTES,
               'logical_payload_limit_bytes': BANK_LIMIT,
               'selection_path': str(selection_path), 'selection_sha256': sha_file(selection_path),
               'source_manifest_path': str(SOURCE_MANIFEST.resolve()),
               'source_manifest_sha256': sha_file(SOURCE_MANIFEST),
               'dependency': {'self_contained': False, 'description': 'Original real trace archive is an external read-only dependency',
                   'selected_trace_count': len(unique), 'selected_trace_total_bytes': sum(x['bytes'] for x in unique.values()),
                   'full_800_trace_archive_bytes': archive_bytes, 'files': unique},
               'rows': rows}
    data = (json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('utf-8')
    folder.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(folder.parent).free - len(data) < DISK_RESERVE:
        raise OSError('20 GiB free-space reserve prevents index publication')
    guard()
    folder.mkdir(exist_ok=False)
    try:
        path = folder / 'manifest.json'
        with path.open('xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        # Only remove files and directory created in this invocation.
        path = folder / 'manifest.json'
        if path.exists():
            path.unlink()
        folder.rmdir()
        raise
    return {'records': len(rows), 'manifest_sha256': sha_file(folder/'manifest.json'),
            'index_bytes': len(data), 'logical_payload_bytes': payload['logical_payload_bytes'],
            'dependency': payload['dependency']}


def load_bank(folder, *, guard=lambda: None):
    """Reconstruct one canonical FineState-compatible NumPy bank in memory.

    Underlying trace hashes are verified in `_selected_arrays`, once per
    selected source request. BF16 output is a uint16 bit-view, not a cast.
    This is a read-only archive dependency, not a self-contained export.
    """
    folder = Path(folder)
    guard()
    index = read_json(folder / 'manifest.json')
    if index.get('schema') != SCHEMA or not index.get('passed'):
        raise ValueError('Invalid reference-bank index')
    selection_path = Path(index['selection_path'])
    if sha_file(selection_path) != index['selection_sha256']:
        raise ValueError('Selection file SHA changed')
    selection = read_json(selection_path)
    if index['source_manifest_sha256'] != sha_file(SOURCE_MANIFEST):
        raise ValueError('Source manifest SHA changed')
    _, rows = _validated_rows(selection, SOURCE_MANIFEST)
    if rows != index['rows'] or len(rows) != index['records']:
        raise ValueError('Saved row list differs from bound selection')
    ordered, tensor_arrays = _selected_arrays(rows, guard=guard)
    if ordered != rows:
        raise ValueError('Runtime row ordering differs from canonical index')
    arrays = as_numpy_bank(tensor_arrays)
    actual = sum(a.nbytes for a in arrays.values())
    if actual != index['logical_payload_bytes'] or actual > BANK_LIMIT:
        raise ValueError('Runtime payload size exceeds or differs from manifest')
    return arrays, ordered, {'records': len(rows), 'logical_payload_bytes': actual,
                             'index_bytes': (folder/'manifest.json').stat().st_size,
                             'manifest_sha256': sha_file(folder/'manifest.json'),
                             'dependency': index['dependency']}


def audit_bank(folder, *, guard=lambda: None):
    """Recheck all stored pairs, true-source bit patterns, and matching API."""
    from .coarse_diverse_build import _consumer_audit, _similarity, _source_audit
    arrays, coords, storage = load_bank(folder, guard=guard)
    # Load source a second time to independently verify BF16, keys and flags.
    source = _source_audit(arrays, coords, coords, guard)
    similarity = _similarity(arrays, coords, guard, threshold=.9)
    consumer = _consumer_audit(arrays, coords, guard)
    return {'passed': True, 'records': len(coords), 'storage': storage,
            'source_audit': source, 'similarity': similarity, 'consumer_audit': consumer}


def main():
    from .coarse_diverse_build import _memory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lease', type=Path, required=True)
    parser.add_argument('--audit', type=Path)
    args = parser.parse_args()
    selection = args.selection.resolve(strict=True)
    output = args.output.resolve()
    root = DEFAULT_ROOT.resolve()
    audit_path = (args.audit or output.parent / 'bank_audit.json').resolve()
    if (not selection.is_relative_to(root) or not output.is_relative_to(root)
            or not audit_path.is_relative_to(root) or audit_path == selection
            or audit_path == output or output in audit_path.parents):
        raise ValueError('All execution outputs must stay in the independent new results root')
    if audit_path.exists():
        raise FileExistsError('Preserve the previously published audit')
    guard = lambda: check_lease(args.lease)
    guard()
    start = time.monotonic()
    if not output.exists():
        create_index(output, selection, guard=guard)
    else:
        index = read_json(output / 'manifest.json')
        if index.get('selection_path') != str(selection) or index.get('selection_sha256') != sha_file(selection):
            raise ValueError('Existing bank index is bound to a different selection')
    audit = audit_bank(output, guard=guard)
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU-only audit unexpectedly initialized CUDA')
    guard()
    audit.update(at=now(), code_sha256=sha_file(__file__), selection_path=str(selection),
                 selection_sha256=sha_file(selection), elapsed_seconds=time.monotonic()-start,
                 cuda_initialized=False, memory=_memory())
    atomic_json(audit_path, audit)
    print(json.dumps({'passed': audit['passed'], 'records': audit['records'],
                      'nearest_mean': audit['similarity']['nearest_mean'],
                      'nearest_max': audit['similarity']['nearest_max'],
                      'audit_path': str(audit_path)}), flush=True)


if __name__ == '__main__':
    main()
