"""Explicit-capacity loading and full-pair audit of a 2500-token coarse bank.

The index references pre-existing BF16/FP32 trace files.  Nothing is allocated
until the caller explicitly supplies a coarse-data budget large enough for the
whole 2500-row payload.  This module itself grants no budget authorization; the
controller must pass the limit actually approved for the run.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from . import coarse_2500_manifest as manifest
from .common import check_lease, now, read_json, sha_file

EXPECTED_ROWS = 2500
PREVIOUS_LIMIT = 500_000_000
EXPECTED_PAYLOAD_BYTES = EXPECTED_ROWS * manifest.ROW_BYTES


def _validate_limit(index, *, coarse_limit_bytes):
    """Fail before materializing any tensor if the explicit limit is too small."""
    if type(coarse_limit_bytes) is not int or coarse_limit_bytes <= 0:
        raise ValueError('An explicit positive integer coarse_limit_bytes is required')
    if (index.get('schema') != manifest.SCHEMA or index.get('passed') is not True
            or index.get('index_only') is not True or index.get('selected_count') != EXPECTED_ROWS
            or index.get('row_payload_bytes') != manifest.ROW_BYTES
            or index.get('logical_payload_bytes') != EXPECTED_PAYLOAD_BYTES
            or len(index.get('representatives', [])) != EXPECTED_ROWS):
        raise ValueError('Expected a complete 2500-row index with the native payload geometry')
    if coarse_limit_bytes < EXPECTED_PAYLOAD_BYTES:
        raise ValueError('The explicit coarse-data limit is below the 2500-row BF16/FP32 payload')
    return EXPECTED_PAYLOAD_BYTES


def _pinned_sources():
    """Read current identities only; do not touch tensor payloads."""
    base_path, audit_path = manifest.BASE/'selection.json', manifest.BASE/'bank_audit.json'
    paths = {'base_selection_sha256':base_path, 'base_audit_sha256':audit_path,
             'continuation_sha256':manifest.CONTINUATION, 'source_manifest_sha256':manifest.SOURCE_MANIFEST,
             'continuation_receipt_sha256':manifest.CONTINUATION_RECEIPT}
    current = {name:sha_file(path) for name,path in paths.items()}
    if current != manifest.EXPECTED_INPUTS or not read_json(manifest.CONTINUATION_RECEIPT).get('passed'):
        raise ValueError('Pinned source or continuation receipt identity changed')
    return paths, current


def verify_index(index_path, *, coarse_limit_bytes, guard=lambda: None):
    """Reconstruct the expected coordinates from sealed source manifests."""
    guard()
    index_path = Path(index_path)
    if index_path.is_symlink() or not index_path.is_file():
        raise ValueError('The coordinate index must be a nonsymlink regular file')
    resolved = index_path.resolve(strict=True)
    if not resolved.is_relative_to(manifest.OUTPUT_ROOT.resolve()):
        raise ValueError('The index must be under the independent 2500/500 result root')
    index = read_json(resolved)
    _validate_limit(index, coarse_limit_bytes=coarse_limit_bytes)
    paths, hashes = _pinned_sources()
    guard()
    base = read_json(paths['base_selection_sha256'])
    prior_audit = read_json(paths['base_audit_sha256'])
    continuation = read_json(paths['continuation_sha256'])
    source = read_json(paths['source_manifest_sha256'])
    if (not prior_audit.get('passed') or prior_audit.get('records') != 2000
            or prior_audit.get('selection_sha256') != hashes['base_selection_sha256']
            or prior_audit.get('similarity', {}).get('nearest_max') != continuation.get('initial_max_fp64')):
        raise ValueError('Prior bank audit or its continuation changed')
    expected = manifest.assemble(base, continuation, source, hashes=hashes,
                                 trace_root=manifest.SOURCE_ROOT/'collection/build/traces')
    for name, value in expected.items():
        if index.get(name) != value:
            raise ValueError('Coordinate index differs from sealed sources: ' + name)
    if (index.get('code_sha256') != sha_file(manifest.__file__)
            or index.get('base_selection_path') != str(paths['base_selection_sha256'])
            or index.get('base_audit_path') != str(paths['base_audit_sha256'])
            or index.get('continuation_path') != str(paths['continuation_sha256'])
            or index.get('source_manifest_path') != str(paths['source_manifest_sha256'])):
        raise ValueError('Coordinate index source code or path identity changed')
    guard()
    return index, {'path':str(resolved), 'sha256':sha_file(resolved), 'source_hashes':hashes}


def _materialize(rows, *, guard):
    """Call only after source and explicit payload budget checks have passed."""
    from .wildchat_bank import _selected_arrays
    from .fine_sim_lru_replay import as_numpy_bank
    ordered, tensors = _selected_arrays(rows, guard=guard)
    return as_numpy_bank(tensors), ordered


def _check_arrays(arrays, n):
    specs = {'keys_a':((25,n,64),'float32'), 'keys_m':((25,n,64),'float32'),
             'values_a':((n,26,2048),'uint16'), 'values_m':((n,26,2048),'uint16'),
             'flags':((25,n),'uint8')}
    if set(arrays) != set(specs):
        raise ValueError('Loaded tensor fields differ from the native bank schema')
    for name,(shape,dtype) in specs.items():
        a = arrays[name]
        if tuple(a.shape) != shape or getattr(a.dtype,'name',str(a.dtype)) != dtype:
            raise ValueError('Loaded tensor geometry or dtype differs: ' + name)
    return sum(int(x.nbytes) for x in arrays.values())


def load_bank(index_path, *, coarse_limit_bytes, guard=lambda: None):
    """Return (NumPy BF16-bit-view arrays, canonical coordinates, audit data).

    ``coarse_limit_bytes`` is mandatory and means the authorized limit on the
    coarse numeric payload, not a cap on process RSS or temporary memory.
    Original source files remain an external read-only dependency.
    """
    index, identity = verify_index(index_path, coarse_limit_bytes=coarse_limit_bytes, guard=guard)
    guard()
    arrays, ordered = _materialize(index['representatives'], guard=guard)
    expected_order = sorted(index['representatives'], key=manifest.coordinate)
    if ordered != expected_order:
        raise ValueError('Materialized canonical order differs from the verified index')
    payload = _check_arrays(arrays, len(ordered))
    if payload != EXPECTED_PAYLOAD_BYTES or payload > coarse_limit_bytes:
        raise ValueError('Actual payload differs from the authorized 2500-row geometry')
    guard()
    files = {row['trace_path']:row['trace_sha256'] for row in ordered}
    return arrays, ordered, {'records':len(ordered), 'numeric_payload_bytes':payload,
        'coarse_limit_bytes':coarse_limit_bytes, 'previous_limit_bytes':PREVIOUS_LIMIT,
        'source_trace_count':len(files), 'source_trace_bytes':sum(Path(p).stat().st_size for p in files),
        'storage':'one reconstructed CPU numeric bank, original trace files external and read-only',
        'index_identity':identity}


def _audit_loaded(arrays, coordinates, *, guard):
    """Independent checks from the existing unchanged scientific implementation."""
    from .coarse_diverse_build import _source_audit, _similarity, _consumer_audit, _memory
    source = _source_audit(arrays, coordinates, coordinates, guard)
    similarity = _similarity(arrays, coordinates, guard, threshold=.9)
    consumer = _consumer_audit(arrays, coordinates, guard)
    return source, similarity, consumer, _memory()


def audit_bank(index_path, *, coarse_limit_bytes, guard=lambda: None):
    """Verify source bit patterns, every record pair, and FineState consumption."""
    start = time.monotonic()
    arrays, coordinates, storage = load_bank(index_path, coarse_limit_bytes=coarse_limit_bytes, guard=guard)
    source, similarity, consumer, memory = _audit_loaded(arrays, coordinates, guard=guard)
    if (source.get('rows_checked') != EXPECTED_ROWS
            or similarity.get('pairs_checked') != EXPECTED_ROWS*(EXPECTED_ROWS-1)//2
            or similarity.get('threshold_strict') != .9
            or not similarity.get('nearest_max') < .9
            or consumer.get('layers_checked') != 25):
        raise ValueError('The independent source, all-pair or consumer audit is incomplete')
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU-only bank audit unexpectedly initialized CUDA')
    guard()
    return {'passed':True, 'at':now(), 'records':EXPECTED_ROWS,
            'selection_index_sha256':storage['index_identity']['sha256'],
            'storage':storage, 'source_audit':source, 'similarity':similarity,
            'consumer_audit':consumer, 'memory':memory, 'cuda_initialized':False,
            'elapsed_seconds':time.monotonic()-start, 'code_sha256':sha_file(__file__)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--lease',type=Path,required=True)
    parser.add_argument('--coarse-limit-bytes',type=int,required=True,
                        help='Explicit authorized coarse numeric-payload limit; no implicit override')
    args=parser.parse_args()
    audit_path=args.audit.resolve()
    if (not audit_path.is_relative_to(manifest.OUTPUT_ROOT.resolve())
            or audit_path == args.index.resolve() or audit_path.exists()):
        raise ValueError('Use a new audit path under the independent result root')
    guard=lambda:check_lease(args.lease)
    result=audit_bank(args.index,coarse_limit_bytes=args.coarse_limit_bytes,guard=guard)
    guard()
    data=(json.dumps(result,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')
    audit_path.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(audit_path.parent).free-len(data) < 20<<30:
        raise OSError('The 20 GiB free-space reserve prevents audit publication')
    with tempfile.NamedTemporaryFile(mode='wb',prefix='.coarse2500-audit-',
                                     dir=audit_path.parent,delete=False) as stream:
        temp=Path(stream.name)
        try:
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        guard()
        os.link(temp,audit_path)
    finally:
        temp.unlink(missing_ok=True)
    print(json.dumps({'passed':result['passed'],'records':result['records'],
                      'nearest_mean':result['similarity']['nearest_mean'],
                      'nearest_max':result['similarity']['nearest_max']}),flush=True)


if __name__=='__main__':
    main()
