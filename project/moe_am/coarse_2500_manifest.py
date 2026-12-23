"""Create a small, source-bound 2500-coordinate continuation index.

This module stores no a/m tensors and does not alter the existing archive.
The resulting rows have the metadata required by wildchat_bank._selected_arrays,
but loading full BF16/FP32 payloads would exceed the previous 500 MB coarse
bank limit and therefore remains a separate, explicit operation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

from .common import check_lease, now, read_json, sha_file

REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
SOURCE_ROOT = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
SOURCE_MANIFEST = SOURCE_ROOT/'collection/build/trace_manifest_0800.json'
BASE = Path('/opt/moe/data/results/deepseek_coarse_maxdiv_2000_v1')
CONTINUATION = Path('/opt/moe/data/results/deepseek_coarse_threshold_05_v1/result.json')
CONTINUATION_RECEIPT = Path('/opt/moe/data/execution/deepseek_coarse_threshold_05_v1/run.json')
OUTPUT_ROOT = Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1')
SCHEMA = 'wildchat-coarse2500-coordinate-index-v1'
ROW_BYTES = 225_817
CATEGORIES = frozenset(('chat', 'code', 'knowledge', 'math', 'planning',
                        'summary', 'translation', 'writing'))
EXPECTED_INPUTS = {
    'base_selection_sha256':'f9f857d264f8b202ca4a9b1049eeae24bdbb4e30320f66f0b54b30ab0bda40eb',
    'base_audit_sha256':'59dc28d257aac2c4fc8cb50c9b00df0320d74f44a3e7dd2c701ed1e85e16f9bb',
    'continuation_sha256':'72a453767b854d5374e2938cb9e3f3574fe5ed62bb50459e3224fc70971bb4c5',
    'source_manifest_sha256':'b9ffbedd135cd49b23ad75f9122d4cb1c865352f90a2066c881fd1777f0ae171',
    'continuation_receipt_sha256':'ab6bcb9d4651af042f95d51c850c589ada5b4ab002d311ab67185474d1a88167'}


def coordinate(row):
    rid, step = row.get('request_id'), row.get('decode_step')
    if not isinstance(rid, str) or not rid or type(step) is not int or step < 1:
        raise ValueError('A real request ID and decode step >= 1 are required')
    return rid, step


def _source_identity(item, *, trace_root):
    path = Path(item['trace_path'])
    if path.is_symlink() or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError('A source trace must be an actual nonsymlink regular file')
    if not path.resolve(strict=True).is_relative_to(Path(trace_root).resolve(strict=True)):
        raise ValueError('A source trace escaped the frozen build archive')
    sha = item.get('trace_sha256')
    if not isinstance(sha, str) or len(sha) != 64:
        raise ValueError('A source trace SHA-256 is required')
    try:
        bytes.fromhex(sha)
    except ValueError as error:
        raise ValueError('Invalid source trace SHA-256') from error
    if item.get('category') not in CATEGORIES or not isinstance(item.get('document_group'), str) or not item['document_group']:
        raise ValueError('An approved category and nonempty document group are required')


def assemble(base, continuation, source, *, hashes, trace_root, base_count=2000, add_count=500,
             require_requests=800):
    """Validate sealed inputs and return an ordered, compact coordinate index.

    The index preserves all base rows followed by the first ``add_count`` rows
    in the sealed farthest-first continuation; it does not select on outcomes.
    The inherited <0.5 upper bound is from the audited 4244-row superset, not
    a newly computed exact maximum for this 2500-row subset.
    """
    if any(type(x) is not int or x < 1 for x in (base_count, add_count, require_requests)):
        raise ValueError('Requested counts must be positive integers')
    if (not source.get('passed') or source.get('model_revision') != REVISION
            or source.get('request_count') != require_requests
            or len(source.get('traces', [])) != require_requests):
        raise ValueError('Source manifest revision or request count differs')
    if (not base.get('passed') or base.get('model_revision') != REVISION
            or base.get('selected_count') != base_count
            or len(base.get('representatives', [])) != base_count
            or base.get('source_manifest_sha256') != hashes['source_manifest_sha256']):
        raise ValueError('Original fixed bank or source binding differs')
    identity = continuation.get('source_identity', {})
    if (not continuation.get('passed') or continuation.get('initial_count') != base_count
            or continuation.get('threshold') != .5
            or continuation.get('comparison') != 'strictly less'
            or continuation.get('added_below_threshold', 0) < add_count
            or len(continuation.get('added_coordinates', [])) < add_count
            or not 0 <= continuation.get('final_max_fp64', 1) < .5
            or identity.get('selection_sha256') != hashes['base_selection_sha256']
            or identity.get('source_sha256') != hashes['source_manifest_sha256']
            or identity.get('old_audit_sha256') != hashes['base_audit_sha256']):
        raise ValueError('Continuation, threshold, or source binding differs')
    items = {str(item['id']): item for item in source['traces']}
    if len(items) != require_requests:
        raise ValueError('Duplicate source request ID')
    seen, rows = set(), []
    for rank, entry in enumerate([*base['representatives'], *continuation['added_coordinates'][:add_count]]):
        rid, step = coordinate(entry)
        key = (rid, step)
        item = items.get(rid)
        if key in seen or item is None or type(item.get('n_decode')) is not int or step >= item['n_decode']:
            raise ValueError('Duplicate or out-of-range source coordinate')
        _source_identity(item, trace_root=trace_root)
        if rank < base_count:
            if entry.get('selection_rank') != rank:
                raise ValueError('Original selection rank differs')
            for key_name in ('category', 'document_group', 'trace_path', 'trace_sha256'):
                if entry.get(key_name) != item.get(key_name):
                    raise ValueError('Original row metadata differs from source: ' + key_name)
        seen.add(key)
        row = {'request_id':rid, 'decode_step':step, 'selection_rank':rank,
               **{k:item[k] for k in ('category','document_group','trace_path','trace_sha256')}}
        if item.get('metadata_path'):
            row['source_metadata_path'] = item['metadata_path']
        rows.append(row)
    category_counts = Counter(row['category'] for row in rows)
    return {'schema':SCHEMA, 'passed':True, 'index_only':True,
            'model_revision':REVISION, 'selected_count':len(rows),
            'base_count':base_count, 'added_count':add_count,
            'selection_rule':'unchanged 2000-row bank plus first 500 sealed farthest-first continuation rows',
            'selection_order':'base rank followed by continuation order',
            'target_layers':list(range(2,27)), 'values_dtype':'BF16', 'keys_dtype':'FP32',
            'row_payload_bytes':ROW_BYTES, 'logical_payload_bytes':len(rows)*ROW_BYTES,
            'previous_coarse_payload_limit_bytes':500_000_000,
            'payload_exceeds_previous_limit':len(rows)*ROW_BYTES > 500_000_000,
            'payload_loaded_or_written':False,
            'inherited_subset_max_upper_bound':continuation['final_max_fp64'],
            'subset_max_exact_independent_audit':'not yet measured',
            'upper_bound_explanation':'subset of the <0.5 4244-row continuation under the prior FP32 error-bound screen and selective FP64 checks; the subset maximum can be lower',
            'representatives':rows, 'selected_by_category':dict(sorted(category_counts.items())),
            'selected_request_count':len({row['request_id'] for row in rows}),
            **hashes}


def make_index(output, *, lease=None):
    """Bind the exact existing receipts and write only a new JSON index."""
    guard = lambda: check_lease(lease)
    guard()
    output = Path(output).resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()) or output == OUTPUT_ROOT.resolve():
        raise ValueError('Output must be within the dedicated 2500/500 results root')
    if output.exists():
        raise FileExistsError('An existing result is preserved')
    base_path, audit_path = BASE/'selection.json', BASE/'bank_audit.json'
    original, audit, continuation, source = map(read_json, (base_path, audit_path, CONTINUATION, SOURCE_MANIFEST))
    hashes = {'base_selection_sha256':sha_file(base_path), 'base_audit_sha256':sha_file(audit_path),
              'continuation_sha256':sha_file(CONTINUATION), 'source_manifest_sha256':sha_file(SOURCE_MANIFEST),
              'continuation_receipt_sha256':sha_file(CONTINUATION_RECEIPT)}
    if hashes != EXPECTED_INPUTS or not read_json(CONTINUATION_RECEIPT).get('passed'):
        raise ValueError('Pinned source or original continuation receipt changed')
    if (not audit.get('passed') or audit.get('records') != 2000
            or audit.get('selection_sha256') != hashes['base_selection_sha256']
            or audit.get('similarity', {}).get('nearest_max') != continuation.get('initial_max_fp64')):
        raise ValueError('Prior 2000-row bank audit differs from continuation')
    result = assemble(original, continuation, source, hashes=hashes,
                      trace_root=SOURCE_ROOT/'collection/build/traces')
    result.update(at=now(), code_sha256=sha_file(__file__),
                  base_selection_path=str(base_path), source_manifest_path=str(SOURCE_MANIFEST),
                  continuation_path=str(CONTINUATION), base_audit_path=str(audit_path))
    guard()
    data = (json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free - len(data) < 20 << 30:
        raise OSError('The 20 GiB free-space reserve prevents index publication')
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='.coarse2500-',
                                     dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data.decode('utf-8'));stream.flush();os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        guard()
        os.link(temp, output)  # Exclusive; never overwrite another run.
    finally:
        temp.unlink(missing_ok=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--lease',type=Path,required=True)
    args=parser.parse_args()
    result=make_index(args.output,lease=args.lease)
    print(json.dumps({'passed':result['passed'],'selected_count':result['selected_count'],
                      'logical_payload_bytes':result['logical_payload_bytes'],
                      'payload_loaded_or_written':result['payload_loaded_or_written']}),flush=True)


if __name__ == '__main__':
    main()
