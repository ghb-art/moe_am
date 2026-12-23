"""Selection-stage adapter for immutable original keys and layer-1 sidecars.

I/O is injected: callers own stage-specific source/sidecar SHA verification,
resource guard, atomic checkpoint and publishing. No model forward occurs here.
The original a/m values and old source files are never modified.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
from collections import Counter, defaultdict

import numpy as np

from .coarse1000_layer1_select import coverage_diagnostics, select, valid_rows
from .coarse1000_layer1_population import summarize_population
from .coarse_selection import _key_views
from .fine_sim_lru_state import _flags_valid

REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
SCHEMA = 'wildchat-coarse1000-layer1-selection-v1'
LAYERS = tuple(range(1, 27))
ROOT = Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1')
BUILD = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/collection/build/trace_manifest_0800.json')
VALIDATION = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/collection/validation/trace_manifest.json')


def _array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def embedding_dictionary(token_ids, keys_e1, embedding_sha256=None):
    """Validate a lossless, sorted token-ID -> original FP32 key dictionary.

    The producer must verify duplicate occurrences' original keys bitwise;
    this consumer never averages or reprojects the dictionary values.
    """
    token_ids, keys_e1 = np.asarray(token_ids), np.asarray(keys_e1)
    if (token_ids.dtype != np.int64 or token_ids.ndim != 1
            or keys_e1.dtype != np.float32 or keys_e1.shape != (len(token_ids), 64)
            or (token_ids < 0).any() or (len(token_ids) > 1 and (np.diff(token_ids) <= 0).any())
            or not np.isfinite(keys_e1).all()):
        raise ValueError('Embedding dictionary must contain unique sorted I64 IDs and finite FP32 [U,64] keys')
    if embedding_sha256 is not None:
        embedding_sha256 = np.asarray(embedding_sha256)
        if embedding_sha256.dtype != np.uint8 or embedding_sha256.shape != (len(token_ids), 32):
            raise ValueError('Embedding SHA256 dictionary must be uint8 [U,32]')
    return {'token_ids': token_ids, 'keys_e1': keys_e1, 'embedding_sha256': embedding_sha256,
            'token_ids_sha256': _array_sha(token_ids), 'keys_e1_sha256': _array_sha(keys_e1)}


class IncrementalDictionaryAudit:
    """Compare every sealed first-occurrence entry to the final dictionary.

    Only one O(U) boolean array is allocated; 64-dimensional keys are compared
    by their original FP32 bits. The producer separately checks every repeated
    occurrence before persistence; duplicates are not stored per token here.
    """
    def __init__(self, dictionary):
        self.dictionary = embedding_dictionary(dictionary['token_ids'], dictionary['keys_e1'],
                                               dictionary.get('embedding_sha256'))
        self.seen = np.zeros(len(self.dictionary['token_ids']), dtype=bool)

    def accept(self, sidecar):
        ids = np.asarray(sidecar['embedding_new_ids'])
        keys = np.asarray(sidecar['embedding_new_keys'])
        hashes = np.asarray(sidecar['embedding_sha256'])
        input_ids = np.asarray(sidecar['input_token_ids'])
        n = len(ids) if ids.ndim == 1 else -1
        if (ids.dtype != np.int64 or ids.shape != (n,) or (ids < 0).any()
                or keys.dtype != np.float32 or keys.shape != (n, 64)
                or hashes.dtype != np.uint8 or hashes.shape != (n, 32)
                or input_ids.dtype != np.int64 or input_ids.ndim != 1
                or len(np.unique(ids)) != n or not np.isin(ids, input_ids).all()):
            raise ValueError('Incremental dictionary ID, key, SHA, or request coordinates differ')
        dictionary_ids = self.dictionary['token_ids']
        positions = np.searchsorted(dictionary_ids, ids)
        if ((positions >= len(dictionary_ids)).any()
                or not np.array_equal(dictionary_ids[positions], ids)):
            raise ValueError('Incremental dictionary token is absent from the final dictionary')
        if self.seen[positions].any():
            raise ValueError('Incremental dictionary token appeared more than once')
        expected = self.dictionary['keys_e1'][positions]
        if not np.array_equal(keys.view(np.uint32), expected.view(np.uint32)):
            raise ValueError('Incremental and final FP32 keys differ bitwise')
        final_hashes = self.dictionary['embedding_sha256']
        if final_hashes is not None and not np.array_equal(hashes, final_hashes[positions]):
            raise ValueError('Incremental and final embedding SHA256 bytes differ')
        self.seen[positions] = True

    def finish(self):
        if not self.seen.all():
            raise ValueError('Final dictionary has tokens missing from incremental sidecars')
        return {'dictionary_entries_checked':len(self.seen),
                'incremental_ids_unique_and_complete':True,
                'fp32_keys_bitwise_equal':True,
                'embedding_sha256_format_checked':True,
                'final_embedding_sha256_compared':self.dictionary['embedding_sha256'] is not None}


def source_eligibility(keys_a, keys_m, flags, raw_a, raw_m):
    """Filter by the actual a1..26 and m1..25 axes; m0 is checked later.

    Source archives contain m26, but target1..26 never consumes it as a
    returned value. A nonfinite unused m26 must not exclude a legal row.
    BF16 payloads are inspected as raw uint16, so finite zero is accepted.
    """
    a, m, flags, va, vm = map(np.asarray, (keys_a, keys_m, flags, raw_a, raw_m))
    n = a.shape[0] if a.ndim else -1
    if (a.dtype != np.float32 or a.shape != (n, 25, 64) or m.dtype != np.float32 or m.shape != a.shape
            or flags.dtype != np.uint8 or flags.shape != (n, 25)
            or va.dtype != np.uint16 or va.shape != (n, 26, 2048)
            or vm.dtype != np.uint16 or vm.shape != va.shape):
        raise ValueError('Original BF16/FP32 source geometry differs')
    finite_a = ((va & np.uint16(0x7f80)) != np.uint16(0x7f80)).all(axis=(1, 2))
    finite_m = ((vm[:, :25] & np.uint16(0x7f80)) != np.uint16(0x7f80)).all(axis=(1, 2))
    unused_m26 = ((vm[:, 25] & np.uint16(0x7f80)) != np.uint16(0x7f80)).all(axis=1)
    finite_keys = np.isfinite(a).all(axis=(1, 2)) & np.isfinite(m).all(axis=(1, 2))
    complete = _flags_valid(flags).all(axis=1)
    eligible = (np.arange(n) >= 1) & finite_a & finite_m & finite_keys & complete
    return eligible, {'recorded_decode':n, 'excluded_decode0':int(n > 0),
                      'nonfinite_required_values':int((~(finite_a & finite_m))[1:].sum()),
                      'invalid_or_incomplete_keys':int((~(finite_keys & complete))[1:].sum()),
                      'unused_m26_nonfinite':int((~unused_m26)[1:].sum()),
                      'eligible_candidates':int(eligible.sum())}


def source_pool(items, *, guard=lambda: None):
    """Materialize only target2..26 keys with correct physical FFN axes."""
    from .wildchat_bank import _trace_check, _trace_keys
    from .history_bitwidth_codec import raw_bf16
    records, totals, request_reports = [], Counter(), []
    for item in items:
        guard()
        path = _trace_check(item)
        count = item['n_decode']
        a, m, flags = _trace_keys(path, count)
        raw_a, raw_m = raw_bf16(path, 'a'), raw_bf16(path, 'ffn')
        mask, summary = source_eligibility(a, m, flags, raw_a, raw_m)
        request_reports.append({'request_id':str(item['id']), 'category':str(item['category']),
                                'document_group':str(item['document_group']), **summary})
        records.append((item, np.flatnonzero(mask)))
        totals.update(summary)
        del raw_a, raw_m, a, m, flags
    n = totals['eligible_candidates']
    keys_a = np.empty((25, n, 64), np.float32)
    keys_m = np.empty_like(keys_a)
    coordinates, offset = [], 0
    for item, steps in records:
        guard()
        a, m, _ = _trace_keys(item['trace_path'], item['n_decode'])
        size = len(steps)
        keys_a[:, offset:offset+size] = a[steps].transpose(1, 0, 2)
        keys_m[:, offset:offset+size] = m[steps].transpose(1, 0, 2)
        for step in steps:
            coordinates.append({'request_id':str(item['id']), 'decode_step':int(step),
                                'category':item['category'], 'document_group':item['document_group'],
                                'trace_path':str(item['trace_path']), 'trace_sha256':item['trace_sha256'],
                                'source_metadata_path':item.get('metadata_path')})
        offset += size
    return {'a':keys_a, 'm':keys_m}, coordinates, {**dict(totals), 'by_request':request_reports}


def prepare_join(keys25, rows, source_items, *, load_sidecar, load_source_coordinates,
                 dictionary, guard=lambda: None):
    """Prepend target-1 keys to the original 2..26 key pool.

    ``load_sidecar(item)`` returns validated per-request arrays keys_a1 [D,64],
    flags_1 [D], decode_steps [D], input_token_ids [D]. The producer's original
    keys_e1 are stored once by token ID in ``dictionary``. ``load_source_coordinates``
    returns original decode_steps/input_token_ids, independently bound by the
    caller to each source trace SHA. Every source request, including an empty
    one, is checked before any selection. Old arrays are read only.
    """
    a, m = _key_views(keys25)
    n = len(rows)
    if a.shape != (25, n, 64):
        raise ValueError('Original keys must have target2..26 shape [25,N,64]')
    if not callable(load_sidecar) or not callable(load_source_coordinates):
        raise ValueError('Validated sidecar and source coordinate readers are required')
    dictionary = embedding_dictionary(dictionary['token_ids'], dictionary['keys_e1'],
                                      dictionary.get('embedding_sha256'))
    ids, values = dictionary['token_ids'], dictionary['keys_e1']
    coords = [(str(r['request_id']), int(r['decode_step'])) for r in rows]
    if any(a >= b for a, b in zip(coords, coords[1:])):
        raise ValueError('Candidate coordinates must be canonical sorted and unique')
    items = {str(i['id']): i for i in source_items}
    if len(items) != len(source_items):
        raise ValueError('Duplicate build request IDs')
    by_request = defaultdict(list)
    for index, row in enumerate(rows):
        rid, step = coords[index]
        item = items.get(rid)
        if (item is None or step < 1 or step >= item['n_decode']
                or any(row.get(k) != item.get(k) for k in
                       ('category', 'document_group', 'trace_path', 'trace_sha256'))):
            raise ValueError('Candidate differs from sealed source manifest')
        by_request[rid].append((index, step))
    keys_a = np.empty((26, n, 64), dtype=np.float32)
    keys_m = np.empty((26, n, 64), dtype=np.float32)
    keys_a[1:], keys_m[1:] = a, m
    valid = np.ones(n, dtype=bool)
    populated = np.zeros(n, dtype=bool)
    for rid, item in sorted(items.items()):
        guard()
        sidecar, source = load_sidecar(item), load_source_coordinates(item)
        count = item['n_decode']
        a1 = np.asarray(sidecar['keys_a1'])
        flags = np.asarray(sidecar['flags_1'])
        steps = np.asarray(sidecar['decode_steps'])
        token_ids = np.asarray(sidecar['input_token_ids'])
        if (a1.dtype != np.float32 or a1.shape != (count, 64)
                or flags.dtype != np.uint8 or flags.shape != (count,)
                or steps.dtype != np.int64 or token_ids.dtype != np.int64
                or steps.shape != (count,) or token_ids.shape != (count,)
                or not np.array_equal(steps, np.arange(count, dtype=np.int64))
                or not np.array_equal(steps, np.asarray(source['decode_steps']))
                or not np.array_equal(token_ids, np.asarray(source['input_token_ids']))):
            raise ValueError('Layer1 sidecar geometry or original consumed Token coordinates differ')
        pairs = by_request.get(rid, ())
        if not pairs:
            continue
        row_indices = np.asarray([p[0] for p in pairs], np.int64)
        source_steps = np.asarray([p[1] for p in pairs], np.int64)
        token_subset = token_ids[source_steps]
        positions = np.searchsorted(ids, token_subset)
        if (positions >= len(ids)).any() or not np.array_equal(ids[positions], token_subset):
            raise ValueError('Embedding dictionary is missing an actual consumed Token ID')
        keys_a[0, row_indices] = a1[source_steps]
        keys_m[0, row_indices] = values[positions]
        # Keys require VALID; finite paired values may be VALID or ZERO.
        valid[row_indices] = _flags_valid(flags[source_steps])
        populated[row_indices] = True
    if not populated.all():
        raise ValueError('Some candidate layer1 keys were not joined')
    return {'a': keys_a, 'm': keys_m}, valid, {
        'source_requests_checked': len(items), 'joined_rows': n,
        'layer1_flag_invalid_rows': int((~valid).sum()),
        'target_axis': list(LAYERS), 'dictionary_entries': len(ids),
        'dictionary_token_ids_sha256': dictionary['token_ids_sha256'],
        'dictionary_keys_e1_sha256': dictionary['keys_e1_sha256'],
        'key_bytes': int(keys_a.nbytes + keys_m.nbytes)}


def run_selection(keys26, rows, value_valid, *, source_manifest_sha256, binding,
                  guard=lambda: None, checkpoint=None, resume_state=None,
                  capacity=1000, quota=25):
    """Select real records and independently summarize reference coverage.

    Outputs contain only coordinates/provenance and metadata; actual BF16
    values remain in source archives. The caller publishes both objects using
    a size-bounded, SHA-bound atomic commit.
    """
    if (not isinstance(source_manifest_sha256, str) or len(source_manifest_sha256) != 64
            or any(c not in '0123456789abcdef' for c in source_manifest_sha256)):
        raise ValueError('A pinned source manifest SHA256 is required')
    coords = [(str(row['request_id']), int(row['decode_step'])) for row in rows]
    categories = [str(row['category']) for row in rows]
    groups = [str(row['document_group']) for row in rows]
    result = select(keys26, coords, categories, groups, value_valid=value_valid,
                    binding=binding, layers=LAYERS, capacity=capacity, quota=quota,
                    guard=guard, checkpoint=checkpoint, resume_state=resume_state)
    selected = result['selected_indices']
    if not selected or len(selected) > 1000:
        raise ValueError('Selection produced no usable representatives')
    representatives = []
    for step, index in zip(result['steps'], selected):
        row = dict(rows[index])
        row.update(selection_rank=step['selection_rank'], source_pool_row=int(index),
                   selection_gain=float(step['gain']))
        representatives.append(row)
    coverage = coverage_diagnostics(keys26, coords, categories, groups, selected,
                                    value_valid=value_valid, layers=LAYERS,
                                    reference=.15, guard=guard)
    output = {'schema':SCHEMA, 'passed':True, 'model_revision':REVISION,
              'source_manifest_sha256':source_manifest_sha256,
              'binding':binding, 'selected_count':len(selected), 'capacity':capacity,
              'quota':quota, 'representatives':representatives,
              'selected_by_category':result['selected_by_category'],
              'source_count':result['source_count'], 'valid_count':result['valid_count'],
              'invalid_count':result['invalid_count'], 'layers':list(LAYERS),
              'attention_values_axis':list(range(1,27)),
              'ffn_values_axis':list(range(0,26)),
              'reference_similarity':.15, 'reference_is_admission_threshold':False,
              'selection_method':'exact layerwise weighted lazy coverage gain',
              'quota_order':result['quota_order'],
              'not_self_contained':True, 'original_bank_modified':False}
    return output, coverage


def _atomic_replace(path, data, *, guard, budget):
    """Atomic checkpoint replacement; reserve both old and new bytes."""
    guard(); budget(len(data) + (64 << 10))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name,
                                         suffix='.partial', delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(data); handle.flush(); os.fsync(handle.fileno())
        guard(); budget(64 << 10)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _publish_exact(path, data, *, guard, budget):
    """Publish exclusively; accept interrupted prior publication only if equal."""
    guard(); budget(len(data) + (64 << 10))
    path = Path(path)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            raise FileExistsError('Existing unsealed selection artifact differs')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name,
                                         suffix='.partial', delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(data); handle.flush(); os.fsync(handle.fileno())
        guard(); budget(64 << 10)
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def run_stage(job, *, guard, budget):
    """Run the guarded select phase; return output relative-path -> SHA mapping.

    The top-level study worker owns lease/resource admission and publishes the
    stage complete marker after this function returns. Every original request
    and every layer-1 sidecar is validated before any candidate is selected.
    """
    from safetensors import safe_open
    from .common import digest, read_json, sha_file
    from .coarse1000_layer1_eval import validate_disjoint
    from .coarse1000_layer1_eval_worker import read_sidecar
    import torch

    identity = job.get('identity')
    if (job.get('stage') != 'select' or not isinstance(identity, str) or len(identity) != 64
            or Path(job.get('output_dir', '')).resolve() != ROOT.resolve()
            or job.get('protocol', {}).get('revision') != REVISION
            or job.get('protocol', {}).get('target_layers') != list(LAYERS)
            or job.get('protocol', {}).get('capacity') != 1000
            or job.get('protocol', {}).get('quota_per_category') != 25
            or torch.cuda.is_initialized()):
        raise ValueError('Select job identity, scope, or CPU-only contract differs')
    if not callable(guard) or not callable(budget):
        raise ValueError('Explicit lease and resource budget guards are required')
    guard(); budget(2 << 20)
    config_path = ROOT / 'run_config.json'
    config = read_json(config_path)
    if config.get('identity') != identity or config.get('protocol') != job['protocol']:
        raise ValueError('Job does not match the frozen run configuration')
    build_sha, validation_sha = sha_file(BUILD), sha_file(VALIDATION)
    expected_inputs = config.get('input_manifest_sha256', {})
    if (expected_inputs.get(str(BUILD)) != build_sha
            or expected_inputs.get(str(VALIDATION)) != validation_sha):
        raise ValueError('Frozen construction or validation manifest changed')
    build, validation = read_json(BUILD), read_json(VALIDATION)
    validate_disjoint(build, validation)
    supplement_marker = ROOT / 'phases/supplement/complete.json'
    if supplement_marker.is_symlink() or not supplement_marker.is_file():
        raise ValueError('The completed layer1 supplement marker is missing')
    marker = read_json(supplement_marker)
    marker_sha = sha_file(supplement_marker)
    dictionary_path = ROOT / 'supplement/embedding_keys.safetensors'
    dictionary_rel = 'supplement/embedding_keys.safetensors'
    if dictionary_path.is_symlink() or not dictionary_path.is_file():
        raise ValueError('The sealed supplement dictionary is not a regular file')
    dictionary_sha = sha_file(dictionary_path)
    if (marker.get('passed') is not True or marker.get('stage') != 'supplement'
            or marker.get('identity') != identity or dictionary_path.is_symlink()
            or not dictionary_path.is_file() or marker.get('outputs', {}).get(dictionary_rel) != dictionary_sha):
        raise ValueError('The sealed supplement dictionary identity differs')
    with safe_open(str(dictionary_path), framework='np') as stream:
        if not {'token_ids', 'keys_e1'}.issubset(stream.keys()):
            raise ValueError('Supplement token dictionary fields missing')
        hashes = stream.get_tensor('embedding_sha256') if 'embedding_sha256' in stream.keys() else None
        dictionary = embedding_dictionary(stream.get_tensor('token_ids'), stream.get_tensor('keys_e1'), hashes)
    dictionary_audit = IncrementalDictionaryAudit(dictionary)
    side_identity = {'model_revision':REVISION, 'run_identity':identity, 'phase':'build_keys'}
    side_dir = ROOT / 'supplement/build_keys'
    fields = ('keys_a1', 'flags_1', 'decode_steps', 'input_token_ids',
              'embedding_new_ids', 'embedding_new_keys', 'embedding_sha256')

    def load_sidecar(item):
        guard()
        stem = hashlib.sha256(item['id'].encode()).hexdigest()[:24]
        receipt_rel = 'supplement/build_keys/' + stem + '.json'
        receipt_path = ROOT / receipt_rel
        if (receipt_path.is_symlink() or not receipt_path.is_file()
                or marker.get('outputs', {}).get(receipt_rel) != sha_file(receipt_path)):
            raise ValueError('Per-request sidecar receipt is not bound to the sealed supplement marker')
        tensors, _ = read_sidecar(side_dir, item['id'], side_identity, fields=fields, guard=guard)
        arrays = {name:tensor.numpy() for name, tensor in tensors.items()}
        dictionary_audit.accept(arrays)
        return arrays

    def load_source(item):
        guard()
        path = Path(item['trace_path'])
        source_root = BUILD.parent / 'traces'
        if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(source_root.resolve())
                or sha_file(path) != item['trace_sha256']):
            raise ValueError('Original source trace SHA or path differs')
        with safe_open(str(path), framework='np') as stream:
            return {name:stream.get_tensor(name) for name in ('decode_steps', 'input_token_ids')}

    keys25, rows, source_counts = source_pool(build['traces'], guard=guard)
    keys26, valid, join_audit = prepare_join(keys25, rows, build['traces'],
        load_sidecar=load_sidecar, load_source_coordinates=load_source,
        dictionary=dictionary, guard=guard)
    join_audit['incremental_dictionary_audit'] = dictionary_audit.finish()
    del keys25
    # Report the actual row filter used by select(), including requests with
    # no source rows; diagnostics are not part of the selection objective.
    final_valid = valid_rows(keys26, valid, guard=guard)
    population = summarize_population(source_counts.pop('by_request'), rows, valid, final_valid)
    del final_valid
    binding = digest({'run_identity':identity, 'build_manifest_sha256':build_sha,
                      'validation_manifest_sha256':validation_sha,
                      'supplement_marker_sha256':marker_sha,
                      'dictionary_file_sha256':dictionary_sha,
                      'worker_sha256':sha_file(__file__),
                      'selector_sha256':sha_file(Path(__file__).with_name('coarse1000_layer1_select.py')),
                      'capacity':1000, 'quota':25, 'layers':list(LAYERS)})
    selection_path, coverage_path = ROOT / 'selection.json', ROOT / 'coverage.json.gz'
    checkpoint_path = ROOT / 'selection_checkpoint.json'
    resume = None
    if checkpoint_path.exists():
        if checkpoint_path.is_symlink() or not checkpoint_path.is_file():
            raise ValueError('Checkpoint must be a regular file')
        envelope = read_json(checkpoint_path)
        resume = envelope.get('state')
        if (envelope.get('schema') != 'coarse1000-layer1-checkpoint-v1'
                or envelope.get('binding') != binding or not isinstance(resume, dict)
                or envelope.get('state_sha256') != digest(resume)):
            raise ValueError('Checkpoint binding or digest differs')

    def save(state):
        envelope = {'schema':'coarse1000-layer1-checkpoint-v1', 'binding':binding,
                    'state_sha256':digest(state), 'state':state}
        _atomic_replace(checkpoint_path, _encoded(envelope), guard=guard, budget=budget)

    output, coverage = run_selection(keys26, rows, valid, source_manifest_sha256=build_sha,
                                     binding=binding, guard=guard, checkpoint=save,
                                     resume_state=resume, capacity=1000, quota=25)
    guard()
    if (sha_file(BUILD) != build_sha or sha_file(VALIDATION) != validation_sha
            or sha_file(supplement_marker) != marker_sha
            or dictionary_sha != sha_file(dictionary_path)):
        raise ValueError('Input identity changed during selection')
    coverage_bytes = gzip.compress(_encoded(coverage), compresslevel=6, mtime=0)
    coverage_sha = hashlib.sha256(coverage_bytes).hexdigest()
    output.update(run_identity=identity, source_counts=source_counts, population=population, join_audit=join_audit,
                  validation_manifest_sha256=validation_sha,
                  supplement_marker_sha256=marker_sha,
                  dictionary_file_sha256=dictionary_sha,
                  coverage_file='coverage.json.gz', coverage_sha256=coverage_sha)
    _publish_exact(coverage_path, coverage_bytes, guard=guard, budget=budget)
    _publish_exact(selection_path, _encoded(output), guard=guard, budget=budget)
    return {'selection.json':sha_file(selection_path), 'coverage.json.gz':sha_file(coverage_path)}


def main():
    from .common import check_lease, read_json
    from .coarse_1000_layer1 import budget
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    job = read_json(parser.parse_args().job)
    outputs = run_stage(job, guard=lambda:check_lease(job['lease_path']), budget=budget)
    print(json.dumps(outputs, sort_keys=True))


if __name__ == '__main__':
    main()
