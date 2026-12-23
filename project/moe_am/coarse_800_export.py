"""Export the user-authorized800-request fixed bank without changing science.

The frozen exporter owns all BF16/key/coverage serialization. This adapter only
binds its existing selection800 output to the amended scope. Nothing runs on
import; production calls belong inside the campaign's existing CPU guard.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import wildchat_spec as spec

SCIENCE = 'e5d77585fbb842faa740d0285d7537e8c913f86412982c6fbce727e4d4b38413'
CORE = 'c11651e78ea26dff0a11a48a77851334e7021aab444c51a6309f69e425911c96'
OPERATION = '87cf4299e879906c403bf2b094ae2f5f3d810250340cbfe5efd099f85f1f014a'
BASE = Path('/opt/moe/project')
DATA_FILES = ('bank.safetensors', 'coordinates.json',
              'coverage_by_representative_layer.csv', 'coverage_by_layer.csv')


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _files(folder):
    result = {}
    for path in sorted(Path(folder).rglob('*')):
        _need(not path.is_symlink(), 'Bank must not depend on symlinks')
        if path.is_file():
            result[str(path.relative_to(folder))] = {
                'sha256': sha_file(path), 'bytes': path.stat().st_size}
    return result


def _ordered_coverage(path, expected_rows):
    """Restore sealed CSV ordering without changing any scalar/nested value.

    Selection JSON sorts dictionary keys, whereas the frozen CSV writer uses
    insertion order. Preserve both its columns and embedded JSON-object order;
    require its exact original bytes before passing rows to the native writer.
    The caller has already checked this CSV against the selection receipt SHA.
    """
    original = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(original.decode('utf-8'), newline=''))
    fields = reader.fieldnames
    expected_fields = set().union(*(row.keys() for row in expected_rows))
    _need(fields is not None and len(fields) == len(set(fields))
          and set(fields) == expected_fields, 'Sealed coverage CSV columns differ')
    ordered = []
    for index, cells in enumerate(reader):
        _need(index < len(expected_rows) and None not in cells
              and all(value is not None for value in cells.values()), 'Sealed coverage CSV row differs')
        expected = expected_rows[index]
        _need(set(expected) == set(fields), 'Sealed coverage JSON fields differ')
        row = {}
        for key in fields:
            reference, cell = expected[key], cells[key]
            if reference is None:
                _need(cell == '', 'Sealed coverage null differs: ' + key)
                value = None
            elif isinstance(reference, str):
                value = cell
            else:
                value = json.loads(cell)
            # digest ignores object-key order while retaining scalar types,
            # exact finite JSON numbers, nested membership and list order.
            _need(digest(value) == digest(reference), 'Sealed coverage value differs: ' + key)
            row[key] = value
        ordered.append(row)
    _need(len(ordered) == len(expected_rows), 'Sealed coverage row count differs')
    reproduced = io.StringIO(newline='')
    writer = csv.DictWriter(reproduced, fieldnames=fields)
    writer.writeheader()
    for row in ordered:
        writer.writerow({k: (json.dumps(v, ensure_ascii=False, separators=(',', ':'))
                            if isinstance(v, (dict, list, tuple)) else v) for k, v in row.items()})
    _need(reproduced.getvalue().encode('utf-8') == original,
          'Sealed coverage CSV cannot be reproduced byte-for-byte')
    return ordered


def _context():
    amendment_path = spec.EXECUTION / 'scope800/user_amendment.json'
    amendment = read_json(amendment_path)
    expected = {'passed': True, 'schema': 'wildchat-final800-user-amendment-v1',
        'final_stage': 800, 'stages': [200, 400, 800], 'build_requests': 800,
        'build_per_category': 100, 'validation_requests': 80,
        'validation_per_category': 10, 'representatives': 1024,
        'bank_limit_bytes': 500000000, 'cancelled_stages': [1000],
        'original_prepared_inputs_retained': 1000, 'original_science_identity': SCIENCE,
        'core_revision': CORE, 'execution_revision': OPERATION}
    for name, value in expected.items():
        _need(amendment.get(name) == value, 'Amended800 scope differs: ' + name)
    config_path = spec.ROOT / 'run_config.json'
    config = read_json(config_path)
    _need(sha_file(config_path) == amendment['original_run_config_sha256'], 'run_config changed')
    body = {key: config[key] for key in ('sources', 'protocol', 'inputs', 'preparation_sha256')}
    _need(config['identity'] == SCIENCE == digest(body) and digest(config['sources']) == CORE,
          'Frozen scientific identity differs')
    for path, expected_sha in config['sources'].items():
        _need(sha_file(path) == expected_sha, 'Frozen scientific source changed: ' + path)
    for name, field in (('build.jsonl', 'build_input_sha256'),
                        ('validation.jsonl', 'validation_input_sha256')):
        _need(sha_file(spec.ROOT / 'inputs' / name) == amendment[field] == config['inputs'][name],
              'Original prepared input changed: ' + name)
    master = _rows(spec.ROOT / 'inputs/build.jsonl')
    active = [r for r in master if r['stage_rank'] <= 100]
    _need(len(master) == len({r['id'] for r in master}) == 1000 and len(active) == 800
          and Counter(r['category'] for r in active) == Counter({c: 100 for c in spec.CATEGORIES}),
          'Original1000 or active800 input membership differs')
    active_path = Path(amendment['active_build_manifest_path'])
    _need(sha_file(active_path) == amendment['active_build_manifest_sha256'], 'Active800 manifest changed')
    declared = read_json(active_path)
    fields = ('id', 'category', 'document_group', 'input_ids_sha256', 'stage_rank')
    _need(declared['source_sha256'] == amendment['build_input_sha256']
          and Path(declared['source']).resolve() == (spec.ROOT / 'inputs/build.jsonl').resolve()
          and len(declared['requests']) == 800
          and {r['id']: r for r in declared['requests']} ==
              {r['id']: {k: r[k] for k in fields} for r in active}, 'Active800 requests differ')
    manifest_path = spec.ROOT / 'collection/build/trace_manifest_0800.json'
    _need(sha_file(manifest_path) == amendment['stage_manifest_sha256'], 'Collection800 changed')
    manifest = read_json(manifest_path)
    items = {r['id']: r for r in manifest['traces']}
    _need(manifest.get('passed') is True and manifest['stage'] == 800
          and manifest['model_revision'] == spec.REVISION and len(manifest['traces']) == len(items) == 800
          and set(items) == {r['id'] for r in active}, 'Collection800 membership differs')
    folder = spec.EXECUTION / 'gain_batch_execution'
    operation = read_json(folder / 'revision.json')
    _need(operation['science_identity'] == SCIENCE and operation['core_revision'] == CORE
          and operation['revision'] == OPERATION == digest(operation['sources']), 'Execution identity differs')
    for name, expected_sha in operation['sources'].items():
        path = folder / 'probe_real_gains.py' if name == 'execution/probe_real_gains.py' else BASE / name
        _need(sha_file(path) == expected_sha, 'Execution source changed: ' + name)
    for name, expected_sha in operation['proofs'].items():
        _need(sha_file(folder / name) == expected_sha, 'Execution proof changed: ' + name)
    return amendment, amendment_path, items, operation


def _selected(amendment, items, operation):
    folder = spec.ROOT / 'selection/800'
    complete = read_json(folder / 'complete.json')
    _need(complete.get('passed') is True and complete['stage'] == complete['requests'] == 800
          and complete['representatives'] == 1024, 'Selection800 is not complete')
    for name in ('selection.json', 'representatives.json',
                 'coverage_by_representative_layer.csv', 'coverage_by_layer.csv'):
        _need(sha_file(folder / name) == complete['outputs'][name], 'Sealed selection changed: ' + name)
    selected = read_json(folder / 'selection.json')
    representatives = read_json(folder / 'representatives.json')
    binding = selected['binding']
    expected_requests = [{k: row[k] for k in ('id', 'trace_sha256', 'n_decode', 'category', 'document_group')}
                         for _, row in sorted(items.items())]
    _need(digest(binding) == selected['binding_id'] == complete['binding_id']
          and binding['stage'] == 800 and binding['capacity'] == 1024
          and binding['input_sha256'] == amendment['build_input_sha256']
          and binding['stage_manifest_sha256'] == amendment['stage_manifest_sha256']
          and binding['model_revision'] == spec.REVISION and binding['requests'] == expected_requests
          and binding['source_code_sha256'] == sha_file(BASE / 'moe_am/wildchat_bank.py'),
          'Selection800 binding differs')
    _need(len(representatives) == len(selected['selection_steps']) == len(selected['selected_indices']) == 1024
          and len({(r['request_id'], r['decode_step']) for r in representatives}) == 1024,
          'Selection800 must contain1024 distinct representatives')
    for rank, row in enumerate(representatives):
        source = items[row['request_id']]
        step = selected['selection_steps'][rank]
        _need(type(row['decode_step']) is int and 1 <= row['decode_step'] < source['n_decode']
              and row['selection_rank'] == step['selection_rank'] == rank
              and step['coordinate'] == [row['request_id'], row['decode_step']]
              and step['source_row'] == selected['selected_indices'][rank]
              and all(row[k] == source[k] for k in ('category', 'document_group', 'trace_path', 'trace_sha256')),
              'Representative/source coordinate differs')
    adapter_path = folder / 'execution_adapter.json'
    adapter = read_json(adapter_path)
    _need(adapter.get('passed') is True and adapter['stage'] == 800
          and adapter['science_identity'] == SCIENCE and adapter['core_revision'] == CORE
          and adapter['execution_revision'] == OPERATION and adapter['operation_sources'] == operation['sources']
          and adapter['proofs'] == operation['proofs'] and adapter['algorithm_changed'] is False
          and adapter['fp64_reduction_changed'] is False and adapter['tie_rule_changed'] is False,
          'Selection800 execution adapter differs')
    worker = read_json(spec.ROOT / 'worker_receipts/select-800.json')
    _need(worker.get('passed') is True and worker['execution_adapter_sha256'] == sha_file(adapter_path),
          'Selection800 worker receipt differs')
    return complete, selected, representatives


def export_800(lease=None):
    """Export only a completed800 stage; never starts sampling or selection."""
    check_lease(lease)
    started = time.perf_counter()
    amendment, amendment_path, items, operation = _context()
    complete, selected, representatives = _selected(amendment, items, operation)
    folder = spec.ROOT / 'bank_1024'
    receipt_path = spec.EXECUTION / 'scope800/export_complete.json'
    identity = {'final_stage': 800, 'build_requests': 800, 'validation_requests': 80,
        'representatives': 1024, 'scope_identity': digest(amendment),
        'original_science_identity': SCIENCE, 'core_revision': CORE, 'execution_revision': OPERATION,
        'amendment_sha256': sha_file(amendment_path),
        'selection_complete_sha256': sha_file(spec.ROOT / 'selection/800/complete.json'),
        'selection_binding_id': complete['binding_id']}
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        files = _files(folder)
        _need(receipt.get('passed') is True and all(receipt.get(k) == v for k, v in identity.items())
              and receipt['bank_files'] == files
              and receipt['bank_directory_bytes'] == sum(f['bytes'] for f in files.values()) <= spec.COARSE_BYTES,
              'Existing800 export identity or bank files changed')
        return receipt
    marker = spec.EXECUTION / 'scope800/export_started.json'
    if folder.exists() and any(folder.iterdir()):
        _need(marker.exists() and read_json(marker)['identity'] == identity,
              'Existing bank belongs to another or unbound export')
    spec.budget(additional=spec.COARSE_BYTES)
    atomic_json(marker, {'identity': identity, 'at': now(), 'source_sha256': sha_file(__file__)})
    from .wildchat_bank import export_bank
    coverage_folder = spec.ROOT / 'selection/800'
    coverage_rows = _ordered_coverage(coverage_folder / 'coverage_by_representative_layer.csv',
                                      selected['coverage_rows'])
    coverage_layers = _ordered_coverage(coverage_folder / 'coverage_by_layer.csv',
                                        selected['coverage_summary']['layers'])
    export_started = time.perf_counter()
    exported = export_bank(folder, representatives, complete['binding_id'],
        coverage_rows=coverage_rows, coverage_layers=coverage_layers,
        guard=lambda: check_lease(lease))
    export_seconds = time.perf_counter() - export_started
    check_lease(lease)
    manifest_path = folder / 'manifest.json'
    manifest = read_json(manifest_path)
    _need(manifest.get('passed') is True and manifest['records'] == 1024
          and manifest['binding'] == complete['binding_id'] and set(manifest['files']) == set(DATA_FILES),
          'Frozen exporter returned a different bank')
    for name, info in manifest['files'].items():
        _need(sha_file(folder / name) == info['sha256'] and (folder / name).stat().st_size == info['bytes'],
              'Exported bank file differs: ' + name)
    provenance = {'passed': True, 'schema': 'wildchat-final800-bank-provenance-v1', **identity,
        'amendment_path': str(amendment_path), 'model_revision': spec.REVISION,
        'stage_manifest_sha256': amendment['stage_manifest_sha256'],
        'build_input_sha256': amendment['build_input_sha256'],
        'validation_input_sha256': amendment['validation_input_sha256'],
        'active_build_manifest_sha256': amendment['active_build_manifest_sha256'],
        'candidate_count': complete['candidate_count'],
        'representative_source_requests': len({r['request_id'] for r in representatives}),
        'bank_manifest_sha256': sha_file(manifest_path),
        'selection_algorithm_changed': False, 'tensor_serialization_changed': False,
        'scope': 'Final800 sources; stage1000 cancelled, not completed. Original master1000 inputs retained.'}
    atomic_json(folder / 'scope800_provenance.json', provenance)
    files = _files(folder)
    size = sum(f['bytes'] for f in files.values())
    _need(set(files) == set(DATA_FILES) | {'manifest.json', 'scope800_provenance.json'}
          and size <= spec.COARSE_BYTES, 'Final800 bank contents or500MB budget differs')
    spec.budget()
    receipt = {'passed': True, 'at': now(), **identity, 'bank_path': str(folder),
        'bank_manifest_sha256': sha_file(manifest_path), 'bank_files': files,
        'bank_directory_bytes': size, 'bank_limit_bytes': spec.COARSE_BYTES,
        'export_wall_seconds': export_seconds, 'total_wall_seconds': time.perf_counter() - started,
        'source_sha256': sha_file(__file__), 'native_export': exported,
        'raw_values_reencoded': False, 'selection_recomputed': False, 'stage1000_completed': False}
    atomic_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lease-path')
    args = parser.parse_args()
    print(json.dumps(export_800(args.lease_path), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
