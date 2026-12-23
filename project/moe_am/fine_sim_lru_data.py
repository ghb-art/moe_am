"""Inputs and a narrow native-capture bridge for the fixed coarse/fine study.

Importing this module is stdlib-only.  The old WildChat collector and all old
files remain unchanged.  Its validation exporter supplies the true residuals
and labels required by the new, explicitly identified test capture.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace

from .common import atomic_json, digest, now, read_json, sha_file

CATEGORIES = ('knowledge', 'math', 'code', 'writing', 'summary', 'translation', 'planning', 'chat')
COLLECTOR_SHA = '4f77246bb674aeb4292aef8c46c921a2fc64e14a709d38f3fd329e4de15d9bac'
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
SCHEMA = 'deepseek-wildchat-fine-sim-lru-preparation-v1'
_ACTIVE_CAPTURE = False


def _spec():
    from . import fine_sim_lru_spec
    return fine_sim_lru_spec


def read_rows(path):
    # Physical LF boundaries preserve literal U+2028 inside valid JSON strings.
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_rows(path, rows):
    path = Path(path)
    body = ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n'
                   for r in rows).encode('utf-8')
    if path.exists():
        if path.read_bytes() != body:
            raise RuntimeError('Prepared immutable input changed: ' + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name('.' + path.name + '.partial')
        temporary.write_bytes(body)
        temporary.replace(path)
    return {'path': str(path), 'sha256': hashlib.sha256(body).hexdigest(),
            'bytes': len(body), 'requests': len(rows)}


def split_inputs(master_build, validation):
    """Keep the original final800 and reinterpret only ranks101..125 as test."""
    from .wildchat_collect import validate_row
    master_build, validation = list(master_build), list(validation)
    for row in master_build + validation:
        validate_row(row, categories=CATEGORIES)
    if len(master_build) != 1000 or len(validation) != 80:
        raise ValueError('The preserved master1000 and validation80 are required')
    for category in CATEGORIES:
        ranks = [r.get('stage_rank') for r in master_build if r['category'] == category]
        if any(type(rank) is not int for rank in ranks) or sorted(ranks) != list(range(1, 126)):
            raise ValueError('Master category ranks are not exactly1..125')
        if sum(r['category'] == category for r in validation) != 10:
            raise ValueError('Validation category count differs from10')
    build = sorted((r for r in master_build if r['stage_rank'] <= 100), key=lambda r: r['id'])
    test = sorted((r for r in master_build if r['stage_rank'] > 100), key=lambda r: r['id'])
    validation = sorted(validation, key=lambda r: r['id'])
    for name, rows, count in [('build', build, 100), ('validation', validation, 10), ('test', test, 25)]:
        if Counter(r['category'] for r in rows) != Counter({c: count for c in CATEGORIES}):
            raise ValueError('Unexpected category quota for ' + name)
    return build, validation, test


def partition_audit(build, validation, test):
    """Check recorded conversation/near-duplicate groups and exact identities."""
    fields = ('id', 'document_group', 'normalized_text_sha256', 'input_ids_sha256')
    rows_by_split = dict(build=build, validation=validation, test=test)
    identities = {name: {field: set() for field in (*fields, 'turn_identifiers')}
                  for name in rows_by_split}
    for split, rows in rows_by_split.items():
        for row in rows:
            for field in fields:
                value = row.get(field)
                if not isinstance(value, str) or not value:
                    raise ValueError('Input lacks identity field: ' + field)
                if value in identities[split][field] and field == 'id':
                    raise ValueError('Repeated request ID in ' + split)
                identities[split][field].add(value)
            source = row.get('source') or {}
            turns = list(source.get('turn_identifiers') or [])
            if source.get('first_user_turn_identifier'):
                turns.append(source['first_user_turn_identifier'])
            identities[split]['turn_identifiers'].update(str(t) for t in turns if t)
    collisions = {}
    for field in (*fields, 'turn_identifiers'):
        collisions[field] = {}
        for first, second in [('build', 'validation'), ('build', 'test'), ('validation', 'test')]:
            overlap = identities[first][field] & identities[second][field]
            collisions[field][first + '_' + second] = len(overlap)
            if overlap:
                raise ValueError('Cross-split identity collision: ' + field)
    return {'passed': True, 'counts': {k: len(v) for k, v in rows_by_split.items()},
            'collisions': collisions,
            'near_duplicate_basis': 'Preserved final document_group from the original full candidate grouping; not a new weaker text-only grouping.',
            'original_input_split_labels_preserved_as_provenance': True}


def tensor_header(path):
    with Path(path).open('rb') as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError('Truncated safetensors header')
        length, = struct.unpack('<Q', prefix)
        if not 2 <= length <= 4 << 20:
            raise ValueError('Unexpected safetensors header length')
        header = json.loads(stream.read(length))
    return {k: v for k, v in header.items() if k != '__metadata__'}


def verify_coarse(old_root, old_execution, *, hash_payload=True):
    old_root, old_execution = Path(old_root), Path(old_execution)
    receipt = old_execution / 'scope800/final_scope800_completion.json'
    completed = read_json(receipt)
    if (completed.get('passed') is not True or completed.get('requirements') != 47
            or completed.get('verified') != 47
            or completed.get('effective_scope', {}).get('build_requests') != 800):
        raise RuntimeError('Final800 coarse acceptance has not finished')
    folder = old_root / 'bank_1024'
    manifest = read_json(folder / 'manifest.json')
    if (manifest.get('passed') is not True or manifest.get('records') != 1024
            or manifest.get('model_revision') != REVISION
            or manifest.get('target_layers') != list(range(2, 27))):
        raise ValueError('Final coarse model/shape identity differs')
    for name, entry in manifest['files'].items():
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Coarse file must be a regular original file')
        if name != 'bank.safetensors' or hash_payload:
            if sha_file(path) != entry['sha256']:
                raise ValueError('Final coarse file SHA changed: ' + name)
    headers = tensor_header(folder / 'bank.safetensors')
    expected = {'keys_a': ('F32', [25, 1024, 64]), 'keys_m': ('F32', [25, 1024, 64]),
                'values_a': ('BF16', [1024, 26, 2048]), 'values_m': ('BF16', [1024, 26, 2048]),
                'flags': ('U8', [25, 1024])}
    if set(headers) != set(expected) or any((headers[k]['dtype'], headers[k]['shape']) != v
                                           for k, v in expected.items()):
        raise ValueError('Final BF16/FP32 bank schema differs')
    coordinates = read_json(folder / 'coordinates.json')
    if (len(coordinates) != 1024 or len({(x['request_id'], x['decode_step']) for x in coordinates}) != 1024
            or any(type(x['decode_step']) is not int or not 1 <= x['decode_step'] <= 63 for x in coordinates)):
        raise ValueError('Final representative coordinates are not1024 unique legal rows')
    config = read_json(old_root / 'run_config.json')
    for name, expected_sha in config['sources'].items():
        if sha_file(name) != expected_sha:
            raise RuntimeError('Frozen source changed: ' + name)
    return {'passed': True, 'completion_receipt': str(receipt),
            'completion_sha256': sha_file(receipt), 'bank_path': str(folder),
            'bank_manifest_sha256': sha_file(folder / 'manifest.json'),
            'bank_tensor_sha256': manifest['files']['bank.safetensors']['sha256'],
            'bank_payload_independently_rehashed': bool(hash_payload),
            'coordinates_sha256': sha_file(folder / 'coordinates.json'),
            'source_science_identity': config['identity'], 'frozen_sources_checked': len(config['sources'])}


def storage_forecast(*, test_requests=200, max_decode=64, event_bytes=1024,
                     update_bytes=2048, metadata_bytes=65536):
    """Worst-case uncompressed storage; gzip savings are deliberately not assumed.

    Event/update row bounds must also be enforced by the actual writer.  Two
    reference-only checkpoint generations and an atomic temporary checkpoint
    are accounted for, rather than pretending complete snapshot vectors free.
    """
    if any(type(v) is not int or v <= 0 for v in
           (test_requests, max_decode, event_bytes, update_bytes, metadata_bytes)):
        raise ValueError('Positive integer storage bounds are required')
    if test_requests != 200 or max_decode != 64:
        raise ValueError('The formal scope stays200 requests and64decode maximum')
    per_decode = 344969
    trace_header = 1096  # Exact current D64 validation schema, including its8-byte prefix.
    # Only actual accuracy streams create JSONL event/update shards.  The
    # coarse-reference check keeps its small proof, not another event copy;
    # fixed5x3x3 measured requests produce separately budgeted numeric CSVs.
    request_replays = 3 * 80 + 2 * 3 * test_requests
    main_events = request_replays * max_decode * 25
    full_tokens = request_replays * max_decode
    # All nine accuracy streams retain their own two rolling generations.
    # A checkpoint includes immutable source references and complete bindings,
    # not only an array of1024 slot IDs.  At most one atomic writer and one
    # benchmark request's three prefix snapshots are simultaneously active.
    checkpoint_bytes = 2 << 20
    retained_accuracy_checkpoints = (3 + 2 * 3) * 2
    parts = {'test_tensor_files': test_requests * (per_decode * max_decode + trace_header),
             'test_metadata': test_requests * metadata_bytes,
             'two_validation_smoke_files_and_metadata': 2 * (8 * (per_decode + 4096) + 2048 + metadata_bytes),
             'all_calibration_and_two_order_prediction_events': main_events * event_bytes,
             'all_full_token_update_events': full_tokens * update_bytes,
             'accuracy_timing_event_CSVs': main_events * 128,
             'accuracy_timing_token_CSVs': full_tokens * 256,
             'all_accuracy_request_metrics_and_receipt_JSONs': request_replays * (64 << 10),
             'all_accuracy_aggregate_metric_CSVs': request_replays * 50 * 512,
             'fixed5x3x3_timing_CSVs': (5 * 3 * 3) * max_decode * (25 * 256 + 512) + (1 << 20),
             'all9_accuracy_streams_two_checkpoint_generations_plus_one_atomic_temp':
                 (retained_accuracy_checkpoints + 1) * checkpoint_bytes,
             'three_current_benchmark_prefix_snapshots_plus_one_atomic_temp': 4 * checkpoint_bytes,
             'four_final_fine_reference_snapshots': 4 * checkpoint_bytes,
             'capture_atomic_temporary_and_recovery_reserve': 64 << 20,
             'code_inputs_reports_indices_and_small_fixtures': 32 << 20}
    return {'schema': 'fine-sim-lru-conservative-storage-v2', 'parts': parts,
            'additional_peak_bytes': sum(parts.values()),
            'additional_required_bytes': sum(parts.values()), 'prediction_events': main_events,
            'full_token_updates': full_tokens, 'accuracy_request_replays': request_replays,
            'accuracy_streams': 9, 'retained_accuracy_checkpoint_files': retained_accuracy_checkpoints,
            'checkpoint_file_upper_bytes': checkpoint_bytes,
            'E0_payload_alone_bytes': test_requests * max_decode * 25 * 2048 * 2,
            'gzip_compression_ratio_assumed': None,
            'event_row_upper_bytes': event_bytes, 'update_row_upper_bytes': update_bytes,
            'writer_must_enforce_declared_row_bounds': True,
            'checkpoint_payload_policy': 'immutable trace references + full slot/LRU metadata; no copied full fine bank',
            'no_scope_reduction_or_budget_change': True}


def prepare():
    s = _spec()
    build, validation, test = split_inputs(read_rows(s.OLD_ROOT / 'inputs/build.jsonl'),
                                            read_rows(s.OLD_ROOT / 'inputs/validation.jsonl'))
    separation = partition_audit(build, validation, test)
    coarse = verify_coarse(s.OLD_ROOT, s.OLD_EXECUTION)
    reps = read_json(s.OLD_ROOT / 'bank_1024/coordinates.json')
    build_ids, test_ids = {r['id'] for r in build}, {r['id'] for r in test}
    if any(c['request_id'] not in build_ids for c in reps):
        raise ValueError('A coarse representative came from outside final800')
    for path in sorted((s.OLD_ROOT / 'collection').rglob('trace_manifest*.json')):
        if any(x['id'] in test_ids for x in read_json(path)['traces']):
            raise ValueError('A formal test request already has a captured trajectory')
    s.budget(1 << 20)
    outputs = {name: _write_rows(s.ROOT / 'inputs' / (name + '.jsonl'), rows)
               for name, rows in [('validation', validation), ('test', test)]}
    old_validation = s.OLD_ROOT / 'collection/validation/trace_manifest.json'
    manifest = read_json(old_validation)
    if (manifest.get('passed') is not True or manifest.get('request_count') != 80
            or {x['id'] for x in manifest['traces']} != {r['id'] for r in validation}):
        raise ValueError('Existing80 validation trajectories do not match prepared inputs')
    audit = {'passed': True, 'at': now(), 'schema': SCHEMA, 'model_revision': REVISION,
             'isolation': separation, 'coarse': coarse, 'outputs': outputs,
             'source_build_sha256': sha_file(s.OLD_ROOT / 'inputs/build.jsonl'),
             'source_validation_sha256': sha_file(s.OLD_ROOT / 'inputs/validation.jsonl'),
             'validation_trace_manifest': str(old_validation),
             'validation_trace_manifest_sha256': sha_file(old_validation),
             'existing_validation_traces_reused_read_only': True,
             'test_source': 'original master stage_rank101..125,8x25; source split labels retained only as provenance',
             'test_trajectories_already_present': False,
             'prediction_truth_not_read_or_scored': True,
             'full_test_storage_forecast': storage_forecast()}
    atomic_json(s.ROOT / 'storage_forecast.json', audit['full_test_storage_forecast'])
    atomic_json(s.ROOT / 'prepare_complete.json', audit)
    return audit


@contextmanager
def capture_adapter(kind, *, successor_identity, capture_module=None):
    """Scope three runtime attributes in one admitted, single-threaded worker."""
    global _ACTIVE_CAPTURE
    if kind not in ('smoke', 'test') or not isinstance(successor_identity, str) or not successor_identity:
        raise ValueError('Expected smoke/test and the frozen successor identity')
    if _ACTIVE_CAPTURE:
        raise RuntimeError('Nested/concurrent capture adapters are not allowed')
    s = _spec()
    if capture_module is None:
        from . import wildchat_collect as capture_module
    module = capture_module
    if sha_file(module.__file__) != COLLECTOR_SHA:
        raise RuntimeError('Frozen native WildChat collector changed')
    prepared = read_json(s.ROOT / 'prepare_complete.json')
    if prepared.get('passed') is not True or prepared.get('schema') != SCHEMA:
        raise RuntimeError('Successor preparation has not passed')
    source = s.ROOT / 'inputs' / ('validation.jsonl' if kind == 'smoke' else 'test.jsonl')
    entry = prepared['outputs']['validation' if kind == 'smoke' else 'test']
    if sha_file(source) != entry['sha256']:
        raise RuntimeError('Prepared successor inputs changed')
    role_root = s.ROOT / 'native_capture' / kind
    legacy_kind = 'smoke' if kind == 'smoke' else 'validation'
    request_path = role_root / 'inputs' / ('build.jsonl' if kind == 'smoke' else 'validation.jsonl')
    selected = read_rows(source)
    if kind == 'smoke':
        selected = sorted(selected, key=lambda r: r['id'])[:8]
    s.budget(sum(len(json.dumps(r, ensure_ascii=False).encode()) + 1 for r in selected) + (1 << 16))
    request = _write_rows(request_path, selected)
    bridge = {'passed': True, 'schema': SCHEMA, 'capture_role': kind,
              'successor_identity': successor_identity, 'preparation_path': str(s.ROOT / 'prepare_complete.json'),
              'preparation_sha256': sha_file(s.ROOT / 'prepare_complete.json'),
              'input': request, 'collector_sha256': COLLECTOR_SHA,
              'adapter_sha256': sha_file(__file__), 'legacy_export_kind': legacy_kind,
              'role_is_not_an_old_validation_or_build_capture': True}
    bridge_path = role_root / 'prepare_complete.json'
    if bridge_path.exists() and read_json(bridge_path) != bridge:
        raise RuntimeError('Capture bridge identity changed on resume')
    atomic_json(bridge_path, bridge)
    old_settings, old_loader, old_identity = module._settings, module.load_rows, module._identity
    settings = SimpleNamespace(ROOT=role_root, EXECUTION=s.EXECUTION, MODEL=s.MODEL,
                               REVISION=s.REVISION, CATEGORIES=s.CATEGORIES, budget=s.budget)

    def rows(path, *, kind, stage=None, categories=None):
        if Path(path).resolve() != request_path.resolve() or kind != legacy_kind or stage is not None:
            raise ValueError('Capture adapter was called for an undeclared path/kind/stage')
        if sha_file(path) != request['sha256']:
            raise RuntimeError('Capture input changed')
        values = read_rows(path)
        for value in values:
            module.validate_row(value, categories=categories)
        if len({x['id'] for x in values}) != len(values):
            raise ValueError('Duplicate adapted capture ID')
        if legacy_kind == 'validation' and (len(values) != 200 or any(
                sum(r['category'] == c for r in values) != 25 for c in s.CATEGORIES)):
            raise ValueError('Formal test capture requires exactly8x25 requests')
        if legacy_kind == 'smoke' and not 2 <= len(values) <= 8:
            raise ValueError('Smoke requires a fixed2..8 validation request prefix')
        return sorted(values, key=lambda r: r['id'])

    def identity(job, decoder, proof, inner_kind, prepare_sha):
        value = old_identity(job, decoder, proof, inner_kind, prepare_sha)
        body = copy.deepcopy(value['binding'])
        body['successor'] = {'campaign': 'deepseek_wildchat_fine_sim_lru_v1', 'role': kind,
                              'identity': successor_identity, 'adapter_sha256': sha_file(__file__),
                              'native_capture_input_sha256': request['sha256']}
        return {'sha256': digest(body), 'binding': body}

    _ACTIVE_CAPTURE = True
    module._settings, module.load_rows, module._identity = lambda: settings, rows, identity
    try:
        yield module, legacy_kind
    finally:
        module._settings, module.load_rows, module._identity = old_settings, old_loader, old_identity
        _ACTIVE_CAPTURE = False
        if sha_file(module.__file__) != COLLECTOR_SHA:
            raise RuntimeError('Frozen collector source changed during capture')


def capture_binding(kind):
    """Only native-capture dependencies; report/replay repairs do not change raw identity."""
    if kind not in ('smoke', 'test'):
        raise ValueError('Expected a declared native capture role')
    s = _spec()
    from . import wildchat_collect as capture
    if sha_file(capture.__file__) != COLLECTOR_SHA:
        raise RuntimeError('Frozen native collector changed')
    prepared_path = s.ROOT / 'prepare_complete.json'
    prepared = read_json(prepared_path)
    if prepared.get('passed') is not True or prepared.get('schema') != SCHEMA:
        raise RuntimeError('Native capture preparation has not passed')
    input_kind = 'validation' if kind == 'smoke' else 'test'
    source = s.ROOT / 'inputs' / (input_kind + '.jsonl')
    if sha_file(source) != prepared['outputs'][input_kind]['sha256']:
        raise RuntimeError('Prepared native input changed')
    parent = s.OLD_EXECUTION / 'scope800/final_scope800_completion.json'
    parent_value = read_json(parent)
    if parent_value.get('passed') is not True or parent_value.get('verified') != 47:
        raise RuntimeError('The parent final coarse acceptance is missing')
    return {'schema': 'fine-sim-lru-native-capture-binding-v1', 'role': kind,
            'model_revision': s.REVISION, 'model_path': str(Path(s.MODEL).resolve()),
            'parent47_receipt_sha256': sha_file(parent),
            'coarse_manifest_sha256': prepared['coarse']['bank_manifest_sha256'],
            'preparation_sha256': sha_file(prepared_path),
            'input_sha256': sha_file(source), 'adapter_sha256': sha_file(__file__),
            'spec_sha256': sha_file(Path(__file__).with_name('fine_sim_lru_spec.py')),
            'native_implementation_sources': capture._source_hashes()}


def collect(kind='test', lease=None, *, successor_identity=None):
    """Native capture only; caller owns GPU admission, container and release."""
    if not lease:
        raise ValueError('Admitted native capture requires an explicit business lease')
    s = _spec()
    native_binding = capture_binding(kind)
    expected_identity = digest(native_binding)
    if successor_identity is not None and successor_identity != expected_identity:
        raise RuntimeError('Explicit native identity does not match its actual capture dependencies')
    successor_identity = expected_identity
    binding_path = s.ROOT / 'native_capture' / kind / 'capture_binding.json'
    binding_receipt = {'passed': True, 'identity': successor_identity, 'binding': native_binding}
    if binding_path.exists() and read_json(binding_path) != binding_receipt:
        raise RuntimeError('Native capture dependency receipt changed on resume')
    atomic_json(binding_path, binding_receipt)
    with capture_adapter(kind, successor_identity=successor_identity) as (module, legacy_kind):
        complete = module.collect(legacy_kind, lease=lease)
    original_manifest = Path(complete['manifest_path'])
    manifest = read_json(original_manifest)
    result = dict(manifest, successor_role=kind, successor_identity=successor_identity,
                  legacy_native_kind=legacy_kind, native_manifest_path=str(original_manifest),
                  native_manifest_sha256=sha_file(original_manifest))
    output = s.ROOT / 'collection' / kind
    atomic_json(output / 'trace_manifest.json', result)
    receipt = dict(complete, successor_role=kind, successor_identity=successor_identity,
                   manifest_path=str(output / 'trace_manifest.json'),
                   manifest_sha256=sha_file(output / 'trace_manifest.json'),
                   native_manifest_path=str(original_manifest),
                   native_manifest_sha256=sha_file(original_manifest), adapter_sha256=sha_file(__file__),
                   capture_binding_path=str(binding_path), capture_binding_sha256=sha_file(binding_path))
    atomic_json(output / 'complete.json', receipt)
    return receipt


def test_manifest():
    """Read only an atomically completed new200-test manifest, never old build data."""
    s = _spec()
    folder = s.ROOT / 'collection/test'
    complete = read_json(folder / 'complete.json')
    path = folder / 'trace_manifest.json'
    if (complete.get('passed') is not True or complete.get('successor_role') != 'test'
            or complete.get('request_count') != 200
            or complete.get('manifest_sha256') != sha_file(path)):
        raise RuntimeError('New200 test capture has not completed with its own identity')
    value = read_json(path)
    inputs = {x['id']: x for x in read_rows(s.ROOT / 'inputs/test.jsonl')}
    traces = value.get('traces')
    if (value.get('passed') is not True or value.get('successor_role') != 'test'
            or value.get('model_revision') != s.REVISION or not isinstance(traces, list)
            or len(traces) != 200 or {x['id'] for x in traces} != set(inputs)):
        raise RuntimeError('Captured test population/model differs from the prepared200')
    native_root = (s.ROOT / 'native_capture/test').resolve()
    for item in traces:
        trace = Path(item['trace_path'])
        if (trace.is_symlink() or not trace.is_file() or not trace.resolve().is_relative_to(native_root)
                or type(item.get('n_decode')) is not int or not 0 <= item['n_decode'] <= 64
                or item['category'] != inputs[item['id']]['category']
                or item['document_group'] != inputs[item['id']]['document_group']):
            raise RuntimeError('A test trace has invalid provenance or decode extent')
    return value
