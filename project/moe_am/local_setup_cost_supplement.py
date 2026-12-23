"""Independent, guarded measurement of frozen A's per-request view setup.

This worker never launches a container and never executes model generation.
It requires the completed noextra run, a fresh platform-priority lease, the
original full model placement, and exactly one shared historical index.  The
parent result and its receipts remain read-only; output is additive under
``setup_supplement``.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import time
import uuid
import weakref

from .common import (BusinessBusy, atomic_json, check_lease, digest, now,
                     read_json, sha_file)
from .full_trace_precheck import LIMIT, NEW, OLD
from .history_common import MODEL_PATH, MODEL_REVISION
from .history_v2_budget import v2_budget

ROOT = Path('/opt/moe/data/results/local_cross_layer_noextra_v1')
PREVIOUS_A = Path('/opt/moe/data/results/local_cross_layer_optimized_v1')
CAPACITY = 64
ROUNDS = 3
OUTPUT_NAMES = {'request_setup_times.csv', 'request_setup_memory.json', 'summary.json'}
DEPENDENCY_NAMES = ('common.py', 'history_common.py', 'history_capture_v2.py',
    'history_live_b.py', 'history_evaluation.py', 'joint_collector.py', 'joint_adapters.py',
    'joint_spec.py', 'collector.py', 'adapters.py', 'local_cross_layer_index.py',
    'noextra_candidates.py', 'noextra_measure.py', 'noextra_precision.py', 'noextra_finalize.py',
    'spec.py', 'history_v2_budget.py')


def _checked_file(folder, name, expected):
    raw = folder / name
    path = raw.resolve()
    if raw.is_symlink() or not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise ValueError('Missing or unsafe setup source: ' + str(raw))
    if sha_file(path) != expected:
        raise ValueError('Setup source SHA differs: ' + str(raw))
    return path


def _parent(job):
    """Check completion before importing torch or constructing any model."""
    root = Path(job['output_dir']).resolve()
    if (root != ROOT.resolve() or Path(job['source_dir']).resolve() != OLD.resolve()
            or Path(job['model_path']).resolve() != MODEL_PATH.resolve()
            or Path(job['source_precheck_path']).resolve() != (NEW/'precheck.json').resolve()
            or job.get('model_key') != 'deepseek' or job.get('revision') != MODEL_REVISION
            or job.get('mode') != 'setup_cost_supplement' or job.get('seed') != 17
            or job.get('result_limit_bytes') != LIMIT or job.get('gpu_memory_gib', 34) != 34
            or job.get('cpu_memory_gib', 48) != 48):
        raise ValueError('Wrong fixed setup-supplement job identity')
    check_lease(job['lease_path'])
    final_path = root/'complete.json'
    expected = job.get('parent_complete_sha256')
    if (not isinstance(expected, str) or len(expected) != 64
            or not final_path.is_file() or sha_file(final_path) != expected):
        raise ValueError('Completed parent receipt with the bound SHA is required')
    final = read_json(final_path)
    if (final.get('passed') is not True or final.get('requests_accuracy') != 50
            or final.get('requests_timing') != 5 or final.get('trials') != 80):
        raise ValueError('Parent experiment is not complete at the agreed scope')
    for name, wanted in final.get('outputs', {}).items():
        _checked_file(root, name, wanted)
    if not final.get('outputs'):
        raise ValueError('Parent output SHA inventory is empty')
    selection_path = _checked_file(root, 'selection.json', final['selection_sha256'])
    selection = read_json(selection_path)
    if not selection.get('passed') or selection.get('version') != final.get('version'):
        raise ValueError('Parent selection differs from completion')
    for name, wanted in selection['evidence_sha256'].items():
        _checked_file(root, name, wanted)
    config_path = _checked_file(root, 'run_config.json', job.get('source_run_config_sha256'))
    config = read_json(config_path)
    audit_path = _checked_file(root, 'audit.json', config['source_audit_sha256'])
    precision_path = _checked_file(root, 'precision_settings.json', config['precision_settings_sha256'])
    precision = read_json(precision_path)
    if not precision.get('passed'):
        raise ValueError('Frozen precision receipt did not pass')
    audit = read_json(audit_path)
    pre_path = _checked_file(NEW, 'precheck.json', audit['precheck_sha256'])
    pre = read_json(pre_path)
    ids = pre.get('timing_request_ids')
    if (not audit.get('passed') or not pre.get('passed') or pre.get('request_count') != 50
            or not isinstance(ids, list) or len(ids) != 5 or len(set(ids)) != 5
            or ids != audit.get('timing_request_ids')
            or ids != random.Random(17).sample(sorted(x['id'] for x in pre['traces']), 5)):
        raise ValueError('Fixed five-request source audit differs')
    for name, field in (('requests.jsonl', 'requests_sha256'),
                        ('collect/complete.json', 'collect_sha256'),
                        ('route_replay_audit.json', 'calibration_sha256'),
                        ('sampling_audit.json', 'sampling_sha256')):
        check_lease(job['lease_path'])
        _checked_file(OLD, name, pre[field])
    if len(pre['traces']) != 50 or len({item['id'] for item in pre['traces']}) != 50:
        raise ValueError('Frozen trace inventory is incomplete')
    for item in pre['traces']:
        check_lease(job['lease_path'])
        _checked_file(OLD, item['metadata_path'], item['metadata_sha256'])
        _checked_file(OLD, item['trace_path'], item['trace_sha256'])
    project = Path(__file__).resolve().parent.parent
    for name, wanted in config['sources'].items():
        _checked_file(project/'moe_am', name, wanted)
    for name, wanted in config['tests'].items():
        _checked_file(project/'tests', name, wanted)
    old_config_path = _checked_file(PREVIOUS_A, 'run_config.json', audit['previous_run_config_sha256'])
    old_config = read_json(old_config_path)
    for name, wanted in old_config['sources'].items():
        _checked_file(project/'moe_am', name, wanted)
    old_complete_path = _checked_file(PREVIOUS_A, 'complete.json', audit['previous_complete_sha256'])
    old_complete = read_json(old_complete_path)
    if (not old_complete.get('passed') or old_complete.get('requests_accuracy') != 50
            or old_complete.get('requests_timing') != 5 or old_complete.get('request_trials') != 45):
        raise ValueError('Original A completion scope differs')
    for name, wanted in old_complete['outputs'].items():
        _checked_file(PREVIOUS_A, name, wanted)
    old_setup = read_json(PREVIOUS_A/'setup_and_memory.json')['serial_request']
    if not old_setup.get('passed'):
        raise ValueError('Hash-bound original A request setup did not pass')
    original_placement = old_setup['actual_parameter_device_counts']['parameter_elements_by_device']
    inputs_path = _checked_file(root/'inputs', 'complete.json', audit['original_inputs_receipt_sha256'])
    inputs = read_json(inputs_path)
    if not inputs.get('passed'):
        raise ValueError('Recovered original inputs are not verified')
    if inputs['inputs_sha256'] != audit['original_inputs_sha256']:
        raise ValueError('Recovered input bytes differ from the source audit')
    _checked_file(root/'inputs', 'gsm8k_50.jsonl', audit['original_inputs_sha256'])
    from .noextra_finalize import request_rows
    request_dir = (root/selection['request_run_rel']).resolve()
    if not request_dir.is_relative_to(root):
        raise ValueError('Parent request run escaped result root')
    _checked_file(request_dir, 'complete.json', final['request_complete_sha256'])
    request_rows(request_dir, ids)
    return pre, {'parent_complete_sha256': expected,
                 'source_run_config_sha256': sha_file(config_path),
                 'audit_sha256': sha_file(audit_path),
                 'precision_settings_sha256': sha_file(precision_path),
                 'torch_reduction_settings': precision['settings'],
                 'previous_A_complete_sha256': sha_file(old_complete_path),
                 'previous_A_setup_and_memory_sha256': old_complete['outputs']['setup_and_memory.json'],
                 'original_A_parameter_elements_by_device': original_placement,
                 'dependency_sources_sha256': {name: sha_file(project/'moe_am'/name) for name in DEPENDENCY_NAMES},
                 'precheck_sha256': sha_file(pre_path),
                 'original_inputs_receipt_sha256': sha_file(root/'inputs/complete.json'),
                 'original_inputs_sha256': inputs['inputs_sha256'],
                 'calibration_sha256': pre['calibration_sha256'],
                 'requests_sha256': pre['requests_sha256'],
                 'base_image': config['base_image']}


def _a_view(bank, record):
    # This is the exact A branch of noextra_request.predictor_for.
    from .noextra_candidates import candidate_for_request
    return candidate_for_request(bank, record, version='A', capacity=CAPACITY, enabled=[])


def _view_metadata(view, bank, record):
    if (view.bank is not bank or view.capacity != CAPACITY or view.ref['id'] != str(record['id'])
            or view.ref['document_group'] != record['document_group'] or view.step is not None
            or view.completed or view.current or view.events):
        raise ValueError('Constructed A request view is not a fresh shared-bank view')
    return {'offline_candidates': len(view.offline_coordinates), 'online_capacity': view.capacity,
            'online_completed_tokens': len(view.completed), 'shared_bank_identity_equal': True}


def measure_group(bank, record, *, lease_path, snapshot, factory=_a_view,
                  clock=time.perf_counter_ns, collect=gc.collect):
    """Measure one request atomically, never retaining two views together.

    The warm-up is view construction/release only. The constructor's returned
    CPU object is the endpoint; memory observations and validation are outside
    that interval. Release includes the same explicit gc.collect as A's real
    request runner. There is no model forward, projection or history commit.
    """
    check_lease(lease_path)
    warm_started = clock()
    view = factory(bank, record)
    _view_metadata(view, bank, record)
    ref = weakref.ref(view)
    del view
    collect()
    if ref() is not None:
        raise ValueError('Warm-up request view remained alive')
    warmup_ms = (clock()-warm_started)/1e6
    rows = []
    for round_id in range(ROUNDS):
        check_lease(lease_path)
        before = snapshot()
        started = clock()
        view = factory(bank, record)
        construct_ms = (clock()-started)/1e6
        if not math.isfinite(construct_ms) or construct_ms < 0:
            raise ValueError('Constructor wall time is not a valid monotonic duration')
        metadata = _view_metadata(view, bank, record)
        after_construct = snapshot()
        ref = weakref.ref(view)
        started = clock()
        del view
        collected = collect()
        release_ms = (clock()-started)/1e6
        if not math.isfinite(release_ms) or release_ms < 0:
            raise ValueError('Release wall time is not a valid monotonic duration')
        if ref() is not None:
            raise ValueError('Previous request view is still alive before the next construction')
        after_release = snapshot()
        rows.append({'request_id': str(record['id']), 'round': round_id,
                     'construct_cpu_ready_ms': construct_ms, 'release_with_gc_wall_ms': release_ms,
                     'gc_collected_objects': collected, **metadata,
                     'memory_before': before, 'memory_after_construct': after_construct,
                     'memory_after_release': after_release})
    return rows, warmup_ms


def _load_context(job, pre, original_placement):
    """Match A's full model plus its one existing independent GateBank."""
    import torch
    from .history_capture_v2 import GateBank, runtime_precision, validate_architecture
    from .history_live_b import _device_map, _load_records
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .local_cross_layer_index import SharedLocalIndex
    from .noextra_measure import memory_snapshot
    from .noextra_precision import settings

    root = Path(job['output_dir']).resolve()
    saved = read_json(root/'precision_settings.json')
    if not saved.get('passed') or saved.get('settings') != settings():
        raise ValueError('Frozen torch reduction settings differ')
    calibration = read_json(OLD/'route_replay_audit.json')
    if (not calibration.get('passed') or calibration.get('route_mode') != 'native'
            or calibration.get('precision') != runtime_precision()
            or sha_file(OLD/'route_replay_audit.json') != pre['calibration_sha256']):
        raise ValueError('Native calibration or runtime precision differs')
    started = time.perf_counter_ns()
    records, metas, ids = _load_records(job, pre)
    expected_traces = {item['id']: item for item in pre['traces']}
    if set(expected_traces) != {str(record['id']) for record in records}:
        raise ValueError('Trace request inventory differs from the frozen precheck')
    for record in records:
        check_lease(job['lease_path'])
        expected = expected_traces[str(record['id'])]
        metadata = Path(expected['metadata_path']).resolve()
        if (not metadata.is_relative_to(OLD.resolve())
                or sha_file(metadata) != expected['metadata_sha256']
                or record['trace_sha256'] != expected['trace_sha256']
                or metas[str(record['id'])]['n_decode'] != expected['n_decode']):
            raise ValueError('Original trace/metadata SHA differs: '+str(record['id']))
    trace_seconds = (time.perf_counter_ns()-started)/1e9
    started = time.perf_counter_ns()
    model, tokenizer, loading, proof = load_native(job)
    model_seconds = (time.perf_counter_ns()-started)/1e9
    if proof != pre['model_proof']:
        raise ValueError('Pinned official checkpoint identity differs')
    devices = _device_map(model)
    if devices['parameter_elements_by_device'] != original_placement:
        raise ValueError('Actual full-model parameter placement differs from frozen A')
    spec, modules = decoder_spec(model, 'deepseek')
    validate_architecture(model, spec, modules)
    device = torch.device('cuda:0')
    model_baseline = memory_snapshot()
    started = time.perf_counter_ns()
    gate_bank = GateBank.from_checkpoint(job['model_path'], device='cuda:0')
    gate_load_seconds = (time.perf_counter_ns()-started)/1e9
    gate_storages = {}
    for layer, pair in gate_bank.layers.items():
        for module in pair:
            for value in module.parameters():
                if value.device != device or value.dtype != torch.bfloat16:
                    raise ValueError('Existing A GateBank placement/precision differs: '+str(layer))
                storage = value.untyped_storage()
                gate_storages[(str(value.device), storage.data_ptr(), storage.nbytes())] = storage.nbytes()
    gate_baseline = memory_snapshot()
    started = time.perf_counter_ns()
    bank = SharedLocalIndex(records, gate_bank, lease_path=job['lease_path'])
    torch.cuda.synchronize(device)
    index_seconds = (time.perf_counter_ns()-started)/1e9
    if tuple(bank.layers) != tuple(range(2, 27)) or ids != pre['timing_request_ids']:
        raise ValueError('Shared index target layers or timing IDs differ')
    setup = {'model_load_seconds': model_seconds, 'trace_load_seconds': trace_seconds,
             'shared_index_build_cpu_ready_seconds': index_seconds,
             'original_gate_bank_load_seconds': gate_load_seconds,
             'actual_parameter_device_counts': devices, 'model_proof': proof,
             'runtime_precision': runtime_precision(), 'torch_reduction_settings': settings(),
             'thread_environment': {name: os.environ.get(name) for name in
                                    ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
             'torch_num_threads': torch.get_num_threads(),
             'full_text_model_loaded': True, 'full_model_forward_calls': 0,
             'gate_bank_instances': 1, 'gate_bank_kind': 'existing_A_from_checkpoint',
             'original_independent_gate_parameter_bytes': sum(gate_storages.values()),
             'additional_gate_bank_relative_to_A': False,
             'model_loaded_memory': model_baseline, 'existing_gate_bank_ready_memory': gate_baseline,
             'shared_bank_ready_memory': memory_snapshot(),
             'placement_note': 'Full model parameter placement and the single GateBank.from_checkpoint match noextra_request A. The original independent GateBank is part of A, not a new optimization or additional duplicate. This standalone setup measurement is not added to prior request wall time.'}
    # Keep exactly one full model, one original history and one bank alive.
    return records, bank, (model, tokenizer, gate_bank), setup


def _csv(path, rows):
    tmp = path.with_name('.'+path.name+'.partial')
    with tmp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
        stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


def _duration(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _validate_group(folder, entry, identity, request_id, source):
    session = entry.get('session')
    values = entry.get('samples')
    if (entry.get('passed') is not True or entry.get('identity') != identity
            or entry.get('request_id') != request_id
            or not isinstance(session, str) or re.fullmatch('[0-9a-f]{32}', session) is None
            or not isinstance(values, list) or len(values) != ROUNDS
            or {row.get('round') for row in values} != set(range(ROUNDS))
            or not _duration(entry.get('view_only_warmup_ms'))):
        raise ValueError('Setup request group identity, coverage or warmup differs')
    session_path = _checked_file(folder/'sessions', session+'.json', entry['setup_session_sha256'])
    setup = read_json(session_path)
    if (setup.get('passed') is not True or setup.get('identity') != identity
            or setup.get('session') != session or setup.get('full_text_model_loaded') is not True
            or setup.get('full_model_forward_calls') != 0 or setup.get('gate_bank_instances') != 1
            or setup.get('additional_gate_bank_relative_to_A') is not False
            or setup.get('torch_reduction_settings') != source['torch_reduction_settings']
            or setup.get('actual_parameter_device_counts', {}).get('parameter_elements_by_device')
               != source['original_A_parameter_elements_by_device']):
        raise ValueError('Setup request group context session differs')
    for row in values:
        if (row.get('request_id') != request_id or type(row.get('round')) is not int
                or not _duration(row.get('construct_cpu_ready_ms'))
                or not _duration(row.get('release_with_gc_wall_ms'))
                or type(row.get('gc_collected_objects')) is not int or row['gc_collected_objects'] < 0
                or type(row.get('offline_candidates')) is not int or row['offline_candidates'] < 0
                or row.get('online_capacity') != CAPACITY or row.get('online_completed_tokens') != 0
                or row.get('shared_bank_identity_equal') is not True):
            raise ValueError('Setup sample is invalid or no longer represents frozen A')
        for key in ('memory_before', 'memory_after_construct', 'memory_after_release'):
            memory = row.get(key)
            if (not isinstance(memory, dict) or any(name not in memory for name in
                    ('rss_bytes','pss_bytes','cuda_allocated_bytes','cuda_reserved_bytes'))
                    or any(value is not None and (type(value) is not int or value < 0)
                           for name, value in memory.items() if name.endswith('_bytes'))
                    or memory['cuda_allocated_bytes'] is None or memory['cuda_reserved_bytes'] is None):
                raise ValueError('Setup sample memory observations are incomplete or invalid')
    return values


def _reuse(folder, identity, source, request_ids):
    done = read_json(folder/'complete.json')
    if (done.get('passed') is not True or done.get('identity') != identity
            or done.get('baseline_version') != 'A' or done.get('requests') != 5
            or done.get('rounds') != ROUNDS or done.get('samples') != 15
            or done.get('parent_complete_sha256') != source['parent_complete_sha256']
            or done.get('source_run_config_sha256') != source['source_run_config_sha256']
            or set(done.get('outputs', {})) != OUTPUT_NAMES):
        raise ValueError('Existing setup supplement identity or scope differs')
    for name, expected in done['outputs'].items():
        _checked_file(folder, name, expected)
    groups = done.get('group_receipts_sha256', {})
    sessions = done.get('setup_session_receipts_sha256', {})
    if len(groups) != 5 or not sessions:
        raise ValueError('Setup supplement group/session inventory is incomplete')
    samples, used_sessions = [], {}
    for index, rid in enumerate(request_ids):
        name = f'{index:04d}_'+digest(rid)[:12]+'.json'
        if name not in groups:
            raise ValueError('Setup supplement request inventory differs')
        group_path = _checked_file(folder/'groups', name, groups[name])
        entry = read_json(group_path)
        samples.extend(_validate_group(folder, entry, identity, rid, source))
        used_sessions[entry['session']+'.json'] = entry['setup_session_sha256']
    if used_sessions != sessions:
        raise ValueError('Setup session inventory differs from committed requests')
    for name, expected in sessions.items():
        _checked_file(folder/'sessions', name, expected)
    if read_json(folder/'request_setup_memory.json') != samples:
        raise ValueError('Setup memory output differs from committed request samples')
    flat = [{k: v for k, v in row.items() if not k.startswith('memory_')} for row in samples]
    with (folder/'request_setup_times.csv').open(newline='', encoding='utf-8') as stream:
        actual = list(csv.DictReader(stream))
    expected = [{k: '' if v is None else str(v) for k, v in row.items()} for row in flat]
    if actual != expected:
        raise ValueError('Setup timing CSV differs from committed samples')
    summary = read_json(folder/'summary.json')
    if (summary.get('request_ids') != request_ids or summary.get('source') != source
            or summary.get('group_receipts_sha256') != groups
            or summary.get('setup_session_receipts_sha256') != sessions
            or summary.get('baseline_version') != 'A' or summary.get('requests') != 5
            or summary.get('rounds') != ROUNDS or summary.get('samples') != 15):
        raise ValueError('Setup summary source or inventory differs')
    for name in ('construct_cpu_ready_ms', 'release_with_gc_wall_ms'):
        values = [row[name] for row in samples]
        expected_metric = {'n': 15, 'mean_ms': statistics.mean(values),
                           'p50_ms': _quantile(values, .5), 'p95_ms': _quantile(values, .95)}
        if summary.get('metrics', {}).get(name) != expected_metric or summary.get(name+'_mean') != expected_metric['mean_ms']:
            raise ValueError('Setup summary timing statistics differ from request samples')
    return done


def _quantile(values, probability):
    values = sorted(values)
    point = (len(values)-1)*probability
    lo, hi = math.floor(point), math.ceil(point)
    return values[lo] + (values[hi]-values[lo])*(point-lo)


def run(job):
    started = time.perf_counter_ns()
    pre, source = _parent(job)
    parent_validation_seconds = (time.perf_counter_ns()-started)/1e9
    root = Path(job['output_dir']).resolve(); lease = job['lease_path']
    check_lease(lease); v2_budget(8 << 20, limit_bytes=LIMIT)
    source['worker_sha256'] = sha_file(__file__)
    identity = digest({'schema': 'local-view-setup-supplement-v1', **source,
                       'request_ids': pre['timing_request_ids'], 'rounds': ROUNDS,
                       'capacity': CAPACITY, 'baseline_version': 'A'})
    folder = root/'setup_supplement'; folder.mkdir(parents=True, exist_ok=True)
    marker = folder/'complete.json'
    if marker.is_file():
        return _reuse(folder, identity, source, pre['timing_request_ids'])
    import torch
    from .noextra_measure import memory_snapshot
    # Match noextra_request's loading context; only the actual measurement
    # loop enters inference mode, and it executes no model forward.
    records, bank, keep_alive, setup = _load_context(job, pre, source['original_A_parameter_elements_by_device'])
    with torch.inference_mode():
        by_id = {str(record['id']): record for record in records}
        if len(by_id) != 50 or any(rid not in by_id for rid in pre['timing_request_ids']):
            raise ValueError('Expected the original 50 records and fixed five timing requests')
        session = uuid.uuid4().hex
        sessions = folder/'sessions'; sessions.mkdir(exist_ok=True)
        setup.update(passed=True, identity=identity, session=session, recorded_at=now(),
                     parent_validation_seconds=parent_validation_seconds)
        setup_path = sessions/(session+'.json'); atomic_json(setup_path, setup)
        groups = folder/'groups'; groups.mkdir(exist_ok=True)
        samples, inventory, warmups = [], {}, {}
        for index, rid in enumerate(pre['timing_request_ids']):
            check_lease(lease); v2_budget(1 << 20, limit_bytes=LIMIT)
            path = groups/(f'{index:04d}_'+digest(rid)[:12]+'.json')
            if path.is_file():
                entry = read_json(path)
            else:
                values, warmup_ms = measure_group(bank, by_id[rid], lease_path=lease,
                                                  snapshot=memory_snapshot)
                entry = {'passed': True, 'identity': identity, 'request_id': rid,
                         'session': session, 'setup_session_sha256': sha_file(setup_path),
                         'samples': values, 'view_only_warmup_ms': warmup_ms, 'recorded_at': now()}
                check_lease(lease); atomic_json(path, entry)
            samples.extend(_validate_group(folder, entry, identity, rid, source))
            warmups[rid] = entry['view_only_warmup_ms']
            inventory[path.name] = sha_file(path)
            print(json.dumps({'phase': 'setup_supplement_request', 'request_id': rid}), flush=True)
        del bank, records, keep_alive
    coordinates = {(row['request_id'], row['round']) for row in samples}
    if len(samples) != 15 or coordinates != {(rid, rnd) for rid in pre['timing_request_ids'] for rnd in range(ROUNDS)}:
        raise ValueError('Setup sample coverage is incomplete')
    flat = [{k: v for k, v in row.items() if not k.startswith('memory_')} for row in samples]
    write_started = time.perf_counter_ns()
    check_lease(lease); _csv(folder/'request_setup_times.csv', flat)
    atomic_json(folder/'request_setup_memory.json', samples)
    selected_sessions = {read_json(groups/name)['session'] for name in inventory}
    session_inventory = {name+'.json': sha_file(sessions/(name+'.json')) for name in sorted(selected_sessions)}
    summary = {'baseline_version': 'A', 'requests': 5, 'rounds': ROUNDS, 'samples': 15,
               'construct_cpu_ready_ms_mean': statistics.mean(row['construct_cpu_ready_ms'] for row in samples),
               'release_with_gc_wall_ms_mean': statistics.mean(row['release_with_gc_wall_ms'] for row in samples),
               'metrics': {name: {'n': len(samples), 'mean_ms': statistics.mean(row[name] for row in samples),
                                  'p50_ms': _quantile([row[name] for row in samples], .5),
                                  'p95_ms': _quantile([row[name] for row in samples], .95)}
                           for name in ('construct_cpu_ready_ms', 'release_with_gc_wall_ms')},
               'request_ids': pre['timing_request_ids'], 'warmup_view_constructions_per_request': 1,
               'view_only_warmup_ms_by_request': warmups, 'source': source,
               'group_receipts_sha256': inventory, 'setup_session_receipts_sha256': session_inventory,
               'measurement_boundary': 'Construct: immediately before frozen A factory call through its returned CPU-ready view. Release: del(view) plus gc.collect. Memory observations, validation, warm-up, shared-bank/model load and output writes are outside constructor latency.',
               'scope': 'Independent per-request setup/release cost with the full model resident. No generation, no prediction, no history commit, no cache clearing, no second shared bank. Do not add overlapping or independently measured phases to prior request-wall results.',
               'memory_scope': 'RSS/PSS and GPU allocated/reserved snapshots only; no temporary-peak or allocator-coverage acceptance claim.',
               'current_invocation_elapsed_before_summary_write_seconds': (time.perf_counter_ns()-started)/1e9}
    atomic_json(folder/'summary.json', summary)
    names = ('request_setup_times.csv', 'request_setup_memory.json', 'summary.json')
    result = {'passed': True, 'identity': identity, 'baseline_version': 'A', 'requests': 5,
              'rounds': ROUNDS, 'samples': 15, 'parent_complete_sha256': source['parent_complete_sha256'],
              'source_run_config_sha256': source['source_run_config_sha256'],
              'group_receipts_sha256': inventory, 'setup_session_receipts_sha256': session_inventory,
              'outputs': {name: sha_file(folder/name) for name in names},
              'output_write_before_receipt_seconds': (time.perf_counter_ns()-write_started)/1e9,
              'current_invocation_wall_before_receipt_seconds': (time.perf_counter_ns()-started)/1e9,
              'worker_sha256': source['worker_sha256'], 'completed_at': now()}
    check_lease(lease); v2_budget(limit_bytes=LIMIT); atomic_json(marker, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(read_json(args.job)), ensure_ascii=False, sort_keys=True))
    except BusinessBusy:
        raise SystemExit(75)


if __name__ == '__main__':
    main()
