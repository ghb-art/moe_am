"""Freeze three-arm timing only after CPU and native smoke prerequisites pass."""
from pathlib import Path
import hashlib

from .common import atomic_json, read_json, sha_file
from .five_core_prepare import MODEL
from .local_single_pipeline import check_stage, check_worker_receipt, validate_config, verify
from .deepseek_13gb_native_smoke_v5 import validate_cap_probe_prior
from .deepseek_13gb_lru_timing_v4 import SOURCE, MANIFEST
from .rank6_admission_timing import validate_all_prediction_references
from .deepseek_layer_distance_real_smoke_v2 import ROOT as REAL_ROOT, STAGE as REAL_STAGE
from .deepseek_layer_distance_real_smoke_v2_tests import (EXECUTION as REAL_EXECUTION,
    NAMES as REAL_NAMES, PROJECT as REAL_PROJECT, TEST_COUNT as REAL_TEST_COUNT)
from .deepseek_layer_distance_timing_v3 import (ROOT, STAGE, SMOKE_STAGE, validate_sources,
    validate_segmented_prior, validate_prediction_reference, validate_distance_prior)
from .deepseek_layer_distance_timing_v3_tests import EXECUTION, NAMES, PROJECT, TEST_COUNT

CONFIG = EXECUTION / 'config.json'
RECEIPT = EXECUTION / 'tests/complete.json'
POLICIES = ['lru_first1', 'segmented192_first1', 'distance_first1']
REAL_POLICIES = ('lru_demand', 'lru_first1', 'distance_demand', 'distance_first1')


def validate_resource_release(summary):
    """Require four complete resource-release records from the real v2 smoke."""
    rows = summary.get('arm_resource_release') if isinstance(summary, dict) else None
    if (not isinstance(rows, list) or len(rows) != len(REAL_POLICIES)
            or any(not isinstance(row, dict) for row in rows)
            or tuple(row.get('policy') for row in rows) != REAL_POLICIES):
        raise ValueError('V2 smoke resource-release coverage differs')
    fields = ('allocated_before_bytes', 'allocated_after_bytes', 'reserved_before_bytes',
              'reserved_after_bytes', 'live_slot_tensors', 'live_cache_owners', 'python_gc_collected')
    for row in rows:
        if (any(type(row.get(key)) is not int or row[key] < 0 for key in fields)
                or row['live_slot_tensors'] != 0 or row['live_cache_owners'] != 0
                or row['allocated_after_bytes'] > row['allocated_before_bytes']):
            raise ValueError('V2 smoke left live cache resources or extra allocation')
    return True


def validate_real_cpu_contract():
    receipt_path = REAL_EXECUTION / 'tests/complete.json'
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError('V2 smoke fixed-image CPU contract receipt is missing')
    receipt = read_json(receipt_path)
    entries = receipt.get('source_sha256')
    if (type(REAL_TEST_COUNT) is not int or REAL_TEST_COUNT < 1 or receipt.get('passed') is not True
            or receipt.get('gpu_requested') is not False or receipt.get('test_count') != REAL_TEST_COUNT
            or not isinstance(entries, dict)
            or set(entries) != {str(REAL_PROJECT / name) for name in REAL_NAMES}):
        raise ValueError('V2 smoke fixed-image CPU contract differs')
    for name, expected in entries.items():
        if sha_file(name) != expected:
            raise ValueError('V2 smoke CPU contract source changed: ' + name)
    log = Path(receipt['attempt']) / 'worker.log'
    if log.is_symlink() or not log.is_file() or sha_file(log) != receipt.get('worker_log_sha256'):
        raise ValueError('V2 smoke CPU contract log changed')
    text = log.read_text()
    if f'Ran {REAL_TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
        raise ValueError('V2 smoke CPU contract log incomplete')
    return receipt_path


def build():
    tests = read_json(RECEIPT)
    entries = tests.get('source_sha256')
    if (tests.get('passed') is not True or tests.get('gpu_requested') is not False
            or not isinstance(TEST_COUNT, int) or TEST_COUNT <= 0
            or tests.get('test_count') != TEST_COUNT or not isinstance(entries, dict)
            or set(entries) != {str(PROJECT / name) for name in NAMES}):
        raise ValueError('Fixed-image three-arm CPU contracts differ')
    for name, expected in entries.items():
        if sha_file(name) != expected:
            raise ValueError('Three-arm source changed after CPU contract: ' + name)
    log = Path(tests['attempt']) / 'worker.log'
    if log.is_symlink() or not log.is_file() or sha_file(log) != tests.get('worker_log_sha256'):
        raise ValueError('Three-arm CPU contract log changed')
    text = log.read_text()
    if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
        raise ValueError('Three-arm CPU contract log incomplete')

    # A completed worker receipt alone is insufficient: require the controller's
    # committed stage, then bind all upstream inputs into the new run identity.
    smoke_config = REAL_ROOT / 'run_config.json'
    prior = read_json(smoke_config)
    verify(prior, REAL_ROOT)
    if not check_stage(REAL_ROOT, REAL_STAGE, prior['identity']):
        raise ValueError('Real layer-distance smoke stage has not committed')
    smoke_receipt = check_worker_receipt(REAL_ROOT, REAL_STAGE, prior['identity'])
    real_cpu_receipt = validate_real_cpu_contract()
    real_cpu_log = Path(read_json(real_cpu_receipt)['attempt']) / 'worker.log'
    smoke_summary = REAL_ROOT / REAL_STAGE / 'summary.json'
    validate_resource_release(read_json(smoke_summary))
    paths = {Path(name) for name in prior['inputs']}
    paths.update((RECEIPT, real_cpu_receipt, real_cpu_log, smoke_config, smoke_receipt,
                  REAL_ROOT / 'stages' / (REAL_STAGE + '.json'),
                  smoke_summary))
    # The formal worker audits every prediction after the model forward; bind
    # all five old references, not just the single short-smoke reference.
    manifest = read_json(MANIFEST)
    ids = manifest.get('timing_request_ids')
    if not isinstance(ids, list) or len(ids) != 5 or len(set(ids)) != 5 or not all(isinstance(x, str) for x in ids):
        raise ValueError('Expected five fixed timing requests')
    evaluation = SOURCE / 'evaluation'
    paths.add(evaluation / 'complete.json')
    for rid in ids:
        folder = evaluation / 'local_first' / 'requests' / hashlib.sha256(rid.encode()).hexdigest()[:24]
        paths.update((folder / 'complete.json', folder / 'events.jsonl.gz'))
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError('A prerequisite or frozen input is missing')
    inputs = {str(path): sha_file(path) for path in paths}
    record = {'model_path': str(MODEL), 'inputs': inputs}
    manifest, _, _, ids = validate_sources(record)
    validate_segmented_prior(record)
    validate_prediction_reference(record, ids[0], manifest)
    validate_all_prediction_references(record, manifest, ids)
    validate_cap_probe_prior(record)
    validate_distance_prior(record)
    config = {'schema': 'local-single-pipeline-v1', 'output_dir': str(ROOT),
        'execution_dir': str(EXECUTION), 'worker_module': 'moe_am.deepseek_layer_distance_timing_v3',
        'stages': [{'name': SMOKE_STAGE, 'gpu': True}, {'name': STAGE, 'gpu': True}],
        'sources': list(NAMES), 'inputs': inputs,
        'worker_options': {'policies': POLICIES, 'rounds': 3}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG) != config:
        raise ValueError('Existing three-arm timing config differs')
    atomic_json(CONFIG, config)
    return config


if __name__ == '__main__':
    build()
    print('Prepared', CONFIG, flush=True)
