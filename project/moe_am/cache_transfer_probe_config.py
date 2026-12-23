"""Freeze a transfer probe config only after its CPU-only guarded contracts."""
from pathlib import Path

from .common import atomic_json, read_json, sha_file
from .cache_transfer_probe import ROOT, STAGE
from .cache_transfer_probe_tests import EXECUTION, NAMES, PROJECT, TEST_COUNT
from .local_single_pipeline import validate_config

CONFIG = EXECUTION / 'config.json'
RECEIPT = EXECUTION / 'tests/complete.json'


def build():
    receipt = read_json(RECEIPT)
    entries = receipt.get('source_sha256', {})
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('test_count') != TEST_COUNT
            or not {str(PROJECT / name) for name in NAMES}.issubset(entries)):
        raise ValueError('Guarded fixed-image CPU test receipt missing')
    for path, expected in entries.items():
        if sha_file(path) != expected:
            raise ValueError('CPU-tested source changed: ' + path)
    if sha_file(Path(receipt['attempt']) / 'worker.log') != receipt.get('worker_log_sha256'):
        raise ValueError('CPU test log changed')
    config = {'schema': 'local-single-pipeline-v1', 'output_dir': str(ROOT),
              'execution_dir': str(EXECUTION), 'worker_module': 'moe_am.cache_transfer_probe',
              'stages': [{'name': STAGE, 'gpu': True}], 'sources': list(NAMES),
              'inputs': {str(RECEIPT): sha_file(RECEIPT)}, 'worker_options': {}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG) != config:
        raise ValueError('Existing experiment config differs; preserve previous identity')
    atomic_json(CONFIG, config)
    return config


if __name__ == '__main__':
    build()
    print('Prepared', CONFIG, flush=True)
