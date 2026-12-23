"""Freeze the real-checkpoint smoke only after all prerequisite receipts."""
from pathlib import Path

from .common import atomic_json, read_json, sha_file
from .deepseek_13gb_native_smoke_v5 import (ROOT, STAGE, TINY_ROOT, TINY_STAGE, PROBE_ROOT, PROBE_STAGE,
    REQUESTS, REQUEST_ID, read_source, validate_tiny_prior, validate_cap_probe_prior)
from .deepseek_13gb_native_smoke_v5_tests import EXECUTION, PROJECT, NAMES, TEST_COUNT
from .five_core_prepare import MODEL
from .local_single_pipeline import validate_config

CONFIG = EXECUTION / 'config.json'
RECEIPT = EXECUTION / 'tests/complete.json'


def build():
    tests = read_json(RECEIPT)
    entries = tests.get('source_sha256', {})
    if (tests.get('passed') is not True or tests.get('gpu_requested') is not False
            or tests.get('test_count') != TEST_COUNT
            or set(entries) != {str(PROJECT/name) for name in NAMES}):
        raise ValueError('Missing matching fixed-image CPU contract receipt')
    for name, expected in entries.items():
        if sha_file(name) != expected:
            raise ValueError('Source changed since CPU contract: ' + name)
    if sha_file(Path(tests['attempt'])/'worker.log') != tests.get('worker_log_sha256'):
        raise ValueError('Fixed-image CPU contract log changed')
    _, _, metadata, trace = read_source(REQUEST_ID, max_prompt_tokens=128, decode_steps=3)
    files = (RECEIPT, REQUESTS, metadata, trace, MODEL/'.moe_am_verified.json',
             TINY_ROOT/'run_config.json', TINY_ROOT/'receipts'/(TINY_STAGE+'.json'),
             TINY_ROOT/TINY_STAGE/'summary.json', PROBE_ROOT/'run_config.json',
             PROBE_ROOT/'receipts'/(PROBE_STAGE+'.json'), PROBE_ROOT/PROBE_STAGE/'summary.json')
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError('Required receipt or frozen input missing or symlinked')
    inputs = {str(path): sha_file(path) for path in files}
    validate_tiny_prior({'inputs': inputs, 'sources': {name: sha_file(PROJECT/name) for name in NAMES}})
    validate_cap_probe_prior({'inputs':inputs})
    config = {'schema': 'local-single-pipeline-v1', 'output_dir': str(ROOT),
        'execution_dir': str(EXECUTION), 'worker_module': 'moe_am.deepseek_13gb_native_smoke_v5',
        'stages': [{'name': STAGE, 'gpu': True}], 'sources': list(NAMES), 'inputs': inputs,
        'worker_options': {'request_id': REQUEST_ID, 'max_prompt_tokens': 128,
                           'decode_steps': 3, 'expert_slots': 320, 'pinned_staging_slots': 2}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG) != config:
        raise ValueError('Existing native smoke config differs')
    atomic_json(CONFIG, config)
    return config


if __name__ == '__main__':
    build()
    print('Prepared', CONFIG, flush=True)
