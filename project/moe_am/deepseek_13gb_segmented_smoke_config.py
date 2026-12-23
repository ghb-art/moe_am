"""Freeze segmented smoke only after all CPU and real-GPU prerequisites."""
from pathlib import Path
from .common import atomic_json, read_json, sha_file
from .five_core_prepare import MODEL
from .local_single_pipeline import validate_config, verify
from .deepseek_13gb_native_smoke_v5 import validate_cap_probe_prior
from .deepseek_13gb_segmented_smoke import (ROOT, STAGE, LOCAL_ROOT, LOCAL_STAGE,
    ADAPTER_RECEIPT, validate_inputs, validate_prerequisites)
from .deepseek_13gb_segmented_smoke_tests import EXECUTION, NAMES, PROJECT, TEST_COUNT

CONFIG = EXECUTION/'config.json'
RECEIPT = EXECUTION/'tests/complete.json'


def build():
    test = read_json(RECEIPT); entries = test.get('source_sha256', {})
    if (test.get('passed') is not True or test.get('gpu_requested') is not False
            or test.get('test_count') != TEST_COUNT
            or set(entries) != {str(PROJECT/name) for name in NAMES}):
        raise ValueError('Fixed-image segmented CPU receipt is missing or differs')
    for name, expected in entries.items():
        if sha_file(name) != expected:
            raise ValueError('Segmented source changed since CPU test: '+name)
    if sha_file(Path(test['attempt'])/'worker.log') != test.get('worker_log_sha256'):
        raise ValueError('Segmented CPU test log changed')
    prior_path = LOCAL_ROOT/'run_config.json'
    prior = read_json(prior_path); verify(prior, LOCAL_ROOT)
    paths = {Path(name) for name in prior['inputs']}
    paths.update((RECEIPT, prior_path, LOCAL_ROOT/'receipts'/(LOCAL_STAGE+'.json'),
                  LOCAL_ROOT/LOCAL_STAGE/'summary.json', ADAPTER_RECEIPT))
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError('A segmented prerequisite or frozen source is missing')
    inputs = {str(path):sha_file(path) for path in paths}
    checked = {'model_path':str(MODEL), 'inputs':inputs}
    validate_inputs(checked); validate_prerequisites(checked); validate_cap_probe_prior(checked)
    config = {'schema':'local-single-pipeline-v1', 'output_dir':str(ROOT),
        'execution_dir':str(EXECUTION), 'worker_module':'moe_am.deepseek_13gb_segmented_smoke',
        'stages':[{'name':STAGE,'gpu':True}], 'sources':list(NAMES), 'inputs':inputs, 'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG) != config:
        raise ValueError('Existing segmented smoke config differs')
    atomic_json(CONFIG, config)
    return config


if __name__ == '__main__':
    build()
    print('Prepared', CONFIG, flush=True)
