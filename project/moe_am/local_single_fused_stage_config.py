"""Prepare the separate guarded probe config after the CPU receipt is real."""
from pathlib import Path
import argparse
import subprocess
import time

from .common import atomic_json, read_json, sha_file
from .local_single_fused_stage_probe import PROBE_SOURCES
from .local_single_pipeline import validate_config

CPU_UNIT = 'moe-local-single-fused-stage-tests-20261031-v1.service'
EXECUTION = Path('/opt/moe/data/execution/local_single_fused_stage_probe_v1')
RECEIPT = EXECUTION / 'tests/complete.json'
PRIOR_CONFIG = Path('/opt/moe/data/execution/local_single_incremental_async_v1/config.json')
CONFIG = EXECUTION / 'config.json'
PROJECT = Path('/opt/moe/project')


def build():
    receipt = read_json(RECEIPT)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Pinned CPU contract receipt missing or failed')
    expected = {str(PROJECT / name) for name in (
        'moe_am/local_single_fused_stage.py', 'moe_am/local_single_fused_stage_probe.py',
        'moe_am/local_single_incremental.py', 'tests/test_local_single_fused_stage.py',
        'moe_am/local_single_fused_stage_tests.py')}
    entries = receipt.get('source_sha256', {})
    if not expected.issubset(entries):
        raise ValueError('CPU test receipt source inventory is incomplete')
    for path, digest in entries.items():
        if sha_file(path) != digest:
            raise ValueError('Source differs from CPU test receipt: ' + path)
    log = Path(receipt['attempt']) / 'worker.log'
    if sha_file(log) != receipt.get('worker_log_sha256'):
        raise ValueError('CPU test log differs from receipt')
    prior = read_json(PRIOR_CONFIG)
    names = set(prior['sources']) | set(PROBE_SOURCES) | {
        'moe_am/local_single_fused_stage_tests.py', 'moe_am/local_single_fused_stage_config.py'}
    config = {'schema': 'local-single-pipeline-v1',
        'output_dir': '/opt/moe/data/results/local_single_fused_stage_probe_v1',
        'execution_dir': str(EXECUTION),
        'worker_module': 'moe_am.local_single_fused_stage_probe',
        'stages': [{'name': 'fused_stage_probe', 'gpu': True}],
        'sources': sorted(names), 'inputs': {str(RECEIPT): sha_file(RECEIPT)},
        'worker_options': {'stage_backend': 'final'}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG) != config:
        raise ValueError('An existing probe configuration differs; preserve it')
    atomic_json(CONFIG, config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-cpu', action='store_true')
    args = parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl', 'is-active', '--quiet', CPU_UNIT], check=False).returncode == 0:
            time.sleep(5)
    build()
    print('Prepared', CONFIG, flush=True)


if __name__ == '__main__':
    main()
