"""Bind the guarded graph probe to completed CPU and native-reference receipts."""
from pathlib import Path
import argparse
import subprocess
import time
from .common import atomic_json, read_json, sha_file
from .local_single_graph_probe import FINAL_ROOT, REQUIRED_SOURCES, validate_final_reference
from .local_single_graph_tests import NAMES
from .local_single_pipeline import validate_config

CPU_UNIT = 'moe-local-single-graph-probe-tests-20261031-v7.service'
EXECUTION = Path('/opt/moe/data/execution/local_single_graph_probe_v3')
RECEIPT = EXECUTION / 'tests/complete.json'
PRIOR_CONFIG = Path('/opt/moe/data/execution/local_single_final_probe_v1/config.json')
CONFIG = EXECUTION / 'config.json'
PROJECT = Path('/opt/moe/project')


def build():
    receipt = read_json(RECEIPT)
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('test_count') != 15):
        raise ValueError('Pinned graph CPU contracts have not passed')
    entries = receipt.get('source_sha256', {})
    if not {str(PROJECT / name) for name in NAMES}.issubset(entries):
        raise ValueError('Pinned CPU receipt source inventory is incomplete')
    for path, expected in entries.items():
        if sha_file(path) != expected:
            raise ValueError('Graph source differs from CPU contract: ' + path)
    log = Path(receipt['attempt']) / 'worker.log'
    if sha_file(log) != receipt.get('worker_log_sha256'):
        raise ValueError('CPU test log differs from receipt')
    prior = read_json(PRIOR_CONFIG)
    prior_run = read_json(FINAL_ROOT / 'run_config.json')
    names = set(prior['sources']) | set(prior_run['sources']) | set(REQUIRED_SOURCES) | set(NAMES) | {
        'moe_am/local_single_graph_config.py'}
    reference_paths = (FINAL_ROOT / 'run_config.json', FINAL_ROOT / 'receipts/final_probe.json',
                       FINAL_ROOT / 'fused_probe/fused_probe.json')
    inputs = {str(p): sha_file(p) for p in (RECEIPT, *reference_paths)}
    config = {'schema': 'local-single-pipeline-v1',
        'output_dir': '/opt/moe/data/results/local_single_graph_probe_v3',
        'execution_dir': str(EXECUTION), 'worker_module': 'moe_am.local_single_graph_probe',
        'stages': [{'name': 'single_layer_graph_probe', 'gpu': True}],
        'sources': sorted(names), 'inputs': inputs, 'worker_options': {}}
    validate_config(config)
    frozen = {'inputs': inputs, 'sources': {n: sha_file(PROJECT / n) for n in names}}
    validate_final_reference(frozen)
    if CONFIG.exists() and read_json(CONFIG) != config:
        raise ValueError('Preserve the existing different graph config')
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
