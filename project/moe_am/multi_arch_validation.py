"""CPU-only native validation under the existing business/resource guard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

from .common import atomic_json, now, read_json, sha_file

ROOT = Path('/opt/moe/data/results/multi_arch_cache_v1')
EXECUTION = Path('/opt/moe/data/execution/multi_arch_cache_v1')
MODULES = (
    'tests.test_architecture_contracts', 'tests.test_architecture_registry',
    'tests.test_expert_capacity', 'tests.test_multi_pool_engine', 'tests.test_request_session',
    'tests.test_prefetch_arbiter', 'tests.test_architecture_runtime',
    'tests.test_model_arch_adapters', 'tests.test_model_arch_native_cpu',
    'tests.test_architecture_runtime_native_cpu',
)


def source_hashes():
    project = Path('/opt/moe/project')
    names = ('architecture_contracts', 'architecture_registry', 'expert_capacity',
             'multi_pool_engine', 'request_session', 'prefetch_arbiter', 'architecture_runtime',
             'torch_slot_backend', 'multi_arch_validation')
    paths = [project/'moe_am'/f'{name}.py' for name in names]
    paths += sorted((project/'moe_am/model_adapters').glob('*.py'))
    paths += [project/Path(*name.split('.')).with_suffix('.py') for name in MODULES]
    return {str(path.relative_to(project)): sha_file(path) for path in paths}


def run():
    from . import dali_accuracy
    from .c4_guarded_docker_v1 import run_cpu_container
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_prefetch_13g_v2 import verify
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    assert_host_io_cap()
    original_identity = verify()['identity']
    before = source_hashes()
    old = dali_accuracy.ROOT, dali_accuracy.EXECUTION, dali_accuracy.LIMIT
    dali_accuracy.ROOT, dali_accuracy.EXECUTION, dali_accuracy.LIMIT = ROOT, EXECUTION, 32 << 20
    started = time.monotonic()
    try:
        with dali_accuracy.guard_namespace() as guard, \
                guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
            configure(monitor, ROOT, MODEL)
            guard.run_budget(output=ROOT, execution=EXECUTION, additional=8 << 20)
            attempt = run_cpu_container(monitor,
                ['env', 'CUDA_VISIBLE_DEVICES=', 'NVIDIA_VISIBLE_DEVICES=void',
                 'python3', '-m', 'unittest', '-v', *MODULES], label='multi-arch-native-cpu')
            log = (attempt/'worker.log').read_text()
            release = read_json(attempt/'release.json')
            if not release.get('released'):
                raise RuntimeError('CPU validation container release is unknown')
            if (before != source_hashes() or original_identity != verify()['identity']
                    or not log.rstrip().endswith('OK') or re.search(r'\bskipped\b', log, re.I)):
                raise ValueError('Native CPU tests skipped, incomplete, or source changed')
            counts = re.findall(r'Ran (\d+) tests? in ', log)
            if len(counts) != 1:
                raise ValueError('CPU test summary is missing or ambiguous')
            receipt = {'passed': True, 'tests': int(counts[0]), 'skipped': 0,
                'scope': 'tiny real native BF16 CPU models plus contracts; no checkpoint/GPU validation',
                'gpu': False, 'checkpoint_loaded': False, 'sources': before,
                'prior_v2_identity': original_identity, 'attempt': str(attempt),
                'log_sha256': sha_file(attempt/'worker.log'),
                'release_sha256': sha_file(attempt/'release.json'),
                'elapsed_wall_s': time.monotonic() - started, 'completed_at': now()}
            latest = ROOT/'validation/native_cpu.json'
            if latest.exists():
                old_receipt = read_json(latest)
                archive = ROOT/'validation/history'/(sha_file(latest) + '.json')
                if not archive.exists():
                    atomic_json(archive, old_receipt)
            atomic_json(latest, receipt)
            print(json.dumps(receipt, ensure_ascii=False))
            return receipt
    finally:
        dali_accuracy.ROOT, dali_accuracy.EXECUTION, dali_accuracy.LIMIT = old


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('run', 'status'))
    args = parser.parse_args()
    if args.command == 'run':
        run()
    else:
        path = ROOT/'validation/native_cpu.json'
        print(json.dumps(read_json(path) if path.exists() else {'phase': 'not_completed'}, ensure_ascii=False))


if __name__ == '__main__': main()
