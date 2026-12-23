"""Run independent CPU-only probe contracts under the shared experiment guard."""
from pathlib import Path

from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor

ROOT = Path('/opt/moe/data/results/deepseek_13gb_transfer_probe_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_13gb_transfer_probe_v1')
PROJECT = Path('/opt/moe/project')
NAMES = ('moe_am/cache_transfer_probe.py', 'moe_am/cache_transfer_probe_tests.py',
         'moe_am/cache_transfer_probe_config.py', 'tests/test_cache_transfer_probe.py')
TEST_COUNT = 6


def main():
    dest = EXECUTION / 'tests'
    ROOT.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    before = {str(PROJECT / name): sha_file(PROJECT / name) for name in NAMES}
    with BudgetMonitor(directory=dest / 'guard', execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        attempt = retry_container(monitor, ['python', '-m', 'unittest',
            'tests.test_cache_transfer_probe', '-v'], gpu=False, label='cache-transfer-contracts')
        log = attempt / 'worker.log'
        content = log.read_text()
        if 'skipped=' in content or f'Ran {TEST_COUNT} tests' not in content or '\nOK\n' not in content:
            raise RuntimeError('Fixed-image transfer contracts skipped or incomplete')
        after = {str(PROJECT / name): sha_file(PROJECT / name) for name in NAMES}
        if before != after:
            raise RuntimeError('Transfer probe code changed during contract tests')
        atomic_json(dest / 'complete.json', {'passed': True, 'completed_at': now(),
            'gpu_requested': False, 'attempt': str(attempt), 'test_count': TEST_COUNT,
            'worker_log_sha256': sha_file(log), 'source_sha256': before})


if __name__ == '__main__':
    main()
