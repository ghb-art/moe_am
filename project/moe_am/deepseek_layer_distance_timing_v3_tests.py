"""Fixed-image CPU-only contracts for real three-policy timing.

Import is inert. The runner is intentionally not launched by this module's
consumers. TEST_COUNT is set only after the new test suite is frozen.
"""
from pathlib import Path
import fcntl

from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_13gb_lru_timing_v4_tests import NAMES as TIMING_BASE
from .deepseek_layer_distance_real_smoke_v2_tests import NAMES as REAL_BASE, CONTRACTS as REAL_CONTRACTS, PROJECT
from .deepseek_layer_distance_timing_v3 import ROOT

EXECUTION = Path('/opt/moe/data/execution/deepseek_layer_distance_timing_v3')
NAMES = tuple(sorted(set(TIMING_BASE) | set(REAL_BASE) | {
    'moe_am/deepseek_layer_distance_timing_v3.py',
    'moe_am/deepseek_layer_distance_timing_v3_controller.py',
    'moe_am/deepseek_layer_distance_timing_v3_config.py',
    'moe_am/deepseek_layer_distance_timing_v3_tests.py',
    'moe_am/safe_local_index.py',
    'moe_am/rank6_admission_timing.py',
    'tests/test_deepseek_layer_distance_timing_v3.py',
    'tests/test_deepseek_layer_distance_timing_v3_config.py',
    'tests/test_safe_local_index.py',
}))
CONTRACTS = REAL_CONTRACTS + ('tests.test_safe_local_index',
                              'tests.test_deepseek_layer_distance_timing_v3',
                              'tests.test_deepseek_layer_distance_timing_v3_config')
# 107 inherited smoke + 5 safe-index + 15 timing + 3 config contracts.
# The count is fixed provisionally; do not launch before source SHA freeze.
TEST_COUNT = 130


def main():
    if type(TEST_COUNT) is not int or TEST_COUNT < 1:
        raise RuntimeError('Three-arm fixed-image test count has not been frozen')
    dest = EXECUTION / 'tests'
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (dest / 'complete.json').exists():
            raise FileExistsError('Preserve existing three-arm CPU receipt')
        ROOT.mkdir(parents=True, exist_ok=True)
        before = {str(PROJECT / name): sha_file(PROJECT / name) for name in NAMES}
        with BudgetMonitor(directory=dest / 'guard', execution=EXECUTION) as monitor:
            configure(monitor, ROOT, MODEL)
            attempt = retry_container(monitor, ['python', '-m', 'unittest', *CONTRACTS, '-v'],
                gpu=False, label='layer-distance-timing-cpu-contracts')
            log = attempt / 'worker.log'
            text = log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image three-arm contracts failed or skipped')
            if before != {str(PROJECT / name): sha_file(PROJECT / name) for name in NAMES}:
                raise RuntimeError('Three-arm sources changed during CPU contracts')
            atomic_json(dest / 'complete.json', {'passed': True, 'gpu_requested': False,
                'completed_at': now(), 'attempt': str(attempt), 'test_count': TEST_COUNT,
                'worker_log_sha256': sha_file(log), 'source_sha256': before,
                'scope': 'CPU timing and causal contracts; no model or GPU result'})


if __name__ == '__main__':
    main()
