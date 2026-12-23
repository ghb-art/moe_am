"""Run the independent segmented adapter contracts without GPU devices."""
from pathlib import Path

from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BASE_SOURCES, BudgetMonitor

PROJECT = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_segmented_adapter_contracts_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_segmented_adapter_contracts_v1')
NAMES = tuple(sorted(set(BASE_SOURCES) | {
    'moe_am/deepseek_segmented_adapter_tests.py',
    'moe_am/deepseek_segmented_cache_adapter.py',
    'moe_am/deepseek_expert_cache_adapter.py',
    'moe_am/expert_cache_runtime.py', 'moe_am/expert_cache_segmented192.py',
    'moe_am/cache_replacement_exploration_v1.py', 'moe_am/cache_trace_analysis.py',
    'moe_am/cache_policy_simulator.py', 'moe_am/cache_first_ranked_simulator_v3.py',
    'moe_am/cache_first_filter_simulator_v2.py',
    'tests/test_expert_cache_runtime.py', 'tests/test_deepseek_expert_cache_adapter.py',
    'tests/test_deepseek_native_expert_cache.py', 'tests/test_expert_cache_segmented192.py',
    'tests/test_deepseek_segmented_cache_adapter.py',
}))
TEST_COUNT = 43


def main():
    dest = EXECUTION/'tests'
    if (dest/'complete.json').exists():
        raise FileExistsError('Existing CPU contract receipt must not be replaced')
    ROOT.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    before = {str(PROJECT/name): sha_file(PROJECT/name) for name in NAMES}
    with BudgetMonitor(directory=dest/'guard', execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        attempt = retry_container(monitor, ['python', '-m', 'unittest',
            'tests.test_expert_cache_runtime', 'tests.test_deepseek_expert_cache_adapter',
            'tests.test_deepseek_native_expert_cache', 'tests.test_expert_cache_segmented192',
            'tests.test_deepseek_segmented_cache_adapter', '-v'], gpu=False,
            label='segmented-adapter-cpu-contracts')
        log = attempt/'worker.log'
        value = log.read_text()
        if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Fixed-image CPU contracts failed or skipped')
        if before != {str(PROJECT/name): sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Segmented adapter sources changed during CPU contracts')
        atomic_json(dest/'complete.json', {'passed': True, 'gpu_requested': False,
            'completed_at': now(), 'attempt': str(attempt), 'test_count': TEST_COUNT,
            'worker_log_sha256': sha_file(log), 'source_sha256': before})


if __name__ == '__main__':
    main()
