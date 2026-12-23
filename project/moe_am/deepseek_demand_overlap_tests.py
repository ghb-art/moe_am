"""Fixed-image CPU-only contracts for current-Gate demand lookahead."""
from pathlib import Path
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_segmented_adapter_tests import NAMES as BASE, PROJECT

ROOT = Path('/opt/moe/data/results/deepseek_demand_overlap_contracts_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_demand_overlap_contracts_v1')
NAMES = tuple(sorted(set(BASE) | {'moe_am/deepseek_demand_overlap.py',
    'moe_am/deepseek_demand_overlap_tests.py', 'tests/test_deepseek_demand_overlap.py'}))
TEST_COUNT = 61


def main():
    dest = EXECUTION/'tests'
    if (dest/'complete.json').exists():
        raise FileExistsError('Demand overlap CPU contract receipt already exists')
    ROOT.mkdir(parents=True, exist_ok=True); dest.mkdir(parents=True, exist_ok=True)
    before = {str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
    with BudgetMonitor(directory=dest/'guard', execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        attempt = run_container(monitor, ['python', '-m', 'unittest',
            'tests.test_expert_cache_runtime', 'tests.test_deepseek_expert_cache_adapter',
            'tests.test_deepseek_native_expert_cache', 'tests.test_expert_cache_segmented192',
            'tests.test_deepseek_segmented_cache_adapter', 'tests.test_deepseek_demand_overlap',
            '-v'], gpu=False, label='demand-overlap-cpu-contracts')
        log = attempt/'worker.log'; value = log.read_text()
        if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Fixed-image demand overlap contracts failed or skipped')
        if before != {str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Demand overlap sources changed during CPU contracts')
        atomic_json(dest/'complete.json', {'passed':True, 'gpu_requested':False,
            'completed_at':now(), 'attempt':str(attempt), 'test_count':TEST_COUNT,
            'worker_log_sha256':sha_file(log), 'source_sha256':before})


if __name__ == '__main__': main()
