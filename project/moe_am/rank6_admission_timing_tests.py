"""Fixed-image CPU contracts for real rank6 timing; inert on import."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_13gb_demand_overlap_timing_tests import NAMES as BASE,PROJECT
from .rank6_admission_timing import ROOT
from .rank6_admission_launcher import FILES as REPLAY_FILES

EXECUTION=Path('/opt/moe/data/execution/rank6_admission_timing_v1')
NAMES=tuple(sorted(set(BASE)|set(REPLAY_FILES)|{'moe_am/rank6_admission_observer.py','moe_am/rank6_admission_timing.py',
    'moe_am/rank6_admission_timing_tests.py','moe_am/rank6_admission_timing_config.py',
    'moe_am/rank6_admission_timing_controller.py','tests/test_rank6_admission_observer.py',
    'tests/test_rank6_admission_timing.py'}))
TEST_COUNT=160


def main():
    dest=EXECUTION/'tests'
    if (dest/'complete.json').exists():raise FileExistsError('Rank6 timing CPU receipt already exists')
    dest.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
    with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=run_container(monitor,['python','-m','unittest',
            'tests.test_expert_cache_runtime','tests.test_deepseek_expert_cache_adapter',
            'tests.test_deepseek_native_expert_cache','tests.test_deepseek_13gb_assembly_v2',
            'tests.test_deepseek_13gb_native_smoke_v5','tests.test_deepseek_13gb_local_prefetch',
            'tests.test_deepseek_13gb_local_prefetch_smoke_v2','tests.test_cuda_driver_uuid',
            'tests.test_expert_cache_segmented192','tests.test_deepseek_segmented_cache_adapter',
            'tests.test_deepseek_13gb_segmented_smoke','tests.test_deepseek_13gb_grouped_prefetch',
            'tests.test_deepseek_13gb_lru_timing_v4','tests.test_deepseek_demand_overlap',
            'tests.test_deepseek_13gb_demand_overlap_smoke','tests.test_deepseek_13gb_demand_overlap_timing',
            'tests.test_rank6_admission_observer','tests.test_rank6_admission_timing','-v'],
            gpu=False,label='rank6-paired-timing-cpu-contracts')
        log=attempt/'worker.log';contents=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in contents or '\nOK\n' not in contents or 'skipped=' in contents:
            raise RuntimeError('Pinned rank6 timing CPU contracts failed or skipped')
        if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Rank6 timing source changed during CPU contracts')
        atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),'source_sha256':before})


if __name__=='__main__':main()
