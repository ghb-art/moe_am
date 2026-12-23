"""Fixed-image CPU-only contracts for the real-model overlap smoke."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_13gb_lru_timing_v4_tests import NAMES as BASE,PROJECT
from .deepseek_demand_overlap_tests import NAMES as OVERLAP
from .deepseek_13gb_demand_overlap_smoke import ROOT

EXECUTION=Path('/opt/moe/data/execution/deepseek_13gb_demand_overlap_smoke_v1')
NAMES=tuple(sorted(set(BASE)|set(OVERLAP)|{
    'moe_am/deepseek_13gb_demand_overlap_smoke.py',
    'moe_am/deepseek_13gb_demand_overlap_smoke_tests.py',
    'moe_am/deepseek_13gb_demand_overlap_smoke_config.py',
    'moe_am/deepseek_13gb_demand_overlap_smoke_controller.py',
    'tests/test_deepseek_13gb_demand_overlap_smoke.py'}))
TEST_COUNT=141


def main():
    dest=EXECUTION/'tests'
    if (dest/'complete.json').exists():raise FileExistsError('Overlap smoke CPU receipt already exists')
    ROOT.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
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
            'tests.test_deepseek_13gb_demand_overlap_smoke','-v'],gpu=False,
            label='actual-demand-overlap-smoke-cpu')
        log=attempt/'worker.log';value=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Fixed-image overlap smoke contracts failed or skipped')
        if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Overlap smoke sources changed during CPU contracts')
        atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),
            'source_sha256':before})


if __name__=='__main__':main()
