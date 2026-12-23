"""Prepare fixed-image CPU-only analysis contracts. No execution on import."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_13gb_demand_overlap_timing import ROOT
from .deepseek_13gb_demand_overlap_timing_tests import NAMES as BASE,PROJECT

EXECUTION=Path('/opt/moe/data/execution/deepseek_13gb_demand_overlap_analysis_v1')
NAMES=tuple(sorted(set(BASE)|{'moe_am/deepseek_13gb_demand_overlap_analysis.py',
    'moe_am/deepseek_13gb_demand_overlap_analysis_tests.py',
    'moe_am/deepseek_13gb_demand_overlap_analysis_run.py',
    'moe_am/deepseek_13gb_lru_timing_analysis_v4.py',
    'tests/test_deepseek_13gb_demand_overlap_analysis.py',
    'tests/test_deepseek_13gb_lru_timing_analysis_v4.py'}))
TEST_COUNT=8


def main():
    dest=EXECUTION/'tests'
    if (dest/'complete.json').exists():raise FileExistsError('Analysis CPU receipt already exists')
    dest.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
    with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=run_container(monitor,['python','-m','unittest',
            'tests.test_deepseek_13gb_demand_overlap_analysis',
            'tests.test_deepseek_13gb_lru_timing_analysis_v4','-v'],gpu=False,
            label='paired-overlap-analysis-cpu-contracts')
        log=attempt/'worker.log';value=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Fixed-image analysis contracts failed or skipped')
        if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Analysis source changed during CPU contracts')
        atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),
            'source_sha256':before})


if __name__=='__main__':main()
