"""Fixed-image CPU-only contracts for paired overlap timing; no launch on import."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_13gb_demand_overlap_smoke_tests import NAMES as BASE, PROJECT
from .deepseek_13gb_demand_overlap_timing import ROOT

EXECUTION=Path('/opt/moe/data/execution/deepseek_13gb_demand_overlap_timing_v1')
NAMES=tuple(sorted(set(BASE)|{
    'moe_am/deepseek_13gb_demand_overlap_timing.py',
    'moe_am/deepseek_13gb_demand_overlap_timing_controller.py',
    'moe_am/deepseek_13gb_demand_overlap_timing_config.py',
    'moe_am/deepseek_13gb_demand_overlap_timing_tests.py',
    'tests/test_deepseek_13gb_demand_overlap_timing.py'}))
TEST_COUNT=6


def main():
    dest=EXECUTION/'tests'
    if (dest/'complete.json').exists():raise FileExistsError('Paired timing CPU receipt already exists')
    ROOT.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
    with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=run_container(monitor,['python','-m','unittest',
            'tests.test_deepseek_13gb_demand_overlap_timing','-v'],gpu=False,
            label='paired-demand-overlap-timing-cpu')
        log=attempt/'worker.log';value=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Fixed-image paired timing CPU contracts failed or skipped')
        if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Paired timing sources changed during CPU contracts')
        atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),
            'source_sha256':before})


if __name__=='__main__':main()
