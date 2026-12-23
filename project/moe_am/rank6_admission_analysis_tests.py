"""Prepare fixed-image CPU analysis contracts; no launch on import."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .rank6_admission_analysis import ROOT

EXECUTION=Path('/opt/moe/data/execution/rank6_admission_analysis_v1')
TEST_COUNT=13


def sources():
    # Delayed import keeps this runner inert while the independent worker is
    # still being prepared. Its frozen source list will be hash-bound.
    from .rank6_admission_timing_tests import NAMES as BASE,PROJECT
    names=tuple(sorted(set(BASE)|{'moe_am/rank6_admission_analysis.py',
        'moe_am/rank6_admission_analysis_tests.py','moe_am/rank6_admission_analysis_run.py',
        'moe_am/deepseek_13gb_lru_timing_analysis_v4.py',
        'tests/test_rank6_admission_analysis.py','tests/test_rank6_admission_analysis_run.py',
        'tests/test_deepseek_13gb_lru_timing_analysis_v4.py'}))
    return PROJECT,names


def main():
    dest=EXECUTION/'tests'
    if (dest/'complete.json').exists():raise FileExistsError('Rank6 analysis CPU receipt exists')
    dest.mkdir(parents=True,exist_ok=True)
    project,names=sources();before={str(project/name):sha_file(project/name) for name in names}
    with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=run_container(monitor,['python','-m','unittest',
            'tests.test_rank6_admission_analysis','tests.test_rank6_admission_analysis_run',
            'tests.test_deepseek_13gb_lru_timing_analysis_v4','-v'],
            gpu=False,label='rank6-admission-analysis-cpu-contracts')
        log=attempt/'worker.log';contents=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in contents or '\nOK\n' not in contents or 'skipped=' in contents:
            raise RuntimeError('Pinned rank6 analysis contracts failed or skipped')
        if before!={str(project/name):sha_file(project/name) for name in names}:
            raise RuntimeError('Rank6 analysis source changed during CPU contracts')
        atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),'source_sha256':before})


if __name__=='__main__':main()
