"""Prepare guarded fixed-image, CPU-only contracts for the v4 analyzer.

This module does not start anything on import.  ``main`` may be invoked by the
experiment owner; the existing guard serializes it with GPU experiment jobs.
It reads the committed smoke but never modifies timing-v4 inputs/results.
"""
from pathlib import Path

from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_13gb_lru_timing_v4 import ROOT,SMOKE_STAGE
from .deepseek_13gb_lru_timing_v4_tests import NAMES as BASE,PROJECT

EXECUTION=Path('/opt/moe/data/execution/deepseek_13gb_lru_analysis_v4_contracts')
NAMES=tuple(sorted(set(BASE)|{'moe_am/deepseek_13gb_lru_timing_analysis_v4.py',
    'moe_am/deepseek_13gb_lru_timing_analysis_v4_tests.py',
    'tests/test_deepseek_13gb_lru_timing_analysis_v4.py',
    'tests/test_deepseek_13gb_lru_analysis_v4_live_contract.py'}))
INPUTS=(ROOT/'run_config.json',ROOT/'receipts'/(SMOKE_STAGE+'.json'),ROOT/SMOKE_STAGE/'summary.json')
TEST_COUNT=7


def main():
    dest=EXECUTION/'tests'
    if (dest/'complete.json').exists():raise FileExistsError('Analyzer CPU contract receipt already exists')
    dest.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
    inputs={str(path):sha_file(path) for path in INPUTS}
    with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest',
            'tests.test_deepseek_13gb_lru_timing_analysis_v4',
            'tests.test_deepseek_13gb_lru_analysis_v4_live_contract','-v'],
            gpu=False,label='lru-analysis-v4-cpu-contracts')
        log=attempt/'worker.log';contents=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in contents or '\nOK\n' not in contents or 'skipped=' in contents:
            raise RuntimeError('Fixed-image analyzer contracts failed or skipped')
        if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Analyzer source changed during CPU contracts')
        if inputs!={str(path):sha_file(path) for path in INPUTS}:
            raise RuntimeError('Analyzer frozen timing/smoke identity changed')
        atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),
            'source_sha256':before,'input_sha256':inputs})


if __name__=='__main__':main()
