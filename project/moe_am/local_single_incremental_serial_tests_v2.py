"""Guarded fixed-image CPU contracts; never launches a GPU worker."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor

PROJECT=Path('/opt/moe/project');ROOT=Path('/opt/moe/data/results/local_single_incremental_serial_v2')
EXECUTION=Path('/opt/moe/data/execution/local_single_incremental_serial_v2/tests')
NAMES=('moe_am/local_single_incremental_serial_v2.py','moe_am/local_single_incremental_serial_validate_v2.py',
       'moe_am/local_single_incremental_serial_tests_v2.py','moe_am/local_single_incremental_serial_config_v2.py',
       'moe_am/local_single_incremental.py','moe_am/local_single_fused_stage.py',
       'tests/test_local_single_incremental_serial_v2.py','tests/test_local_single_incremental_serial_validate_v2.py',
       'tests/test_local_single_incremental.py','tests/test_local_single_fused_stage.py')

def main():
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/n):sha_file(PROJECT/n) for n in NAMES}
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION.parent) as monitor:
        configure(monitor,ROOT,MODEL)
        argv=['python','-m','unittest','tests.test_local_single_incremental_serial_v2',
              'tests.test_local_single_incremental_serial_validate_v2',
              'tests.test_local_single_incremental','tests.test_local_single_fused_stage','-v']
        attempt=retry_container(monitor,argv,gpu=False,label='local-single-incremental-serial-v2-tests')
        log=attempt/'worker.log';text=log.read_text()
        if 'skipped=' in text or '\nOK\n' not in text:raise RuntimeError('Pinned CPU contracts failed or skipped')
        if before!={str(PROJECT/n):sha_file(PROJECT/n) for n in NAMES}:raise ValueError('Tested source changed')
        atomic_json(EXECUTION/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'worker_log_sha256':sha_file(log),'source_sha256':before,
            'note':'CPU contracts only; no real forward, trajectory equivalence, or GPU timing.'})

if __name__=='__main__':main()
