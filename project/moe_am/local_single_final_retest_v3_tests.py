"""Run lightweight repeat contracts in the guarded fixed CPU image."""
from pathlib import Path
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .local_single_final_retest_v3 import OLD,OLD_RUN

PROJECT=Path('/opt/moe/project')
ROOT=Path('/opt/moe/data/results/local_single_final_retest_v3')
EXECUTION=Path('/opt/moe/data/execution/local_single_final_retest_v3/tests')
NAMES=('moe_am/local_single_final_retest_v3.py','moe_am/local_single_final_retest_v3_tests.py',
       'moe_am/local_single_final_retest_v3_config.py','tests/test_local_single_final_retest_v3.py')

def main():
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/n):sha_file(PROJECT/n) for n in NAMES}
    inputs=[OLD_RUN]+[OLD/'receipts'/(n+'.json') for n in ('final_smoke','final_accuracy','final_benchmark')]
    before_inputs={str(p):sha_file(p) for p in inputs}
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION.parent) as monitor:
        configure(monitor,ROOT,MODEL)
        argv=['python','-m','unittest','tests.test_local_single_final_retest_v3','-v']
        attempt=retry_container(monitor,argv,gpu=False,label='local-single-final-retest-v3-tests')
        log=attempt/'worker.log';text=log.read_text()
        if 'skipped=' in text or '\nOK\n' not in text:raise RuntimeError('Fixed CPU contracts failed')
        if before!={str(PROJECT/n):sha_file(PROJECT/n) for n in NAMES} or before_inputs!={str(p):sha_file(p) for p in inputs}:
            raise ValueError('Sources or prior receipts changed during tests')
        atomic_json(EXECUTION/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'worker_log_sha256':sha_file(log),'source_sha256':before,
            'prior_inputs':before_inputs,'note':'CPU contracts only; no model/GPU run.'})

if __name__=='__main__':main()
