"""Fixed-image guarded CPU contracts; import does not launch workloads."""
from pathlib import Path
import fcntl
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_layer_distance_timing_v3_tests import NAMES as BASE,CONTRACTS as BASE_CONTRACTS,PROJECT
from .selected_layer_real_timing_controller_v1 import ROOT,EXECUTION

NAMES=tuple(sorted(set(BASE)|{'moe_am/selected_layer_first_observer.py',
    'moe_am/selected_layer_real_timing_v1.py','moe_am/selected_layer_real_timing_controller_v1.py',
    'moe_am/selected_layer_real_timing_config_v1.py','moe_am/selected_layer_real_timing_tests_v1.py',
    'moe_am/pipeline.py','moe_am/history_common.py',
    'tests/test_selected_layer_first_observer.py','tests/test_selected_layer_real_timing_v1.py',
    'tests/test_selected_layer_real_timing_config_v1.py','SELECTED_LAYER_REAL_TIMING_V1.md'}))
CONTRACTS=BASE_CONTRACTS+('tests.test_selected_layer_first_observer',
                         'tests.test_selected_layer_real_timing_v1',
                         'tests.test_selected_layer_real_timing_config_v1')
TEST_COUNT=147
RECEIPT=EXECUTION/'tests/complete.json'


def main():
    dest=EXECUTION/'tests';dest.mkdir(parents=True,exist_ok=True)
    with (dest/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if RECEIPT.exists():raise FileExistsError('Preserve existing CPU receipt')
        ROOT.mkdir(parents=True,exist_ok=True)
        before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
        with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            attempt=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],
                                    gpu=False,label='selected-layer-real-cpu-contracts')
            log=attempt/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image CPU contracts failed or skipped')
            if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
                raise RuntimeError('Sources changed during CPU contracts')
            atomic_json(RECEIPT,{'passed':True,'gpu_requested':False,'completed_at':now(),
                'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),
                'source_sha256':before,'scope':'CPU contracts only; no model or GPU result'})

if __name__=='__main__':main()
