"""Guarded fixed-image CPU contracts for the bounded-wait real worker."""
from pathlib import Path
import fcntl
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .selected_layer_real_timing_tests_v1 import NAMES as BASE,CONTRACTS as BASE_CONTRACTS,PROJECT
from .cache_truncated_layer_eviction_guard_v1 import SOURCES as CANDIDATE_SOURCES
from .bounded_wait_prior_guard_v1 import SOURCES as PRIOR_SOURCES
from .bounded_wait_real_timing_controller_v1 import ROOT,EXECUTION

NAMES=tuple(sorted(set(BASE)|set(CANDIDATE_SOURCES)|set(PRIOR_SOURCES)|{
    'moe_am/expert_cache_bounded_wait_v1.py','moe_am/bounded_wait_real_timing_v1.py',
    'moe_am/bounded_wait_real_timing_config_v1.py','moe_am/bounded_wait_real_timing_controller_v1.py',
    'moe_am/bounded_wait_real_timing_tests_v1.py','tests/test_expert_cache_bounded_wait_v1.py',
    'tests/test_bounded_wait_real_timing_v1.py','tests/test_bounded_wait_real_timing_config_v1.py',
    'BOUNDED_WAIT_REAL_TIMING_V1.md'}))
CONTRACTS=BASE_CONTRACTS+('tests.test_expert_cache_bounded_wait_v1','tests.test_bounded_wait_prior_v1',
    'tests.test_bounded_wait_prior_guard_v1','tests.test_bounded_wait_real_timing_v1',
    'tests.test_bounded_wait_real_timing_config_v1')
TEST_COUNT=175
RECEIPT=EXECUTION/'tests/complete.json'


def main():
    if type(TEST_COUNT) is not int or TEST_COUNT<1:raise RuntimeError('CPU contract count not frozen')
    dest=EXECUTION/'tests';dest.mkdir(parents=True,exist_ok=True)
    with (dest/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if RECEIPT.exists():raise FileExistsError('Preserve existing CPU receipt')
        ROOT.mkdir(parents=True,exist_ok=True)
        before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
        with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            attempt=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,
                                    label='bounded-wait-real-cpu-contracts')
            log=attempt/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image CPU contracts failed or skipped')
            if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
                raise RuntimeError('Sources changed during CPU contracts')
            atomic_json(RECEIPT,{'passed':True,'gpu_requested':False,'completed_at':now(),'attempt':str(attempt),
                'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),'source_sha256':before,
                'scope':'CPU contracts only; no actual model or GPU result'})

if __name__=='__main__':main()
