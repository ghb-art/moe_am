"""Independent fixed-image CPU contracts for tiny bounded CUDA smoke."""
from pathlib import Path
import fcntl
from .allocator_cap_probe_v2_tests import NAMES as BASE,PROJECT
from .cache_truncated_layer_eviction_guard_v1 import SOURCES as CANDIDATE_SOURCES
from .common import atomic_json,now,sha_file
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .bounded_wait_tiny_cuda_controller_v1 import ROOT,EXECUTION

NAMES=tuple(sorted(set(BASE)|set(CANDIDATE_SOURCES)|{'moe_am/expert_cache_segmented192.py','tests/test_expert_cache_segmented192.py',
    'moe_am/expert_cache_bounded_wait_v1.py','tests/test_expert_cache_bounded_wait_v1.py',
    'moe_am/bounded_wait_tiny_cuda_v1.py','moe_am/bounded_wait_tiny_cuda_v1.spec.json',
    'moe_am/bounded_wait_tiny_cuda_controller_v1.py','moe_am/bounded_wait_tiny_cuda_config_v1.py',
    'moe_am/bounded_wait_tiny_cuda_tests_v1.py','tests/test_bounded_wait_tiny_cuda_v1.py',
    'tests/test_bounded_wait_tiny_cuda_config_v1.py'}))
CONTRACTS=('tests.test_expert_cache_runtime','tests.test_expert_cache_segmented192',
    'tests.test_expert_cache_bounded_wait_v1','tests.test_cuda_driver_uuid',
    'tests.test_bounded_wait_tiny_cuda_v1','tests.test_bounded_wait_tiny_cuda_config_v1')
TEST_COUNT=58
RECEIPT=EXECUTION/'tests/complete.json'


def hashes():return {str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}


def main():
    if type(TEST_COUNT) is not int or TEST_COUNT<1:raise RuntimeError('Tiny CPU contract count not frozen')
    dest=EXECUTION/'tests';dest.mkdir(parents=True,exist_ok=True)
    with (dest/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if RECEIPT.exists():raise FileExistsError('Preserve existing tiny CPU receipt')
        ROOT.mkdir(parents=True,exist_ok=True);before=hashes()
        with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,Path('/opt/moe/project/models'))
            attempt=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,
                                  label='tiny-bounded-cuda-cpu-contracts')
            log=attempt/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image tiny CPU contracts failed or skipped')
            if before!=hashes():raise RuntimeError('Tiny sources changed during CPU contracts')
            atomic_json(RECEIPT,{'passed':True,'gpu_requested':False,'completed_at':now(),'test_count':TEST_COUNT,
                'attempt':str(attempt),'worker_log_sha256':sha_file(log),'source_sha256':before,
                'scope':'CPU safety contracts only; no CUDA or model'})

if __name__=='__main__':main()
