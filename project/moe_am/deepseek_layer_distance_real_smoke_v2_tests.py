"""Fixed-image CPU-only contracts for guarded layer-distance real smoke v2."""
from pathlib import Path
import fcntl
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_layer_distance_real_smoke_tests import NAMES as OLD,CONTRACTS as OLD_CONTRACTS,PROJECT
from .deepseek_layer_distance_real_smoke_v2 import ROOT

EXECUTION=Path('/opt/moe/data/execution/deepseek_layer_distance_real_smoke_v2')
NAMES=tuple(sorted(set(OLD)|{
    'moe_am/deepseek_layer_distance_real_smoke_v2.py',
    'moe_am/deepseek_layer_distance_real_smoke_v2_controller.py',
    'moe_am/deepseek_layer_distance_real_smoke_v2_config.py',
    'moe_am/deepseek_layer_distance_real_smoke_v2_tests.py',
    'tests/test_deepseek_layer_distance_real_smoke_v2.py'}))
CONTRACTS=OLD_CONTRACTS+('tests.test_deepseek_layer_distance_real_smoke_v2',)
# 101 inherited contracts plus 6 dedicated v2 lifecycle contracts.
TEST_COUNT=107


def main():
    if type(TEST_COUNT) is not int or TEST_COUNT < 1:
        raise RuntimeError('V2 smoke contract count is not frozen')
    dest=EXECUTION/'tests';dest.mkdir(parents=True,exist_ok=True)
    with (dest/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (dest/'complete.json').exists():raise FileExistsError('Preserve prior CPU receipt')
        ROOT.mkdir(parents=True,exist_ok=True)
        before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
        with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            attempt=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],
                                    gpu=False,label='layer-distance-real-smoke-v2-cpu-contracts')
            log=attempt/'worker.log';text=log.read_text()
            if TEST_COUNT<1 or f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image smoke contracts failed or skipped')
            if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
                raise RuntimeError('Frozen smoke sources changed during CPU contracts')
            atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
                'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),
                'source_sha256':before,'scope':'CPU causal smoke contracts; no real model or GPU'})

if __name__=='__main__':main()
