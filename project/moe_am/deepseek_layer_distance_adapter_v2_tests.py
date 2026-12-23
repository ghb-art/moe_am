"""Guarded fixed-image CPU-only contracts for all-policy phase adapter v2."""
from pathlib import Path
import fcntl
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_layer_distance_adapter_tests import NAMES as BASE,CONTRACTS as OLD,PROJECT

ROOT=Path('/opt/moe/data/results/deepseek_layer_distance_adapter_v2_contracts')
EXECUTION=Path('/opt/moe/data/execution/deepseek_layer_distance_adapter_v2_contracts')
NAMES=tuple(sorted(set(BASE)|{'moe_am/deepseek_layer_distance_adapter_v2.py',
    'moe_am/deepseek_layer_distance_adapter_v2_tests.py','tests/test_deepseek_layer_distance_adapter_v2.py'}))
CONTRACTS=OLD+('tests.test_deepseek_layer_distance_adapter_v2',)
TEST_COUNT=76


def main():
    dest=EXECUTION/'tests';dest.mkdir(parents=True,exist_ok=True)
    with (dest/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (dest/'complete.json').exists():raise FileExistsError('Preserve existing CPU receipt')
        ROOT.mkdir(parents=True,exist_ok=True)
        before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
        with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            attempt=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],
                                    gpu=False,label='layer-distance-native-v2-cpu-contracts')
            log=attempt/'worker.log';text=log.read_text()
            if TEST_COUNT<1 or f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image v2 contracts failed or skipped')
            if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
                raise RuntimeError('Distance adapter v2 sources changed during CPU contracts')
            atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
                'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),
                'source_sha256':before,'scope':'CPU native expert and all-policy phase contracts; no GPU or real-model result'})

if __name__=='__main__':main()
