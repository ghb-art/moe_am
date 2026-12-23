"""Guarded fixed-image CPU-only contracts for layer-distance native adapter."""
from pathlib import Path
import fcntl
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_segmented_adapter_tests import NAMES as BASE,PROJECT

ROOT=Path('/opt/moe/data/results/deepseek_layer_distance_adapter_contracts_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_layer_distance_adapter_contracts_v1')
NAMES=tuple(sorted(set(BASE)|{
    'moe_am/deepseek_layer_distance_adapter.py',
    'moe_am/deepseek_layer_distance_adapter_tests.py',
    'moe_am/expert_cache_layer_distance.py','moe_am/adapters.py',
    'moe_am/cache_layer_distance_exploration_v1.py',
    'tests/test_expert_cache_layer_distance.py','tests/test_deepseek_layer_distance_adapter.py'}))
CONTRACTS=('tests.test_expert_cache_runtime','tests.test_deepseek_expert_cache_adapter',
    'tests.test_deepseek_native_expert_cache','tests.test_expert_cache_segmented192',
    'tests.test_deepseek_segmented_cache_adapter','tests.test_expert_cache_layer_distance',
    'tests.test_deepseek_layer_distance_adapter')
TEST_COUNT=65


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
                                    gpu=False,label='layer-distance-native-cpu-contracts')
            log=attempt/'worker.log';text=log.read_text()
            if TEST_COUNT<1 or f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image distance/native CPU contracts failed or skipped')
            if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
                raise RuntimeError('Distance adapter sources changed during CPU contracts')
            atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
                'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),
                'source_sha256':before,'scope':'CPU native expert arithmetic and phase contracts; no GPU or real-model result'})

if __name__=='__main__':main()
