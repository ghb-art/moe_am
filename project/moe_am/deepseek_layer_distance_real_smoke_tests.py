"""Fixed-image CPU-only contracts for guarded layer-distance real smoke."""
from pathlib import Path
import fcntl
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_13gb_demand_overlap_smoke_tests import NAMES as OLD,PROJECT
from .deepseek_layer_distance_adapter_v2_tests import NAMES as V2,CONTRACTS as V2_CONTRACTS
from .deepseek_layer_distance_real_smoke import ROOT

EXECUTION=Path('/opt/moe/data/execution/deepseek_layer_distance_real_smoke_v1')
NAMES=tuple(sorted(set(OLD)|set(V2)|{
    'moe_am/deepseek_layer_distance_real_smoke.py',
    'moe_am/deepseek_layer_distance_real_smoke_controller.py',
    'moe_am/deepseek_layer_distance_real_smoke_config.py',
    'moe_am/deepseek_layer_distance_real_smoke_tests.py',
    'tests/test_deepseek_layer_distance_real_smoke.py'}))
CONTRACTS=V2_CONTRACTS+('tests.test_deepseek_13gb_demand_overlap_smoke',
                         'tests.test_deepseek_layer_distance_real_smoke')
TEST_COUNT=101


def main():
    dest=EXECUTION/'tests';dest.mkdir(parents=True,exist_ok=True)
    with (dest/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (dest/'complete.json').exists():raise FileExistsError('Preserve prior CPU receipt')
        ROOT.mkdir(parents=True,exist_ok=True)
        before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
        with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            attempt=retry_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],
                                    gpu=False,label='layer-distance-real-smoke-cpu-contracts')
            log=attempt/'worker.log';text=log.read_text()
            if TEST_COUNT<1 or f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image smoke contracts failed or skipped')
            if before!={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
                raise RuntimeError('Frozen smoke sources changed during CPU contracts')
            atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
                'attempt':str(attempt),'test_count':TEST_COUNT,'worker_log_sha256':sha_file(log),
                'source_sha256':before,'scope':'CPU causal smoke contracts; no real model or GPU'})

if __name__=='__main__':main()
