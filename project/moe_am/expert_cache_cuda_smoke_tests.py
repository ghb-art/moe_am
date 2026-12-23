"""Run CUDA smoke's CPU-only contracts through the existing business guard."""
from pathlib import Path
from .common import atomic_json, now, sha_file, read_json
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .expert_cache_cuda_smoke import ROOT, CONTRACT, verify_contract

EXECUTION=Path('/opt/moe/data/execution/expert_cache_cuda_smoke_v1')
PROJECT=Path('/opt/moe/project')
NAMES=('moe_am/expert_cache_cuda_smoke.py','moe_am/expert_cache_cuda_smoke_tests.py',
       'moe_am/expert_cache_cuda_smoke_config.py','tests/test_expert_cache_cuda_smoke.py',
       'moe_am/expert_cache_runtime.py','moe_am/deepseek_expert_cache_adapter.py')
TEST_COUNT=7


def main():
    dest=EXECUTION/'tests'
    if (dest/'complete.json').exists(): raise FileExistsError('Prior receipt exists')
    verify_contract(read_json(CONTRACT))
    ROOT.mkdir(parents=True,exist_ok=True); dest.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}
    with BudgetMonitor(directory=dest/'guard',execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','tests.test_expert_cache_cuda_smoke','-v'],
                                gpu=False,label='expert-cache-cuda-smoke-cpu-contracts')
        log=attempt/'worker.log'; value=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('CPU contracts failed or skipped')
        if before != {str(PROJECT/name):sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Source changed during CPU tests')
        atomic_json(dest/'complete.json',dict(passed=True,gpu_requested=False,completed_at=now(),
            attempt=str(attempt),test_count=TEST_COUNT,worker_log_sha256=sha_file(log),
            source_sha256=before,base_contract_sha256=sha_file(CONTRACT)))

if __name__=='__main__': main()
