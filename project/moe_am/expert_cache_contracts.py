"""Run expert cache prototype contracts on the pinned image without GPU."""
from pathlib import Path
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor

OUTPUT=Path('/opt/moe/data/results/expert_cache_contracts_v1')
EXECUTION=Path('/opt/moe/data/execution/expert_cache_contracts_v1')
ROOT=Path('/opt/moe/project')
NAMES=('moe_am/expert_cache_runtime.py','moe_am/deepseek_expert_cache_adapter.py',
       'tests/test_expert_cache_runtime.py','tests/test_deepseek_expert_cache_adapter.py',
       'moe_am/expert_cache_contracts.py')


def main():
    if (EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve previous contracts receipt')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    before={name:sha_file(ROOT/name) for name in NAMES}
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
        configure(monitor,OUTPUT,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest',
            'tests.test_expert_cache_runtime','tests.test_deepseek_expert_cache_adapter','-v'],
            gpu=False,label='expert-cache-cpu-contracts')
        log=attempt/'worker.log';value=log.read_text()
        if 'Ran 25 tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Expected all 25 CPU contracts, no skips')
        if before!={name:sha_file(ROOT/name) for name in NAMES}:
            raise RuntimeError('Expert cache source changed during tests')
        atomic_json(EXECUTION/'complete.json',{'passed':True,'at':now(),'gpu_requested':False,
            'scope':'CPU correctness only; no CUDA, actual model, global memory, or performance claim',
            'source_sha256':before,'test_log_sha256':sha_file(log),'attempt':str(attempt)})


if __name__=='__main__':main()
