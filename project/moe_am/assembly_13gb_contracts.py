"""Guarded pinned-image CPU contracts; no actual model or CUDA execution."""
from pathlib import Path
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor

OUTPUT=Path('/opt/moe/data/results/deepseek_13gb_assembly_contracts_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_13gb_assembly_contracts_v1')
ROOT=Path('/opt/moe/project')
NAMES=('moe_am/deepseek_13gb_assembly.py','moe_am/deepseek_expert_cache_adapter.py',
       'moe_am/expert_cache_runtime.py','tests/test_deepseek_13gb_assembly.py',
       'tests/test_deepseek_native_expert_cache.py','moe_am/assembly_13gb_contracts.py')


def main():
    if (EXECUTION/'complete.json').exists():raise FileExistsError('Preserve previous receipt')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    before={name:sha_file(ROOT/name) for name in NAMES}
    with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
        configure(monitor,OUTPUT,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest',
            'tests.test_deepseek_13gb_assembly','tests.test_deepseek_native_expert_cache','-v'],
            gpu=False,label='assembly-13gb-cpu-contracts')
        log=attempt/'worker.log';content=log.read_text()
        if 'Ran 16 tests' not in content or '\nOK\n' not in content or 'skipped=' in content:
            raise RuntimeError('Expected 16 fixed-image CPU contracts, none skipped')
        if before!={name:sha_file(ROOT/name) for name in NAMES}:
            raise RuntimeError('Assembly sources changed during contracts')
        atomic_json(EXECUTION/'complete.json',{'passed':True,'at':now(),'gpu_requested':False,
            'scope':'CPU fake-model and tiny real Transformers expert tests only; no full checkpoint, GPU, 13GB total, or performance guarantee',
            'source_sha256':before,'test_log_sha256':sha_file(log),'attempt':str(attempt)})


if __name__=='__main__':main()
