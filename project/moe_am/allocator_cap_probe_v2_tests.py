"""Run probe and prerequisite contracts in the guarded fixed CPU image."""
from pathlib import Path
import re
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor
from .deepseek_13gb_native_smoke_v3_tests import NAMES as BASE, PROJECT
from .allocator_cap_probe_v2 import ROOT

EXECUTION=Path('/opt/moe/data/execution/deepseek_allocator_cap_probe_v2')
NAMES=tuple(sorted(set(BASE)|{'moe_am/allocator_cap_probe_v2.py','moe_am/allocator_cap_probe_v2_controller.py',
    'moe_am/allocator_cap_probe_v2_tests.py','moe_am/allocator_cap_probe_v2_config.py','tests/test_allocator_cap_probe_v2.py',
    'moe_am/cuda_driver_uuid.py','tests/test_cuda_driver_uuid.py'}))
TEST_COUNT=64


def main():
    dest=EXECUTION/'tests'
    if (dest/'complete.json').exists(): raise FileExistsError('Probe CPU receipt already exists')
    ROOT.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    before={str(PROJECT/n):sha_file(PROJECT/n) for n in NAMES}
    with BudgetMonitor(directory=dest/'guard', execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','tests.test_expert_cache_runtime',
            'tests.test_deepseek_expert_cache_adapter','tests.test_deepseek_native_expert_cache',
            'tests.test_deepseek_13gb_assembly','tests.test_deepseek_13gb_native_smoke_v3',
            'tests.test_allocator_cap_probe_v2','tests.test_cuda_driver_uuid','-v'],gpu=False,label='allocator-cap-probe-cpu')
        log=attempt/'worker.log';value=log.read_text()
        if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Fixed-image probe contracts failed or skipped')
        commits=re.findall(r'TORCH_GIT_SHA=([0-9a-f]{40})',value)
        if len(commits)!=1:
            raise RuntimeError('Fixed-image Torch git commit is missing or ambiguous')
        if before!={str(PROJECT/n):sha_file(PROJECT/n) for n in NAMES}:
            raise RuntimeError('Probe sources changed during CPU contracts')
        atomic_json(dest/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'test_count':TEST_COUNT,'torch_git_commit':commits[0],
            'worker_log_sha256':sha_file(log),'source_sha256':before})


if __name__=='__main__':main()
