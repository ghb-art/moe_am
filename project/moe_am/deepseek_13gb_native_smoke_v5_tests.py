"""Guarded fixed-image CPU-only contracts for the native 13 GB smoke."""
from pathlib import Path

from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BASE_SOURCES, BudgetMonitor
from .deepseek_13gb_native_smoke_v5 import ROOT

PROJECT = Path('/opt/moe/project')
EXECUTION = Path('/opt/moe/data/execution/deepseek_13gb_native_smoke_v5')
NAMES = tuple(sorted(set(BASE_SOURCES) | {
    'moe_am/deepseek_13gb_native_smoke_v5.py', 'moe_am/deepseek_13gb_native_smoke_v5_tests.py',
    'moe_am/deepseek_13gb_native_smoke_v5_config.py', 'moe_am/deepseek_13gb_native_smoke_v5_controller.py',
    'tests/test_deepseek_13gb_native_smoke_v5.py',
    'moe_am/deepseek_13gb_assembly.py', 'tests/test_deepseek_13gb_assembly.py',
    'moe_am/deepseek_13gb_assembly_v2.py', 'tests/test_deepseek_13gb_assembly_v2.py',
    'moe_am/allocator_cap_probe_v2.py', 'moe_am/deepseek_13gb_native_smoke_v3.py',
    'moe_am/cuda_driver_uuid.py', 'tests/test_cuda_driver_uuid.py',
    'moe_am/expert_cache_runtime.py', 'tests/test_expert_cache_runtime.py',
    'moe_am/deepseek_expert_cache_adapter.py', 'tests/test_deepseek_expert_cache_adapter.py',
    'tests/test_deepseek_native_expert_cache.py', 'moe_am/cache_transfer_probe.py',
    'moe_am/joint_collector.py', 'moe_am/joint_adapters.py', 'moe_am/joint_spec.py',
    'moe_am/collector.py', 'moe_am/adapters.py', 'moe_am/history_capture_v2.py',
    'moe_am/history_data.py', 'moe_am/five_core_prepare.py', 'moe_am/spec.py',
}))
TEST_COUNT = 63


def main():
    dest = EXECUTION/'tests'
    if (dest/'complete.json').exists():
        raise FileExistsError('Existing native smoke CPU receipt must not be replaced')
    ROOT.mkdir(parents=True, exist_ok=True); dest.mkdir(parents=True, exist_ok=True)
    before = {str(PROJECT/name): sha_file(PROJECT/name) for name in NAMES}
    with BudgetMonitor(directory=dest/'guard', execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        attempt = retry_container(monitor, ['python', '-m', 'unittest',
            'tests.test_expert_cache_runtime', 'tests.test_deepseek_expert_cache_adapter',
            'tests.test_deepseek_native_expert_cache', 'tests.test_deepseek_13gb_assembly_v2',
            'tests.test_deepseek_13gb_native_smoke_v5', 'tests.test_cuda_driver_uuid', '-v'], gpu=False,
            label='native-13gb-smoke-cpu-contracts')
        log = attempt/'worker.log'; value = log.read_text()
        if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
            raise RuntimeError('Fixed-image native smoke CPU contracts failed or skipped')
        if before != {str(PROJECT/name): sha_file(PROJECT/name) for name in NAMES}:
            raise RuntimeError('Native smoke source changed during CPU contracts')
        atomic_json(dest/'complete.json', {'passed': True, 'gpu_requested': False,
            'completed_at': now(), 'attempt': str(attempt), 'test_count': TEST_COUNT,
            'worker_log_sha256': sha_file(log), 'source_sha256': before})


if __name__ == '__main__':
    main()
