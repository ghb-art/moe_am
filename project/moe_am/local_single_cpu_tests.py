"""Run new single-predictor tests in the guarded, pinned CPU image."""
from __future__ import annotations

from pathlib import Path
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root = Path('/opt/moe/data/results/local_single_fast_v1')
    execution = Path('/opt/moe/data/execution/local_single_fast_v1/cpu_tests')
    root.mkdir(parents=True, exist_ok=True)
    execution.mkdir(parents=True, exist_ok=True)
    source = Path('/opt/moe/project')
    paths = [source/'moe_am/local_single_reference.py',
             source/'moe_am/local_single_device.py',
             source/'moe_am/local_single_adapter.py',
             source/'moe_am/local_single_async.py',
             source/'moe_am/local_single_async_benchmark.py',
             source/'moe_am/local_single_benchmark.py',
             source/'moe_am/local_single_gpu_probe.py',
             source/'moe_am/local_single_fused.py',
             source/'moe_am/local_single_fused_adapter.py',
             source/'moe_am/local_single_fused_probe.py',
             source/'moe_am/local_single_bare_pure.py',
             source/'moe_am/local_single_pipeline.py',
             source/'tests/test_local_single_reference.py',
             source/'tests/test_local_single_device.py',
             source/'tests/test_local_single_adapter.py',
             source/'tests/test_local_single_async.py',
             source/'tests/test_local_single_async_benchmark.py',
             source/'tests/test_local_single_gpu_probe.py',
             source/'tests/test_local_single_fused.py',
             source/'tests/test_local_single_fused_adapter.py',
             source/'tests/test_local_single_bare_pure.py',
             source/'tests/test_local_single_benchmark.py',
             source/'tests/test_local_single_pipeline.py']
    before = {str(p): sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor, root, MODEL)
        attempt = retry_container(monitor, ['python','-m','unittest','discover',
            '-s','/opt/moe/project/tests','-p','test_local_single_*.py','-v'],
            gpu=False, label='local-single-cpu-tests')
        log = (attempt/'worker.log').read_text()
        if 'skipped=' in log:
            raise RuntimeError('Pinned scientific tests unexpectedly skipped')
        if before != {str(p): sha_file(p) for p in paths}:
            raise RuntimeError('Source changed while pinned tests ran')
        atomic_json(execution/'complete.json', {'passed': True, 'completed_at': now(),
            'attempt': str(attempt), 'worker_log_sha256': sha_file(attempt/'worker.log'),
            'source_sha256': before})


if __name__ == '__main__':
    main()
