"""Guarded CPU tests and immutable source receipt for the fused candidate."""
from pathlib import Path

from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root = Path('/opt/moe/data/results/local_single_fused_benchmark_v1')
    execution = Path('/opt/moe/data/execution/local_single_fused_benchmark_v1/tests')
    root.mkdir(parents=True, exist_ok=True)
    execution.mkdir(parents=True, exist_ok=True)
    paths = [Path('/opt/moe/project') / name for name in (
        'moe_am/local_single_fused.py', 'moe_am/local_single_fused_adapter.py',
        'moe_am/local_single_fused_probe.py', 'moe_am/local_single_fused_benchmark.py',
        'tests/test_local_single_fused.py', 'tests/test_local_single_fused_adapter.py',
        'tests/test_local_single_fused_benchmark.py')]
    before = {str(path): sha_file(path) for path in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor, root, MODEL)
        attempt = retry_container(monitor, ['python', '-m', 'unittest', 'discover',
            '-s', '/opt/moe/project/tests', '-p', 'test_local_single_fused*.py', '-v'],
            gpu=False, label='local-single-fused-tests')
        text = (attempt/'worker.log').read_text()
        if 'skipped=' in text:
            raise RuntimeError('Pinned fused scientific tests unexpectedly skipped')
        if before != {str(path): sha_file(path) for path in paths}:
            raise RuntimeError('Fused source changed during testing')
        atomic_json(execution/'complete.json', {'passed': True, 'completed_at': now(),
            'attempt': str(attempt), 'worker_log_sha256': sha_file(attempt/'worker.log'),
            'source_sha256': before})


if __name__ == '__main__':
    main()
