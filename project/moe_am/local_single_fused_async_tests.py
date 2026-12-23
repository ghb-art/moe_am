"""Guarded fixed-image contracts for the fused, reusable-stream worker."""
from pathlib import Path
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root = Path('/opt/moe/data/results/local_single_fused_async_v1')
    execution = Path('/opt/moe/data/execution/local_single_fused_async_v1/tests')
    root.mkdir(parents=True, exist_ok=True)
    execution.mkdir(parents=True, exist_ok=True)
    base = Path('/opt/moe/project')
    names = ('moe_am/local_single_fused_async.py', 'moe_am/local_single_async_v2.py',
             'moe_am/local_single_fused_adapter.py', 'moe_am/local_single_fused.py',
             'tests/test_local_single_fused_async.py')
    paths = [base/name for name in names]
    before = {str(path): sha_file(path) for path in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor, root, MODEL)
        attempt = retry_container(monitor, ['python', '-m', 'unittest', 'discover',
            '-s', '/opt/moe/project/tests', '-p', 'test_local_single_fused_async.py', '-v'],
            gpu=False, label='local-single-fused-async-tests')
        if 'skipped=' in (attempt/'worker.log').read_text():
            raise RuntimeError('Pinned fused async tests unexpectedly skipped')
        if before != {str(path): sha_file(path) for path in paths}:
            raise RuntimeError('Fused async source changed during testing')
        atomic_json(execution/'complete.json', {'passed': True, 'completed_at': now(),
            'attempt': str(attempt), 'worker_log_sha256': sha_file(attempt/'worker.log'),
            'source_sha256': before})


if __name__ == '__main__':
    main()
