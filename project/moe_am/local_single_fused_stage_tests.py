"""Run fused-stage CPU contracts under the pinned image and platform guard."""
from pathlib import Path

from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root = Path('/opt/moe/data/results/local_single_fused_stage_probe_v1')
    execution = Path('/opt/moe/data/execution/local_single_fused_stage_probe_v1/tests')
    root.mkdir(parents=True, exist_ok=True)
    execution.mkdir(parents=True, exist_ok=True)
    base = Path('/opt/moe/project')
    names = ('moe_am/local_single_fused_stage.py',
             'moe_am/local_single_fused_stage_probe.py',
             'moe_am/local_single_incremental.py',
             'tests/test_local_single_fused_stage.py',
             'moe_am/local_single_fused_stage_tests.py')
    paths = [base / name for name in names]
    before = {str(path): sha_file(path) for path in paths}
    with Monitor(directory=execution / 'guard') as monitor:
        configure(monitor, root, MODEL)
        attempt = retry_container(monitor, ['python', '-m', 'unittest', 'discover',
            '-s', '/opt/moe/project/tests', '-p', 'test_local_single_fused_stage.py', '-v'],
            gpu=False, label='local-single-fused-stage-tests')
        log = attempt / 'worker.log'
        if 'skipped=' in log.read_text():
            raise RuntimeError('Pinned fused-stage contracts unexpectedly skipped')
        if before != {str(path): sha_file(path) for path in paths}:
            raise RuntimeError('Fused-stage source changed during tests')
        atomic_json(execution / 'complete.json', {'passed': True, 'completed_at': now(),
            'gpu_requested': False, 'attempt': str(attempt),
            'worker_log_sha256': sha_file(log), 'source_sha256': before})


if __name__ == '__main__':
    main()
