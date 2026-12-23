"""Run CUDA-graph prototype CPU contracts in the pinned guarded image."""
from pathlib import Path
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor

ROOT = Path('/opt/moe/data/results/local_single_graph_probe_v3')
EXECUTION = Path('/opt/moe/data/execution/local_single_graph_probe_v3')
PROJECT = Path('/opt/moe/project')
NAMES = ('moe_am/local_single_graph.py', 'moe_am/local_single_graph_kernels.py',
         'moe_am/local_single_graph_probe.py', 'moe_am/local_single_graph_tests.py',
         'tests/test_local_single_graph.py', 'tests/test_local_single_graph_kernels.py',
         'tests/test_local_single_graph_probe.py')


def main():
    tests = EXECUTION / 'tests'
    ROOT.mkdir(parents=True, exist_ok=True)
    tests.mkdir(parents=True, exist_ok=True)
    paths = [PROJECT / name for name in NAMES]
    before = {str(path): sha_file(path) for path in paths}
    with BudgetMonitor(directory=tests / 'guard', execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        attempt = retry_container(monitor, ['python', '-m', 'unittest',
            'tests.test_local_single_graph', 'tests.test_local_single_graph_kernels',
            'tests.test_local_single_graph_probe', '-v'], gpu=False,
            label='local-single-graph-probe-tests')
        log = attempt / 'worker.log'
        content = log.read_text()
        if 'skipped=' in content or 'Ran 15 tests' not in content or '\nOK\n' not in content:
            raise RuntimeError('Pinned graph contracts failed, skipped or incomplete')
        if before != {str(path): sha_file(path) for path in paths}:
            raise RuntimeError('Graph source changed during contracts')
        atomic_json(tests / 'complete.json', {'passed': True, 'completed_at': now(),
            'gpu_requested': False, 'attempt': str(attempt), 'test_count': 15,
            'worker_log_sha256': sha_file(log), 'source_sha256': before})


if __name__ == '__main__':
    main()
