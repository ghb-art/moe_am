"""Launcher for fixed-image CPU-only contracts under the shared guard lock."""
from pathlib import Path
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root=Path('/opt/moe/data/results/local_single_projection_reference4_v1')
    execution=Path('/opt/moe/data/execution/local_single_projection_reference4_v1/tests')
    root.mkdir(parents=True,exist_ok=True); execution.mkdir(parents=True,exist_ok=True)
    project=Path('/opt/moe/project')
    names=('moe_am/local_single_projection_reference4.py',
           'moe_am/local_single_projection_reference4_config.py',
           'moe_am/local_single_projection_reference4_tests.py',
           'moe_am/local_single_projection_reference4_controller.py',
           'tests/test_local_single_projection_reference4.py')
    paths=[project/name for name in names]; before={str(p):sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p','test_local_single_projection_reference4.py','-v'],gpu=False,
            label='local-single-projection-reference4-tests')
        if 'skipped=' in (attempt/'worker.log').read_text(): raise RuntimeError('Unexpected skipped test')
        if before!={str(p):sha_file(p) for p in paths}: raise RuntimeError('Contract source changed')
        atomic_json(execution/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'worker_log_sha256':sha_file(attempt/'worker.log'),'source_sha256':before})


if __name__ == '__main__': main()
