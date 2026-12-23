"""Guarded actual fresh-thread Torch/MKL/OpenBLAS contracts."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root=Path('/opt/moe/data/results/local_single_thread_compare_v2')
    execution=Path('/opt/moe/data/execution/local_single_thread_compare_v2/fresh_tests')
    root.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    base=Path('/opt/moe/project')
    names=('moe_am/local_single_thread_audit.py','moe_am/local_single_thread_fresh_tests.py',
           'tests/check_local_single_thread_fresh_worker.py')
    paths=[base/name for name in names];before={str(p):sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p','check_local_single_thread_fresh_worker.py','-v'],gpu=False,label='local-single-thread-fresh-tests')
        if 'skipped=' in (attempt/'worker.log').read_text():raise RuntimeError('Fresh-thread tests unexpectedly skipped')
        if before!={str(p):sha_file(p) for p in paths}:raise RuntimeError('Fresh-thread test source changed')
        atomic_json(execution/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'worker_log_sha256':sha_file(attempt/'worker.log'),'source_sha256':before})


if __name__=='__main__':main()
