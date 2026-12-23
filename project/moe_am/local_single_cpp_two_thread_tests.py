"""Guarded fixed-image CPU contracts for combined two-thread comparison."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root=Path('/opt/moe/data/results/local_single_cpp_two_thread_v1')
    execution=Path('/opt/moe/data/execution/local_single_cpp_two_thread_v1/tests')
    root.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    base=Path('/opt/moe/project')
    names=('moe_am/local_single_cpp_two_thread_worker.py','moe_am/local_single_cpp_two_thread_core.py',
           'moe_am/local_single_cpp_four_thread_adapter.py','moe_am/local_single_cpp_two_thread_tests.py',
           'moe_am/local_single_projection_reference4.py','moe_am/local_single_cpp_projection.py',
           'moe_am/local_single_cpp_projection_smoke.py','moe_am/local_single_aten_router.py',
           'moe_am/local_single_thread_audit.py','tests/check_local_single_cpp_two_thread_core.py')
    paths=[base/name for name in names];before={str(p):sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p','check_local_single_cpp_two_thread_core.py','-v'],gpu=False,label='local-single-cpp-two-thread-tests')
        if 'skipped=' in (attempt/'worker.log').read_text():raise RuntimeError('Fixed-image tests unexpectedly skipped')
        if before!={str(p):sha_file(p) for p in paths}:raise RuntimeError('Two-thread source changed during tests')
        atomic_json(execution/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'worker_log_sha256':sha_file(attempt/'worker.log'),'source_sha256':before})


if __name__=='__main__':main()
