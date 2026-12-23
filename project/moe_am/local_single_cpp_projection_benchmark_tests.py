"""Guarded fixed-image contracts for paired projection timing."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root=Path('/opt/moe/data/results/local_single_cpp_projection_benchmark_v1')
    execution=Path('/opt/moe/data/execution/local_single_cpp_projection_benchmark_v1/tests')
    root.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    base=Path('/opt/moe/project')
    names=('moe_am/local_single_cpp_projection_benchmark.py','moe_am/local_single_cpp_projection_benchmark_tests.py',
           'moe_am/local_single_cpp_projection_smoke.py','moe_am/local_single_cpp_projection_equivalence_v2.py',
           'moe_am/local_single_cpp_projection.py','moe_am/cpp/local_single_projection.cpp',
           'moe_am/local_single_aten_router.py','tests/test_local_single_cpp_projection_benchmark.py')
    paths=[base/name for name in names];before={str(p):sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p','test_local_single_cpp_projection_benchmark.py','-v'],gpu=False,label='local-single-cpp-projection-benchmark-tests')
        if 'skipped=' in (attempt/'worker.log').read_text():raise RuntimeError('Fixed-image benchmark tests unexpectedly skipped')
        if before!={str(p):sha_file(p) for p in paths}:raise RuntimeError('Projection benchmark source changed')
        atomic_json(execution/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'worker_log_sha256':sha_file(attempt/'worker.log'),'source_sha256':before})


if __name__=='__main__':main()
