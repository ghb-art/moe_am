"""Guarded contracts for isolation smoke and its benchmark dependency."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root=Path('/opt/moe/data/results/local_single_cpu_isolation_v2')
    execution=Path('/opt/moe/data/execution/local_single_cpu_isolation_v2/tests')
    root.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    base=Path('/opt/moe/project')
    names=('moe_am/local_single_cpu_isolation_guarded.py','moe_am/local_single_cpu_isolation_benchmark.py',
           'moe_am/local_single_cpu_isolation_observers.py','moe_am/local_single_cpu_isolation_guarded_tests.py',
           'moe_am/local_single_cpu_actor.py','moe_am/local_single_async.py',
           'moe_am/local_single_cpu_prestage.py','moe_am/local_single_cpu_prestage_benchmark.py',
           'tests/check_local_single_cpu_isolation_guarded.py',
           'tests/test_local_single_cpu_isolation_observers.py',
           'tests/test_local_single_cpu_isolation_benchmark.py')
    paths=[base/name for name in names];before={str(p):sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p','*local_single_cpu_isolation_*.py','-v'],gpu=False,label='local-single-cpu-isolation-guarded-tests')
        if 'skipped=' in (attempt/'worker.log').read_text():
            raise RuntimeError('Pinned isolation smoke tests unexpectedly skipped')
        if before!={str(p):sha_file(p) for p in paths}:
            raise RuntimeError('Isolation smoke source changed during testing')
        atomic_json(execution/'complete.json',{'passed':True,'completed_at':now(),'attempt':str(attempt),
            'worker_log_sha256':sha_file(attempt/'worker.log'),'source_sha256':before})


if __name__=='__main__':main()
