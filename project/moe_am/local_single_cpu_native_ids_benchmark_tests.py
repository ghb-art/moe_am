"""Run fixed-image native-ID benchmark contracts under the shared guard."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root=Path('/opt/moe/data/results/local_single_cpu_native_ids_benchmark_v1')
    execution=Path('/opt/moe/data/execution/local_single_cpu_native_ids_benchmark_v1/tests')
    root.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    base=Path('/opt/moe/project')
    names=('moe_am/local_single_cpu_native_ids_benchmark.py',
           'tests/test_local_single_cpu_native_ids_benchmark.py',
           'moe_am/local_single_cpu_native_ids_benchmark_tests.py',
           'moe_am/local_single_cpu_native_ids.py','moe_am/local_single_cpu_native_ids_smoke.py',
           'tests/test_local_single_cpu_native_ids.py','tests/test_local_single_cpu_native_ids_smoke.py',
           'moe_am/local_single_thread_audit.py','moe_am/local_single_cpu_packet.py',
           'moe_am/local_single_cpu_benchmark.py','moe_am/history_evaluation.py')
    paths=[base/name for name in names];before={str(p):sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover',
            '-s','/opt/moe/project/tests','-p','test_local_single_cpu_native_ids*.py','-v'],
            gpu=False,label='local-single-cpu-native-ids-benchmark-tests')
        log=attempt/'worker.log'
        if 'skipped=' in log.read_text():raise RuntimeError('Native-ID benchmark tests unexpectedly skipped')
        if before!={str(p):sha_file(p) for p in paths}:raise RuntimeError('Sources changed during benchmark tests')
        atomic_json(execution/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
            'attempt':str(attempt),'worker_log_sha256':sha_file(log),'source_sha256':before})


if __name__=='__main__':main()
