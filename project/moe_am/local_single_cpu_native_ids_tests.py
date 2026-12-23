"""Guarded fixed-image CPU contracts for native ID postprocessing."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root=Path('/opt/moe/data/results/local_single_cpu_native_ids_smoke_v1')
    execution=Path('/opt/moe/data/execution/local_single_cpu_native_ids_smoke_v1/tests')
    root.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    base=Path('/opt/moe/project')
    names=('moe_am/local_single_cpu_native_ids.py','moe_am/local_single_cpu_native_ids_smoke.py',
        'tests/test_local_single_cpu_native_ids.py','tests/test_local_single_cpu_native_ids_smoke.py',
        'moe_am/local_single_cpu_native_ids_tests.py','moe_am/history_evaluation.py',
        'moe_am/local_cross_layer_index.py','moe_am/local_single_cpu_core.py',
        'moe_am/local_single_cpu_packet.py','moe_am/local_single_cpu_packet_smoke.py')
    paths=[base/name for name in names];before={str(p):sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover',
            '-s','/opt/moe/project/tests','-p','test_local_single_cpu_native_ids*.py','-v'],
            gpu=False,label='local-single-cpu-native-ids-tests')
        log=attempt/'worker.log'
        if 'skipped=' in log.read_text():raise RuntimeError('CPU native ID contracts unexpectedly skipped')
        if before!={str(p):sha_file(p) for p in paths}:raise RuntimeError('CPU native ID sources changed during tests')
        atomic_json(execution/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
            'attempt':str(attempt),'worker_log_sha256':sha_file(log),'source_sha256':before})


if __name__=='__main__':main()
