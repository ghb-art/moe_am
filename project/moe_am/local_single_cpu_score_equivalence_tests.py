"""Guarded fixed-image contracts for score-buffer equivalence audit."""
from pathlib import Path
from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root=Path('/opt/moe/data/results/local_single_cpu_score_equivalence_v1')
    execution=Path('/opt/moe/data/execution/local_single_cpu_score_equivalence_v1/tests')
    root.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    base=Path('/opt/moe/project')
    names=('moe_am/local_single_cpu_score_equivalence.py','moe_am/local_single_cpu_score_equivalence_tests.py',
           'moe_am/local_single_cpu_score_buffer.py','moe_am/local_single_cpu_prestage.py',
           'moe_am/local_single_cpu_core.py','moe_am/local_single_reference.py',
           'moe_am/local_cross_layer_index.py','tests/check_local_single_cpu_score_equivalence.py',
           'tests/test_local_single_cpu_score_buffer.py')
    paths=[base/name for name in names];before={str(p):sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p','*local_single_cpu_score_*.py','-v'],gpu=False,label='local-single-cpu-score-equivalence-tests')
        if 'skipped=' in (attempt/'worker.log').read_text():raise RuntimeError('Fixed-image tests unexpectedly skipped')
        if before!={str(p):sha_file(p) for p in paths}:raise RuntimeError('Score audit source changed during tests')
        atomic_json(execution/'complete.json',{'passed':True,'gpu_requested':False,'completed_at':now(),
            'attempt':str(attempt),'worker_log_sha256':sha_file(attempt/'worker.log'),'source_sha256':before})


if __name__=='__main__':main()
