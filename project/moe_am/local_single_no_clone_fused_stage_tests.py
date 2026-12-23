"""Guarded CPU-only fixed-image contracts for fused-stage no-clone worker."""
from pathlib import Path

from .common import atomic_json,now,sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor
from .local_single_pipeline import budget


def main():
    root=Path('/opt/moe/data/results/local_single_no_clone_fused_stage_v1')
    execution=Path('/opt/moe/data/execution/local_single_no_clone_fused_stage_v1/tests')
    budget(8<<20);root.mkdir(parents=True,exist_ok=True);execution.mkdir(parents=True,exist_ok=True)
    base=Path('/opt/moe/project')
    names=('moe_am/local_single_no_clone_fused_stage.py','tests/test_local_single_no_clone_fused_stage.py',
           'moe_am/local_single_fused_stage.py','moe_am/local_single_fused_stage_probe.py',
           'tests/test_local_single_fused_stage.py','moe_am/local_single_no_clone_combined.py',
           'moe_am/local_single_no_clone.py','moe_am/local_single_no_clone_v2.py',
           'moe_am/local_single_incremental_async.py','moe_am/local_single_incremental.py',
           'moe_am/local_single_final_kernel.py','moe_am/local_single_final_adapter.py')
    paths=[base/name for name in names];before={str(p):sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover',
            '-s','/opt/moe/project/tests','-p','test_local_single_no_clone_fused_stage.py','-v'],
            gpu=False,label='local-single-no-clone-fused-stage-tests')
        log=attempt/'worker.log'
        if 'skipped=' in log.read_text():raise RuntimeError('Pinned fused-stage no-clone tests unexpectedly skipped')
        if before!={str(p):sha_file(p) for p in paths}:raise RuntimeError('Fused-stage sources changed during tests')
        budget(1<<20)
        atomic_json(execution/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
            'attempt':str(attempt),'worker_log_sha256':sha_file(log),'source_sha256':before})


if __name__=='__main__':main()
