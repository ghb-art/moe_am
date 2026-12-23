"""Guarded contracts for the native-wrapper-aware no-clone observer."""
from pathlib import Path
from .common import atomic_json, now, sha_file
from .five_core_prepare import MODEL
from .guard import retry_container
from .history_prediction import configure
from .joint_guard import Monitor


def main():
    root=Path('/opt/moe/data/results/local_single_no_clone_v2')
    execution=Path('/opt/moe/data/execution/local_single_no_clone_v2/tests')
    root.mkdir(parents=True,exist_ok=True); execution.mkdir(parents=True,exist_ok=True)
    base=Path('/opt/moe/project')
    names=('moe_am/local_single_no_clone.py','moe_am/local_single_no_clone_v2.py',
           'tests/test_local_single_no_clone.py','tests/test_local_single_no_clone_v2.py',
           'moe_am/local_single_async.py','moe_am/history_live_hooks.py')
    paths=[base/name for name in names];before={str(p):sha_file(p) for p in paths}
    with Monitor(directory=execution/'guard') as monitor:
        configure(monitor,root,MODEL)
        attempt=retry_container(monitor,['python','-m','unittest','discover',
            '-s','/opt/moe/project/tests','-p','test_local_single_no_clone*.py','-v'],
            gpu=False,label='local-single-no-clone-v2-tests')
        if 'skipped=' in (attempt/'worker.log').read_text():
            raise RuntimeError('Pinned no-clone v2 tests unexpectedly skipped')
        if before!={str(p):sha_file(p) for p in paths}:
            raise RuntimeError('No-clone v2 source changed during tests')
        atomic_json(execution/'complete.json',{'passed':True,'completed_at':now(),
            'attempt':str(attempt),'worker_log_sha256':sha_file(attempt/'worker.log'),
            'source_sha256':before})


if __name__=='__main__':main()
