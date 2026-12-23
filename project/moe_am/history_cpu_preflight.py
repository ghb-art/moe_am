"""Run only the guarded CPU checks and input preflight for the history study.

This controller has its own lease and the same run lock as the GPU workflow.
It deliberately has no model, calibration or GPU launch capability.
"""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import signal

from .guard import retry_container
from .history_common import DEFAULT_RUN, MODEL_PATH, disk_budget
from .history_prediction import configure, prepare, status_write, validate_paths


def run_cpu_checks(monitor, root, allowed_pids):
    """Check runtime and all new CPU contracts under the existing limits."""
    status_write(root, monitor, phase='checking_cpu_only_history_contracts',
                 execution='cpu_only', permitted_existing_gpu_pids=sorted(allowed_pids))
    retry_container(monitor, ['python','-m','moe_am.joint_environment',
        '--output',str(root/'environment_cpu_preflight.json'), '--lease-path',str(monitor.path)],
        gpu=False, label='history-cpu-environment')
    for filename in ('test_history_capture.py','test_history_evaluation.py','test_history_orchestration.py'):
        retry_container(monitor, ['python','-m','unittest','discover','-s','/opt/moe/project/tests',
            '-p',filename,'-v'], gpu=False, label='history-cpu-'+filename.removesuffix('.py'))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--model-path',type=Path,default=MODEL_PATH)
    parser.add_argument('--allowed-gpu-pid',type=int,action='append',default=[],
                        help='Existing foreign GPU PID permitted only for CPU work; repeatable')
    args=parser.parse_args(argv)
    if any(pid<=0 for pid in args.allowed_gpu_pid) or len(set(args.allowed_gpu_pid))!=len(args.allowed_gpu_pid):
        parser.error('Each permitted existing GPU PID must be unique and positive')
    root,model_path=validate_paths(args.output_dir,args.model_path)
    root.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    lock=(root/'controller.lock').open('a');owned=False
    try:
        # A separate preflight must never race the normal run on shared outputs.
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another history controller owns the shared run lock') from exc
        owned=True
        from .history_cpu_guard import HistoryCPUMonitor
        allowed_pids=set(args.allowed_gpu_pid)
        with HistoryCPUMonitor(allowed_pids=allowed_pids) as monitor:
            configure(monitor,root,model_path)
            disk_budget()
            run_cpu_checks(monitor,root,allowed_pids)
            prepare(root,model_path,monitor)
    except BaseException as exc:
        if owned:status_write(root,phase='stopped_error',execution='cpu_only',error=repr(exc))
        raise
    finally:
        lock.close()


if __name__=='__main__':main()
