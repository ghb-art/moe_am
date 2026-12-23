"""Single admitted system-stream worker entry; not a GPU launcher.

The controller provides a real business lease and an owned job file. This
entry never certifies container exit or GPU release; those belong exclusively
to the outer platform guard and its controller receipt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import BusinessBusy, check_lease, read_json
from .paper_wildchat_supervisor import EXECUTION


def read_job(path):
    path = Path(path)
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or not path.resolve().is_relative_to(EXECUTION.resolve())):
        raise ValueError('A regular job file under this experiment execution directory is required')
    job=read_json(path)
    if not isinstance(job,dict) or not isinstance(job.get('lease_path'),str) or not job['lease_path']:
        raise ValueError('A live business lease is required')
    return job


def worker(job):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads':1})
    import torch
    torch.set_num_threads(1)
    from .paper1600_system_worker import run
    lease=job['lease_path']
    result=run(job,lambda:check_lease(lease))
    return dict(status='worker_returned',arm=result['arm'],reference_scope=result['reference_scope'],
        completed=result['completed'],blocks=result['blocks'],stream_id=result['stream_id'],
        source_identity='bound by frozen config',
        container_exit_and_gpu_release='not verified by this worker')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    args=parser.parse_args()
    try:
        print(json.dumps(worker(read_job(args.job)),ensure_ascii=False,sort_keys=True),flush=True)
    except BusinessBusy:
        raise SystemExit(75)


if __name__=='__main__':main()
