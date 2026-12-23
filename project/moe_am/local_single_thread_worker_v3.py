"""Set thread environment before importing any numerical runtime."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def configure_environment(job):
    threads=job.get('threads')
    if type(threads) is not int or threads not in (1,2,4):raise ValueError('Expected 1, 2 or 4 threads')
    if 'torch' in sys.modules or 'numpy' in sys.modules:
        raise RuntimeError('Numerical runtime was imported before thread environment')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]=str(threads)
    return threads


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    job=json.loads(Path(args.job).read_text(encoding='utf-8'))
    threads=configure_environment(job)
    import torch
    torch.set_num_threads(threads)
    from .common import BusinessBusy
    from .local_single_thread_core_v3 import run
    try:run(job)
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
