"""Configure the isolated two-thread runtime before importing Torch/NumPy."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def configure_environment(job):
    if job.get('threads')!=2 or type(job.get('threads')) is not int:
        raise ValueError('The combined configuration requires exactly two threads')
    if 'torch' in sys.modules or 'numpy' in sys.modules:
        raise RuntimeError('Numerical runtime was imported before thread configuration')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='2'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    job=json.loads(Path(args.job).read_text(encoding='utf-8'));configure_environment(job)
    import torch
    torch.set_num_threads(2)
    from .common import BusinessBusy
    from .local_single_cpp_two_thread_core import run
    try:run(job)
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
