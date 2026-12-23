"""Defer the attempt hint until the history worker has fully returned."""
import argparse
import gc
from pathlib import Path

from .common import atomic_json, read_json
from . import rolling_history_worker as worker


def run(job):
    import torch
    hint=Path(job['completion_hint']); pending=[]; original=worker.atomic_json
    def deferred(path,value):
        if Path(path)==hint:
            if pending:raise RuntimeError('Duplicate attempt completion hint')
            pending.append(value)
        else:original(path,value)
    worker.atomic_json=deferred
    try:
        result=worker.run(job)
        if len(pending)!=1 or result.get('resources_closed') is not True:
            raise RuntimeError('History worker did not seal its resources')
        gc.collect();torch.cuda.synchronize()
        atomic_json(hint,pending[0])
        return result
    finally:
        worker.atomic_json=original


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__=='__main__':main()
