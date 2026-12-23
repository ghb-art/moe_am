"""Publish an evaluation hint only after the worker has returned and drained."""
import argparse
import gc
from pathlib import Path
from .common import atomic_json,read_json
from . import rolling_eval_worker as worker


def run(job):
    import torch
    hint=Path(job['completion_hint']);original=worker.atomic_json;pending=[]
    def defer(path,value):
        if Path(path)==hint:
            if pending:raise RuntimeError('Duplicate completion hint')
            pending.append(value)
        else:original(path,value)
    worker.atomic_json=defer
    try:
        result=worker.run(job)
        if len(pending)!=1 or result.get('resources_closed') is not True:
            raise RuntimeError('Evaluation worker did not close its resources')
        gc.collect();torch.cuda.synchronize();atomic_json(hint,pending[0]);return result
    finally:worker.atomic_json=original


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__=='__main__':main()
