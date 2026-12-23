"""Publish actor-parity drain hint only after its worker returns."""
import argparse
import gc
from pathlib import Path
from .common import atomic_json,read_json
from . import rolling_actor_parity as worker


def run(job):
    import torch
    hint=Path(job['completion_hint']);original=worker.atomic_json;pending=[]
    def defer(path,value):
        if Path(path)==hint:
            if pending:raise RuntimeError('Duplicate actor-parity completion hint')
            pending.append(value)
        else:original(path,value)
    worker.atomic_json=defer
    try:
        result=worker.run(job)
        if len(pending)!=1 or result.get('passed') is not True:
            raise RuntimeError('Actor parity did not complete')
        gc.collect();torch.cuda.synchronize();atomic_json(hint,pending[0]);return result
    finally:worker.atomic_json=original


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__=='__main__':main()
