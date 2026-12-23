"""Run the existing CPU benchmark guard without scanning during another job.

The shared experiment flock protects every controller-side full budget scan
and source verification. While a worker owns it, the monitor uses its last
successful conservative budget observation plus an instantaneous free-space
check; the actual CPU worker rechecks the full budget while holding the lock.
The experiment worker and platform guard are otherwise unchanged.
"""
from __future__ import annotations
import fcntl
from pathlib import Path
import shutil
import threading

from .common import read_json
from . import local_single_pipeline as pipeline

LOCK=Path('/opt/moe/data/execution/gpu_experiment.lock')
CONFIG=Path('/opt/moe/data/execution/local_single_cpu_microbench_v1/config.json')
LIMIT=24 << 30
RESERVE=20 << 30


def wrap_budget(original, *, path=LOCK, results=pipeline.RESULTS, disk_usage=shutil.disk_usage):
    cache={}; local=threading.RLock()
    def guarded(additional=0, *, execution=pipeline.DEFAULT_EXECUTION):
        if type(additional) is not int or additional<0: raise ValueError('Invalid budget allowance')
        with local, Path(path).open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if not cache:
                    # No cached basis: wait for the running experiment to end.
                    fcntl.flock(lock, fcntl.LOCK_EX)
                else:
                    free=disk_usage(results).free
                    if free < RESERVE+additional: raise RuntimeError('Disk reserve of 20 GiB reached')
                    if cache['results_bytes']+cache['execution_bytes']+additional > LIMIT:
                        raise RuntimeError('Cached global results budget reached')
                    return dict(cache, free_bytes=free, cached_while_lock_busy=True)
            try:
                observed=original(additional, execution=execution)
                cache.clear();cache.update(observed)
                return observed
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
    return guarded


def wrap_verify(original, *, path=LOCK):
    def guarded(*args,**kwargs):
        with Path(path).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:return original(*args,**kwargs)
            finally:fcntl.flock(lock,fcntl.LOCK_UN)
    return guarded


def main():
    pipeline.budget=wrap_budget(pipeline.budget)
    pipeline.verify=wrap_verify(pipeline.verify)
    pipeline.run(read_json(CONFIG))


if __name__=='__main__':main()
