"""Scope the frozen scientific worker to the canonical output directory."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
import threading
from .common import check_lease, read_json
from . import local_prefetch_13g_worker_v2 as scientific
from .prefetch_pipeline import ROOT, EXECUTION, REV, check_barriers

_LOCK = threading.Lock()

@contextmanager
def namespace():
    if not _LOCK.acquire(blocking=False): raise RuntimeError('Worker namespace is already active')
    old = scientific.ROOT, scientific.EXECUTION
    try:
        scientific.ROOT, scientific.EXECUTION = ROOT, EXECUTION
        yield
    finally:
        scientific.ROOT, scientific.EXECUTION = old; _LOCK.release()

def run(job):
    if (job.get('stage') not in ('smoke', 'count', 'timing', 'report') or job.get('revision') != REV
            or not job.get('identity') or not job.get('lease_path')
            or Path(job.get('output_dir', '')).resolve() != ROOT.resolve()
            or Path(job.get('execution_dir', '')).resolve() != EXECUTION.resolve()):
        raise ValueError('Invalid canonical prefetch job')
    check_lease(job['lease_path'])
    if job['stage'] != 'report':
        check_barriers()
        with namespace(): return scientific.run(job)
    from . import local_prefetch_13g_report as report
    old = report.ROOT, sys.argv
    try:
        report.ROOT = ROOT; sys.argv = ['prefetch_report', '--job', str(job['_job_path'])]
        return report.main()
    finally: report.ROOT, sys.argv = old

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--job', required=True)
    path = parser.parse_args().job; run(dict(read_json(path), _job_path=path))

if __name__ == '__main__': main()
