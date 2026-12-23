"""New output identity using the unchanged persistent-slot scientific worker."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import threading

from .common import read_json
from . import local_prefetch_13g_worker_v2 as previous

ROOT = Path('/opt/moe/data/results/deepseek_local_prefetch_13g_v4')
EXECUTION = Path('/opt/moe/data/execution/deepseek_local_prefetch_13g_v4')
PRIOR_GPU_BARRIERS = (
    Path('/opt/moe/data/execution/deepseek_local_prefetch_13g_v1/gpu_inflight_or_unknown.json'),
    Path('/opt/moe/data/execution/deepseek_local_prefetch_13g_v2/gpu_inflight_or_unknown.json'),
    Path('/opt/moe/data/execution/deepseek_local_prefetch_13g_v3/gpu_inflight_or_unknown.json'),
)
_LOCK = threading.Lock()


def _check(job):
    if (not isinstance(job, dict) or job.get('stage') not in ('smoke', 'count', 'timing')
            or job.get('revision') != previous.REV or not job.get('identity')
            or not job.get('lease_path') or ROOT.is_symlink()
            or Path(job.get('output_dir', '')).resolve() != ROOT.resolve()
            or Path(job.get('execution_dir', '')).resolve() != EXECUTION.resolve()):
        raise ValueError('Invalid v4 persistent-prefetch job')
    if any(path.is_symlink() or path.exists() for path in PRIOR_GPU_BARRIERS):
        raise RuntimeError('Unresolved v1/v2/v3 GPU barrier; prohibit device setup')


@contextmanager
def previous_namespace():
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError('Overlapping v4 worker namespace')
    old = previous.ROOT, previous.EXECUTION
    try:
        previous.ROOT, previous.EXECUTION = ROOT, EXECUTION
        yield
    finally:
        previous.ROOT, previous.EXECUTION = old
        _LOCK.release()


def run(job):
    _check(job)
    with previous_namespace():
        return previous.run(job)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    run(read_json(parser.parse_args().job))


if __name__ == '__main__': main()
