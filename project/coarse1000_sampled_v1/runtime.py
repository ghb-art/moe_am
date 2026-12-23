"""Use the existing experiment owner and the combined approved storage cap."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import shutil

ROOT = Path('/opt/moe/data/results/deepseek_coarse1000_sampled_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_coarse1000_sampled_v1')
GPU_SAMPLE_LIMIT = 4 << 30


def budget(additional=0):
    """Count both the preceding 56-MiB study and this run, plus global use."""
    if type(additional) is not int or additional < 0:
        raise ValueError('Reservation must be a nonnegative integer')
    from moe_am import coarse_1000_layer1 as study
    from moe_am.coarse1000_layer1_preflight import FLOOR, GLOBAL_LIMIT, RUN_LIMIT
    from moe_am.gamma_gc_budget_guard_v1 import tree_bytes
    shared = study._snapshot_shared_bytes()
    old = tree_bytes(study.ROOT) + tree_bytes(study.EX) - shared
    new = tree_bytes(ROOT) + tree_bytes(EXECUTION)
    total = tree_bytes(study.ROOT.parent) + tree_bytes(study.EX.parent) - shared
    free = shutil.disk_usage('/opt/moe/data').free
    if old < 0 or min(new, total) < 0:
        raise RuntimeError('Invalid shared source budget')
    if old + new + additional > RUN_LIMIT:
        raise RuntimeError('Combined old/new 56 MiB study budget reached')
    if total + additional > GLOBAL_LIMIT:
        raise RuntimeError('Global 36 GiB results budget reached')
    if free - additional < FLOOR:
        raise RuntimeError('20 GiB disk reserve reached')
    return {'old_bytes':old, 'new_bytes':new, 'global_bytes':total,
            'free_bytes':free, 'reserved_additional':additional}


@contextmanager
def guarded():
    """Bind existing priority/lease/GPU-owner machinery to the new run only."""
    from moe_am import cpu_fast_pipeline as shared
    previous = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EXECUTION, budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT = 56 << 20
            yield guard
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = previous


def monitor_type(guard):
    """Retain original health, visibility, lease and 60-second idle checks."""
    from moe_am import coarse_1000_layer1 as study
    return study.monitor_type(guard.GammaBudgetMonitor)


def run_gpu(argv, *, label):
    """Run an owned GPU worker after platform admission and verify release.

    ``argv`` may be a callable accepting the current lease path and returning
    the argv list, allowing the worker to receive the actual owner lease.
    """
    from moe_am import coarse_1000_layer1 as study
    from moe_am.history_prediction import configure
    from moe_am.speculating_experts import usable
    budget(0)
    with guarded() as guard:
        with monitor_type(guard)(output=ROOT, execution=EXECUTION, poll=1) as monitor:
            configure(monitor, ROOT, study.MODEL)
            command = argv(str(monitor.path)) if callable(argv) else argv
            attempt = guard.run_gpu_container(monitor, command, label=label)
    if not usable(attempt, True):
        raise RuntimeError('GPU owner did not finish with a verified release')
    return attempt


def run_cpu(argv, *, label):
    """Run coverage/analysis without a CUDA device under the 2CPU/4GiB owner."""
    from moe_am import coarse_1000_layer1 as study
    from moe_am.history_prediction import configure
    from moe_am.cpu_incremental_cpu_guard import cpu_monitor_type
    from moe_am.c4_guarded_docker_v1 import run_cpu_container
    from moe_am.speculating_experts import usable
    budget(0)
    with guarded() as guard:
        cls = cpu_monitor_type(monitor_type(guard))
        with cls(output=ROOT, execution=EXECUTION, poll=1) as monitor:
            configure(monitor, ROOT, study.MODEL)
            command = argv(str(monitor.path)) if callable(argv) else argv
            attempt = run_cpu_container(monitor, command, label=label)
    if not usable(attempt, False):
        raise RuntimeError('CPU owner did not finish with a verified release')
    return attempt


def enforce_gpu_sample(snapshot, *, initial=False):
    """Device-wide 4-GiB sampled target; not an instantaneous hard cap."""
    if (not isinstance(snapshot, dict) or any(type(snapshot.get(k)) is not int or snapshot[k] < 0
            for k in ('total_bytes', 'used_bytes', 'free_bytes'))
            or snapshot['total_bytes'] <= 0
            or not isinstance(snapshot.get('uuid'), str)
            or not snapshot['uuid'].startswith('GPU-')):
        raise ValueError('Invalid GPU memory observation')
    if snapshot['used_bytes'] > GPU_SAMPLE_LIMIT:
        raise RuntimeError('Sampled GPU device use exceeded 4 GiB')


def memory_guard(lease, *, root=ROOT):
    """Start the existing asynchronous NVML/lease watchdog for GPU selection."""
    from moe_am.cache_transfer_probe import nvml_snapshot
    from moe_am.deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    if not lease:
        raise ValueError('Admitted GPU selection requires a lease')
    return SampledMemoryGuard(nvml_snapshot, enforce_gpu_sample, lease,
        interval=.5, stale_after=3., fault_path=Path(root)/'memory_fault.json').start()
