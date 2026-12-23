"""Persistent-slot worker; preserves the frozen v1 worker and GPU barriers.

The reviewed trial loop is reused under reversible module substitutions.  Only
the output root, cache installation and initial physical-slot lifetime change.
The old unresolved GPU marker is checked before importing the new runtime or
entering any model/device setup.  This module never clears that marker.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import threading

from .common import atomic_json, now, read_json
from . import local_prefetch_13g_worker as legacy

ROOT = Path('/opt/moe/data/results/deepseek_local_prefetch_13g_v2')
EXECUTION = Path('/opt/moe/data/execution/deepseek_local_prefetch_13g_v2')
PRIOR_GPU_BARRIER = Path(
    '/opt/moe/data/execution/deepseek_local_prefetch_13g_v1/gpu_inflight_or_unknown.json')
REV = legacy.REV
_LEGACY_BUILD = legacy._build
_SCOPE_LOCK = threading.Lock()


def _runtime():
    from . import local_prefetch_13g_runtime_v2
    return local_prefetch_13g_runtime_v2


def _assert_no_prior_gpu_barrier():
    if PRIOR_GPU_BARRIER.is_symlink() or PRIOR_GPU_BARRIER.exists():
        raise RuntimeError('Unresolved prior GPU ownership barrier; prohibit device setup: '
                           + str(PRIOR_GPU_BARRIER))


def _validate_job(job):
    if (not isinstance(job, dict)
            or job.get('stage') not in ('smoke', 'count', 'timing')
            or job.get('revision') != REV or not job.get('identity')
            or not job.get('lease_path') or ROOT.is_symlink()
            or Path(job.get('output_dir', '')).resolve() != ROOT.resolve()):
        raise ValueError('Invalid guarded persistent-slot v2 worker job')
    return True


def _build(job, guard, *, _remember_context=None):
    """Pin the original CPU assembly and allocate physical slots once."""
    _assert_no_prior_gpu_barrier()
    runtime = _runtime()
    result, pinned = _LEGACY_BUILD(job, guard)
    ctx, layout, plan, cap, move, records, prepared, setup = result
    if _remember_context is not None:
        _remember_context(ctx)
    bridge = ctx.sink
    if not isinstance(bridge, legacy.BridgeSink):
        raise RuntimeError('Expected the original assembled prediction bridge')
    ctx.sink = runtime.EngineBridgeSink(bridge.inner, ctx)
    ctx.delivery.consumer = ctx.sink
    engine, allocation = runtime.initialize_persistent_slots(
        ctx, layout, plan, cap, move, guard)
    ctx.expert_slot_engine, ctx.expert_slot_allocation = engine, allocation
    ctx.expert_slot_setup_audit = runtime.slot_audit(ctx)
    setup = dict(setup, persistent_expert_slots=ctx.expert_slot_setup_audit,
                 scope='one pinned CPU expert copy and one persistent 256-slot GPU allocation; '
                       'fresh cold LRU metadata per request after predictor drain and sink seal')
    return (ctx, layout, plan, cap, move, records, prepared, setup), pinned


@contextmanager
def _legacy_scope(*, build, install, write):
    """Patch one owner-thread invocation and restore every original binding."""
    if not _SCOPE_LOCK.acquire(blocking=False):
        raise RuntimeError('A persistent-slot worker scope is already active')
    names = ('ROOT', '_build', 'install_pinned_lru', 'atomic_json')
    originals = tuple(getattr(legacy, name) for name in names)
    try:
        legacy.ROOT = ROOT
        legacy._build = build
        legacy.install_pinned_lru = install
        legacy.atomic_json = write
        yield
    finally:
        for name, original in zip(names, originals):
            setattr(legacy, name, original)
        _SCOPE_LOCK.release()


def _error_facts(error):
    return None if error is None else {'type': type(error).__name__, 'message': str(error)}


def _close_context(ctx, runtime, *, stage, identity, worker_error):
    """The runtime proves idle before release; save both successful and failed facts."""
    report = {'identity': identity, 'stage': stage, 'worker_error': _error_facts(worker_error),
              'setup': getattr(ctx, 'expert_slot_setup_audit', None),
              'resources_closed': False, 'passed': False}
    errors = []
    try:
        report['before_close'] = runtime.slot_audit(ctx)
    except BaseException as error:
        report['before_close_error'] = _error_facts(error)
        errors.append(error)
    try:
        # Checks actor/streams, an unbound sink, and no active engine request.
        # It must not enqueue work or infer idle from generate() returning.
        runtime.close_persistent_slots(ctx)
        report['resources_closed'] = True
    except BaseException as error:
        report['close_error'] = _error_facts(error)
        errors.insert(0, error)
    try:
        report['after_close'] = runtime.slot_audit(ctx)
    except BaseException as error:
        report['after_close_error'] = _error_facts(error)
        errors.append(error)
    report['passed'] = worker_error is None and not errors and report['resources_closed']
    report['completed_at'] = now()
    try:
        atomic_json(ROOT/stage/'lifecycle'/'audit.json', report)
    except BaseException as error:
        if errors:
            errors[0].add_note('Lifecycle audit write failed: ' + repr(error))
        else:
            errors.append(error)
    if errors:
        for error in errors[1:]:
            errors[0].add_note('Additional lifecycle failure: ' + repr(error))
        raise errors[0]
    return report


def run(job):
    """Run the frozen trial loop with persistent storage and explicit teardown."""
    _validate_job(job)
    _assert_no_prior_gpu_barrier()
    runtime = _runtime()
    contexts, pending_complete = [], []
    completion_path = ROOT/job['stage']/'complete.json'

    def build(current_job, guard):
        return _build(current_job, guard, _remember_context=contexts.append)

    def write(path, value):
        if Path(path) == completion_path:
            if pending_complete:
                raise RuntimeError('Duplicate worker stage-completion receipt')
            pending_complete.append((Path(path), value))
        else:
            atomic_json(path, value)

    worker_error = None
    try:
        with _legacy_scope(build=build, install=runtime.install_persistent_lru, write=write):
            result = legacy.run(job)
    except BaseException as error:
        worker_error = error
        raise
    finally:
        cleanup_errors = []
        for ctx in reversed(contexts):
            try:
                _close_context(ctx, runtime, stage=job['stage'], identity=job['identity'],
                               worker_error=worker_error)
            except BaseException as error:
                cleanup_errors.append(error)
        if cleanup_errors:
            cleanup = cleanup_errors[0]
            for additional in cleanup_errors[1:]:
                cleanup.add_note('Additional context cleanup failure: ' + repr(additional))
            if worker_error is not None:
                worker_error.add_note('Persistent slot cleanup failed: ' + repr(cleanup))
                raise worker_error from cleanup
            raise cleanup
    # The legacy stage marker cannot claim completion before engine teardown.
    for path, value in pending_complete:
        atomic_json(path, dict(value, persistent_slots_closed=True,
                               lifecycle_audit='lifecycle/audit.json'))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    run(read_json(parser.parse_args().job))


if __name__ == '__main__':
    main()
