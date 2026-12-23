"""Independent controller for engine-owned slots and cold request metadata.

This additive entry point preserves every v1 source and receipt. The old
unresolved ownership marker remains an unconditional barrier to device work;
this controller never removes it. Import, status and source audit use no CUDA.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import shutil
import sys
import threading

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file

PROJECT = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_local_prefetch_13g_v2')
EXECUTION = Path('/opt/moe/data/execution/deepseek_local_prefetch_13g_v2')
PRIOR_ROOT = Path('/opt/moe/data/results/deepseek_local_prefetch_13g_v1')
PRIOR_GPU_BARRIER = Path(
    '/opt/moe/data/execution/deepseek_local_prefetch_13g_v1/gpu_inflight_or_unknown.json')
GAMMA_REFERENCE = Path(
    '/opt/moe/data/results/deepseek_gamma_async_system_v1/accuracy/full_devices/complete.json')
REV = '604d5664dddd88a0433dbae533b7fe9472482de0'
SCHEMA = 'deepseek-local-prefetch-13g-persistent-v2'
STAGES = ('contracts', 'smoke', 'count', 'timing', 'report')
GPU_STAGES = ('smoke', 'count', 'timing')
TEST_MODULES = (
    'tests.test_persistent_expert_slots',
    'tests.test_local_prefetch_lifecycle_v2',
    'tests.test_local_prefetch_install_v2',
    'tests.test_local_prefetch_13g_worker_v2',
    'tests.test_local_prefetch_13g_v2',
    'tests.test_local_prefetch_13g_core',
    'tests.test_local_prefetch_13g_cache_integration',
    'tests.test_deepseek_13gb_native_smoke_v5',
    'tests.test_gamma_13g_dispatch_v2',
    'tests.test_expert_cache_runtime',
)
NEW_SOURCES = (
    'moe_am/local_prefetch_13g_v2.py',
    'moe_am/persistent_expert_slots.py',
    'moe_am/local_prefetch_13g_runtime_v2.py',
    'moe_am/local_prefetch_13g_worker_v2.py',
    'moe_am/gamma_fullgpu_exit_guard_v3.py',
    'moe_am/c4_guarded_docker_v1.py',
    'moe_am/gamma_gc_budget_guard_v1.py',
    'tests/test_persistent_expert_slots.py',
    'tests/test_local_prefetch_lifecycle_v2.py',
    'tests/test_local_prefetch_install_v2.py',
    'tests/test_local_prefetch_13g_worker_v2.py',
    'tests/test_local_prefetch_13g_v2.py',
    'tests/test_local_prefetch_13g_cache_integration.py',
)
_REPORT_LOCK = threading.Lock()


def prior_gpu_barrier_present():
    # A dangling symlink is unknown ownership too; reading the marker's JSON
    # cannot authorize ignoring a marker that still exists.
    return PRIOR_GPU_BARRIER.is_symlink() or PRIOR_GPU_BARRIER.exists()


def assert_gpu_start_allowed():
    if prior_gpu_barrier_present():
        raise RuntimeError('Unresolved prior GPU ownership barrier; prohibit GPU startup: '
                           + str(PRIOR_GPU_BARRIER))


def protocol():
    return {
        'schema': SCHEMA, 'revision': REV,
        'sampled_gpu_target_bytes': 13_000_000_000,
        'allocator_limit_bytes': 11_000_000_000, 'hard_gpu_limit': False,
        'slots': 256, 'expert_bytes': 17_301_504,
        'pinned_expert_bytes': 26 * 64 * 17_301_504,
        'pinned_expert_bytes_scope': 'tensor payload; not host allocator reserved bytes',
        'policies': ['demand', 'prefetch'], 'target_layers': list(range(2, 27)),
        'prefetch': 'all missing predicted IDs in ascending expert-ID order',
        'predictor': 'GPU Graph M1 gamma-only; one layer ahead',
        'requests_count': 50, 'timing_requests': 5, 'timing_rounds': 3, 'seed': 17,
        'physical_slot_lifetime': 'one allocation per worker engine, released after final drain',
        'physical_slot_allocation_count': 1,
        'request_cache_metadata': 'fresh cold LRU per request; prefill fills cache',
        'request_retirement': 'model, predictor, streams and sink drain before slot reuse',
        'cross_request_cache_hits': False,
        'prior_gpu_barrier': str(PRIOR_GPU_BARRIER),
        'run_limit_bytes': 512 << 20, 'total_limit_bytes': 24 << 30,
        'free_reserve_bytes': 20 << 30,
    }


def sources():
    """Bind all frozen reused code, the actual exit guard and the new sources."""
    from .gamma_13g_system_v2 import _sources
    from . import local_prefetch_13g as previous
    required = dict(_sources())
    frozen = previous.verify()
    for name, wanted in frozen['sources'].items():
        if name in required and required[name] != wanted:
            raise ValueError('Reused scientific source identities conflict: ' + name)
        required[name] = wanted
    for name in NEW_SOURCES:
        path = PROJECT/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing v2 source: ' + name)
        observed = sha_file(path)
        if name in required and required[name] != observed:
            raise ValueError('An additional source conflicts with its frozen prior: ' + name)
        required[name] = observed
    for name, wanted in required.items():
        path = PROJECT/name
        if (path.is_symlink() or not path.is_file()
                or not path.resolve().is_relative_to(PROJECT.resolve()) or sha_file(path) != wanted):
            raise ValueError('Frozen or reused source differs: ' + name)
    return dict(sorted(required.items()))


def _configuration():
    from .gamma_13g_system_v2 import _prior
    reference = read_json(GAMMA_REFERENCE)
    if reference.get('passed') is not True:
        raise ValueError('Fifty-request gamma reference incomplete')
    config = dict(protocol(), sources=sources(), prior=_prior(),
                  prior_prefetch_config_sha256=sha_file(PRIOR_ROOT/'run_config.json'),
                  prior_prefetch_audit_sha256=sha_file(PRIOR_ROOT/'audit/complete.json'),
                  gamma_reference_sha256=sha_file(GAMMA_REFERENCE))
    config['identity'] = digest(config)
    return config


def audit():
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    assert_host_io_cap()
    if ROOT.is_symlink() or EXECUTION.is_symlink():
        raise ValueError('Unsafe v2 experiment directory')
    config = _configuration()
    path = ROOT/'run_config.json'
    if path.is_symlink() or (path.exists() and read_json(path) != config):
        raise ValueError('Existing v2 configuration differs; preserve its identity')
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    for name, wanted in config['sources'].items():
        destination = ROOT/'source_snapshot'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_symlink() or (destination.exists() and sha_file(destination) != wanted):
            raise ValueError('Existing v2 source snapshot differs: ' + name)
        if not destination.exists():
            shutil.copy2(PROJECT/name, destination)
        if sha_file(destination) != wanted:
            raise ValueError('Copied v2 source snapshot differs: ' + name)
    atomic_json(path, config)
    atomic_json(ROOT/'audit/complete.json', {
        'identity': config['identity'], 'passed': True, 'config_sha256': sha_file(path),
        'sources': len(config['sources']), 'completed_at': now(),
    })
    return config


def verify():
    config_path, receipt_path = ROOT/'run_config.json', ROOT/'audit/complete.json'
    if (ROOT.is_symlink() or EXECUTION.is_symlink()
            or config_path.is_symlink() or receipt_path.is_symlink()):
        raise ValueError('Unsafe v2 configuration or audit receipt')
    config, receipt = read_json(config_path), read_json(receipt_path)
    if (config != _configuration() or receipt.get('passed') is not True
            or receipt.get('identity') != config.get('identity')
            or receipt.get('config_sha256') != sha_file(config_path)):
        raise ValueError('V2 protocol, sources or audit identity differs')
    for name, wanted in config['sources'].items():
        path = ROOT/'source_snapshot'/name
        if path.is_symlink() or not path.is_file() or sha_file(path) != wanted:
            raise ValueError('Frozen v2 source snapshot differs: ' + name)
    return config


def completed(stage, config):
    if stage not in STAGES:
        raise ValueError('Unknown stage')
    path = ROOT/stage/'complete.json'
    if not path.exists():
        return False
    if path.is_symlink():
        raise ValueError('Unsafe stage receipt: ' + stage)
    value = read_json(path)
    if value.get('passed') is not True or value.get('identity') != config['identity']:
        raise ValueError('Existing v2 stage receipt differs: ' + stage)
    if stage in GPU_STAGES:
        wanted = {'smoke': 4, 'count': 100, 'timing': 30}[stage]
        if (value.get('trials') != wanted
                or len(list((ROOT/stage/'requests').glob('*/complete.json'))) != wanted
                or value.get('persistent_slots_closed') is not True
                or value.get('lifecycle_audit') != 'lifecycle/audit.json'):
            raise ValueError('V2 trial count or persistent-slot lifecycle differs: ' + stage)
        lifecycle_path = ROOT/stage/'lifecycle/audit.json'
        if lifecycle_path.is_symlink():
            raise ValueError('Unsafe lifecycle receipt')
        lifecycle = read_json(lifecycle_path)
        if (lifecycle.get('passed') is not True or lifecycle.get('resources_closed') is not True
                or lifecycle.get('identity') != config['identity'] or lifecycle.get('stage') != stage
                or lifecycle.get('setup', {}).get('physical_allocation_count') != 1
                or lifecycle.get('after_close', {}).get('closed') is not True):
            raise ValueError('Persistent-slot teardown is not verified: ' + stage)
    for name, wanted in value.get('outputs', {}).items():
        output = path.parent/name
        if Path(name).name != name or output.is_symlink() or sha_file(output) != wanted:
            raise ValueError('Stage output differs: ' + name)
    return True


def set_status(phase, **extra):
    value = {'schema': SCHEMA, 'phase': phase, 'updated_at': now(), **extra}
    atomic_json(ROOT/'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


@contextmanager
def report_scope(job_path):
    """Reuse the SHA-validating report with a restored, v2-only output binding."""
    from . import local_prefetch_13g_report as report
    if not _REPORT_LOCK.acquire(blocking=False):
        raise RuntimeError('A report namespace is already active')
    original_root, original_argv = report.ROOT, sys.argv
    try:
        if original_root != PRIOR_ROOT:
            raise RuntimeError('Original report namespace has changed')
        report.ROOT = ROOT
        sys.argv = [report.__name__, '--job', str(job_path)]
        yield report
    finally:
        report.ROOT, sys.argv = original_root, original_argv
        _REPORT_LOCK.release()


def report_worker(job_path):
    job_path = Path(job_path)
    if job_path.is_symlink() or not job_path.is_file():
        raise ValueError('Unsafe report job')
    job, config = read_json(job_path), verify()
    if (job.get('identity') != config['identity'] or not job.get('lease_path')
            or Path(job.get('output_dir', '')).resolve() != ROOT.resolve()):
        raise ValueError('Report job differs from v2 identity')
    check_lease(job['lease_path'])
    for stage in ('count', 'timing'):
        if not completed(stage, config):
            raise ValueError('Actual v2 trials are incomplete: ' + stage)
    with report_scope(job_path) as report:
        report.main()


def run(requested='run'):
    if requested not in ('run', *STAGES):
        raise ValueError('Unknown stage')
    # Reject an explicit GPU command before any guard monitor or setup import.
    if requested in GPU_STAGES:
        assert_gpu_start_allowed()
    from . import dali_accuracy
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_fullgpu_exit_guard_v3 import installed
    config = verify() if (ROOT/'run_config.json').exists() else audit()
    stages = STAGES if requested == 'run' else (requested,)
    for stage in stages:
        for dependency in STAGES[:STAGES.index(stage)]:
            if dependency not in stages and not completed(dependency, config):
                raise ValueError('Required previous stage incomplete: ' + dependency)
    old = dali_accuracy.ROOT, dali_accuracy.EXECUTION, dali_accuracy.LIMIT
    dali_accuracy.ROOT, dali_accuracy.EXECUTION, dali_accuracy.LIMIT = ROOT, EXECUTION, 512 << 20
    try:
        with dali_accuracy.guard_namespace() as guard, \
                guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
            configure(monitor, ROOT, MODEL)
            for stage in stages:
                if completed(stage, config):
                    continue
                while True:
                    if stage in GPU_STAGES:
                        assert_gpu_start_allowed()
                    verify()
                    guard.run_budget(output=ROOT, execution=EXECUTION, additional=32 << 20)
                    set_status('waiting_' + stage, identity=config['identity'], lease_path=str(monitor.path))
                    try:
                        job = {'identity': config['identity'], 'output_dir': str(ROOT),
                               'lease_path': str(monitor.path)}
                        path = EXECUTION/'jobs'/f'{stage}.json'
                        if stage in ('contracts', 'report'):
                            atomic_json(path, job)
                            argv = (['python3', '-m', 'unittest', *TEST_MODULES, '-v']
                                    if stage == 'contracts' else
                                    ['python3', '-m', 'moe_am.local_prefetch_13g_v2',
                                     'report-worker', '--job', str(path)])
                            attempt = run_cpu_container(monitor, argv, label='local-prefetch-13g-v2-' + stage)
                            if not read_json(attempt/'release.json').get('released'):
                                raise RuntimeError('CPU container release is unverified')
                            if stage == 'contracts':
                                atomic_json(ROOT/stage/'complete.json', {
                                    'identity': config['identity'], 'passed': True,
                                    'log_sha256': sha_file(attempt/'worker.log'), 'completed_at': now(),
                                })
                        else:
                            assert_gpu_start_allowed()
                            monitor.wait(gpu=True)
                            assert_gpu_start_allowed()
                            job.update(stage=stage, revision=REV, model_revision=REV,
                                       model_path=str(MODEL), execution_dir=str(EXECUTION), gpu=True)
                            atomic_json(path, job)
                            set_status(stage + '_running', identity=config['identity'], lease_path=str(monitor.path))
                            with installed(guard, EXECUTION/(stage + '_gpu_release.json'),
                                           lambda: guard.guard.running_allowed(monitor.state)):
                                assert_gpu_start_allowed()
                                attempt = guard.run_gpu_container(monitor,
                                    ['python3', '-m', 'moe_am.local_prefetch_13g_worker_v2', '--job', str(path)],
                                    label='local-prefetch-13g-v2-' + stage)
                            release = read_json(attempt/'release.json')
                            if (not release.get('released')
                                    or not release.get('gpu_release', {}).get('verified')):
                                raise RuntimeError('GPU release is unverified')
                        if not completed(stage, config):
                            raise RuntimeError('Worker receipt missing: ' + stage)
                        break
                    except BusinessBusy:
                        monitor.rearm()
            set_status('complete' if requested == 'run' else requested + '_complete', identity=config['identity'])
    except BaseException as error:
        set_status('stopped_error', identity=config['identity'], error=repr(error))
        raise
    finally:
        dali_accuracy.ROOT, dali_accuracy.EXECUTION, dali_accuracy.LIMIT = old


def status():
    path = ROOT/'status.json'
    value = read_json(path) if path.exists() else {'schema': SCHEMA, 'phase': 'not_started'}
    value.update(prior_gpu_barrier_present=prior_gpu_barrier_present(),
                 prior_gpu_barrier=str(PRIOR_GPU_BARRIER))
    for stage in GPU_STAGES:
        value[stage + '_trials_complete'] = len(list((ROOT/stage/'requests').glob('*/complete.json')))
    print(json.dumps(value, ensure_ascii=False))
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('audit', 'run', 'status', 'report-worker', *STAGES))
    parser.add_argument('--job')
    args = parser.parse_args()
    if args.command == 'status':
        status()
    elif args.command == 'audit':
        audit()
    elif args.command == 'report-worker':
        if not args.job:
            parser.error('report-worker requires --job')
        report_worker(args.job)
    else:
        if args.command in GPU_STAGES:
            assert_gpu_start_allowed()
        EXECUTION.mkdir(parents=True, exist_ok=True)
        with (EXECUTION/'controller.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.command)


if __name__ == '__main__':
    main()
