"""Independent guarded diagnosis of rare gamma prediction-start delays.

This controller freezes a new diagnostic identity.  Existing worker, model,
trace and guard evidence are read-only.  The GPU limit is the user-accepted
finite-frequency 13e9-byte target, not an instantaneous hard-cap guarantee.
An outer guard failure is never converted into success by a worker receipt.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
from pathlib import Path
import shutil
import unittest

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from .c4_guarded_docker_v1 import run_cpu_container
from .history_prediction import configure
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from .local_single_pipeline import MODEL
from . import gamma_13g_system_v2 as prior

ROOT = Path('/opt/moe/data/results/gamma_tail_diagnosis_v1')
EXECUTION = Path('/opt/moe/data/execution/gamma_tail_diagnosis_v1')
PROJECT = Path('/opt/moe/project')
SCHEMA = 'gamma-tail-diagnosis-v1'
REVISION = prior.REVISION
RUN_LIMIT = 512 << 20
TESTS = ('tests.test_gamma_tail_controller_v1', 'tests.test_gamma_tail_diagnosis_v1')
NEW_SOURCES = ('moe_am/gamma_tail_controller_v1.py', 'moe_am/gamma_tail_diagnosis_v1.py',
               'tests/test_gamma_tail_controller_v1.py', 'tests/test_gamma_tail_diagnosis_v1.py')
_bound = False


@contextlib.contextmanager
def bound_guard_namespace():
    """Bind only this process's guard output identity and narrower disk cap.

    Guard logic, GPU process tracking, launch lock, resource caps and platform
    visibility are unchanged.  The known exit/cgroup race remains fail-closed.
    """
    global _bound
    from . import gamma_async_guard as guard
    if _bound:
        raise RuntimeError('Nested or concurrent diagnostic guard binding forbidden')
    original = guard.OUTPUT, guard.EXECUTION, guard.RUN_LIMIT
    if (original[0].name != 'deepseek_gamma_async_system_v1'
            or original[1].name != 'deepseek_gamma_async_system_v1'):
        raise RuntimeError('Original guard identity changed')
    _bound = True
    guard.OUTPUT, guard.EXECUTION, guard.RUN_LIMIT = ROOT, EXECUTION, RUN_LIMIT
    try:
        yield guard
    finally:
        guard.OUTPUT, guard.EXECUTION, guard.RUN_LIMIT = original
        _bound = False


def protocol():
    from .gamma_tail_diagnosis_v1 import protocol as worker_protocol
    value = worker_protocol()
    # JSON round-trip prevents mutable or non-serializable worker settings.
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def sources():
    values = prior._sources()
    for name in NEW_SOURCES:
        path = PROJECT / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing diagnostic source: ' + name)
        values[name] = sha_file(path)
    return dict(sorted(values.items()))


def prior_bindings():
    """Pin the already accepted source/model/trace manifests, without copying."""
    contract = prior._verify_contract()
    paths = [prior.ROOT / 'system_config.json', prior.ROOT / 'receipts/contracts.json',
             prior.ROOT / 'request/complete.json', prior.ROOT / 'recovery/request_audit.json',
             prior.PRIOR_GAMMA / 'reuse_and_resource_audit.json',
             Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/source_manifest.json'),
             Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/run_config.json'),
             Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/evaluation/complete.json')]
    bindings = {}
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing existing diagnostic input: ' + str(path))
        bindings[str(path)] = sha_file(path)
    request = read_json(prior.ROOT / 'request/complete.json')
    recovery = read_json(prior.ROOT / 'recovery/request_audit.json')
    if (request.get('passed') is not True or request.get('identity') != contract['identity']
            or recovery.get('passed') is not True or recovery.get('identity') != contract['identity']
            or recovery.get('host_guard', {}).get('gpu_release_verified') is not True
            or recovery.get('host_guard', {}).get('current_owned_gpu_processes') != []):
        raise ValueError('Previous request/recovery identity or GPU release differs')
    return {'v2_identity': contract['identity'], 'files': bindings,
            'prior_outer_guard_passed': recovery['host_guard']['outer_guard_attempt_passed'],
            'prior_outer_guard_error': recovery['host_guard']['outer_guard_error'],
            'limitation': 'Prior failed outer guard is retained; independent output audit is not guard success.'}


def _snapshot(values):
    for name, wanted in values.items():
        dest = ROOT / 'source_snapshot' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.is_symlink() or sha_file(dest) != wanted:
                raise ValueError('Diagnostic source snapshot changed: ' + name)
        else:
            shutil.copy2(PROJECT / name, dest)
        if sha_file(dest) != wanted:
            raise ValueError('Source snapshot copy differs: ' + name)


def status(phase, **extra):
    value = {'schema': SCHEMA, 'phase': phase, 'updated_at': now(), **extra}
    atomic_json(ROOT / 'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def verify_contract():
    value = read_json(ROOT / 'receipts/contracts.json')
    config = read_json(ROOT / 'system_config.json')
    if (value.get('passed') is not True or value.get('skipped') != 0
            or value.get('sources') != sources() or value.get('prior') != prior_bindings()
            or value.get('config_sha256') != sha_file(ROOT / 'system_config.json')
            or config.get('identity') != value.get('identity')
            or config.get('diagnostic_protocol') != protocol()):
        raise ValueError('Diagnostic contract, protocol or prior identity changed')
    for name, wanted in value['sources'].items():
        path = ROOT / 'source_snapshot' / name
        if path.is_symlink() or not path.is_file() or sha_file(path) != wanted:
            raise ValueError('Diagnostic snapshot changed: ' + name)
    for key in ('test_log', 'attempt_complete', 'release'):
        path = Path(value[key])
        if path.is_symlink() or not path.is_file() or sha_file(path) != value.get(key + '_sha256'):
            raise ValueError('Diagnostic contract evidence changed: ' + key)
    return value


def run_budget(*, additional=0):
    """Worker-side canonical budget check with the narrower diagnostic cap."""
    with bound_guard_namespace() as guard:
        return guard.run_budget(output=ROOT, execution=EXECUTION, additional=additional)


def verify_config(job):
    """Reject unbound worker overrides before model or CUDA initialization."""
    allowed = {'stage', 'gpu', 'identity', 'model_path', 'model_revision',
               'lease_path', 'output_dir', 'execution_dir', 'run_config_path'}
    if (not isinstance(job, dict) or set(job) != allowed or job.get('stage') != 'diagnose'
            or job.get('gpu') is not True or job.get('model_revision') != REVISION
            or not isinstance(job.get('identity'), str) or not job['identity']
            or ROOT.is_symlink() or EXECUTION.is_symlink()):
        raise ValueError('Expected the canonical guarded diagnostic job without overrides')
    for key, expected in (('model_path', MODEL), ('output_dir', ROOT),
                          ('execution_dir', EXECUTION), ('run_config_path', ROOT / 'system_config.json')):
        if (not isinstance(job.get(key), str) or not Path(job[key]).is_absolute()
                or Path(job[key]).is_symlink() or Path(job[key]).resolve() != expected.resolve()):
            raise ValueError('Diagnostic worker path differs: ' + key)
    lease = Path(job.get('lease_path', ''))
    if (not isinstance(job.get('lease_path'), str) or not lease.is_absolute()
            or lease.is_symlink() or not lease.is_file()
            or lease.resolve().parent != (EXECUTION / 'guard/leases').resolve()
            or lease.suffix != '.json'):
        raise ValueError('Diagnostic worker lease is not bound to this execution')
    contract = verify_contract()
    config = read_json(ROOT / 'system_config.json')
    if (job['identity'] != contract['identity'] or config.get('identity') != job['identity']
            or config.get('schema') != SCHEMA or config.get('model_revision') != REVISION
            or Path(config.get('model_path', '')).resolve() != MODEL.resolve()
            or config.get('diagnostic_protocol') != protocol()):
        raise ValueError('Diagnostic worker configuration differs from its contract')
    return config


def verify_stage(identity):
    marker = ROOT / 'diagnose/complete.json'
    if not marker.exists():
        return None
    if marker.is_symlink() or not marker.is_file():
        raise ValueError('Unsafe diagnostic stage receipt')
    value = read_json(marker)
    if (value.get('passed') is not True or value.get('stage') != 'diagnose'
            or value.get('identity') != identity or not isinstance(value.get('outputs'), dict)
            or not value['outputs']):
        raise ValueError('Diagnostic stage identity or outputs differ')
    prior.validate_memory_policy(value.get('memory_policy'))
    for rel, wanted in value['outputs'].items():
        if not isinstance(rel, str) or Path(rel).is_absolute():
            raise ValueError('Unsafe diagnostic output path')
        path = ROOT / rel
        if (path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve())
                or not path.is_file() or sha_file(path) != wanted):
            raise ValueError('Diagnostic output missing, unsafe or changed: ' + rel)
    return value


def verify_controller(identity):
    marker = ROOT / 'receipts/diagnose.json'
    if not marker.exists():
        return None
    value = read_json(marker)
    if (value.get('passed') is not True or value.get('stage') != 'diagnose'
            or value.get('identity') != identity
            or value.get('stage_sha256') != sha_file(ROOT / 'diagnose/complete.json')):
        raise ValueError('Diagnostic controller receipt differs')
    attempt = Path(value.get('attempt', ''))
    if (attempt.is_symlink() or not attempt.is_dir()
            or not attempt.resolve().is_relative_to((EXECUTION / 'guard/attempts').resolve())):
        raise ValueError('Unsafe diagnostic guard attempt')
    for key, name in (('attempt_sha256', 'complete.json'), ('release_sha256', 'release.json')):
        path = attempt / name
        if path.is_symlink() or not path.is_file() or sha_file(path) != value.get(key):
            raise ValueError('Diagnostic guard evidence changed')
    complete, release = read_json(attempt / 'complete.json'), read_json(attempt / 'release.json')
    if (complete.get('passed') is not True or complete.get('GPU') is not True
            or complete.get('exit_code') != 0 or complete.get('business_revoked') is not False
            or release.get('released') is not True
            or release.get('gpu_release', {}).get('verified') is not True
            or release.get('gpu_release', {}).get('remaining_owned_gpu') != []):
        raise ValueError('Diagnostic guard success or GPU release is unverified')
    return value


def prepare():
    from .gamma_async_system import _contract_log
    assert_host_io_cap()
    if ROOT.is_symlink() or EXECUTION.is_symlink():
        raise ValueError('Unsafe diagnostic experiment directory')
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT / 'receipts/contracts.json').exists():
            return verify_contract()
        frozen, old_inputs, plan = sources(), prior_bindings(), protocol()
        _snapshot(frozen)
        count = unittest.defaultTestLoader.loadTestsFromNames(TESTS).countTestCases()
        if count < 1:
            raise ValueError('Empty diagnostic contract suite')
        config = {'schema': SCHEMA, 'model_path': str(MODEL), 'model_revision': REVISION,
                  'dtype': 'bfloat16', 'batch_size': 1, 'seed': 17,
                  'diagnostic_protocol': plan,
                  'memory_plan': {'sampled_target_bytes': 13_000_000_000,
                                  'allocator_limit_bytes': 11_000_000_000,
                                  'external_context_reserve_bytes': 2_000_000_000,
                                  'hard_process_limit': False},
                  'resource_policy': 'unchanged pinned image; 4 CPU/64 GiB; platform GPU priority; 60s idle; original I/O limits',
                  'new_run_budget_bytes': RUN_LIMIT, 'results_budget_bytes': 24 << 30,
                  'disk_reserve_bytes': 20 << 30, 'prior': old_inputs,
                  'prior_sources_sha256': frozen,
                  'guard_failure_policy': 'retain failed attempt; no worker-only success or implicit retry'}
        identity = digest({'config': config, 'sources': frozen, 'tests': TESTS, 'test_count': count})
        config['identity'] = identity
        with bound_guard_namespace() as guard:
            guard.run_budget(output=ROOT, execution=EXECUTION, additional=32 << 20)
            with guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
                configure(monitor, ROOT, MODEL)
                while True:
                    status('waiting_contracts', identity=identity, lease_path=str(monitor.path))
                    monitor.wait(gpu=False)
                    try:
                        attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=', 'python3',
                            '-m', 'unittest', '-v', *TESTS], label='gamma-tail-contracts')
                        break
                    except BusinessBusy:
                        monitor.rearm()
                if frozen != sources() or old_inputs != prior_bindings() or plan != protocol():
                    raise ValueError('Diagnostic inputs changed during contracts')
                log = attempt / 'worker.log'
                receipt = _contract_log(log.read_text(), count)
                receipt.update(identity=identity, sources=frozen, prior=old_inputs, modules=list(TESTS),
                               test_log=str(log), test_log_sha256=sha_file(log),
                               attempt_complete=str(attempt / 'complete.json'),
                               attempt_complete_sha256=sha_file(attempt / 'complete.json'),
                               release=str(attempt / 'release.json'), release_sha256=sha_file(attempt / 'release.json'),
                               completed_at=now())
                guard.run_budget(output=ROOT, execution=EXECUTION, additional=1 << 20)
                atomic_json(ROOT / 'system_config.json', config)
                receipt['config_sha256'] = sha_file(ROOT / 'system_config.json')
                atomic_json(ROOT / 'receipts/contracts.json', receipt)
                status('contracts_complete', identity=identity)
                return receipt


def run():
    assert_host_io_cap()
    contract = verify_contract()
    identity = contract['identity']
    existing = verify_stage(identity)
    if existing is not None:
        if verify_controller(identity) is None:
            raise RuntimeError('Worker complete without verified guard success; independent audit required, do not rerun')
        return existing
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with bound_guard_namespace() as guard:
            with guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
                configure(monitor, ROOT, MODEL)
                while True:
                    verify_contract()
                    guard.run_budget(output=ROOT, execution=EXECUTION, additional=32 << 20)
                    status('waiting_diagnose', identity=identity, lease_path=str(monitor.path))
                    monitor.wait(gpu=True)
                    job = {'stage': 'diagnose', 'gpu': True, 'identity': identity,
                           'model_path': str(MODEL), 'model_revision': REVISION,
                           'lease_path': str(monitor.path), 'output_dir': str(ROOT),
                           'execution_dir': str(EXECUTION), 'run_config_path': str(ROOT / 'system_config.json')}
                    job_path = EXECUTION / 'jobs/diagnose.json'
                    atomic_json(job_path, job)
                    try:
                        status('diagnose_running', identity=identity, lease_path=str(monitor.path))
                        attempt = guard.run_gpu_container(monitor, ['python', '-m',
                            'moe_am.gamma_tail_diagnosis_v1', '--job', str(job_path)], label='gamma-tail-diagnose')
                        break
                    except BusinessBusy:
                        if verify_stage(identity) is not None:
                            raise RuntimeError('Preempted worker committed; require independent review instead of retry')
                        monitor.rearm()
                    except BaseException as error:
                        status('stopped_error', identity=identity, error=repr(error),
                               limitation='Guard failure retained; any worker output needs independent audit')
                        raise
                verify_contract()
                result = verify_stage(identity)
                if result is None:
                    raise ValueError('Diagnostic worker did not commit required stage receipt')
                receipt = {'passed': True, 'stage': 'diagnose', 'identity': identity,
                           'stage_sha256': sha_file(ROOT / 'diagnose/complete.json'),
                           'attempt': str(attempt), 'attempt_sha256': sha_file(attempt / 'complete.json'),
                           'release_sha256': sha_file(attempt / 'release.json'),
                           'memory_policy': result.get('memory_policy'), 'completed_at': now()}
                atomic_json(ROOT / 'receipts/diagnose.json', receipt)
                verify_controller(identity)
                status('diagnose_complete', identity=identity)
                return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'status'))
    cmd = parser.parse_args().command
    if cmd == 'status':
        value = read_json(ROOT / 'status.json') if (ROOT / 'status.json').is_file() else {'phase': 'not_started'}
    elif cmd == 'prepare':
        value = prepare()
    else:
        prepare()
        value = run()
    print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
