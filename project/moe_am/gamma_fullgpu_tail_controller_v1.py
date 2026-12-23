"""Independent full-GPU reproduction of rare prediction-start stalls.

The user-authorized full-GPU placement supersedes the prior 13G target for
this experiment only.  All old sources/results remain read-only; platform GPU
priority, one GPU worker, resource limits and result budgets remain unchanged.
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
from . import gamma_async_system as prior
from .gamma_async_report import frozen_schedule

ROOT = Path('/opt/moe/data/results/gamma_fullgpu_tail_v1')
EXECUTION = Path('/opt/moe/data/execution/gamma_fullgpu_tail_v1')
PROJECT = Path('/opt/moe/project')
SCHEMA = 'gamma-fullgpu-tail-v1'
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
STAGES = ('smoke', 'reproduce', 'diagnose')
RUN_LIMIT = 512 << 20
TESTS = ('tests.test_gamma_fullgpu_tail_controller_v1', 'tests.test_gamma_fullgpu_tail_v1',
         'tests.test_gamma_fullgpu_tail_telemetry_v1')
NEW_SOURCES = ('moe_am/gamma_fullgpu_tail_controller_v1.py', 'moe_am/gamma_fullgpu_exit_guard_v3.py',
               'moe_am/gamma_fullgpu_tail_v1.py', 'moe_am/gamma_fullgpu_tail_telemetry_v1.py',
               'tests/test_gamma_fullgpu_tail_controller_v1.py', 'tests/test_gamma_fullgpu_tail_v1.py',
               'tests/test_gamma_fullgpu_tail_telemetry_v1.py')
_bound = False


def protocol():
    from .gamma_fullgpu_tail_v1 import protocol as worker_protocol
    return json.loads(json.dumps(worker_protocol(), sort_keys=True, allow_nan=False))


def sources():
    receipt = prior._verify_contract_receipt()
    values = dict(receipt['sources'])
    for name in ('extra_live', 'extra_full_devices'):
        extra = read_json(prior.ROOT/'receipts'/(name+'.json'))
        if extra.get('passed') is not True or extra.get('skipped') != 0:
            raise ValueError('Previous scientific contracts incomplete: '+name)
        for path, wanted in extra['sources'].items():
            if path in values and values[path] != wanted:
                raise ValueError('Previous scientific source identities conflict: '+path)
            values[path] = wanted
    for name in NEW_SOURCES:
        path = PROJECT/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing full-GPU source: '+name)
        values[name] = sha_file(path)
    for name, wanted in values.items():
        path = PROJECT/name
        if path.is_symlink() or not path.is_file() or sha_file(path) != wanted:
            raise ValueError('Reused or new source changed: '+name)
    return dict(sorted(values.items()))


def prior_bindings():
    contract = prior._verify_contract_receipt()
    identity = contract['identity']
    if (prior._check_gpu_result('fixed_gpu', identity) is None
            or prior._check_gpu_result('full_devices', identity) is None
            or prior._live_complete('request', identity) is None):
        raise ValueError('Complete original accuracy and 75-trial references required')
    paths = [prior.ROOT/'system_config.json', prior.ROOT/'reuse_and_resource_audit.json',
             prior.ROOT/'receipts/contracts.json', prior.ROOT/'receipts/extra_live.json',
             prior.ROOT/'receipts/extra_full_devices.json', prior.ROOT/'request/complete.json',
             prior.ROOT/'accuracy/fixed_gpu/complete.json', prior.ROOT/'accuracy/full_devices/complete.json',
             Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/source_manifest.json'),
             Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/run_config.json')]
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError('Unsafe or missing original model/data evidence')
    return {'source_identity': identity, 'files': {str(path): sha_file(path) for path in paths}}


@contextlib.contextmanager
def bound_guard_namespace():
    global _bound
    from . import gamma_async_guard as guard
    if _bound:
        raise RuntimeError('Nested full-GPU guard binding forbidden')
    original = guard.OUTPUT, guard.EXECUTION, guard.RUN_LIMIT
    if original[0].name != 'deepseek_gamma_async_system_v1' or original[1].name != 'deepseek_gamma_async_system_v1':
        raise RuntimeError('Original guard identity changed')
    _bound = True
    guard.OUTPUT, guard.EXECUTION, guard.RUN_LIMIT = ROOT, EXECUTION, RUN_LIMIT
    try:
        yield guard
    finally:
        guard.OUTPUT, guard.EXECUTION, guard.RUN_LIMIT = original
        _bound = False


def run_budget(*, additional=0):
    with bound_guard_namespace() as guard:
        return guard.run_budget(output=ROOT, execution=EXECUTION, additional=additional)


def status(phase, **extra):
    value = {'schema': SCHEMA, 'phase': phase, 'updated_at': now(), **extra}
    atomic_json(ROOT/'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def verify_contract():
    value = read_json(ROOT/'receipts/contracts.json')
    config = read_json(ROOT/'system_config.json')
    if (value.get('passed') is not True or value.get('skipped') != 0 or value.get('sources') != sources()
            or value.get('prior') != prior_bindings() or value.get('config_sha256') != sha_file(ROOT/'system_config.json')
            or config.get('identity') != value.get('identity') or config.get('protocol') != protocol()
            or config.get('frozen_schedule') != frozen_schedule()
            or config.get('model_placement') != 'all native model parameters CUDA; no CPU offload or LRU'
            or config.get('gpu_memory_policy') != 'original full GPU; no 13G target or allocator limit'):
        raise ValueError('Full-GPU source, protocol or placement contract changed')
    for name, wanted in value['sources'].items():
        path = ROOT/'source_snapshot'/name
        if path.is_symlink() or not path.is_file() or sha_file(path) != wanted:
            raise ValueError('Full-GPU source snapshot changed: '+name)
    for key in ('test_log', 'attempt_complete', 'release'):
        path = Path(value[key])
        if path.is_symlink() or not path.is_file() or sha_file(path) != value.get(key+'_sha256'):
            raise ValueError('Full-GPU contract evidence changed')
    return value


def verify_config(job):
    fields = {'stage', 'gpu', 'identity', 'model_path', 'model_revision', 'lease_path',
              'output_dir', 'execution_dir', 'run_config_path'}
    if (not isinstance(job, dict) or set(job) != fields or job.get('stage') not in STAGES
            or job.get('gpu') is not True or job.get('model_revision') != REVISION
            or ROOT.is_symlink() or EXECUTION.is_symlink()):
        raise ValueError('Expected canonical full-GPU diagnosis job without overrides')
    for key, expected in (('model_path', MODEL), ('output_dir', ROOT), ('execution_dir', EXECUTION),
                          ('run_config_path', ROOT/'system_config.json')):
        if (not isinstance(job.get(key), str) or not Path(job[key]).is_absolute()
                or Path(job[key]).is_symlink() or Path(job[key]).resolve() != expected.resolve()):
            raise ValueError('Full-GPU worker path differs: '+key)
    lease = Path(job.get('lease_path', ''))
    if (not isinstance(job.get('lease_path'), str) or not lease.is_absolute() or lease.is_symlink()
            or not lease.is_file() or lease.resolve().parent != (EXECUTION/'guard/leases').resolve()):
        raise ValueError('Full-GPU worker lease is not bound')
    receipt = verify_contract()
    config = read_json(ROOT/'system_config.json')
    if config.get('identity') != job.get('identity') or job.get('identity') != receipt['identity']:
        raise ValueError('Full-GPU worker identity differs')
    return config


def verify_stage(stage, identity):
    if stage not in STAGES:
        raise ValueError('Unknown full-GPU stage')
    marker = ROOT/stage/'complete.json'
    if not marker.exists():
        return None
    if marker.is_symlink() or not marker.is_file():
        raise ValueError('Unsafe full-GPU stage receipt')
    value = read_json(marker)
    if (value.get('passed') is not True or value.get('stage') != stage or value.get('identity') != identity
            or not isinstance(value.get('outputs'), dict) or not value['outputs']):
        raise ValueError('Full-GPU stage identity or outputs differ')
    for rel, wanted in value['outputs'].items():
        if not isinstance(rel, str) or Path(rel).is_absolute():
            raise ValueError('Unsafe full-GPU output path')
        path = ROOT/rel
        if (path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()) or not path.is_file()
                or sha_file(path) != wanted):
            raise ValueError('Full-GPU output missing or changed: '+rel)
    return value


def verify_controller(stage, identity):
    marker = ROOT/'receipts'/(stage+'.json')
    if not marker.exists():
        return None
    value = read_json(marker)
    if (value.get('passed') is not True or value.get('stage') != stage or value.get('identity') != identity
            or value.get('stage_sha256') != sha_file(ROOT/stage/'complete.json')):
        raise ValueError('Full-GPU controller receipt differs')
    attempt = Path(value.get('attempt', ''))
    if (attempt.is_symlink() or not attempt.is_dir()
            or not attempt.resolve().is_relative_to((EXECUTION/'guard/attempts').resolve())):
        raise ValueError('Unsafe full-GPU guard attempt')
    for key, name in (('attempt_sha256', 'complete.json'), ('release_sha256', 'release.json')):
        path = attempt/name
        if path.is_symlink() or not path.is_file() or sha_file(path) != value.get(key):
            raise ValueError('Full-GPU guard evidence changed')
    complete, release = read_json(attempt/'complete.json'), read_json(attempt/'release.json')
    if (complete.get('passed') is not True or complete.get('GPU') is not True or complete.get('exit_code') != 0
            or complete.get('business_revoked') is not False or release.get('released') is not True
            or release.get('gpu_release', {}).get('verified') is not True
            or release.get('gpu_release', {}).get('remaining_owned_gpu') != []):
        raise ValueError('Full-GPU guard success or GPU release unverified')
    return value


def prepare():
    assert_host_io_cap()
    if ROOT.is_symlink() or EXECUTION.is_symlink():
        raise ValueError('Unsafe full-GPU output directory')
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'receipts/contracts.json').exists():
            return verify_contract()
        frozen, old, plan = sources(), prior_bindings(), protocol()
        for name, wanted in frozen.items():
            path = ROOT/'source_snapshot'/name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if path.is_symlink() or sha_file(path) != wanted:
                    raise ValueError('Existing full-GPU snapshot differs')
            else:
                shutil.copy2(PROJECT/name, path)
        count = unittest.defaultTestLoader.loadTestsFromNames(TESTS).countTestCases()
        if count < 1:
            raise ValueError('Empty full-GPU contract suite')
        config = {'schema': SCHEMA, 'model_path': str(MODEL), 'model_revision': REVISION,
                  'source_identity': old['source_identity'], 'protocol': plan, 'frozen_schedule': frozen_schedule(),
                  'model_placement': 'all native model parameters CUDA; no CPU offload or LRU',
                  'gpu_memory_policy': 'original full GPU; no 13G target or allocator limit',
                  'dtype': 'bfloat16', 'batch_size': 1, 'seed': 17, 'max_new_tokens': 65,
                  'target_layers': list(range(2, 27)), 'CPU_quota': 4, 'host_memory_limit_bytes': 64 << 30,
                  'results_budget_bytes': 24 << 30, 'disk_reserve_bytes': 20 << 30, 'new_run_budget_bytes': RUN_LIMIT,
                  'prior': old, 'run_default_stages': ['smoke', 'reproduce'],
                  'guard_policy': 'new v3 <=1s exact-CID terminal reinspection with fresh business checks; original release required'}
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
                        attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=', 'python3', '-m',
                            'unittest', '-v', *TESTS], label='gamma-fullgpu-tail-contracts')
                        break
                    except BusinessBusy:
                        monitor.rearm()
                if frozen != sources() or old != prior_bindings() or plan != protocol():
                    raise ValueError('Full-GPU inputs changed during contracts')
                log = attempt/'worker.log'
                receipt = prior._contract_log(log.read_text(), count)
                receipt.update(identity=identity, sources=frozen, prior=old, test_log=str(log), test_log_sha256=sha_file(log),
                    attempt_complete=str(attempt/'complete.json'), attempt_complete_sha256=sha_file(attempt/'complete.json'),
                    release=str(attempt/'release.json'), release_sha256=sha_file(attempt/'release.json'), completed_at=now())
                atomic_json(ROOT/'system_config.json', config)
                receipt['config_sha256'] = sha_file(ROOT/'system_config.json')
                atomic_json(ROOT/'receipts/contracts.json', receipt)
                status('contracts_complete', identity=identity)
                return receipt


def run_phase(stage):
    from .gamma_fullgpu_exit_guard_v3 import installed
    assert_host_io_cap()
    if stage not in STAGES:
        raise ValueError('Unknown full-GPU stage')
    contract = verify_contract()
    identity = contract['identity']
    previous = {'reproduce': 'smoke', 'diagnose': 'reproduce'}.get(stage)
    if previous and (verify_stage(previous, identity) is None or verify_controller(previous, identity) is None):
        raise ValueError('Prior full-GPU worker and guard success required: '+previous)
    existing = verify_stage(stage, identity)
    if existing is not None:
        if verify_controller(stage, identity) is None:
            raise RuntimeError('Full-GPU worker complete without guard success; independent review required')
        return existing
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with bound_guard_namespace() as guard:
            with guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
                configure(monitor, ROOT, MODEL)
                while True:
                    verify_contract()
                    guard.run_budget(output=ROOT, execution=EXECUTION, additional=32 << 20)
                    status('waiting_'+stage, identity=identity, lease_path=str(monitor.path))
                    monitor.wait(gpu=True)
                    job = {'stage': stage, 'gpu': True, 'identity': identity, 'model_path': str(MODEL),
                           'model_revision': REVISION, 'lease_path': str(monitor.path), 'output_dir': str(ROOT),
                           'execution_dir': str(EXECUTION), 'run_config_path': str(ROOT/'system_config.json')}
                    path = EXECUTION/'jobs'/(stage+'.json')
                    atomic_json(path, job)
                    try:
                        status(stage+'_running', identity=identity, lease_path=str(monitor.path))
                        with installed(guard, EXECUTION/('exit_recheck_'+stage+'.json'),
                                       lambda: guard.guard.running_allowed(monitor.state)):
                            attempt = guard.run_gpu_container(monitor, ['env', '-u', 'OMP_WAIT_POLICY', 'python', '-m',
                                'moe_am.gamma_fullgpu_tail_v1', '--job', str(path)], label='gamma-fullgpu-tail-'+stage)
                        break
                    except BusinessBusy:
                        if verify_stage(stage, identity) is not None:
                            raise RuntimeError('Preempted full-GPU worker committed; independent review required')
                        monitor.rearm()
                    except BaseException as error:
                        status('stopped_error', identity=identity, stage=stage, error=repr(error))
                        raise
                verify_contract()
                result = verify_stage(stage, identity)
                if result is None:
                    raise ValueError('Full-GPU worker did not commit')
                atomic_json(ROOT/'receipts'/(stage+'.json'), {'passed': True, 'stage': stage, 'identity': identity,
                    'stage_sha256': sha_file(ROOT/stage/'complete.json'), 'attempt': str(attempt),
                    'attempt_sha256': sha_file(attempt/'complete.json'), 'release_sha256': sha_file(attempt/'release.json'),
                    'completed_at': now()})
                verify_controller(stage, identity)
                status(stage+'_complete', identity=identity)
                return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'smoke', 'reproduce', 'diagnose', 'run', 'status'))
    cmd = parser.parse_args().command
    if cmd == 'status':
        value = read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase': 'not_started'}
    elif cmd == 'prepare':
        value = prepare()
    elif cmd in STAGES:
        value = run_phase(cmd)
    else:
        prepare()
        run_phase('smoke')
        value = run_phase('reproduce')
    print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
