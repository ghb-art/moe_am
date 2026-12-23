"""Guarded two-process OpenMP-wait-policy diagnosis on unchanged gamma prediction.

The process-local OpenMP waiting policy is the only treatment.  Default and
PASSIVE each run in a fresh GPU worker at the same four-thread CPU quota and
13e9-byte sampled GPU target.  No platform setting or old source is changed.
The libgomp spinning/quota explanation is a hypothesis, not a preset result.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import gc
import json
import os
from pathlib import Path
import shutil
import threading
import time
import unittest
import uuid

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .c4_guarded_docker_v1 import run_cpu_container
from .history_prediction import configure
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from .local_single_pipeline import MODEL
from . import gamma_tail_controller_v1 as source

ROOT = Path('/opt/moe/data/results/gamma_tail_wait_policy_v1')
EXECUTION = Path('/opt/moe/data/execution/gamma_tail_wait_policy_v1')
PROJECT = Path('/opt/moe/project')
SCHEMA = 'gamma-tail-openmp-wait-policy-v1'
REVISION = source.REVISION
POLICIES = ('default', 'passive')
REQUESTS = ('gsm8k:test:642', 'gsm8k:test:426')
RUN_LIMIT = 512 << 20
TESTS = ('tests.test_gamma_tail_wait_policy_v1',)
NEW_SOURCES = ('moe_am/gamma_tail_wait_policy_v1.py', 'tests/test_gamma_tail_wait_policy_v1.py')
_bound = False


def protocol():
    return {'policies': list(POLICIES), 'requests': list(REQUESTS), 'rounds': 3,
            'method': 'B-S', 'max_new_tokens': 65, 'warmup_new_tokens': 9, 'seed': 17,
            'omp_threads': 4, 'blas_threads': 4, 'torch_threads': 4,
            'treatment': 'fresh worker with absent OMP_WAIT_POLICY versus PASSIVE, before Torch/OpenMP import',
            'gc': 'unchanged automatic GC; callbacks observe only; no explicit collect, disable or threshold change',
            'resource_sample_seconds': .02, 'long_event_threshold_ns': 10_000_000,
            'scope': 'two independent sequential worker diagnostics, not a randomized process crossover or production benchmark'}


def policy_argv(policy, job_path):
    if policy not in POLICIES:
        raise ValueError('Unknown diagnostic OpenMP policy')
    prefix = ['env', '-u', 'OMP_WAIT_POLICY'] if policy == 'default' else ['env', 'OMP_WAIT_POLICY=PASSIVE']
    return [*prefix, 'python', '-m', 'moe_am.gamma_tail_wait_policy_v1', 'worker', '--job', str(job_path)]


def validate_policy_environment(policy, environ):
    if policy not in POLICIES:
        raise ValueError('Unknown diagnostic OpenMP policy')
    actual = environ.get('OMP_WAIT_POLICY')
    if (policy == 'default' and actual is not None) or (policy == 'passive' and actual != 'PASSIVE'):
        raise ValueError('Worker OpenMP wait policy differs before Torch import')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        if environ.get(name) != '4':
            raise ValueError('Existing four-thread budget changed: ' + name)
    return {name: environ.get(name) for name in ('OMP_WAIT_POLICY', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}


@contextlib.contextmanager
def bound_guard_namespace():
    global _bound
    from . import gamma_async_guard as guard
    if _bound:
        raise RuntimeError('Nested wait-policy guard binding forbidden')
    original = guard.OUTPUT, guard.EXECUTION, guard.RUN_LIMIT
    if original[0].name != 'deepseek_gamma_async_system_v1' or original[1].name != 'deepseek_gamma_async_system_v1':
        raise RuntimeError('Original guard namespace changed')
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


def sources():
    values = source.sources()
    for name in NEW_SOURCES:
        path = PROJECT / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing wait-policy source: ' + name)
        values[name] = sha_file(path)
    return dict(sorted(values.items()))


def prior_bindings():
    contract = source.verify_contract()
    stage = source.verify_stage(contract['identity'])
    controller = source.verify_controller(contract['identity'])
    if stage is None or controller is None:
        raise ValueError('Completed gamma-tail diagnosis and verified outer guard required')
    paths = (source.ROOT/'system_config.json', source.ROOT/'receipts/contracts.json',
             source.ROOT/'diagnose/complete.json', source.ROOT/'receipts/diagnose.json')
    return {'tail_identity': contract['identity'], 'files': {str(p): sha_file(p) for p in paths},
            'source_model_and_traces': source.prior_bindings()}


def _snapshot(values):
    for name, wanted in values.items():
        dest = ROOT/'source_snapshot'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.is_symlink() or sha_file(dest) != wanted:
                raise ValueError('Wait-policy snapshot changed: ' + name)
        else:
            shutil.copy2(PROJECT/name, dest)
        if sha_file(dest) != wanted:
            raise ValueError('Wait-policy snapshot copy differs: ' + name)


def status(phase, **extra):
    value = {'schema': SCHEMA, 'phase': phase, 'updated_at': now(), **extra}
    atomic_json(ROOT/'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def verify_contract():
    value = read_json(ROOT/'receipts/contracts.json')
    config = read_json(ROOT/'system_config.json')
    if (value.get('passed') is not True or value.get('skipped') != 0
            or value.get('sources') != sources() or value.get('prior') != prior_bindings()
            or value.get('config_sha256') != sha_file(ROOT/'system_config.json')
            or config.get('identity') != value.get('identity') or config.get('protocol') != protocol()):
        raise ValueError('Wait-policy contracts or frozen protocol changed')
    for name, wanted in value['sources'].items():
        path = ROOT/'source_snapshot'/name
        if path.is_symlink() or not path.is_file() or sha_file(path) != wanted:
            raise ValueError('Wait-policy snapshot changed: ' + name)
    for key in ('test_log', 'attempt_complete', 'release'):
        path = Path(value[key])
        if path.is_symlink() or not path.is_file() or sha_file(path) != value.get(key+'_sha256'):
            raise ValueError('Wait-policy test evidence changed: ' + key)
    return value


def verify_job(job):
    fields = {'stage', 'gpu', 'identity', 'policy', 'model_path', 'model_revision', 'lease_path',
              'output_dir', 'execution_dir', 'run_config_path'}
    if (not isinstance(job, dict) or set(job) != fields or job.get('policy') not in POLICIES
            or job.get('stage') != job.get('policy') or job.get('gpu') is not True
            or job.get('model_revision') != REVISION or ROOT.is_symlink() or EXECUTION.is_symlink()):
        raise ValueError('Expected canonical guarded wait-policy worker job')
    for key, expected in (('model_path', MODEL), ('output_dir', ROOT), ('execution_dir', EXECUTION),
                          ('run_config_path', ROOT/'system_config.json')):
        if (not isinstance(job.get(key), str) or not Path(job[key]).is_absolute()
                or Path(job[key]).is_symlink() or Path(job[key]).resolve() != expected.resolve()):
            raise ValueError('Wait-policy path differs: ' + key)
    lease = Path(job.get('lease_path', ''))
    if (not isinstance(job.get('lease_path'), str) or not lease.is_absolute() or lease.is_symlink()
            or not lease.is_file() or lease.resolve().parent != (EXECUTION/'guard/leases').resolve()):
        raise ValueError('Wait-policy lease differs')
    contract = verify_contract()
    config = read_json(ROOT/'system_config.json')
    if (job.get('identity') != contract['identity'] or config.get('identity') != job.get('identity')
            or config.get('protocol') != protocol()):
        raise ValueError('Wait-policy identity differs')
    validate_policy_environment(job['policy'], os.environ)
    return config


def verify_stage(policy, identity):
    if policy not in POLICIES:
        raise ValueError('Unknown wait-policy stage')
    marker = ROOT/policy/'complete.json'
    if not marker.exists():
        return None
    if marker.is_symlink() or not marker.is_file():
        raise ValueError('Unsafe wait-policy receipt')
    value = read_json(marker)
    if (value.get('passed') is not True or value.get('stage') != policy or value.get('policy') != policy
            or value.get('identity') != identity or not isinstance(value.get('outputs'), dict) or not value['outputs']):
        raise ValueError('Wait-policy stage identity differs')
    source.prior.validate_memory_policy(value.get('memory_policy'))
    for rel, wanted in value['outputs'].items():
        path = ROOT/rel
        if (not isinstance(rel, str) or Path(rel).is_absolute() or path.is_symlink()
                or not path.resolve().is_relative_to(ROOT.resolve()) or not path.is_file() or sha_file(path) != wanted):
            raise ValueError('Wait-policy output missing, unsafe or changed')
    return value


def verify_controller(policy, identity):
    marker = ROOT/'receipts'/(policy+'.json')
    if not marker.exists():
        return None
    value = read_json(marker)
    if (value.get('passed') is not True or value.get('stage') != policy or value.get('identity') != identity
            or value.get('stage_sha256') != sha_file(ROOT/policy/'complete.json')):
        raise ValueError('Wait-policy controller identity differs')
    attempt = Path(value.get('attempt', ''))
    if (attempt.is_symlink() or not attempt.is_dir()
            or not attempt.resolve().is_relative_to((EXECUTION/'guard/attempts').resolve())):
        raise ValueError('Unsafe wait-policy attempt')
    for key, name in (('attempt_sha256', 'complete.json'), ('release_sha256', 'release.json')):
        if sha_file(attempt/name) != value.get(key):
            raise ValueError('Wait-policy outer evidence changed')
    complete, release = read_json(attempt/'complete.json'), read_json(attempt/'release.json')
    if (complete.get('passed') is not True or complete.get('GPU') is not True
            or complete.get('exit_code') != 0 or complete.get('business_revoked') is not False
            or release.get('released') is not True or release.get('gpu_release', {}).get('verified') is not True
            or release.get('gpu_release', {}).get('remaining_owned_gpu') != []):
        raise ValueError('Wait-policy guard success or GPU release not verified')
    return value


def prepare():
    from .gamma_async_system import _contract_log
    assert_host_io_cap()
    if ROOT.is_symlink() or EXECUTION.is_symlink():
        raise ValueError('Unsafe wait-policy output directory')
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'receipts/contracts.json').exists():
            return verify_contract()
        frozen, old = sources(), prior_bindings()
        _snapshot(frozen)
        count = unittest.defaultTestLoader.loadTestsFromNames(TESTS).countTestCases()
        config = {'schema': SCHEMA, 'model_path': str(MODEL), 'model_revision': REVISION,
                  'protocol': protocol(), 'new_run_budget_bytes': RUN_LIMIT,
                  'results_budget_bytes': 24 << 30, 'disk_reserve_bytes': 20 << 30,
                  'cpu_quota': 4, 'host_memory_limit_bytes': 64 << 30,
                  'gpu_sampled_target_bytes': 13_000_000_000, 'allocator_limit_bytes': 11_000_000_000,
                  'external_context_reserve_bytes': 2_000_000_000, 'hard_process_limit': False,
                  'prior': old, 'hypothesis': 'libgomp waiting may consume CPU quota; not assumed proven'}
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
                            'unittest', '-v', *TESTS], label='gamma-wait-contracts')
                        break
                    except BusinessBusy:
                        monitor.rearm()
                if frozen != sources() or old != prior_bindings():
                    raise ValueError('Wait-policy inputs changed during contracts')
                log = attempt/'worker.log'
                result = _contract_log(log.read_text(), count)
                result.update(identity=identity, sources=frozen, prior=old, modules=list(TESTS),
                    test_log=str(log), test_log_sha256=sha_file(log), attempt_complete=str(attempt/'complete.json'),
                    attempt_complete_sha256=sha_file(attempt/'complete.json'), release=str(attempt/'release.json'),
                    release_sha256=sha_file(attempt/'release.json'), completed_at=now())
                atomic_json(ROOT/'system_config.json', config)
                result['config_sha256'] = sha_file(ROOT/'system_config.json')
                atomic_json(ROOT/'receipts/contracts.json', result)
                status('contracts_complete', identity=identity)
                return result


def run_phase(policy):
    assert_host_io_cap()
    if policy not in POLICIES:
        raise ValueError('Unknown wait-policy stage')
    contract = verify_contract()
    identity = contract['identity']
    if policy == 'passive' and (verify_stage('default', identity) is None or verify_controller('default', identity) is None):
        raise ValueError('Successful default worker and outer guard required before PASSIVE')
    old = verify_stage(policy, identity)
    if old is not None:
        if verify_controller(policy, identity) is None:
            raise RuntimeError('Worker complete without outer guard success; independent audit required')
        return old
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with bound_guard_namespace() as guard:
            with guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
                configure(monitor, ROOT, MODEL)
                while True:
                    verify_contract()
                    guard.run_budget(output=ROOT, execution=EXECUTION, additional=32 << 20)
                    status('waiting_'+policy, identity=identity, lease_path=str(monitor.path))
                    monitor.wait(gpu=True)
                    job = {'stage': policy, 'policy': policy, 'gpu': True, 'identity': identity,
                           'model_path': str(MODEL), 'model_revision': REVISION, 'lease_path': str(monitor.path),
                           'output_dir': str(ROOT), 'execution_dir': str(EXECUTION),
                           'run_config_path': str(ROOT/'system_config.json')}
                    job_path = EXECUTION/'jobs'/(policy+'.json')
                    atomic_json(job_path, job)
                    try:
                        status(policy+'_running', identity=identity, lease_path=str(monitor.path))
                        attempt = guard.run_gpu_container(monitor, policy_argv(policy, job_path), label='gamma-wait-'+policy)
                        break
                    except BusinessBusy:
                        if verify_stage(policy, identity) is not None:
                            raise RuntimeError('Preempted wait-policy worker committed; require independent audit')
                        monitor.rearm()
                    except BaseException as error:
                        status('stopped_error', identity=identity, policy=policy, error=repr(error))
                        raise
                verify_contract()
                result = verify_stage(policy, identity)
                if result is None:
                    raise ValueError('Wait-policy worker did not commit')
                atomic_json(ROOT/'receipts'/(policy+'.json'), {'passed': True, 'stage': policy, 'identity': identity,
                    'stage_sha256': sha_file(ROOT/policy/'complete.json'), 'attempt': str(attempt),
                    'attempt_sha256': sha_file(attempt/'complete.json'), 'release_sha256': sha_file(attempt/'release.json'),
                    'completed_at': now()})
                verify_controller(policy, identity)
                status(policy+'_complete', identity=identity)
                return result


def _cpu_state():
    from .gamma_tail_diagnosis_v1 import _read_numbers
    return {'at_ns': time.perf_counter_ns(), 'cpu_stat': _read_numbers('/sys/fs/cgroup/cpu.stat'),
            'cpu_max': Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
            'cpu_pressure': Path('/sys/fs/cgroup/cpu.pressure').read_text().strip()}


def _delta(first, last):
    if not isinstance(first, dict) or not isinstance(last, dict) or set(first) != set(last):
        raise ValueError('CPU statistics fields changed')
    out = {key: last[key]-first[key] for key in first}
    if any(value < 0 for value in out.values()):
        raise ValueError('CPU statistics counter decreased')
    return out


def worker(job):
    # verify_job validates the process environment before importing Torch.
    config = verify_job(job)
    check_lease(job['lease_path'])
    environment = validate_policy_environment(job['policy'], os.environ)
    import torch
    from safetensors import safe_open
    from .gamma_13g_experiment_v2 import _build, install_demand_lru, PRIOR
    from .gamma_13g_trial_v2 import run_trial
    from .gamma_async_experiment import _full_reference
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples, ProcessSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import nvml_snapshot, enforce_device_limit
    from .gamma_tail_diagnosis_v1 import Telemetry, ResourceSamples, instrument, analyze, _gzip_json
    if torch.get_num_threads() != 4:
        raise ValueError('Wait-policy worker changed Torch thread count')
    attempt = ROOT/job['policy']/'attempts'/uuid.uuid4().hex
    attempt.mkdir(parents=True, exist_ok=False)
    ds, ps = DeviceSamples(nvml_snapshot), ProcessSamples()
    memory_guard = SampledMemoryGuard(ds, enforce_device_limit, job['lease_path'],
        process_snapshot=ps, fault_path=attempt/'memory_fatal.json').start()
    telemetry = Telemetry()
    outputs = {}
    gc_before = gc.isenabled(), gc.get_threshold()
    def add(path):
        outputs[str(path.relative_to(ROOT))] = sha_file(path)
    try:
        ctx, layout, plan, cap, move, records, prepared, setup = _build(job, memory_guard)
        setup.update(process_policy=job['policy'], pid=os.getpid(), environment=environment,
                     torch_threads=torch.get_num_threads(), torch_parallel_info=torch.__config__.parallel_info(),
                     loaded_openmp_libraries=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                                                    if 'libgomp' in line or 'libiomp' in line}))
        atomic_json(attempt/'setup.json', setup)
        add(attempt/'setup.json')
        references, labels = {}, {}
        for rid in REQUESTS:
            record, metadata = prepared[rid]
            with safe_open(record['trace_file'], framework='pt', device='cpu') as fp:
                labels[rid] = fp.get_tensor('expert_ids')
            references[rid] = _full_reference(PRIOR, rid)['gpu']
        trials = []
        def do(rid, rnd, maximum=65, diagnostic=True):
            record, metadata = prepared[rid]
            phase = f'{job["policy"]}/{rid}/{rnd}/{maximum}'
            telemetry.phase = phase
            telemetry.spans.clear()
            telemetry.collections.clear()
            check_lease(job['lease_path'])
            memory_guard()
            run_budget(additional=32 << 20)
            before = _cpu_state()
            started = time.perf_counter_ns()
            with ResourceSamples(threading.get_native_id()) as resources:
                with install_demand_lru(ctx.model, layout, plan, cap, move, memory_guard) as cache:
                    trial, events = run_trial(ctx, method='B-S', round_index=rnd, record=record,
                        prompt=record['prompt'], metadata=metadata, native_reference=labels[rid],
                        maximum=maximum, reference_predictions=references[rid])
            ended = time.perf_counter_ns()
            after = _cpu_state()
            memory_guard()
            if (gc.isenabled(), gc.get_threshold()) != gc_before:
                raise RuntimeError('Wait-policy worker changed GC settings')
            if cache['calls'] != 1 or cache['cold'] is not True:
                raise RuntimeError('Wait-policy cold LRU lifecycle differs')
            if diagnostic:
                rows = analyze(events, telemetry, phase=phase)
                row = {'request_id': rid, 'round': rnd, 'policy': job['policy'], 'phase': phase,
                       'trial': trial, 'cpu_before': before, 'cpu_after': after,
                       'cpu_stat_delta': _delta(before['cpu_stat'], after['cpu_stat']),
                       'inclusive_wrapper_ms': (ended-started)/1e6,
                       'inclusive_scope': 'instrumented cold-LRU wrapper and old trial audit; separate from old request boundary',
                       'gc_enabled': gc.isenabled(), 'gc_thresholds': list(gc.get_threshold()), 'cache': cache}
                sub = attempt/f'trial_{len(trials):02d}'
                sub.mkdir()
                atomic_json(sub/'trial.json', row)
                _gzip_json(sub/'events.jsonl.gz', events)
                _gzip_json(sub/'event_diagnosis.jsonl.gz', rows)
                _gzip_json(sub/'spans.jsonl.gz', telemetry.spans)
                _gzip_json(sub/'gc.jsonl.gz', telemetry.collections)
                _gzip_json(sub/'resources.jsonl.gz', resources.rows)
                for path in sub.iterdir():
                    add(path)
                trials.append(row)
                atomic_json(attempt/'progress.json', {'policy': job['policy'], 'completed': len(trials),
                            'planned': 6, 'last': phase, 'updated_at': now()})
        do(REQUESTS[0], 0, maximum=9, diagnostic=False)
        with instrument(torch, telemetry):
            for rnd in range(3):
                for rid in REQUESTS:
                    do(rid, rnd)
        if len(trials) != 6 or telemetry.open_gc:
            raise RuntimeError('Wait-policy diagnostic incomplete')
        memory = memory_guard.stop()
        memory_guard = None
        policy = {'sampled_target_bytes': 13_000_000_000, 'allocator_limit_bytes': 11_000_000_000,
                  'external_context_reserve_bytes': 2_000_000_000, 'hard_process_limit': False,
                  'sample_count': memory['samples'], 'max_sampled_device_used_bytes': memory['max_sampled_device_used_bytes'],
                  'max_sampled_compute_process_sum_bytes': memory['max_sampled_compute_process_sum_bytes']}
        atomic_json(attempt/'summary.json', {'passed': True, 'identity': job['identity'], 'policy': job['policy'],
            'pid': os.getpid(), 'protocol': config['protocol'], 'environment': environment,
            'trials': 6, 'memory': memory, 'span_arena_bytes': len(telemetry.spans.data)*8,
            'source_sha256': sha_file(__file__), 'completed_at': now(),
            'limitations': ['Diagnostic instrumentation can change timing and GC allocation positions.',
                           'Two sequential worker processes do not eliminate process-order confounding.',
                           'Finite-frequency memory sampling is not an instantaneous hard bound.',
                           'A reproduced pause does not retrospectively identify old uninstrumented pauses.']})
        add(attempt/'summary.json')
        check_lease(job['lease_path'])
        run_budget(additional=1 << 20)
        marker = {'passed': True, 'stage': job['policy'], 'policy': job['policy'], 'identity': job['identity'],
                  'attempt': str(attempt.relative_to(ROOT)), 'outputs': outputs, 'memory_policy': policy, 'completed_at': now()}
        atomic_json(ROOT/job['policy']/'complete.json', marker)
        return marker
    finally:
        if memory_guard is not None:
            memory_guard.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'default', 'passive', 'run', 'status', 'worker'))
    parser.add_argument('--job')
    args = parser.parse_args()
    if args.command == 'worker':
        if not args.job:
            raise ValueError('Worker job is required')
        value = worker(read_json(args.job))
    elif args.command == 'status':
        value = read_json(ROOT/'status.json') if (ROOT/'status.json').is_file() else {'phase': 'not_started'}
    elif args.command == 'prepare':
        value = prepare()
    elif args.command in POLICIES:
        value = run_phase(args.command)
    else:
        prepare()
        run_phase('default')
        value = run_phase('passive')
    print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
