"""Independent passive-wait recovery after a preserved default-worker guard failure.

The six completed default trials are audited, not rerun or relabelled as guard
success.  Only a fresh PASSIVE worker is launched.  An exit recheck applies
solely to the new guard and leaves original cleanup/GPU release mandatory.
"""
from __future__ import annotations
import argparse
import contextlib
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .c4_guarded_docker_v1 import run_cpu_container
from .history_prediction import configure
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from .local_single_pipeline import MODEL
from . import gamma_tail_wait_policy_v1 as old

ROOT = Path('/opt/moe/data/results/gamma_tail_wait_passive_v2')
EXECUTION = Path('/opt/moe/data/execution/gamma_tail_wait_passive_v2')
PROJECT = Path('/opt/moe/project')
SCHEMA = 'gamma-tail-passive-independent-recovery-v2'
FAILED = old.EXECUTION/'guard/attempts/gamma-wait-default_20261101T205317_591e7c36'
AUDIT = ROOT/'recovery/default_evidence.json'
JOURNAL = ROOT/'recovery/default_guard_journal.txt'
TESTS = ('tests.test_gamma_tail_wait_passive_v2',)
NEW_SOURCES = ('moe_am/gamma_tail_wait_passive_v2.py', 'moe_am/gamma_tail_exit_guard_v2.py',
               'tests/test_gamma_tail_wait_passive_v2.py')
RUN_LIMIT = 512 << 20
_bound = False


def validate_failure(outcome, terminal, release, journal):
    cid = outcome.get('container_id')
    if (outcome.get('passed') is not False or outcome.get('GPU') is not True
            or outcome.get('exit_code') != 0 or outcome.get('failure') != 'RuntimeError'
            or outcome.get('business_revoked') is not False or terminal.get('Running') is not False
            or terminal.get('ExitCode') != 0 or terminal.get('OOMKilled') is not False
            or release.get('released') is not True or release.get('container_id') != cid
            or release.get('name') != outcome.get('container')
            or release.get('gpu_release', {}).get('verified') is not True
            or release.get('gpu_release', {}).get('remaining_owned_gpu') != []
            or 'Container root PID is not in its cgroup' not in journal):
        raise ValueError('Preserved default failure, terminal state or GPU release differs')
    return True


def sources():
    values = old.sources()
    for name in NEW_SOURCES:
        path = PROJECT/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing passive recovery source: '+name)
        values[name] = sha_file(path)
    return dict(sorted(values.items()))


def prior_bindings():
    contract = old.verify_contract()
    stage = old.verify_stage('default', contract['identity'])
    if stage is None or (old.ROOT/'passive/complete.json').exists():
        raise ValueError('Expected completed default and no previous PASSIVE result')
    files = [old.ROOT/'system_config.json', old.ROOT/'receipts/contracts.json', old.ROOT/'default/complete.json',
             FAILED/'complete.json', FAILED/'terminal.json', FAILED/'release.json', FAILED/'worker.log',
             old.EXECUTION/'jobs/default.json', JOURNAL]
    job = read_json(old.EXECUTION/'jobs/default.json')
    files.append(Path(job['lease_path']))
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError('Missing or unsafe prior evidence')
    validate_failure(read_json(FAILED/'complete.json'), read_json(FAILED/'terminal.json'),
                     read_json(FAILED/'release.json'), JOURNAL.read_text())
    return {'default_identity': contract['identity'], 'default_outputs': len(stage['outputs']),
            'files': {str(p): sha_file(p) for p in files}, 'original_guard_passed': False,
            'scope': 'Independent default-output audit; original failed guard remains failed'}


def _rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as fp:
        yield from (json.loads(line) for line in fp)


def compute_default_evidence():
    from .gamma_async_experiment import _full_reference
    bindings = prior_bindings()
    stage = read_json(old.ROOT/'default/complete.json')
    refs = {rid: _full_reference(old.source.prior.PRIOR_GAMMA, rid)['gpu'] for rid in old.REQUESTS}
    # Native generation references are SHA-bound by the already audited 13G
    # stage; inspect only its Pure rows for the two requests in this diagnosis.
    prior_root = old.source.prior.ROOT
    prior_stage = read_json(prior_root/'request/complete.json')
    paths = [prior_root/rel for rel in prior_stage['outputs'] if rel.endswith('/trials.json')]
    if len(paths) != 1 or sha_file(paths[0]) != prior_stage['outputs'][str(paths[0].relative_to(prior_root))]:
        raise ValueError('Native reference trials changed')
    native = {}
    for row in read_json(paths[0]):
        if row['method'] == 'Pure' and row['request_id'] in old.REQUESTS:
            key = (row['generated_token_ids'], row['stop_reason'], row['native_expert_sha256'], row['model_text_sha256'])
            rid = row['request_id']
            if rid in native and native[rid] != key:
                raise ValueError('Repeated native reference differs')
            native[rid] = key
    if set(native) != set(old.REQUESTS):
        raise ValueError('Native reference missing')
    trial_paths = sorted(old.ROOT/rel for rel in stage['outputs'] if rel.endswith('/trial.json'))
    if len(trial_paths) != 6:
        raise ValueError('Expected six default trials')
    seen, event_count = set(), 0
    for path in trial_paths:
        data = read_json(path)
        rid, rnd, trial = data['request_id'], data['round'], data['trial']
        if (rid not in old.REQUESTS or type(rnd) is not int or not 0 <= rnd < 3
                or (rid, rnd) in seen or data['policy'] != 'default' or trial.get('passed') is not True
                or trial.get('method') != 'B-S' or trial.get('decode_forwards') != 64
                or trial.get('prediction_completed') != 1600 or trial.get('prediction_failed') != 0
                or trial.get('prediction_pending') != 0):
            raise ValueError('Default request identity or prediction coverage differs')
        seen.add((rid, rnd))
        got_native = (trial['generated_token_ids'], trial['stop_reason'], trial['native_expert_sha256'], trial['model_text_sha256'])
        if got_native != native[rid]:
            raise ValueError('Default native generation/routing differs from audited Pure')
        events = list(_rows(path.parent/'events.jsonl.gz'))
        coordinates = set()
        for event in events:
            key = event['decode_step'], event['target_layer']
            if key in coordinates or key not in refs[rid] or event.get('request_id') != rid or event.get('round') != rnd:
                raise ValueError('Default event identity, duplicate or layer differs')
            coordinates.add(key)
            ref = refs[rid][key]
            if (event.get('predicted_ids') != ref['predicted_experts']
                    or event.get('candidate') != ref['candidate'] or event.get('fallback_reason') != ref['fallback_reason']):
                raise ValueError('Default candidate/fallback/Top6 differs from GPU reference')
        if coordinates != {(t, l) for t in range(64) for l in range(2, 27)}:
            raise ValueError('Default event coverage incomplete')
        event_count += len(events)
    job = read_json(old.EXECUTION/'jobs/default.json')
    lease = read_json(job['lease_path'])
    committed = (old.ROOT/'default/complete.json').stat().st_mtime
    return {'passed': True, 'bindings': bindings, 'checked_trials': len(seen), 'checked_events': event_count,
            'source_request_reference_sha256': sha_file(paths[0]), 'original_guard_passed': False,
            'worker_exit_code': 0, 'worker_oom_killed': False, 'gpu_release_verified': True,
            'business_revoked': False, 'last_saved_lease_idle': lease.get('idle'),
            'last_saved_lease_observed_at': lease.get('observed_at'), 'worker_commit_mtime': committed,
            'lease_observed_minus_commit_seconds': (lease['observed_at']-committed) if type(lease.get('observed_at')) in (int, float) else None,
            'limitations': ['The original outer guard remains failed; this audit is not a successful guard receipt.',
                           'Final saved lease does not independently reconstruct lease at the worker commit instant; frozen worker checks lease before commit.',
                           'No predicted-state vector was saved in these formal trials; candidate and final IDs are independently checked, residual SHA is covered only by the earlier smoke.',
                           'NVML sampling does not establish a hard instantaneous GPU cap.']}


def verify_audit():
    value = read_json(AUDIT)
    expected = compute_default_evidence()
    if value != expected:
        raise ValueError('Independent default evidence changed')
    return value


def verify_default_evidence():
    return verify_audit()


@contextlib.contextmanager
def bound_guard_namespace():
    global _bound
    from . import gamma_async_guard as guard
    if _bound:
        raise RuntimeError('Nested passive recovery guard binding forbidden')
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


def _status(phase, **extra):
    value = {'schema': SCHEMA, 'phase': phase, 'updated_at': now(), **extra}
    atomic_json(ROOT/'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def verify_contract():
    receipt = read_json(ROOT/'receipts/contracts.json')
    config = read_json(ROOT/'system_config.json')
    if (receipt.get('passed') is not True or receipt.get('skipped') != 0 or receipt.get('sources') != sources()
            or receipt.get('prior') != prior_bindings() or receipt.get('audit_sha256') != sha_file(AUDIT)
            or receipt.get('config_sha256') != sha_file(ROOT/'system_config.json')
            or config.get('identity') != receipt.get('identity') or config.get('protocol') != old.protocol()):
        raise ValueError('Passive recovery contract identity changed')
    verify_audit()
    for name, wanted in receipt['sources'].items():
        path = ROOT/'source_snapshot'/name
        if path.is_symlink() or not path.is_file() or sha_file(path) != wanted:
            raise ValueError('Passive recovery snapshot changed')
    for key in ('test_log', 'attempt_complete', 'release'):
        path = Path(receipt[key])
        if path.is_symlink() or not path.is_file() or sha_file(path) != receipt.get(key+'_sha256'):
            raise ValueError('Passive recovery contract evidence changed')
    return receipt


def prepare():
    from .gamma_async_system import _contract_log
    assert_host_io_cap()
    if ROOT.is_symlink() or EXECUTION.is_symlink():
        raise ValueError('Unsafe passive recovery directory')
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'receipts/contracts.json').exists():
            return verify_contract()
        if not JOURNAL.exists():
            result = subprocess.run(['journalctl', '-u', 'moe-gamma-tail-wait-policy-v1.service', '--no-pager'],
                                    capture_output=True, text=True, check=True, timeout=10)
            JOURNAL.parent.mkdir(parents=True, exist_ok=True)
            JOURNAL.write_text(result.stdout)
        prior, frozen = prior_bindings(), sources()
        evidence = compute_default_evidence()
        if AUDIT.exists():
            if read_json(AUDIT) != evidence:
                raise ValueError('Existing independent audit differs')
        else:
            atomic_json(AUDIT, evidence)
        for name, wanted in frozen.items():
            path = ROOT/'source_snapshot'/name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if path.is_symlink() or sha_file(path) != wanted:
                    raise ValueError('Passive recovery snapshot differs')
            else:
                shutil.copy2(PROJECT/name, path)
        count = unittest.defaultTestLoader.loadTestsFromNames(TESTS).countTestCases()
        config = {'schema': SCHEMA, 'model_path': str(MODEL), 'model_revision': old.REVISION,
                  'protocol': old.protocol(), 'new_stage': 'PASSIVE six trials only; default audited and read-only',
                  'prior': prior, 'default_audit_sha256': sha_file(AUDIT), 'new_run_budget_bytes': RUN_LIMIT,
                  'results_budget_bytes': 24 << 30, 'disk_reserve_bytes': 20 << 30,
                  'exit_race_policy': 'only exact ownership error plus bound-container terminal re-inspect; original release checks retained'}
        identity = digest({'config': config, 'sources': frozen, 'tests': TESTS, 'test_count': count})
        config['identity'] = identity
        with bound_guard_namespace() as guard:
            guard.run_budget(output=ROOT, execution=EXECUTION, additional=32 << 20)
            with guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
                configure(monitor, ROOT, MODEL)
                while True:
                    _status('waiting_contracts', identity=identity, lease_path=str(monitor.path))
                    monitor.wait(gpu=False)
                    try:
                        attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=', 'python3', '-m',
                            'unittest', '-v', *TESTS], label='gamma-passive-v2-contracts')
                        break
                    except BusinessBusy:
                        monitor.rearm()
                if frozen != sources() or prior != prior_bindings():
                    raise ValueError('Passive inputs changed during contracts')
                verify_audit()
                log = attempt/'worker.log'
                receipt = _contract_log(log.read_text(), count)
                receipt.update(identity=identity, sources=frozen, prior=prior, audit_sha256=sha_file(AUDIT),
                    test_log=str(log), test_log_sha256=sha_file(log), attempt_complete=str(attempt/'complete.json'),
                    attempt_complete_sha256=sha_file(attempt/'complete.json'), release=str(attempt/'release.json'),
                    release_sha256=sha_file(attempt/'release.json'), completed_at=now())
                atomic_json(ROOT/'system_config.json', config)
                receipt['config_sha256'] = sha_file(ROOT/'system_config.json')
                atomic_json(ROOT/'receipts/contracts.json', receipt)
                _status('contracts_complete', identity=identity)
                return receipt


@contextlib.contextmanager
def bind_old_worker(contract=None):
    names = ('ROOT', 'EXECUTION', 'verify_contract', 'run_budget')
    original = {name: getattr(old, name) for name in names}
    def frozen_contract():
        if contract is None:
            raise RuntimeError('An independently verified worker contract is required')
        return contract
    old.ROOT, old.EXECUTION, old.verify_contract, old.run_budget = ROOT, EXECUTION, frozen_contract, run_budget
    try:
        yield
    finally:
        for name, value in original.items():
            setattr(old, name, value)


def verify_stage(identity):
    with bind_old_worker():
        return old.verify_stage('passive', identity)


def verify_controller(identity):
    with bind_old_worker():
        return old.verify_controller('passive', identity)


def run():
    from .gamma_tail_exit_guard_v2 import installed
    assert_host_io_cap()
    contract = verify_contract()
    identity = contract['identity']
    existing = verify_stage(identity)
    if existing is not None:
        if verify_controller(identity) is None:
            raise RuntimeError('PASSIVE worker complete without guard success; independent review required')
        return existing
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with bound_guard_namespace() as guard:
            with guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
                configure(monitor, ROOT, MODEL)
                while True:
                    verify_contract()
                    guard.run_budget(output=ROOT, execution=EXECUTION, additional=32 << 20)
                    _status('waiting_passive', identity=identity, lease_path=str(monitor.path))
                    monitor.wait(gpu=True)
                    job = {'stage': 'passive', 'policy': 'passive', 'gpu': True, 'identity': identity,
                           'model_path': str(MODEL), 'model_revision': old.REVISION, 'lease_path': str(monitor.path),
                           'output_dir': str(ROOT), 'execution_dir': str(EXECUTION),
                           'run_config_path': str(ROOT/'system_config.json')}
                    path = EXECUTION/'jobs/passive.json'
                    atomic_json(path, job)
                    try:
                        _status('passive_running', identity=identity, lease_path=str(monitor.path))
                        with installed(guard, EXECUTION/'exit_recheck.json'):
                            attempt = guard.run_gpu_container(monitor, ['env', 'OMP_WAIT_POLICY=PASSIVE',
                                'python', '-m', 'moe_am.gamma_tail_wait_passive_v2', 'worker', '--job', str(path)],
                                label='gamma-passive-v2')
                        break
                    except BusinessBusy:
                        if verify_stage(identity) is not None:
                            raise RuntimeError('Preempted PASSIVE committed; independent review required')
                        monitor.rearm()
                    except BaseException as error:
                        _status('stopped_error', identity=identity, error=repr(error))
                        raise
                result = verify_stage(identity)
                if result is None:
                    raise ValueError('PASSIVE worker did not commit')
                atomic_json(ROOT/'receipts/passive.json', {'passed': True, 'stage': 'passive', 'identity': identity,
                    'stage_sha256': sha_file(ROOT/'passive/complete.json'), 'attempt': str(attempt),
                    'attempt_sha256': sha_file(attempt/'complete.json'), 'release_sha256': sha_file(attempt/'release.json'),
                    'completed_at': now()})
                verify_controller(identity)
                _status('passive_complete', identity=identity)
                return result


def worker(job):
    # No true model or prediction code changes: use the frozen v1 worker with
    # an independently authenticated new output/configuration identity.
    if job.get('policy') != 'passive':
        raise ValueError('This recovery only runs PASSIVE')
    contract = verify_contract()
    with bind_old_worker(contract):
        return old.worker(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'status', 'worker'))
    parser.add_argument('--job')
    args = parser.parse_args()
    if args.command == 'worker':
        if not args.job:
            raise ValueError('Worker job required')
        value = worker(read_json(args.job))
    elif args.command == 'status':
        value = read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase': 'not_started'}
    elif args.command == 'prepare':
        value = prepare()
    else:
        prepare()
        value = run()
    print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
