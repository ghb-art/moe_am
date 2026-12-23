"""Guarded entry point for the sampled WildChat bank experiment.

Run one controller at a time. Old results are read only; stage outputs are
accepted only after the relevant container has exited and released resources.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys
import time
import unittest

from moe_am.common import atomic_json, check_lease, now, read_json, sha_file
from . import runtime, selection_provider as provider

ROOT = provider.ROOT
EX = provider.EXECUTION
RESULT = provider.RESULT
TESTS = ('coarse1000_sampled_v1.test_loader', 'coarse1000_sampled_v1.test_runtime',
         'coarse1000_sampled_v1.test_provider', 'coarse1000_sampled_v1.test_selector',
         'coarse1000_sampled_v1.test_coverage', 'coarse1000_sampled_v1.test_downstream',
         'coarse1000_sampled_v1.test_validation_owner')


def _need(value, message):
    if not value:
        raise RuntimeError(message)


def _status(phase, **detail):
    runtime.budget(16384)
    ROOT.mkdir(parents=True, exist_ok=True)
    atomic_json(ROOT / 'status.json', {'phase': phase, 'updated_at': now(), **detail})
    print(phase, detail, flush=True)


def _owner(attempt, gpu):
    from moe_am.speculating_experts import usable
    attempt = Path(attempt)
    _need(usable(attempt, gpu), 'Container did not exit and release normally')
    complete = read_json(attempt / 'complete.json')
    _need(complete.get('passed') is True and complete.get('GPU') is gpu
          and complete.get('business_revoked') is False, 'Container completion not accepted')
    return {'passed': True, 'attempt': str(attempt),
            **{name + '_sha256': sha_file(attempt / name)
               for name in ('terminal.json', 'release.json', 'complete.json')}}


def _check_owner(record, gpu):
    _need(isinstance(record, dict) and record.get('passed') is True, 'Owner receipt missing')
    attempt = Path(record['attempt'])
    _need(not attempt.is_symlink() and attempt.is_dir()
          and attempt.resolve().is_relative_to((EX / 'guard' / 'attempts').resolve()),
          'Owner attempt outside this experiment')
    for name in ('terminal.json', 'release.json', 'complete.json'):
        _need(sha_file(attempt / name) == record.get(name + '_sha256'), 'Owner evidence changed')
    _owner(attempt, gpu)
    return True


def _read_stage(path, identity, gpu, proof):
    data = read_json(path)
    _need(data.get('passed') is True and data.get('identity') == identity
          and proof.is_file() and not proof.is_symlink()
          and data.get('result_sha256') == sha_file(proof), 'Stage identity or result changed')
    _check_owner(data['owner'], gpu)
    return data


def _command(action, lease):
    environment = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
    if action == 'contracts-worker':
        environment.append('CUDA_VISIBLE_DEVICES=')
    return environment + ['python3', '-m', 'coarse1000_sampled_v1', action, '--lease', lease]


def _contract_worker(lease):
    config = provider.read_config()
    _need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU contracts require no CUDA visibility')
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    _need(result.testsRun > 0 and not result.failures and not result.errors and not result.skipped,
          'Fixed-image contract tests failed or skipped')
    import torch
    _need(not torch.cuda.is_initialized(), 'CPU contracts unexpectedly initialized CUDA')
    check_lease(lease); runtime.budget(65536)
    atomic_json(ROOT / 'contracts_result.json', {'passed': True, 'identity': config['identity'],
                'tests': result.testsRun, 'cuda_initialized': False})


def contracts(config):
    receipt, proof = ROOT / 'contracts_owner.json', ROOT / 'contracts_result.json'
    if receipt.exists():
        return _read_stage(receipt, config['identity'], False, proof)
    _status('cpu_contracts')
    attempt = runtime.run_cpu(lambda lease: _command('contracts-worker', lease), label='sampled-contracts')
    _need(read_json(proof).get('identity') == config['identity'] and read_json(proof).get('passed') is True,
          'Contract worker result missing')
    data = {'passed': True, 'identity': config['identity'], 'owner': _owner(attempt, False),
            'result_sha256': sha_file(proof)}
    runtime.budget(65536); atomic_json(receipt, data)
    return _read_stage(receipt, config['identity'], False, proof)


def selection(config):
    complete = RESULT / 'complete.json'
    if complete.exists():
        return provider.verify_selection_receipt(config)
    proofs = {}
    for phase, action, result in (('gpu_selection', 'select', RESULT / 'gpu_result.json'),
                                  ('gpu_coverage', 'coverage', RESULT / 'coverage.json.gz')):
        receipt = RESULT / (phase + '_owner.json')
        if receipt.exists():
            data = _read_stage(receipt, config['identity'], True, result)
        else:
            _status(phase, note='等待平台 GPU 空闲及 60 秒准入，随后执行分块计算')
            attempt = runtime.run_gpu(lambda lease: ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                'OPENBLAS_NUM_THREADS=1', 'python3', '-m', 'coarse1000_sampled_v1.selection_worker',
                action, '--lease', lease], label='sampled-' + action)
            _need(result.is_file() and not result.is_symlink(), 'GPU stage did not write its result')
            data = {'passed': True, 'identity': config['identity'], 'owner': _owner(attempt, True),
                    'result_sha256': sha_file(result)}
            runtime.budget(65536); atomic_json(receipt, data)
        proofs[phase] = data['owner']
    candidate = read_json(RESULT / 'gpu_result.json')
    _need(candidate.get('run_identity') == config['identity'] and candidate.get('passed') is True,
          'GPU selected bank identity differs')
    runtime.budget((2 << 20)); atomic_json(RESULT / 'selection.json', candidate)
    receipt = {'schema': 'coarse1000-sampled-selection-v1', 'passed': True,
               'identity': config['identity'], 'selection_sha256': sha_file(RESULT / 'selection.json'),
               'coverage_sha256': sha_file(RESULT / 'coverage.json.gz'), **proofs}
    atomic_json(complete, receipt)
    return provider.verify_selection_receipt(config)


def _values_worker(lease):
    from . import downstream
    config = provider.read_config()
    result = downstream.run_values_worker(provider, lease=lease, budget=runtime.budget)
    _need(result.get('passed') is True, 'Native m0 replay failed')
    check_lease(lease); provider.read_config(); runtime.budget(2 << 20)
    atomic_json(ROOT / 'supplement' / 'values_result.json', result)


def values(config):
    from . import downstream
    info = downstream.selection_inputs(provider)
    identity = downstream.values_config(info)['identity']
    receipt, proof = ROOT / 'supplement' / 'values_owner.json', ROOT / 'supplement' / 'values_result.json'
    if receipt.exists():
        return _read_stage(receipt, identity, True, proof)
    _status('native_m0_replay', note='仅补已选轨迹缺失的首层真实输出')
    attempt = runtime.run_gpu(lambda lease: _command('values-worker', lease), label='sampled-values')
    result = read_json(proof)
    _need(result.get('passed') is True and result.get('values_config', {}).get('identity') == identity,
          'm0 replay result identity differs')
    data = {'schema':'sampled-values-owner-v1', 'passed':True, 'identity':identity,
            'owner':_owner(attempt, True), 'result_sha256':sha_file(proof)}
    runtime.budget(65536); atomic_json(receipt, data)
    return _read_stage(receipt, identity, True, proof)


def run():
    EX.mkdir(parents=True, exist_ok=True)
    with (EX / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = provider.prepare_config()
        contracts(config)
        selection(config)
        values(config)
        from . import validation_owner
        for mode in ('smoke', 'full'):
            _status('validation_' + mode)
            validation_owner.run_validation(mode)
        _status('report')
        validation_owner.report()
        _status('completed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run','status','contracts-worker','values-worker'))
    parser.add_argument('--lease')
    args = parser.parse_args()
    if args.action == 'status':
        print((ROOT / 'status.json').read_text() if (ROOT / 'status.json').exists() else '尚未启动')
    elif args.action == 'contracts-worker':
        _need(bool(args.lease), 'lease required'); _contract_worker(args.lease)
    elif args.action == 'values-worker':
        _need(bool(args.lease), 'lease required'); _values_worker(args.lease)
    else:
        try: run()
        except BaseException as exc:
            try: _status('stopped', error_type=type(exc).__name__, error=str(exc))
            except Exception: pass
            raise


if __name__ == '__main__':
    main()
