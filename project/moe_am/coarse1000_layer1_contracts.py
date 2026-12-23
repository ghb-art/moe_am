"""Independent guarded CPU-only contract runner; never authorizes science.

Unlike the scientific controller, this entry point may test incomplete source
integration. A pass proves only that this exact unittest inventory passed in
the fixed CPU image; it is not an integration or scientific-stage receipt.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import coarse_1000_layer1 as study

EXTRA = ('moe_am/coarse1000_layer1_contracts.py',
         'tests/test_coarse1000_layer1_contracts.py')
SCHEMA = 'coarse1000-independent-cpu-contracts-v1'


def snapshot():
    """Bind the current complete source inventory, without asserting readiness."""
    # Match the scientific controller's dynamically discovered package tree,
    # not just its explicit inventory. New source files must invalidate a job.
    result = study.sources()
    names = tuple(dict.fromkeys((*result, *EXTRA)))
    if len(names) < 2 or any(not isinstance(n, str) or n.startswith('/') or '..' in Path(n).parts for n in names):
        raise ValueError('Invalid source inventory')
    for name in names:
        path = study.PROJECT / name
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('Missing or symbolic contract source: ' + name)
        if name not in result:
            result[name] = sha_file(path)
    return dict(sorted(result.items()))


def make_job(sources, lease):
    tests = sorted(Path(n).stem for n in sources if n.startswith('tests/test_') and n.endswith('.py'))
    if not tests or len(tests) != len(set(tests)):
        raise ValueError('Invalid contract test inventory')
    data = {'schema': SCHEMA, 'sources': sources, 'test_modules': tests,
            'image': study.IMAGE, 'cpu_only': True, 'integration_complete': False}
    return dict(data, identity=digest(data), lease_path=str(lease))


def verify_job(job):
    if not isinstance(job, dict) or not isinstance(job.get('sources'), dict):
        raise ValueError('Invalid contract job')
    if job != make_job(job['sources'], job.get('lease_path')) or job['sources'] != snapshot():
        raise RuntimeError('Contract identity or source hash changed')
    return job


def worker(job):
    """Execute only the bound test inventory, with CUDA context forbidden."""
    import sys
    import unittest
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU contracts require CUDA_VISIBLE_DEVICES empty')
    verify_job(job)
    check_lease(job['lease_path'])
    import numpy  # noqa: F401 -- required by the scientific contract modules
    import torch
    if torch.__version__ != '2.11.0+cu130':
        raise RuntimeError('Fixed Torch version differs from 2.11.0+cu130')
    if torch.cuda.is_initialized():
        raise RuntimeError('Unexpected CUDA context before contracts')
    test_root = str(study.PROJECT / 'tests')
    if test_root not in sys.path:
        sys.path.insert(0, test_root)
    suites = []
    for module in job['test_modules']:
        suite = unittest.defaultTestLoader.loadTestsFromName(module)
        if suite.countTestCases() <= 0:
            raise RuntimeError('Empty contract test module: ' + module)
        suites.append(suite)
    suite = unittest.TestSuite(suites)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    # The fixed image must actually execute the scientific contracts. In
    # particular Torch/NumPy availability is represented by skipUnless in
    # several test modules, and unittest otherwise reports those as success.
    # No skips are currently expected, so fail closed on *any* skip rather
    # than maintain a fragile list of dependency-specific reason strings.
    if not result.wasSuccessful() or result.testsRun <= 0 or result.skipped:
        raise RuntimeError('CPU contract tests failed, skipped, or none ran')
    if torch.cuda.is_initialized():
        raise RuntimeError('Contracts unexpectedly initialized CUDA')
    verify_job(job)
    check_lease(job['lease_path']); study.budget(65536)
    proof = study.ROOT / 'independent_contracts' / (job['identity'] + '.json')
    if proof.exists() or proof.is_symlink():
        raise RuntimeError('Existing contract proof must not be overwritten')
    atomic_json(proof, {'schema': SCHEMA, 'passed': True, 'identity': job['identity'],
        'cpu_only': True, 'cuda_initialized': False, 'integration_complete': False,
        'scientific_stage_complete': False, 'tests_run': result.testsRun,
        'failures': len(result.failures), 'errors': len(result.errors),
        'skipped': len(result.skipped), 'test_modules': job['test_modules'], 'at': now()})
    return proof


def launch():
    """Run a fresh controlled CPU attempt; never call scientific dispatch."""
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .history_prediction import configure
    from .speculating_experts import usable
    # Check complete storage reservation before creating any new artifact.
    study.reserve_remaining()
    sources = snapshot()
    study.EX.mkdir(parents=True, exist_ok=True)
    lock_path = study.EX / 'independent_contracts.lock'
    with lock_path.open('a', encoding='utf-8') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with study.guarded() as guard:
            if guard.guard.BASE_IMAGE != study.IMAGE:
                raise RuntimeError('Fixed CPU image digest differs')
            cls = cpu_monitor_type(study.monitor_type(guard.GammaBudgetMonitor))
            with cls(output=study.ROOT, execution=study.EX, poll=1) as monitor:
                configure(monitor, study.ROOT, study.MODEL)
                job = make_job(sources, monitor.path)
                # atomic_json writes this full, potentially large source map.
                job_bytes = len((json.dumps(job, ensure_ascii=False, sort_keys=True,
                                            indent=2, allow_nan=False) + '\n').encode('utf-8'))
                study.budget(job_bytes + 65536)
                job_path = study.EX / 'jobs' / ('independent_contracts_' + job['identity'] + '.json')
                if job_path.exists() or job_path.is_symlink():
                    raise RuntimeError('Prior contract job requires explicit review')
                atomic_json(job_path, job)
                argv = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                        'OPENBLAS_NUM_THREADS=1', 'python3', '-m',
                        'moe_am.coarse1000_layer1_contracts', 'worker', '--job', str(job_path)]
                attempt = run_cpu_container(monitor, argv, label='coarse1000-independent-contracts')
        if not usable(attempt, False) or not read_json(attempt / 'complete.json').get('passed'):
            raise RuntimeError('CPU contract owner exit or release not verified')
        verify_job(job)
        proof = study.ROOT / 'independent_contracts' / (job['identity'] + '.json')
        data = read_json(proof)
        if (data.get('identity') != job['identity'] or data.get('passed') is not True
                or data.get('integration_complete') is not False
                or data.get('scientific_stage_complete') is not False):
            raise RuntimeError('Independent proof differs from job')
        study.budget(65536)
        receipt = study.EX / 'independent_contracts' / (job['identity'] + '.json')
        if receipt.exists() or receipt.is_symlink():
            raise RuntimeError('Existing contract receipt must not be overwritten')
        atomic_json(receipt, {'schema': SCHEMA, 'passed': True, 'identity': job['identity'],
            'integration_complete': False, 'scientific_stage_complete': False,
            'proof_sha256': sha_file(proof), 'attempt': str(attempt),
            'job_sha256': sha_file(job_path),
            'launch_sha256': sha_file(attempt / 'launch.json'),
            'complete_sha256': sha_file(attempt / 'complete.json'),
            'applied_limits_sha256': sha_file(attempt / 'applied_limits.json'),
            'kernel_limits_sha256': sha_file(attempt / 'kernel_limits.json'),
            'approval_sha256': sha_file(attempt / 'kernel_approved.json'),
            'terminal_sha256': sha_file(attempt / 'terminal.json'),
            'release_sha256': sha_file(attempt / 'release.json'),
            'log_sha256': sha_file(attempt / 'worker.log'), 'at': now()})
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'worker'))
    parser.add_argument('--job')
    args = parser.parse_args()
    if args.command == 'worker':
        if not args.job: parser.error('worker requires --job')
        worker(read_json(args.job))
    else:
        if args.job: parser.error('run does not accept --job')
        print(launch())


if __name__ == '__main__':
    main()
