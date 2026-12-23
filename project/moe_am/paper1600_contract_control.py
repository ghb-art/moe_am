"""Run this study's independent CPU contracts in the pinned experiment image.

Tests do not constitute model, GPU-smoke or scientific-result evidence. The
outer controller records real container exit and release separately.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import uuid

from .common import atomic_json, check_lease, now, read_json, sha_file
from .paper_wildchat_supervisor import ROOT, EXECUTION, budget

CONTRACT_DIR = 'cpu_contracts_v13'
CONTRACT_SERVICE = 'moe-paper1600-cpu-contracts-20261118-v13.service'


def worker(lease, nonce):
    import os
    import unittest
    import torch
    from .paper1600_source_manifest import current, native_artifacts
    if not isinstance(nonce, str) or re.fullmatch('[0-9a-f]{32}', nonce) is None:
        raise ValueError('An attempt-specific nonce is required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
        raise RuntimeError('CPU contracts require CUDA disabled')
    if torch.__version__ != '2.11.0+cu130':
        raise RuntimeError('The fixed Torch image is required')
    torch.set_num_threads(1); check_lease(lease)
    sources = current(); native = native_artifacts()
    suite = unittest.defaultTestLoader.discover('/opt/moe/project/tests', pattern='test_paper1600_*.py')
    for name in ('moe_am.test_paper1600_dataset_verify', 'moe_am.test_paper1600_sealed_bank',
                 'moe_am.test_paper1600_run_control', 'moe_am.test_paper1600_merge_control',
                 'moe_am.test_paper1600_merge_control_v3',
                 'moe_am.test_paper1600_data_seal'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or not result.testsRun or result.skipped:
        raise RuntimeError('Fixed-image CPU contract tests failed, skipped or did not run')
    if torch.cuda.is_initialized() or current() != sources or native_artifacts() != native:
        raise RuntimeError('CUDA initialized or source changed during CPU contracts')
    check_lease(lease); budget(2 << 20)
    output = ROOT/CONTRACT_DIR/'worker.json'
    if output.exists() or output.is_symlink():
        raise FileExistsError('A previous CPU contract result needs review')
    atomic_json(output, {'schema':'paper1600-fixed-image-cpu-contracts-v1', 'passed':True,
        'tests':result.testsRun, 'skips':0, 'cuda_initialized':False, 'nonce':nonce,
        'torch':torch.__version__, 'sources':sources, 'native_artifacts':native, 'at':now()})
    return output


def run():
    from .paper_wildchat_supervisor import guarded_budget
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .history_prediction import configure
    from .paper1600_source_manifest import current
    from .speculating_experts import usable
    if (ROOT/CONTRACT_DIR/'accept.json').exists():
        raise FileExistsError('Existing CPU contract owner requires explicit verification')
    controller_sha = sha_file(__file__)
    nonce = uuid.uuid4().hex
    with guarded_budget() as guard:
        cls = cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT, execution=EXECUTION, poll=1) as monitor:
            configure(monitor, ROOT, '/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
            attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1',
                'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'python3', '-m',
                'moe_am.paper1600_contract_control', 'worker', '--lease', str(monitor.path), '--nonce', nonce],
                label='paper1600-cpu-contracts')
    output = ROOT/CONTRACT_DIR/'worker.json'; proof = read_json(output)
    if (sha_file(__file__) != controller_sha or not usable(attempt, False)
            or proof.get('passed') is not True or proof.get('skips') != 0
            or proof.get('cuda_initialized') is not False or proof.get('nonce') != nonce
            or proof.get('sources') != current()):
        raise RuntimeError('CPU contracts did not finish and release with matching sources')
    accept = {'schema':'paper1600-cpu-contracts-owner-v1', 'passed':True,
        'attempt':str(attempt), 'worker_sha256':sha_file(output),
        'terminal_sha256':sha_file(Path(attempt)/'terminal.json'),
        'release_sha256':sha_file(Path(attempt)/'release.json'),
        'complete_sha256':sha_file(Path(attempt)/'complete.json'),
        'launch_sha256':sha_file(Path(attempt)/'launch.json'), 'worker_log_sha256':sha_file(Path(attempt)/'worker.log'),
        'applied_limits_sha256':sha_file(Path(attempt)/'applied_limits.json'),
        'kernel_limits_sha256':sha_file(Path(attempt)/'kernel_limits.json'),
        'kernel_approved_sha256':sha_file(Path(attempt)/'kernel_approved.json'),
        'nonce':nonce, 'controller_sha256':controller_sha,
        'tests':proof['tests'], 'at':now()}
    _verify_receipt(accept)
    budget(1 << 16); atomic_json(ROOT/CONTRACT_DIR/'accept.json', accept)
    return accept


def verify_owner():
    """Recheck the actual test owner, output and complete source inventory."""
    from .paper1600_source_manifest import current
    from .speculating_experts import usable
    path = ROOT/CONTRACT_DIR/'accept.json'
    if path.is_symlink() or not path.is_file():
        raise ValueError('Fixed-image CPU contract owner is missing')
    return _verify_receipt(read_json(path))


def _verify_receipt(value):
    from .paper1600_source_manifest import current, native_artifacts
    from .speculating_experts import usable
    from .spec import BASE_IMAGE
    from . import guard
    from .coarse1000_layer1_authorization import _kernel
    attempt = Path(value.get('attempt', ''))
    if (value.get('schema') != 'paper1600-cpu-contracts-owner-v1' or value.get('passed') is not True
            or value.get('controller_sha256') != sha_file(__file__)
            or not isinstance(value.get('nonce'), str)
            or re.fullmatch('[0-9a-f]{32}', value['nonce']) is None
            or attempt.is_symlink() or not attempt.is_dir()
            or not attempt.resolve().is_relative_to((EXECUTION/'guard'/'attempts').resolve())):
        raise ValueError('CPU contract owner identity differs')
    for name in ('terminal', 'release', 'complete', 'launch', 'applied_limits', 'kernel_limits', 'kernel_approved'):
        p = attempt/(name+'.json')
        if p.is_symlink() or not p.is_file() or sha_file(p) != value.get(name+'_sha256'):
            raise ValueError('CPU contract owner evidence changed: '+name)
    p = ROOT/CONTRACT_DIR/'worker.json'
    if p.is_symlink() or not p.is_file() or sha_file(p) != value.get('worker_sha256'):
        raise ValueError('CPU contract result changed')
    proof = read_json(p)
    launch = read_json(attempt/'launch.json'); release = read_json(attempt/'release.json')
    complete = read_json(attempt/'complete.json'); argv = launch.get('argv')
    log = attempt/'worker.log'
    nonce_ok = (isinstance(argv, list) and '--nonce' in argv
                and argv.index('--nonce') + 1 < len(argv)
                and argv[argv.index('--nonce')+1] == value.get('nonce'))
    approval_ok = (isinstance(argv, list) and '--token' in argv and '--approval' in argv
                   and argv.index('--token')+1 < len(argv) and argv.index('--approval')+1 < len(argv)
                   and argv[argv.index('--approval')+1] == str(attempt/'kernel_approved.json')
                   and read_json(attempt/'kernel_approved.json').get('token') == argv[argv.index('--token')+1])
    if (not usable(attempt, False) or proof.get('schema') != 'paper1600-fixed-image-cpu-contracts-v1'
            or proof.get('torch') != '2.11.0+cu130' or proof.get('passed') is not True or proof.get('skips') != 0
            or proof.get('cuda_initialized') is not False or proof.get('tests') != value.get('tests')
            or type(proof.get('tests')) is not int or proof['tests'] <= 0
            or proof.get('sources') != current() or proof.get('native_artifacts') != native_artifacts()
            or proof.get('nonce') != value.get('nonce')
            or not isinstance(argv, list) or 'moe_am.paper1600_contract_control' not in argv or not nonce_ok or not approval_ok
            or BASE_IMAGE not in argv or '--gpus' in argv or '--cpus' not in argv
            or argv.index('--cpus')+1 >= len(argv) or argv[argv.index('--cpus')+1] != '2'
            or '--memory' not in argv or argv.index('--memory')+1 >= len(argv)
            or argv[argv.index('--memory')+1] != '4g'
            or launch.get('gpu') is not False or complete.get('passed') is not True
            or complete.get('GPU') is not False or complete.get('business_revoked') is not False
            or complete.get('container') != launch.get('name') or release.get('name') != launch.get('name')
            or release.get('attempt_tag') != launch.get('attempt_tag')
            or release.get('creation', {}).get('released') is not True
            or release.get('start', {}).get('released') is not True
            or log.is_symlink() or not log.is_file() or sha_file(log) != value.get('worker_log_sha256')):
        raise ValueError('CPU contract test/source/release evidence differs')
    guard.verify_limits(read_json(attempt/'applied_limits.json'), False)
    _kernel(read_json(attempt/'kernel_limits.json'), guard.DEVICES, gpu=False)
    return value


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=('worker','run'))
    parser.add_argument('--lease'); parser.add_argument('--nonce'); args = parser.parse_args()
    if args.command == 'worker':
        if not args.lease: raise SystemExit('A live lease is required')
        print(worker(args.lease, args.nonce), flush=True)
    else:
        print(run(), flush=True)


if __name__ == '__main__': main()
