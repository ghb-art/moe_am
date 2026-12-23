"""Guarded, CPU-only contracts and independent audit for the frequency bank.

This is a separate controller and never edits the sealed experiment sources,
the selection, old receipts, GPU state, or the source trace pool.  A successful
worker must have an independently verified terminal state and released cgroup.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from .common import atomic_json, digest, now, read_json, sha_file
from . import coarse_frequency_pipeline as experiment

PROJECT = Path('/opt/moe/project')
AUDIT_ROOT = experiment.ROOT / 'independent'
AUDIT_EX = experiment.EX / 'independent'
OWN_FILES = ('moe_am/coarse_frequency_independent_controller.py',
             'moe_am/coarse_frequency_independent_audit.py',
             'tests/test_coarse_frequency_independent_audit.py',
             'tests/test_coarse_frequency_independent_controller.py')


def independent_sources():
    return {name: sha_file(PROJECT / name) for name in OWN_FILES}


def verify_original(contracts, select_receipt, sources, selection_sha=None):
    """Validate immutable original receipts; selection is optional for contracts."""
    if not contracts.get('passed') or contracts.get('sources') != sources:
        raise ValueError('Original CPU contracts receipt does not match frozen sources')
    if select_receipt is not None:
        if (not select_receipt.get('passed') or select_receipt.get('sources') != sources
                or not selection_sha or select_receipt.get('output_sha256') != selection_sha):
            raise ValueError('Original selection receipt or output SHA mismatch')


def command(phase, lease):
    env = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
           'OPENBLAS_NUM_THREADS=1']
    if phase == 'contracts':
        code = ("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                "suite=unittest.TestLoader().loadTestsFromNames("
                "['test_coarse_frequency_independent_audit',"
                "'test_coarse_frequency_independent_controller']);"
                "sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())")
        return env + ['python3', '-c', code]
    if phase == 'audit':
        return env + ['python3', '-m', 'moe_am.coarse_frequency_independent_audit',
                      '--selection', str(experiment.ROOT / 'selection.json'),
                      '--output', str(AUDIT_ROOT / 'selection_audit.json'), '--lease', str(lease)]
    raise ValueError('Unknown independent audit phase')


def status():
    """Read-only status; presence alone is not reported as a pass."""
    output = {'original_contracts': None, 'original_selection': None,
              'independent_contracts': None, 'independent_audit': None,
              'audit_output': (AUDIT_ROOT / 'selection_audit.json').exists(),
              'budget': experiment.budget()}
    for name, path in (('original_contracts', experiment.EX / 'contracts.json'),
                       ('original_selection', experiment.EX / 'select.json'),
                       ('independent_contracts', AUDIT_EX / 'contracts.json'),
                       ('independent_audit', AUDIT_EX / 'audit.json')):
        if path.exists():
            record = read_json(path)
            output[name] = {'passed': record.get('passed'), 'sha256': sha_file(path)}
    return output


def _inputs(phase, own, original):
    contract_path = experiment.EX / 'contracts.json'
    contracts = read_json(contract_path)
    select_path = experiment.EX / 'select.json'
    selection_path = experiment.ROOT / 'selection.json'
    select_receipt = read_json(select_path) if phase == 'audit' else None
    selection_sha = sha_file(selection_path) if phase == 'audit' else None
    verify_original(contracts, select_receipt, original, selection_sha)
    origin = {'contracts_receipt_sha256': sha_file(contract_path),
              'select_receipt_sha256': sha_file(select_path) if phase == 'audit' else None,
              'selection_sha256': selection_sha}
    identity = digest({'independent_sources': own, 'original_sources': original})
    if phase == 'audit':
        prior = read_json(AUDIT_EX / 'contracts.json')
        if (not prior.get('passed') or prior.get('identity') != identity
                or prior.get('original_contracts_sha256') != origin['contracts_receipt_sha256']):
            raise ValueError('Independent CPU contracts are missing or stale')
    return identity, origin


def run(phase):
    if phase not in ('contracts', 'audit'):
        raise ValueError('Unknown independent audit phase')
    receipt_path = AUDIT_EX / (phase + '.json')
    if receipt_path.exists():
        raise FileExistsError('Completed independent phase is preserved')
    output = AUDIT_ROOT / 'selection_audit.json'
    if phase == 'audit' and output.exists():
        raise FileExistsError('Existing audit output requires review before recovery')
    original, own = experiment.sources(), independent_sources()
    identity, origin = _inputs(phase, own, original)
    experiment.budget(4 << 20)
    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    AUDIT_EX.mkdir(parents=True, exist_ok=True)
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    old = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = experiment.ROOT, experiment.EX, experiment.budget
    try:
        with installed(evidence_path=AUDIT_EX / (phase + '_ownership.json')), shared.guarded() as guard:
            guard.RUN_LIMIT = experiment.NEW_LIMIT
            with experiment.record_denials(guard.guard, AUDIT_EX / 'revocations'), \
                    cpu_monitor_type(guard.GammaBudgetMonitor)(output=experiment.ROOT,
                                                               execution=experiment.EX, poll=1) as monitor:
                configure(monitor, experiment.ROOT, PROJECT / 'models/DeepSeek-V2-Lite-604d5664')
                attempt = run_cpu_container(monitor, command(phase, monitor.path),
                                            label='coarse-frequency-independent-' + phase)
        if not usable(attempt, False):
            raise RuntimeError('Independent worker or cgroup release was not verified')
        if experiment.sources() != original or independent_sources() != own:
            raise RuntimeError('Source identity changed during independent worker')
        current_identity, current_origin = _inputs(phase, own, original)
        if current_identity != identity or current_origin != origin:
            raise RuntimeError('Original receipts or selection changed during independent worker')
        output_sha = None
        if phase == 'audit':
            result = read_json(output)
            selection = read_json(experiment.ROOT / 'selection.json')
            count = int(selection['selected_count'])
            if (not result.get('passed') or result.get('selection_sha256') != origin['selection_sha256']
                    or result.get('selected_count') != count
                    or result.get('frequency_candidates_checked') != selection['candidate_count']
                    or result.get('admission_pairs_checked') != count * (count - 1) // 2):
                raise ValueError('Independent audit did not cover full selection and candidates')
            output_sha = sha_file(output)
        else:
            frozen = AUDIT_EX / 'source' / identity
            for name, expected in own.items():
                destination = frozen / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if sha_file(destination) != expected:
                        raise ValueError('Frozen independent source differs')
                else:
                    experiment.budget((PROJECT / name).stat().st_size)
                    shutil.copyfile(PROJECT / name, destination)
                    if sha_file(destination) != expected:
                        raise ValueError('Frozen independent source checksum differs')
        experiment.budget(1 << 20)
        atomic_json(receipt_path, {'passed': True, 'phase': phase, 'at': now(),
                    'identity': identity, 'independent_sources': own, 'original_sources': original,
                    'original_contracts_sha256': origin['contracts_receipt_sha256'],
                    'original_select_receipt_sha256': origin['select_receipt_sha256'],
                    'selection_sha256': origin['selection_sha256'], 'output_sha256': output_sha,
                    'attempt': str(attempt), 'worker_log_sha256': sha_file(attempt / 'worker.log'),
                    'terminal_sha256': sha_file(attempt / 'terminal.json'),
                    'release_sha256': sha_file(attempt / 'release.json'), 'budget': experiment.budget()})
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contracts', 'audit', 'run', 'status'))
    phase = parser.parse_args().phase
    if phase == 'status':
        print(status())
    elif phase == 'run':
        run('contracts')
        run('audit')
    else:
        run(phase)


if __name__ == '__main__':
    main()
