"""Guarded CPU-only phases for frequency-aware WildChat coarse selection.

Import is side-effect free. All scientific work is delegated to a new worker;
the existing fixed banks and sealed results are never modified.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
import time
import uuid

from .common import atomic_json, digest, now, read_json, sha_file

PROJECT = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_coarse_frequency_v1')
EX = Path('/opt/moe/data/execution/deepseek_coarse_frequency_v1')
SOURCE_FILES = (
    'moe_am/coarse_frequency_pipeline.py',
    'moe_am/coarse_frequency_worker.py',
    'moe_am/coarse_frequency_select.py',
    'moe_am/coarse_frequency_eval.py',
    'tests/test_coarse_frequency_select.py',
    'tests/test_coarse_frequency_eval.py',
    'tests/test_coarse_frequency_pipeline.py',
    'tests/test_coarse_frequency_worker.py',
    'moe_am/coarse_maxdiv_select.py',
    'moe_am/coarse_maxdiv_eval.py',
    'moe_am/coarse_diverse_select.py',
    'moe_am/coarse_selection.py',
    'moe_am/common.py',
    'moe_am/wildchat_bank.py',
    'moe_am/wildchat_spec.py',
    'moe_am/history_bitwidth_codec.py',
    'moe_am/wildchat_oneahead_data.py',
    'moe_am/wildchat_oneahead_collect.py',
    'moe_am/wildchat_oneahead_replay.py',
    'moe_am/fine_sim_lru_state.py',
    'moe_am/fine_sim_lru_replay.py',
    'moe_am/fifo_capacity_core.py',
    'moe_am/coarse_2500_adapter.py',
    'moe_am/coarse_2500_bank.py',
    'moe_am/cpu_fast_pipeline.py',
    'moe_am/c4_guarded_docker_v1.py',
    'moe_am/cpu_incremental_cpu_guard.py',
    'moe_am/gamma_async_guard.py',
)
NEW_LIMIT = 128 << 20
GLOBAL_LIMIT = 36 << 30
FREE_RESERVE = 20 << 30


@contextmanager
def record_denials(guard_module, directory):
    """Record a rejected guard snapshot without altering the admission result.

    The wrapped function is called exactly once with the original arguments.
    Logging failures are reported to stderr but cannot turn a denial into an
    admission or change the existing guard's exception behaviour.
    """
    original = guard_module.running_allowed

    def wrapped(*args, **kwargs):
        allowed = original(*args, **kwargs)
        if not allowed:
            try:
                state = args[0] if args else kwargs.get('state')
                record = {'state': copy.deepcopy(state), 'recorded_unix': time.time(),
                          'scope': 'running_allowed denial snapshot'}
                budget(64 << 10)
                path = Path(directory) / (uuid.uuid4().hex + '.json')
                atomic_json(path, record)
            except Exception as error:
                print('Could not record guard denial:', repr(error), file=sys.stderr, flush=True)
        return allowed

    guard_module.running_allowed = wrapped
    try:
        yield
    finally:
        guard_module.running_allowed = original


def budget(additional=0):
    """Account for actual artifacts and reserve unallocated output bytes."""
    if type(additional) is not int or additional < 0:
        raise ValueError('Expected nonnegative output reserve')
    from .gamma_gc_budget_guard_v1 import tree_bytes
    new = tree_bytes(ROOT) + tree_bytes(EX)
    total = tree_bytes(ROOT.parent) + tree_bytes(EX.parent)
    free = shutil.disk_usage('/opt/moe/data').free
    if (new + additional > NEW_LIMIT or total + additional > GLOBAL_LIMIT
            or free - additional < FREE_RESERVE):
        raise RuntimeError('Frequency study result budget or disk reserve exceeded')
    return {'new_bytes': new, 'global_bytes': total, 'free_bytes': free,
            'reserved_additional': additional}


def sources():
    return {name: sha_file(PROJECT / name) for name in SOURCE_FILES}


def command(phase, lease):
    """Return exact worker argv; no scientific work occurs here."""
    env = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1',
           'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
    if phase == 'contracts':
        code = ("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                "suite=unittest.TestLoader().loadTestsFromNames("
                "['test_coarse_frequency_select','test_coarse_frequency_eval',"
                "'test_coarse_frequency_pipeline','test_coarse_frequency_worker']);"
                "sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())")
        return env + ['python3', '-c', code]
    if phase == 'select':
        return env + ['python3', '-m', 'moe_am.coarse_frequency_worker', 'select',
            '--output', str(ROOT / 'selection.json'),
            '--checkpoint', str(ROOT / 'checkpoint.json'), '--lease', str(lease)]
    raise ValueError('Unknown worker phase')


def evaluation_commands(lease):
    env = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1',
           'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
           'python3', '-m', 'moe_am.coarse_frequency_eval']
    directory = ROOT / 'validation'
    jobs = []
    for mode in ('coarse_only', 'coarse_fifo64'):
        for bank in ('baseline', 'candidate'):
            name = bank + '_' + mode
            output = directory / name
            argv = env + ['replay', '--bank', bank, '--mode', mode,
                          '--output', str(output), '--lease', str(lease)]
            if bank == 'candidate':
                argv += ['--selection', str(ROOT / 'selection.json')]
            jobs.append((name, argv, output / 'complete.json'))
        name = 'compare_' + mode
        output = directory / name
        jobs.append((name, env + ['compare', '--baseline', str(directory / ('baseline_' + mode)),
            '--candidate', str(directory / ('candidate_' + mode)), '--output', str(output),
            '--lease', str(lease)], output / 'complete.json'))
    return jobs


def status():
    return {'budget': budget(), 'selection': (ROOT / 'selection.json').exists(),
            'checkpoint': (ROOT / 'checkpoint.json').exists(),
            'contracts_receipt': (EX / 'contracts.json').exists(),
            'select_receipt': (EX / 'select.json').exists(),
            'evaluate_receipt': (EX / 'evaluate.json').exists()}


def run(phase):
    if phase not in ('contracts', 'select', 'evaluate'):
        raise ValueError('Unknown phase')
    before = sources()
    identity = digest(before)
    budget(4 << 20)
    ROOT.mkdir(parents=True, exist_ok=True)
    EX.mkdir(parents=True, exist_ok=True)
    if phase != 'contracts':
        receipt = read_json(EX / 'contracts.json')
        if not receipt.get('passed') or receipt.get('sources') != before:
            raise ValueError('Current passing CPU contracts are required')
    if phase == 'select' and (ROOT / 'selection.json').exists():
        raise FileExistsError('Completed selection is preserved')
    if phase == 'evaluate':
        selection = read_json(EX / 'select.json')
        if (not selection.get('passed') or selection.get('sources') != before
                or selection.get('output_sha256') != sha_file(ROOT / 'selection.json')):
            raise ValueError('Current selected bank receipt is required')
        if (EX / 'evaluate.json').exists():
            raise FileExistsError('Completed evaluation is preserved')

    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable

    old = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EX, budget
    try:
        with installed(evidence_path=EX / 'ownership.json'), shared.guarded() as guard:
            guard.RUN_LIMIT = NEW_LIMIT
            with record_denials(guard.guard, EX / 'revocations'), \
                    cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT, execution=EX, poll=1) as monitor:
                configure(monitor, ROOT, PROJECT / 'models/DeepSeek-V2-Lite-604d5664')
                attempts = []
                jobs = (evaluation_commands(monitor.path) if phase == 'evaluate' else
                        [(phase, command(phase, monitor.path), None)])
                for name, argv, output in jobs:
                    receipt_path = EX / ('job_' + name + '.json')
                    if phase == 'evaluate' and receipt_path.exists():
                        prior = read_json(receipt_path)
                        if (not prior.get('passed') or prior.get('sources') != before
                                or prior.get('output_sha256') != sha_file(output)):
                            raise ValueError('Completed evaluation job identity differs')
                        attempts.append(prior)
                        continue
                    if phase == 'evaluate' and output.parent.exists():
                        raise RuntimeError('Unsealed partial evaluation requires inspection: ' + name)
                    budget(4 << 20)
                    attempt = run_cpu_container(monitor, argv, label='coarse-frequency-' + name)
                    if not usable(attempt, False) or sources() != before:
                        raise RuntimeError('CPU job, release, or source identity was not verified')
                    entry = {'passed': True, 'name': name, 'sources': before,
                        'attempt': str(attempt), 'log_sha256': sha_file(attempt / 'worker.log'),
                        'release_sha256': sha_file(attempt / 'release.json')}
                    if output is not None:
                        if not read_json(output).get('passed'):
                            raise RuntimeError('Evaluation job failed: ' + name)
                        entry['output_sha256'] = sha_file(output)
                        atomic_json(receipt_path, entry)
                    attempts.append(entry)
        output_sha = None
        if phase == 'contracts':
            frozen = EX / 'source' / identity
            for name, expected in before.items():
                destination = frozen / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if sha_file(destination) != expected:
                        raise ValueError('Frozen source snapshot differs')
                else:
                    budget((PROJECT / name).stat().st_size)
                    shutil.copyfile(PROJECT / name, destination)
                    if sha_file(destination) != expected:
                        raise ValueError('Source snapshot checksum differs')
        if phase == 'select':
            result = read_json(ROOT / 'selection.json')
            if not result.get('passed') or int(result['selected_count']) > 2500:
                raise RuntimeError('Selection result failed or exceeded capacity')
            output_sha = sha_file(ROOT / 'selection.json')
        atomic_json(EX / (phase + '.json'), {'passed': True, 'phase': phase,
            'at': now(), 'sources': before, 'identity': identity, 'attempts': attempts,
            'output_sha256': output_sha, 'budget': budget()})
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contracts', 'select', 'evaluate', 'status'))
    phase = parser.parse_args().phase
    if phase == 'status':
        print(status())
    else:
        run(phase)


if __name__ == '__main__':
    main()
