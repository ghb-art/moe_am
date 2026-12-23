"""Continue the frozen fine-bank experiment with lossless NEW-test storage.

Prediction mathematics and the five completed prefix phases remain unchanged.
Only disk encoding/readers and actual-space reservation are adapted here.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import json
import shutil
import time
import unittest

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from . import fine_sim_lru as core
from . import fine_sim_lru_spec as spec

BASE = Path('/opt/moe/project')
PREFIX = ('contracts', 'prepare', 'coarse_equivalence', 'smoke', 'calibrate')
SUFFIX = ('collect', 'evaluate', 'benchmark', 'report')
TESTS = ('tests.test_fine_lossless_store', 'tests.test_fine_lossless_integration',
         'tests.test_fine_lossless_run')
OPERATIONS = spec.EXECUTION/'lossless_operation'


def sources():
    paths = [*sorted((BASE/'moe_am').glob('fine_lossless_*.py')),
             *sorted((BASE/'tests').glob('test_fine_lossless_*.py'))]
    return {str(p): sha_file(p) for p in paths}


def identity():
    from .fine_lossless_store import policy
    body = {'core_bindings': core.bindings(), 'sources': sources(),
            'policy': policy(), 'target_requests': 200, 'target_methods': list(spec.MODES),
            'admission': 'actual36GiB/free20GiB;64MiB per native request;16MiB per replay input',
            'all_old_files_retained': True, 'no_numeric_or_model_change': True}
    return {**body, 'operation_revision': digest(body)}


def snapshot(value):
    folder = OPERATIONS/'source'/value['operation_revision']
    for name, expected in value['sources'].items():
        target = folder/Path(name).relative_to(BASE)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(name, target)
        if sha_file(target) != expected:
            raise RuntimeError('Lossless source snapshot changed')
    atomic_json(folder/'identity.json', value)


def verify_prefix():
    expected = core.bindings()
    values = {}
    for phase in PREFIX:
        path = spec.ROOT/'receipts'/(phase+'.json')
        core.verify_sealed_phase(phase, read_json(path), expected)
        values[phase] = {'receipt': str(path), 'sha256': sha_file(path)}
    # The original calibration is reused, never recomputed from new test labels.
    tau = read_json(spec.ROOT/'calibration/complete.json')
    if tau.get('passed') is not True or tau.get('test_traces_read') is not False:
        raise RuntimeError('Validation-only frozen threshold receipt is missing')
    return {'passed': True, 'prefix': values, 'selected_tau': tau['selected_tau'],
            'core_bindings': expected, 'no_prefix_scientific_phase_repeated': True}


@contextmanager
def worker_adapters(phase, lease, operation_revision):
    from . import fine_sim_lru_replay as replay
    from .fine_lossless_store import runtime
    old_capacity = core.require_full_capacity
    # This replaces our earlier uncompressed-future upper-bound reservation,
    # never the user's actual quota, GPU guard or minimum free-space rule.
    core.require_full_capacity = lambda: spec.budget(64 << 20)
    try:
        with runtime(lease, operation_identity=operation_revision):
            original_load = replay.load_trace
            def reserved_load(item, *, verify_sha=True):
                # Outside predictor/token timers. Covers the next request's
                # logs, checkpoint atomic temporary, and bounded metadata.
                if phase == 'evaluate':
                    spec.budget(16 << 20)
                return original_load(item, verify_sha=verify_sha)
            replay.load_trace = reserved_load
            try:
                yield
            finally:
                replay.load_trace = original_load
    finally:
        core.require_full_capacity = old_capacity


def output_path(phase):
    return OPERATIONS/'contracts_complete.json' if phase == 'contracts' else core.phase_output(phase)


def worker(phase, lease):
    import torch
    torch.set_num_threads(4 if phase == 'collect' else 1)
    check_lease(lease); spec.budget(64 << 20)
    before = identity(); started = time.monotonic()
    if phase == 'contracts':
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        if not result.wasSuccessful() or result.skipped or result.testsRun < 10:
            raise RuntimeError('Lossless contracts failed, skipped or absent')
        if torch.cuda.is_initialized():
            raise RuntimeError('Lossless CPU contracts initialized CUDA')
        atomic_json(output_path(phase), {'passed': True, 'at': now(), 'tests': result.testsRun,
            'skips': 0, 'CUDA_initialized': False, 'operation': before,
            'wall_seconds': time.monotonic()-started})
    else:
        with worker_adapters(phase, lease, before['operation_revision']):
            core.worker(phase, lease)
        path = output_path(phase); proof = read_json(path)
        proof['lossless_operation'] = before
        proof['old_prefix_reused'] = verify_prefix()
        proof['actual_space_reservation'] = 'No quota/reserve reduction; incremental artifact reservation'
        atomic_json(path, proof)
    if identity() != before:
        raise RuntimeError('Lossless operation or frozen prediction source changed during worker')
    check_lease(lease); spec.budget()


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_async_guard import run_gpu_container
    from .qwen36_exit_control import exit_race_control
    verify_prefix(); value = identity(); snapshot(value)
    seal = OPERATIONS/'receipts'/(phase+'.json')
    if seal.exists():
        result = read_json(seal)
        if (result.get('passed') is not True or result['operation'] != value
                or result['output_sha256'] != sha_file(output_path(phase))):
            raise RuntimeError('Lossless completed phase identity changed')
        attempt = Path(result['attempt'])
        if (sha_file(attempt/'terminal.json') != result['terminal_sha256']
                or sha_file(attempt/'release.json') != result['release_sha256']
                or read_json(attempt/'terminal.json').get('ExitCode') != 0
                or read_json(attempt/'release.json').get('released') is not True):
            raise RuntimeError('Lossless completed phase release differs')
        return result
    spec.budget(64 << 20)
    gpu = phase == 'collect'
    with core.guarded() as guard:
        cls = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=spec.ROOT, execution=spec.EXECUTION, poll=1) as monitor:
            configure(monitor, spec.ROOT, spec.MODEL)
            if spec.FONT.exists():
                monitor.extra_mounts.append((str(spec.FONT), str(spec.FONT), True))
            for name in ('tmp', 'hf_cache', 'mplconfig'):
                (spec.EXECUTION/name).mkdir(parents=True, exist_ok=True)
            threads = '4' if gpu else '1'
            argv = ['env', 'OMP_NUM_THREADS='+threads, 'MKL_NUM_THREADS='+threads,
                'OPENBLAS_NUM_THREADS='+threads, 'TMPDIR='+str(spec.EXECUTION/'tmp'),
                'HF_HOME='+str(spec.EXECUTION/'hf_cache'), 'MPLCONFIGDIR='+str(spec.EXECUTION/'mplconfig')]
            if not gpu:
                argv.append('CUDA_VISIBLE_DEVICES=')
            argv += ['python3', '-m', 'moe_am.fine_lossless_run', phase,
                     '--worker', '--lease-path', str(monitor.path)]
            while True:
                core.status('waiting_gpu' if gpu else 'waiting_cpu', stage='lossless_'+phase)
                try:
                    if gpu:
                        with exit_race_control() as observations:
                            try:
                                attempt = run_gpu_container(monitor, argv, label='fine-lossless-'+phase)
                            finally:
                                atomic_json(OPERATIONS/'exit_observations.json', observations)
                    else:
                        attempt = run_cpu_container(monitor, argv, label='fine-lossless-'+phase)
                    break
                except BusinessBusy:
                    core.status('waiting_platform', stage='lossless_'+phase); monitor.rearm()
    terminal, release = read_json(attempt/'terminal.json'), read_json(attempt/'release.json')
    if (terminal.get('Running') is not False or terminal.get('Pid') != 0
            or terminal.get('ExitCode') != 0 or terminal.get('OOMKilled')
            or release.get('released') is not True or identity() != value):
        raise RuntimeError('Lossless worker did not exit/release successfully')
    result = read_json(output_path(phase))
    if result.get('passed') is not True:
        raise RuntimeError('Lossless worker output did not pass')
    proof = {'passed': True, 'at': now(), 'phase': phase, 'operation': value,
        'attempt': str(attempt), 'output_sha256': sha_file(output_path(phase)),
        'terminal_sha256': sha_file(attempt/'terminal.json'), 'release_sha256': sha_file(attempt/'release.json')}
    atomic_json(seal, proof)
    return proof


def run():
    verify_prefix()
    for phase in ('contracts', *SUFFIX):
        try:
            launch(phase)
        except Exception as exc:
            core.status('stopped_error', stage='lossless_'+phase, reason=str(exc),
                        error_type=type(exc).__name__, full_scope_complete=False)
            raise
    core.status('pipeline_complete', full_scope_complete=False,
                pending='Final source/data/metrics/resource completion audit')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('audit', 'status', 'run', 'contracts', *SUFFIX))
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--lease-path', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.command, args.lease_path)
    elif args.command == 'audit':
        print(json.dumps({'operation': identity(), 'reused': verify_prefix(), 'resources': spec.budget()},
                         ensure_ascii=False, indent=2))
    elif args.command == 'status':
        print(json.dumps(core.status(), ensure_ascii=False, indent=2))
    elif args.command == 'run':
        run()
    else:
        launch(args.command)


if __name__ == '__main__':
    main()
