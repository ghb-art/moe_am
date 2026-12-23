"""Fixed coarse + CPU SIM-LRU entry; old controllers and sources stay frozen.

All launches use the existing platform-priority container monitor. CPU-only
commands do not initialize CUDA. No background job is started on import.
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
from . import fine_sim_lru_spec as spec

BASE = Path('/opt/moe/project')
PHASES = ('contracts', 'prepare', 'coarse_equivalence', 'smoke', 'calibrate',
          'collect', 'evaluate', 'benchmark', 'report')


class CapacityBlocked(RuntimeError):
    pass


def sources():
    # Never use the historical wildchat_*.py glob for a successor's files.
    paths = [BASE/'moe_am/fine_sim_lru.py', *sorted((BASE/'moe_am').glob('fine_sim_lru_*.py')),
             *sorted((BASE/'tests').glob('test_fine_sim_lru_*.py'))]
    return {str(p): sha_file(p) for p in paths}


def parent_identity():
    path = spec.OLD_EXECUTION/'scope800/final_scope800_completion.json'
    value = read_json(path)
    if (value.get('passed') is not True or value.get('status') != 'complete_scope800'
            or value.get('requirements') != 47 or value.get('verified') != 47
            or value.get('bank_bytes') != 238389024):
        raise RuntimeError('The final800 coarse campaign has not been fully sealed')
    # Explicit old paths remain authoritative even after new files are added.
    config = read_json(spec.OLD_ROOT/'run_config.json')
    for name, expected in config['sources'].items():
        if sha_file(name) != expected:
            raise RuntimeError('Frozen original scientific source changed: '+name)
    manifest = read_json(spec.BANK/'manifest.json')
    if (manifest.get('passed') is not True or manifest.get('records') != 1024
            or manifest.get('model_revision') != spec.REVISION
            or manifest.get('target_layers') != list(spec.LAYERS)
            or manifest.get('values_dtype') != 'BF16'):
        raise RuntimeError('Fixed coarse bank schema/model differs')
    return {'parent_receipt': str(path), 'parent_receipt_sha256': sha_file(path),
            'old_science_identity': config['identity'],
            'coarse_manifest_sha256': sha_file(spec.BANK/'manifest.json'),
            'coarse_tensor_sha256': manifest['files']['bank.safetensors']['sha256'],
            'model_revision': spec.REVISION}


def bindings():
    return {**parent_identity(), 'new_sources': sources(), 'source_revision': digest(sources())}


def snapshot_sources(value):
    """Keep source bytes for this exact revision without copying old payloads."""
    folder = spec.EXECUTION/'source'/value['source_revision']
    for source, expected in value['new_sources'].items():
        target = folder/Path(source).relative_to(BASE)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            shutil.copyfile(source, target)
        if sha_file(target) != expected:
            raise RuntimeError('Successor source snapshot differs: '+str(target))
    atomic_json(folder/'identity.json', value)


def status(phase=None, **fields):
    path = spec.ROOT/'status.json'
    if phase is not None:
        spec.ROOT.mkdir(parents=True, exist_ok=True)
        atomic_json(path, {'phase': phase, 'updated_at': now(), 'automatic_resume': False, **fields})
    return read_json(path) if path.exists() else {'phase': 'not_started', 'automatic_resume': False}


@contextmanager
def guarded():
    """Reuse the original business/device/lifecycle guard with this data root."""
    from . import cpu_fast_pipeline as base
    old = base.ROOT, base.EXECUTION, base.space
    base.ROOT, base.EXECUTION, base.space = spec.ROOT, spec.EXECUTION, spec.budget
    try:
        with base.guarded() as guard:
            # This value is descriptive; spec.budget checks the shared total.
            guard.RUN_LIMIT = spec.GLOBAL_LIMIT
            yield guard
    finally:
        base.ROOT, base.EXECUTION, base.space = old


def phase_output(phase):
    return spec.ROOT/'phases'/(phase+'.json')


def phase_artifacts(phase):
    """Bind small transaction receipts; raw tensors are checked by each reader."""
    folders = {'coarse_equivalence': 'coarse_equivalence', 'calibrate': 'calibration',
               'evaluate': 'evaluation', 'benchmark': 'benchmark', 'report': 'report'}
    paths = []
    if phase == 'prepare':
        paths = [spec.ROOT/name for name in ('prepare_complete.json', 'storage_forecast.json',
                                            'inputs/validation.jsonl', 'inputs/test.jsonl')]
    elif phase in ('smoke', 'collect'):
        role = 'smoke' if phase == 'smoke' else 'test'
        paths = list((spec.ROOT/'native_capture'/role).rglob('*.json'))
        paths += list((spec.ROOT/'collection'/role).glob('*.json'))
    elif phase in folders:
        folder = spec.ROOT/folders[phase]
        paths = list(folder.rglob('*.json'))
        if phase == 'report':
            paths += [p for p in folder.iterdir() if p.suffix in ('.md', '.svg', '.csv')]
    return {str(p): sha_file(p) for p in sorted(set(paths))
            if p.is_file() and not p.name.startswith('.')}


def verify_sealed_phase(phase, proof, expected):
    if (proof.get('passed') is not True or proof.get('bindings') != expected
            or proof.get('output_sha256') != sha_file(phase_output(phase))):
        raise RuntimeError('Sealed successor phase identity/output differs')
    attempt = Path(proof['attempt'])
    for name in ('terminal', 'release'):
        if sha_file(attempt/(name+'.json')) != proof[name+'_sha256']:
            raise RuntimeError('Sealed phase exit/release receipt changed')
    terminal, release = read_json(attempt/'terminal.json'), read_json(attempt/'release.json')
    if (terminal.get('Running') is not False or terminal.get('Pid') != 0
            or terminal.get('ExitCode') != 0 or terminal.get('OOMKilled')
            or release.get('released') is not True):
        raise RuntimeError('Sealed phase did not terminate and release successfully')
    value = read_json(phase_output(phase))
    if value.get('passed') is not True or value.get('bindings') != expected:
        raise RuntimeError('Sealed phase worker did not pass with this source')
    if value.get('scientific_outputs') != phase_artifacts(phase):
        raise RuntimeError('Sealed phase scientific receipts changed')
    return proof


def validation_items():
    return read_json(spec.OLD_ROOT/'collection/validation/trace_manifest.json')['traces']


def cpu_context():
    from .coarse_replay import context
    return context(spec.MODEL)


def _worker_action(phase, lease):
    if phase == 'contracts':
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromNames(spec.TEST_MODULES))
        if not result.wasSuccessful() or result.skipped or result.testsRun < 10:
            raise RuntimeError('Fine-bank fixed-image contracts failed/skipped/absent')
        return {'passed': True, 'tests': result.testsRun, 'skips': 0}
    if phase == 'prepare':
        from .fine_sim_lru_data import prepare
        return prepare()
    if phase in ('smoke', 'collect'):
        from .fine_sim_lru_data import collect
        if phase == 'collect':
            # Reserve all remaining scientific outputs before the first test.
            require_full_capacity()
        return collect('smoke' if phase == 'smoke' else 'test', lease=lease)
    from . import fine_sim_lru_replay as replay
    context = cpu_context()
    if phase == 'coarse_equivalence':
        return replay.coarse_reference_check(spec.BANK, validation_items(), context,
                    spec.ROOT/'coarse_equivalence', lease=lease)
    if phase == 'calibrate':
        if not (spec.ROOT/'receipts/smoke.json').is_file():
            raise RuntimeError('Two validation-request real smoke is required first')
        return replay.calibrate_tau(spec.BANK, validation_items(), spec.ROOT/'calibration',
                                    context, bindings=bindings(), lease=lease)
    if phase == 'evaluate':
        from .fine_sim_lru_data import test_manifest
        calibration = read_json(spec.ROOT/'calibration/complete.json')
        tau = calibration['selected_tau']
        receipts = []
        for seed in (spec.SEED, spec.SENSITIVITY_SEED):
            for mode in spec.MODES:
                receipts.append(replay.run_stream(spec.BANK, test_manifest()['traces'],
                    spec.ROOT/'evaluation'/('seed'+str(seed))/mode, context,
                    mode=mode, tau=tau if mode == 'coarse_sim_lru' else None,
                    seed=seed, bindings=bindings(), lease=lease, resume=True))
        return {'passed': all(r.get('passed') is True for r in receipts), 'streams': receipts}
    if phase == 'benchmark':
        return replay.benchmark_prefixes(spec.BANK, spec.ROOT, context,
                                         bindings=bindings(), lease=lease)
    if phase == 'report':
        from .fine_sim_lru_report import report
        return report()
    raise ValueError('Unknown phase: '+phase)


def require_full_capacity():
    path = spec.ROOT/'storage_forecast.json'
    if not path.is_file():
        raise RuntimeError('Missing full-stage storage forecast before test collection')
    value = read_json(path)
    needed = value.get('additional_required_bytes')
    if type(needed) is not int or needed < 0:
        raise RuntimeError('Storage forecast has no explicit additional byte count')
    try:
        return spec.budget(needed)
    except RuntimeError as exc:
        raise CapacityBlocked(str(exc)) from exc


def worker(phase, lease):
    import torch
    torch.set_num_threads(4 if phase in ('smoke', 'collect') else 1)
    spec.budget(); check_lease(lease)
    before = bindings(); began = time.monotonic()
    result = _worker_action(phase, lease)
    if not isinstance(result, dict) or result.get('passed') is not True:
        raise RuntimeError('Worker did not publish a successful phase result')
    if phase not in ('smoke', 'collect') and torch.cuda.is_initialized():
        raise RuntimeError('CPU-only fine-bank worker initialized CUDA')
    if bindings() != before:
        raise RuntimeError('New or inherited source changed during the worker')
    check_lease(lease); spec.budget()
    atomic_json(phase_output(phase), {'passed': True, 'at': now(), 'phase': phase,
        'bindings': before, 'wall_seconds': time.monotonic()-began,
        'result': result, 'CUDA_initialized': torch.cuda.is_initialized(),
        'scientific_outputs': phase_artifacts(phase)})


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_async_guard import run_gpu_container
    from .qwen36_exit_control import exit_race_control
    before = bindings(); seal = spec.ROOT/'receipts'/(phase+'.json')
    snapshot_sources(before)
    if seal.is_file():
        return verify_sealed_phase(phase, read_json(seal), before)
    gpu = phase in ('smoke', 'collect')
    if phase == 'collect':
        require_full_capacity()
    spec.budget()
    with guarded() as guard:
        monitor_type = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with monitor_type(output=spec.ROOT, execution=spec.EXECUTION, poll=1) as monitor:
            configure(monitor, spec.ROOT, spec.MODEL)
            for name in ('tmp', 'hf_cache', 'mplconfig'):
                (spec.EXECUTION/name).mkdir(parents=True, exist_ok=True)
            if spec.FONT.exists():
                monitor.extra_mounts.append((str(spec.FONT), str(spec.FONT), True))
            threads = '4' if gpu else '1'
            argv = ['env', 'OMP_NUM_THREADS='+threads, 'MKL_NUM_THREADS='+threads,
                    'OPENBLAS_NUM_THREADS='+threads, 'TMPDIR='+str(spec.EXECUTION/'tmp'),
                    'HF_HOME='+str(spec.EXECUTION/'hf_cache'), 'MPLCONFIGDIR='+str(spec.EXECUTION/'mplconfig')]
            if not gpu:
                argv.append('CUDA_VISIBLE_DEVICES=')
            argv += ['python3', '-m', 'moe_am.fine_sim_lru', phase,
                     '--worker', '--lease-path', str(monitor.path)]
            while True:
                status('waiting_gpu' if gpu else 'waiting_cpu', stage=phase)
                try:
                    if gpu:
                        with exit_race_control():
                            attempt = run_gpu_container(monitor, argv, label='fine-sim-lru-'+phase)
                    else:
                        attempt = run_cpu_container(monitor, argv, label='fine-sim-lru-'+phase)
                    break
                except BusinessBusy:
                    status('waiting_platform', stage=phase); monitor.rearm()
    terminal, release = read_json(attempt/'terminal.json'), read_json(attempt/'release.json')
    if (terminal.get('Running') is not False or terminal.get('Pid') != 0
            or terminal.get('ExitCode') != 0 or terminal.get('OOMKilled')
            or release.get('released') is not True or bindings() != before):
        raise RuntimeError('Successor worker identity/exit/release not verified')
    out = read_json(phase_output(phase))
    if out.get('passed') is not True or out['bindings'] != before:
        raise RuntimeError('Successor scientific phase result differs')
    proof = {'passed': True, 'at': now(), 'phase': phase, 'bindings': before,
        'attempt': str(attempt), 'output_sha256': sha_file(phase_output(phase)),
        'terminal_sha256': sha_file(attempt/'terminal.json'), 'release_sha256': sha_file(attempt/'release.json')}
    atomic_json(seal, proof)
    status(phase+'_complete', stage=phase)
    return proof


def audit():
    return {'passed': True, 'at': now(), 'parent': parent_identity(),
            'resources': spec.budget(), 'status': status(), 'entry': 'python3 -m moe_am.fine_sim_lru',
            'methods': list(spec.MODES), 'capacity': spec.CAPACITY,
            'source_revision': digest(sources()), 'no_work_started_by_audit': True}


def run():
    for phase in PHASES:
        try:
            launch(phase)
        except CapacityBlocked as exc:
            status('waiting_capacity', stage=phase, reason=str(exc),
                   full_scope_complete=False, automatic_resume=False)
            return
        except Exception as exc:
            status('stopped_error', stage=phase, error_type=type(exc).__name__,
                   reason=str(exc), full_scope_complete=False)
            raise
    status('pipeline_complete', automatic_resume=False,
           full_scope_complete=False, pending='Final independent completion audit')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('audit', 'run', 'status', *PHASES))
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--lease-path', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.command, args.lease_path)
    elif args.command == 'status':
        print(json.dumps(status(), ensure_ascii=False, indent=2))
    elif args.command == 'audit':
        print(json.dumps(audit(), ensure_ascii=False, indent=2))
    elif args.command == 'run':
        run()
    else:
        launch(args.command)


if __name__ == '__main__':
    main()
