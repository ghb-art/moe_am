"""Finish the user-amended 800-request campaign without changing frozen science."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import unittest

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from . import wildchat_coarse as original
from . import wildchat_spec as spec
from . import coarse_gain_run as gain

BASE = Path('/opt/moe/project')
SCOPE = spec.EXECUTION / 'scope800'
STAGES = (200, 400, 800)
TESTS = ('tests.test_coarse_800_run', 'tests.test_coarse_800_export',
         'tests.test_coarse_800_report')
PROJECT_FILES = ('moe_am/coarse_800_run.py', 'moe_am/coarse_800_export.py',
                 'moe_am/coarse_800_report.py', 'tests/test_coarse_800_run.py',
                 'tests/test_coarse_800_export.py', 'tests/test_coarse_800_report.py')
AUDITS = ('verify_audit_numeric.py', 'audit_captures.py', 'audit_bank.py', 'audit_accuracy.py')


def amendment():
    value = read_json(SCOPE / 'user_amendment.json')
    if (value.get('passed') is not True or value.get('final_stage') != 800
            or value.get('build_requests') != 800 or value.get('build_per_category') != 100
            or value.get('validation_requests') != 80 or value.get('representatives') != 1024
            or value.get('stages') != list(STAGES) or value.get('cancelled_stages') != [1000]):
        raise RuntimeError('User amendment differs from the explicit 800-request scope')
    return value


def new_sources():
    paths = [BASE / name for name in PROJECT_FILES]
    paths += [SCOPE / 'final_audit' / name for name in (*AUDITS, 'independent_audit_sources.json')]
    return {str(path): sha_file(path) for path in paths}


def bindings():
    value = amendment()
    core = gain.verify_core()
    operations = gain.operation_sources()
    if digest(operations) != value['execution_revision'] or digest(core) != value['core_revision']:
        raise RuntimeError('Original frozen science/execution changed')
    for name, path in (('original_run_config_sha256', spec.ROOT / 'run_config.json'),
                       ('build_input_sha256', spec.ROOT / 'inputs/build.jsonl'),
                       ('validation_input_sha256', spec.ROOT / 'inputs/validation.jsonl'),
                       ('stage_manifest_sha256', spec.ROOT / 'collection/build/trace_manifest_0800.json')):
        if sha_file(path) != value[name]:
            raise RuntimeError('Preserved input/trace identity differs: ' + str(path))
    if sha_file(value['active_build_manifest_path']) != value['active_build_manifest_sha256']:
        raise RuntimeError('Effective 800-request membership changed')
    sources = new_sources()
    if sha_file(BASE / 'moe_am/coarse_execution_audit.py') != 'd9a147874e218aad4e4e15d41f8a61e0fceaa6ba6c42e3d5ec3d8c02cd3fda1f':
        raise RuntimeError('Previously tested derived cost helper changed')
    return {'scope_identity': digest(value), 'amendment_sha256': sha_file(SCOPE / 'user_amendment.json'),
            'original_science_identity': value['original_science_identity'],
            'core_revision': digest(core), 'execution_revision': digest(operations),
            'source_revision': digest(sources), 'sources': sources}


def output_for(phase):
    return {'contracts': SCOPE / 'contracts_complete.json',
            'export': SCOPE / 'export_complete.json',
            'report': spec.ROOT / 'report/publication.json',
            'audits': SCOPE / 'final_audit/worker_audits_complete.json'}[phase]


def verify_output(phase):
    path = output_for(phase)
    if read_json(path).get('passed') is not True:
        raise RuntimeError('Missing successful amended output: ' + phase)
    return path


def _run_numeric_selfcheck(path, lease, log_path):
    """Fresh interpreter in the same guarded container, not the Torch worker."""
    with Path(log_path).open('w') as log:
        subprocess.run([sys.executable, str(path), '--lease-path', str(lease)],
                       stdout=log, stderr=log, check=True)


def audits_worker(lease):
    folder = SCOPE / 'final_audit'
    outputs = {}
    for index, name in enumerate(AUDITS):
        check_lease(lease)
        spec.budget()
        if not index:
            _run_numeric_selfcheck(folder / name, lease, folder / (name + '.log'))
        else:
            old = sys.argv
            try:
                sys.argv = [str(folder / name), '--lease-path', str(lease)]
                with (folder / (name + '.log')).open('w') as log, redirect_stdout(log), redirect_stderr(log):
                    runpy.run_path(str(folder / name), run_name='__main__')
            finally:
                sys.argv = old
        outputs[str(folder / (name + '.log'))] = sha_file(folder / (name + '.log'))
        if not index:
            summary = json.loads((folder / (name + '.log')).read_text().rstrip().rsplit('\n', 1)[-1])
            if summary.get('passed') is not True or summary.get('production_files_read') is not False:
                raise RuntimeError('Synthetic independent numeric self-check did not pass')
        else:
            name_out = ('final_capture_audit.json', 'final_bank_audit.json', 'accuracy_audit.json')[index - 1]
            result = folder / name_out
            if read_json(result).get('passed') is not True:
                raise RuntimeError('Independent scope800 audit failed: ' + name)
            outputs[str(result)] = sha_file(result)
    # Only this sequential CPU worker uses the derived helper. Restore its
    # stage parameter even on failure; frozen source files remain untouched.
    from . import coarse_execution_audit as costs
    previous = costs.STAGES
    try:
        costs.STAGES = STAGES
        result = costs.buildreport(final=True)
    finally:
        costs.STAGES = previous
    if not result.get('passed') or not result.get('final'):
        raise RuntimeError('Amended execution/storage appendix failed')
    provenance = spec.ROOT / 'execution_audit/scope800_provenance.json'
    atomic_json(provenance, {'passed': True, 'at': now(), 'stages': list(STAGES),
        'scope_identity': bindings()['scope_identity'], 'amendment_sha256': sha_file(SCOPE / 'user_amendment.json'),
        'adapter_source_sha256': sha_file(__file__), 'original_helper_sha256': sha_file(costs.__file__),
        'scope': 'Original derived helper with STAGES=(200,400,800); no original1000 completion asserted. This audit attempt is still in flight; its terminal wall/release are recorded by the parent.'})
    publication_path = spec.ROOT / 'execution_audit/publication.json'
    publication = read_json(publication_path)
    publication.update(scope_identity=bindings()['scope_identity'], stages=list(STAGES),
                       amendment_sha256=sha_file(SCOPE / 'user_amendment.json'))
    publication['outputs'][provenance.name] = sha_file(provenance)
    atomic_json(publication_path, publication)
    outputs[str(provenance)] = sha_file(provenance)
    outputs[str(spec.ROOT / 'execution_audit/publication.json')] = sha_file(spec.ROOT / 'execution_audit/publication.json')
    atomic_json(output_for('audits'), {'passed': True, 'at': now(), 'bindings': bindings(),
        'outputs': outputs, 'all_requirements_manually_verified': False})


def worker(phase, lease):
    import torch
    torch.set_num_threads(1)
    check_lease(lease)
    spec.budget()
    before = bindings()
    began = time.monotonic()
    if phase == 'contracts':
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        if not result.wasSuccessful() or result.skipped or result.testsRun < 5:
            raise RuntimeError('Scope800 contracts failed, skipped or absent')
        atomic_json(output_for(phase), {'passed': True, 'at': now(), 'tests': result.testsRun,
            'skips': 0, 'CUDA_initialized': torch.cuda.is_initialized(), 'bindings': before})
    elif phase == 'export':
        from .coarse_800_export import export_800
        export_800(lease=lease)
    elif phase == 'report':
        from .coarse_800_report import report_800
        report_800(lease=lease)
    elif phase == 'audits':
        audits_worker(lease)
    else:
        raise ValueError('Unknown amended CPU phase')
    check_lease(lease)
    spec.budget()
    if torch.cuda.is_initialized() or bindings() != before:
        raise RuntimeError('Scope800 worker initializedCUDA or changed its sources')
    output = verify_output(phase)
    atomic_json(SCOPE / 'worker_receipts' / (phase + '.json'), {'passed': True, 'at': now(),
        'phase': phase, 'bindings': before, 'wall_seconds': time.monotonic() - began,
        'output': str(output), 'output_sha256': sha_file(output)})


def launch(phase):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    expected = bindings()
    seal = SCOPE / 'receipts' / (phase + '.json')
    if seal.exists():
        result = read_json(seal)
        proof = SCOPE / 'worker_receipts' / (phase + '.json')
        if (result.get('passed') is not True or result['bindings'] != expected
                or result['worker_receipt_sha256'] != sha_file(proof)
                or read_json(proof)['output_sha256'] != sha_file(verify_output(phase))):
            raise RuntimeError('Sealed amended phase differs: ' + phase)
        return result
    with original.guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=spec.ROOT, execution=spec.EXECUTION, poll=1) as monitor:
            configure(monitor, spec.ROOT, spec.MODEL)
            if spec.FONT.exists():
                monitor.extra_mounts.append((str(spec.FONT), str(spec.FONT), True))
            argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                    'CUDA_VISIBLE_DEVICES=', 'TMPDIR=' + str(spec.EXECUTION / 'tmp'),
                    'MPLCONFIGDIR=' + str(spec.EXECUTION / 'mplconfig'),
                    'HF_HOME=' + str(spec.EXECUTION / 'hf_cache'),
                    'python3', '-m', 'moe_am.coarse_800_run', phase, '--worker', '--lease-path', str(monitor.path)]
            while True:
                original.status('waiting_cpu', stage='scope800-' + phase)
                try:
                    attempt = run_cpu_container(monitor, argv, label='wildchat-scope800-' + phase)
                    break
                except BusinessBusy:
                    original.status('waiting_business', stage='scope800-' + phase)
                    monitor.rearm()
    proof = SCOPE / 'worker_receipts' / (phase + '.json')
    result = read_json(proof)
    terminal, release = read_json(attempt / 'terminal.json'), read_json(attempt / 'release.json')
    if (not result.get('passed') or result['bindings'] != expected or bindings() != expected
            or not release.get('released') or terminal.get('Running') is not False
            or terminal.get('Pid') != 0 or terminal.get('ExitCode') != 0 or terminal.get('OOMKilled')):
        raise RuntimeError('Amended worker or resource release not verified')
    out = verify_output(phase)
    if sha_file(out) != result['output_sha256']:
        raise RuntimeError('Amended output differs after worker exit')
    value = {'passed': True, 'at': now(), 'phase': phase, 'attempt': str(attempt),
        'bindings': expected, 'worker_receipt_sha256': sha_file(proof),
        'scientific_receipt_sha256': sha_file(out), 'release_sha256': sha_file(attempt / 'release.json')}
    atomic_json(seal, value)
    return value


def freeze_sources():
    value = bindings()
    path = SCOPE / 'source_identity.json'
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError('Frozen amended sources changed')
    else:
        for name in value['sources']:
            source = Path(name)
            relative = source.relative_to(BASE) if source.is_relative_to(BASE) else Path('final_audit') / source.name
            target = SCOPE / 'source' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        atomic_json(path, value)
    return value


def seal_core(value):
    """Keep one core timestamp so resumed audits retain their input identities."""
    path = SCOPE / 'core_complete.json'
    root_path = spec.ROOT / 'complete.json'
    if path.exists():
        previous = read_json(path)
        if ({k: v for k, v in previous.items() if k != 'at'}
                != {k: v for k, v in value.items() if k != 'at'}):
            raise RuntimeError('Existing amended core completion differs')
        if root_path.exists() and read_json(root_path) != previous:
            raise RuntimeError('Existing root completion differs from amended core')
        if not root_path.exists():
            atomic_json(root_path, previous)
        return previous
    if root_path.exists():
        raise RuntimeError('Root completion already belongs to another run')
    atomic_json(path, value)
    atomic_json(root_path, value)
    return value


def run():
    spec.budget()
    gain.verify_execution_proofs()
    launch('contracts')
    identity = freeze_sources()
    from .coarse_exit_race import campaign_exit_race_control
    with campaign_exit_race_control(), gain.select_dispatcher():
        original.launch('select', stage=800)
        original.launch('validate', stage=800)
    launch('export')
    launch('report')
    core = {'passed': True, 'at': now(), 'identity': identity['scope_identity'], **identity,
        'stages': list(STAGES), 'final_stage': 800, 'build_requests': 800,
        'validation_requests': 80, 'cancelled_stages': [1000], 'audits_pending': True,
        'scope': 'User-amended800 core outputs complete; independent/manual audit not yet complete',
        'receipts': {name: sha_file(SCOPE / 'receipts' / (name + '.json')) for name in ('contracts', 'export', 'report')},
        'original_phase_receipts': {name: sha_file(spec.ROOT / 'receipts' / (name + '.json'))
                                    for name in ('select-800', 'validate-800')}, 'automatic_resume': False}
    seal_core(core)
    launch('audits')
    atomic_json(SCOPE / 'pipeline_complete.json', {'passed': True, 'at': now(),
        'scope_identity': identity['scope_identity'], 'core_complete_sha256': sha_file(SCOPE / 'core_complete.json'),
        'audits_receipt_sha256': sha_file(SCOPE / 'receipts/audits.json'),
        'manual_completion_pending': True, 'automatic_resume': False})
    original.status('scope800_audited_manual_review_pending', final_stage=800, automatic_resume=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'status', 'contracts', 'export', 'report', 'audits'))
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--lease-path')
    args = parser.parse_args()
    if args.worker:
        if args.command in ('run', 'status') or not args.lease_path:
            parser.error('Worker needs a CPU phase and lease')
        worker(args.command, args.lease_path)
    elif args.command == 'run':
        run()
    elif args.command == 'status':
        print(json.dumps({'amendment': amendment(), 'status': read_json(spec.ROOT / 'status.json'),
            'pipeline_complete': (SCOPE / 'pipeline_complete.json').exists()}, ensure_ascii=False))
    else:
        launch(args.command)


if __name__ == '__main__':
    main()
