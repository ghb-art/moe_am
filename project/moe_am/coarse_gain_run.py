"""Execution-only entry for bounded batching of exact lazy marginal refreshes.

Only select workers are redirected. Scientific sources, lazy heap ordering,
FP64 reduction, candidate identities and all other campaign phases stay with
the original implementation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import runpy
import shutil
import sys
import time
import unittest
import io
from contextlib import redirect_stderr, redirect_stdout

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from . import wildchat_coarse as campaign
from . import wildchat_spec as s


CORE_REVISION = 'c11651e78ea26dff0a11a48a77851334e7021aab444c51a6309f69e425911c96'
SCIENCE_IDENTITY = 'e5d77585fbb842faa740d0285d7537e8c913f86412982c6fbce727e4d4b38413'
OP_FILES = ('moe_am/coarse_lazy_batch.py', 'tests/test_coarse_lazy_batch.py',
            'moe_am/coarse_gain_run.py', 'moe_am/coarse_exit_race.py')
GAIN_TEST_MODULE = 'tests.test_coarse_lazy_batch'
GAIN_TEST_COUNT = 11
BASE = Path('/opt/moe/project')
ORIGINAL_RUN, ORIGINAL_WORKER = campaign.run, campaign.worker


def operation_sources():
    result = {name: sha_file(BASE / name) for name in OP_FILES}
    result['execution/probe_real_gains.py'] = sha_file(
        s.EXECUTION / 'gain_batch_execution/probe_real_gains.py')
    return result


def operation_path(name):
    if name == 'execution/probe_real_gains.py':
        return s.EXECUTION / 'gain_batch_execution/probe_real_gains.py'
    return BASE / name


def prototype_preserved(path):
    """Only the explicitly archived first prototype may be superseded."""
    folder = s.EXECUTION / 'gain_batch_execution'
    archive = folder / 'prototype_first_refresh'
    manifest = read_json(archive / 'archive_manifest.json')
    relative = str(Path(path).relative_to(folder))
    expected = manifest.get('files', {}).get(relative)
    return (manifest.get('unused_first_refresh_prototype') is True and expected is not None
            and sha_file(path) == expected and sha_file(archive / relative) == expected)


def verify_core():
    config = read_json(s.ROOT / 'run_config.json')
    current = campaign.sources()
    body = {key: config[key] for key in
            ('sources', 'protocol', 'inputs', 'preparation_sha256')}
    if (config.get('identity') != SCIENCE_IDENTITY or digest(body) != SCIENCE_IDENTITY
            or config['sources'] != current or digest(current) != CORE_REVISION
            or digest(config['protocol']) != digest(campaign.protocol())):
        raise RuntimeError('Frozen coarse campaign identity/source/protocol differs')
    tests = campaign.verify_contracts()
    if tests.get('tests') != 160 or tests.get('cuda_initialized') is not False:
        raise RuntimeError('Original 160 fixed-image CPU contracts are not verified')
    if sha_file(s.ROOT / 'prepare_complete.json') != config['preparation_sha256']:
        raise RuntimeError('Frozen preparation receipt differs')
    for name, expected in config['inputs'].items():
        if sha_file(s.ROOT / 'inputs' / name) != expected:
            raise RuntimeError('Frozen formal input differs: ' + name)
    return current


def verify_execution_proofs():
    """Require actual fixed-image tests and a real-candidate numerical probe."""
    folder = s.EXECUTION / 'gain_batch_execution'
    actual = operation_sources()
    required = {name: actual[name] for name in OP_FILES[:2]}
    proofs = {}
    for name in ('fixed_image_tests.json', 'real_probe.json'):
        path = folder / name
        proof = read_json(path)
        if (proof.get('passed') is not True or proof.get('core_revision') != CORE_REVISION
                or any(proof.get('adapter_sources', {}).get(k) != v
                       for k, v in required.items())):
            raise RuntimeError('Actual gain execution proof is missing/stale: ' + name)
        proofs[name] = sha_file(path)
    fixed = read_json(folder / 'fixed_image_tests.json')
    log = folder / 'fixed_image_tests.log'
    if fixed.get('exit_code') != 0 or sha_file(log) != fixed.get('log_sha256'):
        raise RuntimeError('Actual gain contract execution/log differs')
    summary = json.loads(log.read_text().partition('\n')[0])
    if (summary.get('tests') != GAIN_TEST_COUNT or summary.get('passed') is not True
            or summary.get('skips') != 0 or summary.get('CUDA_initialized') is not False):
        raise RuntimeError('Gain contracts did not run all eleven CPU tests without skips')
    if read_json(folder / 'real_probe.json').get('probe_source_sha256') != actual['execution/probe_real_gains.py']:
        raise RuntimeError('Real-candidate probe source differs')
    return proofs


def snapshot_operation(proofs):
    hashes = operation_sources()
    revision = digest(hashes)
    folder = s.EXECUTION / 'gain_batch_execution'
    for name, expected in hashes.items():
        for prefix in (folder / 'source', folder / 'revisions' / revision):
            target = prefix / name
            if target.exists():
                if sha_file(target) != expected:
                    if prefix != folder / 'source' or not prototype_preserved(target):
                        raise RuntimeError('Execution source snapshot differs: ' + str(target))
                    shutil.copyfile(operation_path(name), target)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(operation_path(name), target)
    if operation_sources() != hashes:
        raise RuntimeError('Execution source changed during snapshot')
    atomic_json(folder / 'revision.json', {'at': now(), 'revision': revision,
        'sources': hashes, 'proofs': proofs, 'core_revision': CORE_REVISION,
        'science_identity': SCIENCE_IDENTITY})
    return hashes, revision


def preserved_references(*, include_proofs=True):
    """Hash existing seals/receipts, not unsealed heap/checkpoint work."""
    paths = [s.ROOT / name for name in
             ('run_config.json', 'cpu_tests.json', 'prepare_complete.json')]
    paths += sorted((s.ROOT / 'receipts').glob('*.json'))
    for seal in tuple(paths[3:]):
        paths.append(s.ROOT / 'worker_receipts' / seal.name)
    folder = s.EXECUTION / 'gain_batch_execution'
    if include_proofs:
        paths += [folder / name for name in
                  ('fixed_image_tests.json', 'fixed_image_tests.log', 'real_probe.json')]
    return {str(path): sha_file(path) for path in paths}


def verify_unchanged(core, operations, references):
    if campaign.sources() != core or operation_sources() != operations:
        raise RuntimeError('Scientific or execution source changed during operation')
    for name, expected in references.items():
        if sha_file(name) != expected:
            raise RuntimeError('Existing sealed campaign receipt changed: ' + name)


@contextmanager
def select_dispatcher(*, container_module=None):
    """Change only the module in an original ``select --worker`` launch."""
    if container_module is None:
        from . import c4_guarded_docker_v1 as container_module
    original = container_module.run_cpu_container
    if getattr(original, '_coarse_gain_dispatcher', False):
        raise RuntimeError('Coarse gain dispatcher cannot be nested')

    def dispatched(monitor, argv, *, label):
        replacement = argv
        for index in range(len(argv) - 2):
            if (list(argv[index:index + 3]) == ['-m', 'moe_am.wildchat_coarse', 'select']
                    and '--worker' in argv[index + 3:]):
                replacement = list(argv)
                replacement[index + 1] = 'moe_am.coarse_gain_run'
                break
        return original(monitor, replacement, label=label)

    dispatched._coarse_gain_dispatcher = True
    container_module.run_cpu_container = dispatched
    try:
        yield
    finally:
        container_module.run_cpu_container = original


def select_worker(stage, lease):
    if stage not in s.STAGES:
        raise ValueError('Select requires a fixed campaign stage')
    check_lease(lease)
    core = verify_core()
    proofs = verify_execution_proofs()
    operations = operation_sources()
    revision = digest(operations)
    references = preserved_references()
    folder = s.ROOT / 'selection' / str(stage)
    started = {'at': now(), 'stage': stage, 'science_identity': SCIENCE_IDENTITY,
        'core_revision': CORE_REVISION, 'execution_revision': revision,
        'operation_sources': operations, 'proofs': proofs,
        'optimization': 'Original exact lazy heap; only its singleton gain call uses '
                        'bounded same-generation lookahead batches of at most64 marginals'}
    atomic_json(folder / 'execution_adapter_started.json', started)
    from .coarse_lazy_batch import batched_lazy_refresh
    from . import wildchat_bank as bank
    original_choose = bank.choose
    try:
        with batched_lazy_refresh() as observations:
            ORIGINAL_WORKER('select', None, stage, lease)
        if bank.choose is not original_choose:
            raise RuntimeError('Original scientific choose function was not restored')
        # JSON round-trip both freezes counters and rejects engine references.
        plain = json.loads(json.dumps(observations, allow_nan=False))
        verify_unchanged(core, operations, references)
        worker_path = s.ROOT / 'worker_receipts' / ('select-' + str(stage) + '.json')
        worker = read_json(worker_path)
        if worker.get('passed') is not True or worker.get('sources') != core:
            raise RuntimeError('Original select worker receipt differs')
        adapter = dict(started, passed=True, completed_at=now(), observations=plain,
            original_worker_receipt_sha256=sha_file(worker_path),
            algorithm_changed=False, fp64_reduction_changed=False, tie_rule_changed=False,
            singleton_callsite_replacements=1, lazy_heap_changed=False,
            maximum_batch_size=64, maximum_cached_future_marginals=63)
        adapter_path = folder / 'execution_adapter.json'
        atomic_json(adapter_path, adapter)
        worker['execution_adapter_sha256'] = sha_file(adapter_path)
        atomic_json(worker_path, worker)
    finally:
        verify_unchanged(core, operations, references)


def verify_worker(lease):
    """Run all adapter tests and the native-key probe inside the CPU guard."""
    check_lease(lease)
    core, operations = verify_core(), operation_sources()
    references = preserved_references(include_proofs=False)
    folder = s.EXECUTION / 'gain_batch_execution'
    folder.mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU execution verification already initializedCUDA')
    began = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromName(GAIN_TEST_MODULE)
    if suite.countTestCases() != GAIN_TEST_COUNT:
        raise RuntimeError('Execution adapter test count differs')
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    summary = {'tests': result.testsRun, 'passed': result.wasSuccessful(),
        'skips': len(result.skipped), 'CUDA_initialized': torch.cuda.is_initialized(),
        'Torch_threads': torch.get_num_threads()}
    passed = (summary['passed'] and summary['tests'] == GAIN_TEST_COUNT
              and summary['skips'] == 0 and not summary['CUDA_initialized'])
    summary['passed'] = bool(passed)
    log = folder / 'fixed_image_tests.log'
    log.write_text(json.dumps(summary) + '\n' + output.getvalue())
    atomic_json(folder / 'fixed_image_tests.json', {'passed': bool(passed),
        'at': now(), 'exit_code': 0 if passed else 1, **summary,
        'core_revision': CORE_REVISION, 'source_identity': SCIENCE_IDENTITY,
        'scope': 'Actual fixed-image CPU2/4GiB contracts; single-thread, noCUDA',
        'adapter_sources': {k: operations[k] for k in OP_FILES[:2]},
        'log_sha256': sha_file(log), 'elapsed_s': time.monotonic() - began})
    try:
        if not passed:
            raise RuntimeError('Actual execution-adapter contracts failed/skipped/initializedCUDA')
        check_lease(lease)
        probe = operation_path('execution/probe_real_gains.py')
        old_argv = sys.argv
        try:
            sys.argv = [str(probe), '--lease-path', str(lease)]
            with (folder / 'real_probe.log').open('w') as stream:
                with redirect_stdout(stream), redirect_stderr(stream):
                    runpy.run_path(str(probe), run_name='__main__')
        finally:
            sys.argv = old_argv
        if torch.cuda.is_initialized():
            raise RuntimeError('Actual CPU key probe initializedCUDA')
        check_lease(lease)
        verify_execution_proofs()
    finally:
        verify_unchanged(core, operations, references)


def ensure_verification():
    """Reuse current proofs; otherwise launch one original protected CPU job."""
    try:
        return verify_execution_proofs()
    except (FileNotFoundError, ValueError, RuntimeError):
        folder = s.EXECUTION / 'gain_batch_execution'
        previous = [folder / name for name in
                    ('fixed_image_tests.json', 'fixed_image_tests.log', 'real_probe.json', 'real_probe.log')
                    if (folder / name).exists()]
        if any(not prototype_preserved(path) for path in previous):
            raise RuntimeError('Preserve/archive stale execution proofs before guarded verification')
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    with campaign.guarded() as guard:
        parent = cpu_monitor_type(guard.GammaBudgetMonitor)
        with parent(output=s.ROOT, execution=s.EXECUTION, poll=1) as monitor:
            configure(monitor, s.ROOT, s.MODEL)
            for name in ('tmp', 'mplconfig', 'hf_cache'):
                (s.EXECUTION / name).mkdir(exist_ok=True)
            argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                'OPENBLAS_NUM_THREADS=1', 'CUDA_VISIBLE_DEVICES=',
                'TMPDIR=' + str(s.EXECUTION / 'tmp'),
                'MPLCONFIGDIR=' + str(s.EXECUTION / 'mplconfig'),
                'HF_HOME=' + str(s.EXECUTION / 'hf_cache'),
                'python3', '-m', 'moe_am.coarse_gain_run', 'verify', '--worker',
                '--lease-path', str(monitor.path)]
            while True:
                campaign.status('waiting_cpu', stage='execution-gain-verify')
                try:
                    run_cpu_container(monitor, argv, label='coarse-gain-verify')
                    break
                except BusinessBusy:
                    campaign.status('waiting_business', stage='execution-gain-verify')
                    monitor.rearm()
    return verify_execution_proofs()


def run(command='run', stage=None):
    core = verify_core()
    proofs = ensure_verification()
    if command == 'verify':
        snapshot_operation(proofs)
        return
    operations, _ = snapshot_operation(proofs)
    references = preserved_references()
    from .coarse_exit_race import campaign_exit_race_control
    try:
        with campaign_exit_race_control(), select_dispatcher():
            ORIGINAL_RUN(command, stage=stage)
    finally:
        verify_unchanged(core, operations, references)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('verify', 'run', 'select'))
    parser.add_argument('--stage', type=int, choices=s.STAGES)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--lease-path')
    args = parser.parse_args()
    if args.command == 'select' and args.stage is None:
        parser.error('select requires --stage')
    if args.worker:
        if args.command not in ('verify', 'select') or not args.lease_path:
            parser.error('--worker requires verify/select with --lease-path')
        if args.command == 'verify':
            if args.stage is not None:
                parser.error('verify does not accept --stage')
            verify_worker(args.lease_path)
        else:
            select_worker(args.stage, args.lease_path)
    else:
        if args.command != 'select' and args.stage is not None:
            parser.error('verify/run do not accept --stage')
        run(args.command, args.stage)


if __name__ == '__main__':
    main()
