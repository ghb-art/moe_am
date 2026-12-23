"""Resume the sealed comparison with evaluator-owned smoke residual auditing.

Old scientific sources/data stay frozen. The added revision changes only the
smoke truth source, preserves all prediction checks, and never wraps formal
request execution. Already accepted demand smoke is reused.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import time
import unittest

from .common import atomic_json, digest, now, read_json, sha_file
from . import cpu_incremental_timing as main

ROOT, EXECUTION = main.ROOT, main.EXECUTION
RECOVERY = EXECUTION/'recovery'
FAILED = EXECUTION/'guard/attempts/cpu-specialized-smoke-incremental_20261105T182339_6c8bf191'
FILES = ('cpu_incremental_timing_recovery.py', 'cpu_incremental_live_audit.py')
TESTS = ('tests.test_cpu_incremental_live_audit', 'tests.test_cpu_incremental_timing_recovery')


def sources():
    return {name: sha_file(main.campaign.source_path(name)) for name in (*FILES, *TESTS)}


def revision_content():
    config = read_json(ROOT/'run_config.json')
    for name, expected in config['sources'].items():
        if sha_file(main.campaign.source_path(name)) != expected:
            raise ValueError('Frozen main source changed')
    released = read_json(FAILED/'release.json')
    if not released.get('released') or not released.get('gpu_release', {}).get('verified'):
        raise RuntimeError('Failed original container/GPU release must be verified')
    return {'sources': sources(), 'main_identity': config['identity'],
            'main_config_sha256': sha_file(ROOT/'run_config.json'),
            'failed_attempt': str(FAILED), 'failed_log_sha256': sha_file(FAILED/'worker.log'),
            'failed_release_sha256': sha_file(FAILED/'release.json'),
            'change': 'Smoke source-z truth is read from the evaluator full trace, never the a/m-only predictor history. Original prediction audit stays enabled.',
            'formal_hot_path_changed': False, 'prediction_math_changed': False}


def revision():
    value = read_json(RECOVERY/'revision.json')
    current = revision_content()
    if value.get('identity') != digest(current) or value.get('content') != current:
        raise ValueError('Recovery source/evidence changed')
    return value


def prepare_worker():
    import torch
    torch.set_num_threads(1)
    if torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Fixed CPU-only recovery contracts required')
    before = revision_content()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if (not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized()
            or before != revision_content()):
        raise ValueError('Evaluator smoke-audit regression failed')
    atomic_json(RECOVERY/'tests.json', {'passed': True, 'tests': result.testsRun,
        'content': before, 'cuda_initialized': False, 'at': now()})


def prepare():
    main.space(4 << 20)
    before = revision_content()
    attempt = main.cpu_stage('recovery_prepare_worker', 'cpu-incremental-evaluator-audit-fix')
    proof = read_json(RECOVERY/'tests.json')
    if not proof.get('passed') or proof['content'] != before or before != revision_content():
        raise ValueError('Current evaluator-audit regression evidence required')
    content = revision_content()
    atomic_json(RECOVERY/'revision.json', {'identity': digest(content), 'content': content,
        'tests_sha256': sha_file(RECOVERY/'tests.json'), 'attempt': str(attempt),
        'test_log_sha256': sha_file(attempt/'worker.log'), 'at': now()})
    for name in (*FILES, *TESTS):
        dest = RECOVERY/'source'/(name.replace('.', '_') if name.startswith('tests.') else name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(main.campaign.source_path(name), dest)


@contextmanager
def smoke_audit_source(job):
    if job['arm'] != 'incremental' or job['stage'] != 'smoke':
        yield
        return
    from . import cpu_background_live as live
    from .cpu_incremental_live_audit import installed
    original = live.run
    def checked(ctx, *args, **kwargs):
        record = args[5] if len(args) > 5 else kwargs.get('record')
        if kwargs.get('audit') is not True or record is None:
            raise ValueError('Real smoke must retain all existing audits')
        with installed(record):
            return original(ctx, *args, **kwargs)
    live.run = checked
    try:
        yield
    finally:
        live.run = original


def worker(job):
    proof = revision()
    with smoke_audit_source(job):
        result = main.worker(job)
    base = ROOT/job['arm']/job['stage']/job['mode']/str(job['round'])
    group = read_json(base/'complete.json')
    if not group.get('passed') or not group.get('resources_closed'):
        raise RuntimeError('Revised worker did not complete cleanup')
    files = {str(p.relative_to(ROOT)): sha_file(p) for p in sorted(base.glob('*/complete.json'))}
    atomic_json(RECOVERY/'groups'/(job['identity']+'.json'), {
        'passed': True, 'execution_revision': proof['identity'], 'group_identity': job['identity'],
        'stage': job['stage'], 'arm': job['arm'], 'round': job['round'],
        'group_sha256': sha_file(base/'complete.json'), 'request_receipts': files,
        'smoke_source_fix_active': job['stage'] == 'smoke' and job['arm'] == 'incremental', 'at': now()})
    return result


@contextmanager
def scope():
    from . import gamma_async_guard as guard, c4_guarded_docker_v1 as docker
    with main.scope():
        gpu, cpu = guard.run_gpu_container, docker.run_cpu_container
        def redirect(argv):
            return ['moe_am.cpu_incremental_timing_recovery' if value in
                    ('moe_am.cpu_specialized', 'moe_am.cpu_incremental_timing') else value for value in argv]
        def gpu_run(monitor, argv, **kwargs): return gpu(monitor, redirect(argv), **kwargs)
        def cpu_run(monitor, argv, **kwargs): return cpu(monitor, redirect(argv), **kwargs)
        guard.run_gpu_container, docker.run_cpu_container = gpu_run, cpu_run
        try:
            yield
        finally:
            guard.run_gpu_container, docker.run_cpu_container = gpu, cpu


def finish_revision():
    proof = revision()
    if not read_json(ROOT/'campaign_complete.json').get('passed'):
        raise RuntimeError('Main comparison incomplete')
    groups = []
    expected = [('smoke', 'incremental', 0)] + [('timing', arm, rnd) for rnd in range(3) for arm in main.ARMS]
    for stage, arm, rnd in expected:
        group = main.campaign.group_identity(proof['content']['main_identity'], stage, arm, rnd)
        path = RECOVERY/'groups'/(group+'.json')
        seal = read_json(path)
        if not seal.get('passed') or seal.get('execution_revision') != proof['identity']:
            raise ValueError('Worker execution revision missing')
        for rel, expected_sha in seal['request_receipts'].items():
            if sha_file(ROOT/rel) != expected_sha:
                raise ValueError('Revised request receipt changed')
        groups.append({'path': str(path), 'sha256': sha_file(path)})
    atomic_json(ROOT/'recovery_complete.json', {'passed': True, 'execution_revision': proof['identity'],
        'main_identity': proof['content']['main_identity'], 'groups': groups,
        'main_campaign_complete_sha256': sha_file(ROOT/'campaign_complete.json'),
        'main_report_sha256': sha_file(ROOT/'report/summary.json'), 'at': now()})


def run():
    if not (RECOVERY/'revision.json').exists(): prepare()
    revision()
    main.campaign.status('resuming_after_evaluator_audit_fix')
    main.run()
    finish_revision()


def profile_run():
    # The original diagnostic math/source is unchanged. Add explicit acceptance
    # of the operational audit fix before reusing its already-passed CPU proof.
    while not (ROOT/'recovery_complete.json').exists():
        state = read_json(ROOT/'status.json')
        if state.get('phase') == 'failed':
            raise RuntimeError('Revised main comparison failed; profile not launched')
        time.sleep(15)
    proof = revision(); done = read_json(ROOT/'recovery_complete.json')
    if (not done.get('passed') or done.get('execution_revision') != proof['identity']
            or done.get('main_report_sha256') != sha_file(ROOT/'report/summary.json')
            or done.get('main_campaign_complete_sha256') != sha_file(ROOT/'campaign_complete.json')):
        raise ValueError('Recovered main evidence differs')
    from . import cpu_incremental_profile as profile
    atomic_json(profile.ROOT/'main_recovery_reference.json', {
        'passed': True, 'execution_revision': proof['identity'],
        'recovery_complete_sha256': sha_file(ROOT/'recovery_complete.json'), 'at': now()})
    with profile.scope():
        profile.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('run', 'worker', 'recovery_prepare_worker', 'profile_run', 'status'))
    parser.add_argument('--job'); args = parser.parse_args()
    if args.command == 'profile_run': profile_run()
    else:
        with scope():
            if args.command == 'worker': worker(read_json(args.job))
            elif args.command == 'recovery_prepare_worker': prepare_worker()
            elif args.command == 'status': main.campaign.status()
            else: run()
