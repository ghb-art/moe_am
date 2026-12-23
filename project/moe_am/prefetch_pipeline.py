"""Single manifest and stage receipts for the fixed 13 GB prefetch experiment."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import shutil
from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file

PROJECT = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_local_prefetch_13g_simple')
EXECUTION = Path('/opt/moe/data/execution/deepseek_local_prefetch_13g_simple')
BASE = Path('/opt/moe/data/results/deepseek_local_prefetch_13g_v2/run_config.json')
REV = '604d5664dddd88a0433dbae533b7fe9472482de0'
STAGES = ('contracts', 'smoke', 'count', 'timing', 'report')
GPU = {'smoke': 4, 'count': 100, 'timing': 30}
LIMIT = 512 << 20
NEW = ('moe_am/prefetch_pipeline.py', 'moe_am/prefetch_worker.py', 'moe_am/prefetch_exit.py',
       'tests/test_prefetch_pipeline.py', 'tests/test_prefetch_exit.py')
TESTS = ('tests.test_prefetch_pipeline', 'tests.test_prefetch_exit',
         'tests.test_gamma_async_guard', 'tests.test_persistent_expert_slots',
         'tests.test_local_prefetch_lifecycle_v2', 'tests.test_local_prefetch_install_v2',
         'tests.test_local_prefetch_13g_core', 'tests.test_local_prefetch_13g_cache_integration')
OPERATIONAL = frozenset(('moe_am/prefetch_pipeline.py', 'moe_am/prefetch_exit.py',
                        'tests/test_prefetch_pipeline.py', 'tests/test_prefetch_exit.py'))

def barriers():
    return tuple(path for path in EXECUTION.parent.glob('deepseek_local_prefetch_13g*/gpu_inflight_or_unknown.json')
                 if path.parent != EXECUTION)

def check_barriers():
    if barriers(): raise RuntimeError('Unresolved prior experiment GPU ownership barrier')

def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .local_single_pipeline import budget as global_budget
    used = sum(tree_bytes(path) for parent in (ROOT.parent, EXECUTION.parent)
               for path in parent.glob('deepseek_local_prefetch_13g*'))
    if used + additional > LIMIT: raise RuntimeError('Combined prefetch artifacts exceed 512 MiB')
    return dict(global_budget(additional, execution=EXECUTION), prefetch_bytes=used)

def audit():
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    assert_host_io_cap(); budget(8 << 20)
    base = read_json(BASE)
    if (base.get('revision') != REV or base.get('slots') != 256
            or base.get('sampled_gpu_target_bytes') != 13_000_000_000):
        raise ValueError('Frozen scientific configuration differs')
    sources = dict(base['sources'])
    for name in NEW: sources[name] = sha_file(PROJECT/name)
    for name, wanted in sources.items():
        path = PROJECT/name
        if path.is_symlink() or not path.is_file() or sha_file(path) != wanted:
            raise ValueError('Scientific source differs: ' + name)
    config = {'schema': 'prefetch-simple-v1', 'revision': REV, 'slots': 256,
        'sampled_gpu_target_bytes': 13_000_000_000, 'allocator_limit_bytes': 11_000_000_000,
        'expert_payload_bytes': 4_429_185_024, 'policies': ['demand', 'prefetch'],
        'requests': 50, 'timing_requests': 5, 'rounds': 3, 'seed': 17,
        'targets': list(range(2, 27)), 'base_config_sha256': sha_file(BASE), 'sources': sources}
    config['identity'] = digest(config)
    path = ROOT/'manifest.json'
    if path.exists() and read_json(path) != config: raise ValueError('Existing manifest differs')
    for name, wanted in sources.items():
        target = ROOT/'source_snapshot'/name; target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha_file(target) != wanted: raise ValueError('Snapshot differs: ' + name)
        if not target.exists(): shutil.copy2(PROJECT/name, target)
    atomic_json(path, config)
    return config

def original_manifest():
    config = read_json(ROOT/'manifest.json')
    if digest({k: v for k, v in config.items() if k != 'identity'}) != config.get('identity'):
        raise ValueError('Manifest identity differs')
    if config.get('revision') != REV or sha_file(BASE) != config['base_config_sha256']:
        raise ValueError('Frozen configuration changed')
    for name, wanted in config['sources'].items():
        if sha_file(ROOT/'source_snapshot'/name) != wanted:
            raise ValueError('Original snapshot changed: ' + name)
    return config

def load():
    config = original_manifest(); path = ROOT/'operational_revision.json'; changes = {}
    if path.exists():
        revision = read_json(path); changes = revision['changes']
        if (digest({k: v for k, v in revision.items() if k != 'operation_id'}) != revision.get('operation_id')
                or revision.get('parent_manifest_sha256') != sha_file(ROOT/'manifest.json')
                or revision.get('original_identity') != config['identity'] or not revision.get('reason')
                or not changes or not set(changes).issubset(OPERATIONAL)):
            raise ValueError('Operational revision identity or whitelist differs')
        for name, value in changes.items():
            if (value['old_sha256'] != config['sources'].get(name)
                    or sha_file(ROOT/'operational_source_snapshot'/name) != value['new_sha256']):
                raise ValueError('Operational source snapshot differs: ' + name)
        for name, wanted in {**revision['submitted_receipts'], **revision['inherited_finished']}.items():
            if sha_file(ROOT/name) != wanted: raise ValueError('Inherited receipt changed: ' + name)
        config = dict(config, operation_id=revision['operation_id'])
    for name, wanted in config['sources'].items():
        if sha_file(PROJECT/name) != changes.get(name, {}).get('new_sha256', wanted):
            raise ValueError('Frozen source changed: ' + name)
    return config

def revise(reason):
    config = original_manifest(); path = ROOT/'operational_revision.json'
    if path.exists(): raise ValueError('Operational revision already exists')
    changes = {}
    for name, wanted in config['sources'].items():
        actual = sha_file(PROJECT/name)
        if actual == wanted: continue
        if name not in OPERATIONAL: raise ValueError('Scientific source changed: ' + name)
        changes[name] = {'old_sha256': wanted, 'new_sha256': actual}
    if not changes or not reason.strip(): raise ValueError('Revision needs changes and a reason')
    for stage in ('contracts', 'smoke'):
        if not finished(stage, config): raise ValueError('Inherited stage is incomplete: ' + stage)
    receipts = sorted((ROOT/'count/requests').glob('*/complete.json'))
    for receipt in receipts:
        value = read_json(receipt)
        if (value.get('passed') is not True or value.get('identity') != config['identity']
                or not isinstance(value.get('outputs'), dict) or not value['outputs']):
            raise ValueError('Submitted request identity differs')
        for name, wanted in value.get('outputs', {}).items():
            if Path(name).name != name or sha_file(receipt.parent/name) != wanted:
                raise ValueError('Submitted request output differs')
    revision = {'parent_manifest_sha256': sha_file(ROOT/'manifest.json'), 'original_identity': config['identity'],
        'reason': reason, 'changes': changes,
        'submitted_receipts': {str(p.relative_to(ROOT)): sha_file(p) for p in receipts},
        'inherited_finished': {s+'/finished.json': sha_file(ROOT/s/'finished.json') for s in ('contracts', 'smoke')}}
    revision['operation_id'] = digest(revision)
    for name in changes:
        target = ROOT/'operational_source_snapshot'/name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT/name, target)
    atomic_json(path, revision); load(); return revision

def worker_files(stage, config):
    directory = ROOT/stage; marker = directory/'complete.json'
    value = read_json(marker)
    if value.get('passed') is not True or value.get('identity') != config['identity']:
        raise ValueError('Worker stage receipt differs')
    paths = [marker]
    if stage in GPU:
        receipts = sorted((directory/'requests').glob('*/complete.json'))
        if (value.get('trials') != GPU[stage] or len(receipts) != GPU[stage]
                or value.get('persistent_slots_closed') is not True):
            raise ValueError('Worker request coverage or slot teardown differs')
        if any(read_json(path).get('passed') is not True or read_json(path).get('identity') != config['identity']
               for path in receipts): raise ValueError('Worker request receipt differs')
        life = directory/'lifecycle/audit.json'; data = read_json(life); paths.append(life)
        if (data.get('passed') is not True or data.get('identity') != config['identity']
                or data.get('resources_closed') is not True or data.get('after_close', {}).get('closed') is not True):
            raise ValueError('Worker lifecycle is incomplete')
        paths.extend(receipts)
    for receipt in tuple(paths):
        for name, wanted in read_json(receipt).get('outputs', {}).items():
            path = receipt.parent/name
            if Path(name).name != name or path.is_symlink() or sha_file(path) != wanted:
                raise ValueError('Worker output differs: ' + name)
            paths.append(path)
    return {str(path.relative_to(ROOT)): sha_file(path) for path in paths}

def check_attempt(attempt, gpu):
    attempt = Path(attempt)
    if attempt.is_symlink() or not attempt.resolve().is_relative_to((EXECUTION/'guard/attempts').resolve()):
        raise ValueError('Attempt is outside this experiment')
    done, release = read_json(attempt/'complete.json'), read_json(attempt/'release.json')
    if (done.get('passed') is not True or done.get('exit_code') != 0
            or done.get('business_revoked') is not False or release.get('released') is not True):
        raise ValueError('Container did not complete and release successfully')
    if gpu and (release.get('gpu_release', {}).get('verified') is not True
                or release.get('gpu_release', {}).get('remaining_owned_gpu') != []):
        raise ValueError('GPU release is unverified')
    if gpu and (not done.get('container_id') or done['container_id'] != release.get('container_id')
                or not done.get('container') or done['container'] != release.get('name')):
        raise ValueError('GPU container identity differs')

def finish(stage, config, attempt):
    check_attempt(attempt, stage in GPU)
    files = worker_files(stage, config)
    atomic_json(ROOT/stage/'finished.json', {'identity': config['identity'], 'stage': stage,
        'operation_id': config.get('operation_id', config['identity']),
        'attempt': str(attempt), 'files': files, 'completed_at': now(),
        'guard': {name: sha_file(Path(attempt)/name) for name in ('complete.json', 'release.json')}})

def finished(stage, config):
    marker = ROOT/stage/'finished.json'
    if not marker.exists(): return False
    done = read_json(marker)
    if done.get('identity') != config['identity'] or done.get('stage') != stage:
        raise ValueError('Finished stage identity differs')
    operation = config.get('operation_id', config['identity'])
    recorded_operation = done.get('operation_id', config['identity'])
    if recorded_operation != operation and not (operation != config['identity']
            and recorded_operation == config['identity'] and stage in ('contracts', 'smoke')):
        raise ValueError('Finished operation differs')
    if worker_files(stage, config) != done['files']: raise ValueError('Finished output changed')
    check_attempt(done['attempt'], stage in GPU)
    if any(sha_file(Path(done['attempt'])/name) != wanted for name, wanted in done['guard'].items()):
        raise ValueError('Finished guard evidence changed')
    return True

def status(phase=None, **extra):
    if phase is not None: atomic_json(ROOT/'status.json', {'phase': phase, 'at': now(), **extra})
    path = ROOT/'status.json'; value = read_json(path) if path.exists() else {'phase': 'not_started'}
    value['barriers'] = [str(path) for path in barriers()]
    value['requests'] = {stage: len(list((ROOT/stage/'requests').glob('*/complete.json'))) for stage in GPU}
    print(json.dumps(value, ensure_ascii=False)); return value

@contextmanager
def guard_context():
    from . import dali_accuracy as module
    old = module.ROOT, module.EXECUTION, module.LIMIT
    module.ROOT, module.EXECUTION, module.LIMIT = ROOT, EXECUTION, LIMIT
    try:
        with module.guard_namespace() as guard:
            original = guard.run_budget
            def checked(*args, **kwargs):
                budget(kwargs.get('additional', 0)); return original(*args, **kwargs)
            guard.run_budget = checked
            try: yield guard
            finally: guard.run_budget = original
    finally: module.ROOT, module.EXECUTION, module.LIMIT = old

def run(requested='run'):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    from .prefetch_exit import installed
    config = load() if (ROOT/'manifest.json').exists() else audit()
    operation = config.get('operation_id', config['identity'])
    budget(); stages = STAGES if requested == 'run' else (requested,)
    for stage in stages:
        if stage not in STAGES: raise ValueError('Unknown stage')
        if any(not finished(prior, config) for prior in STAGES[:STAGES.index(stage)] if prior not in stages):
            raise ValueError('Required previous stage is incomplete')
    with guard_context() as guard, guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION) as monitor:
        configure(monitor, ROOT, MODEL)
        if operation != config['identity']:
            receipt = EXECUTION/'revision_contracts/complete.json'
            if not receipt.exists():
                attempt = run_cpu_container(monitor, ['python3', '-m', 'unittest', '-v', *TESTS], label='prefetch-revision-contracts')
                check_attempt(attempt, False)
                atomic_json(receipt, {'passed': True, 'operation_id': operation, 'attempt': str(attempt),
                    'guard': {n: sha_file(attempt/n) for n in ('complete.json', 'release.json', 'worker.log')}})
            tested = read_json(receipt)
            if tested.get('passed') is not True or tested.get('operation_id') != operation:
                raise ValueError('Operational tests differ')
            check_attempt(tested['attempt'], False)
            if any(sha_file(Path(tested['attempt'])/n) != wanted for n, wanted in tested['guard'].items()):
                raise ValueError('Operational test evidence changed')
        for stage in stages:
            if finished(stage, config): continue
            while True:
                status('waiting_' + stage, identity=config['identity'], operation_id=operation)
                job = {'identity': config['identity'], 'operation_id': operation, 'stage': stage, 'revision': REV,
                    'output_dir': str(ROOT), 'execution_dir': str(EXECUTION), 'lease_path': str(monitor.path)}
                path = EXECUTION/'jobs'/f'{stage}.json'
                try:
                    if stage in GPU:
                        check_barriers(); monitor.wait(gpu=True); check_barriers()
                        job.update(gpu=True, model_revision=REV, model_path=str(MODEL)); atomic_json(path, job)
                        status(stage + '_running', identity=config['identity'], operation_id=operation)
                        with installed(guard, EXECUTION/(stage + '_exit.json'), lambda: guard.guard.running_allowed(monitor.state)):
                            attempt = guard.run_gpu_container(monitor, ['python3', '-m', 'moe_am.prefetch_worker', '--job', str(path)], label='prefetch-simple-' + stage)
                    else:
                        atomic_json(path, job)
                        argv = (['python3', '-m', 'unittest', '-v', *TESTS] if stage == 'contracts' else
                                ['python3', '-m', 'moe_am.prefetch_worker', '--job', str(path)])
                        attempt = run_cpu_container(monitor, argv, label='prefetch-simple-' + stage)
                        if stage == 'contracts': atomic_json(ROOT/stage/'complete.json',
                            {'passed': True, 'identity': config['identity'], 'log_sha256': sha_file(attempt/'worker.log')})
                    finish(stage, config, attempt); break
                except BusinessBusy: monitor.rearm()
                except BaseException as error:
                    status('stopped_error', error=repr(error), operation_id=operation); raise
        status('complete' if requested == 'run' else requested + '_complete', identity=config['identity'], operation_id=operation)

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=('audit', 'revision', 'run', 'status', *STAGES))
    parser.add_argument('--reason', default='Operational stop handling repair; scientific worker unchanged')
    args = parser.parse_args(); command = args.command
    if command == 'status': status()
    elif command == 'audit': audit()
    else:
        EXECUTION.mkdir(parents=True, exist_ok=True)
        with (EXECUTION/'controller.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            revise(args.reason) if command == 'revision' else run(command)

if __name__ == '__main__': main()
