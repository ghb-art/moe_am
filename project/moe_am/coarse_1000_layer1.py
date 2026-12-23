"""Guarded lifecycle for the 1--26-layer, 1000-record coarse-bank study.

Import and ``status`` are read-only. A stage is accepted only after a bound
worker receipt, successful container exit and verified resource release.
The worker is a separate module; an unavailable worker is an explicit error.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import uuid

from .common import atomic_json, digest, now, read_json, sha_file
from . import coarse1000_layer1_preflight as preflight

PROJECT = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1')
EX = Path('/opt/moe/data/execution/deepseek_coarse1000_layer1_v1')
MODEL = PROJECT / 'models/DeepSeek-V2-Lite-604d5664'
BASELINE = Path('/opt/moe/data/results/deepseek_coarse2500_fifo500_v1/selection.json')
IMAGE = 'sha256:fcccc358405a9f491d42fdfd9f86f02cacf83e12f535b4f16dab9cd2fbeb72cb'
WORKER = 'moe_am.coarse1000_layer1_worker'
DUAL_CONTROLLER_READY = False
STAGES = ('contracts', 'smoke', 'supplement', 'select', 'values',
          'validation_evaluate', 'report')
GPU_STAGES = frozenset(('smoke', 'supplement', 'values', 'validation_evaluate'))
SOURCE_FILES = (
    'moe_am/coarse_1000_layer1.py',
    'moe_am/coarse1000_layer1_preflight.py',
    'moe_am/coarse1000_layer1_worker.py',
    'moe_am/coarse1000_layer1_producer.py',
    'moe_am/coarse1000_layer1_worker_contract.md',
    'moe_am/coarse1000_layer1_sidecar_contract.md',
    'moe_am/coarse1000_layer1_catalog.py',
    'moe_am/coarse1000_layer1_dual_lifecycle.py',
    'moe_am/coarse1000_layer1_dual_intent.py',
    'moe_am/coarse1000_layer1_dual_factory.py',
    'moe_am/coarse1000_layer1_dual_recovery.py',
    'moe_am/coarse1000_layer1_recovery_probe.py',
    'moe_am/coarse1000_layer1_dual_seal.py',
    'moe_am/coarse1000_layer1_dual_supervisor.py',
    'moe_am/coarse1000_layer1_docker_adapter.py',
    'moe_am/coarse1000_layer1_select_worker.py',
    'moe_am/coarse1000_layer1_eval_worker.py',
    'moe_am/coarse1000_layer1_supplement.py',
    'moe_am/coarse1000_layer1_select.py',
    'moe_am/coarse1000_layer1_eval.py',
    'moe_am/coarse1000_layer1_report.py',
    'moe_am/coarse_selection.py',
    'moe_am/wildchat_bank.py',
    'moe_am/history_evaluation.py',
    'moe_am/history_bitwidth_codec.py',
    'moe_am/fine_sim_lru_state.py',
    'moe_am/local_split_core.py',
    'moe_am/common.py',
    'moe_am/spec.py',
    'moe_am/guard.py',
    'moe_am/gamma_async_guard.py',
    'moe_am/gamma_fullgpu_exit_guard_v3.py',
    'moe_am/c4_guarded_docker_v1.py',
    'moe_am/cpu_incremental_cpu_guard.py',
    'moe_am/cpu_fast_pipeline.py',
    'moe_am/history_prediction.py',
    'moe_am/history_capture_v2.py',
    'moe_am/joint_collector.py',
    'moe_am/adapters.py',
    'moe_am/wildchat_collect.py',
    'moe_am/fine_sim_lru_replay.py',
    'moe_am/coarse_replay.py',
    'tests/test_coarse_1000_layer1.py',
    'tests/test_coarse1000_layer1_contracts.py',
    'tests/test_coarse1000_layer1_worker.py',
    'tests/test_coarse1000_layer1_producer.py',
    'tests/test_coarse1000_layer1_preflight.py',
    'tests/test_coarse1000_layer1_supplement.py',
    'tests/test_coarse1000_layer1_select.py',
    'tests/test_coarse1000_layer1_eval.py',
    'tests/test_coarse1000_layer1_catalog.py',
    'tests/test_coarse1000_layer1_dual_lifecycle.py',
    'tests/test_coarse1000_layer1_dual_intent.py',
    'tests/test_coarse1000_layer1_dual_factory.py',
    'tests/test_coarse1000_layer1_dual_recovery.py',
    'tests/test_coarse1000_layer1_recovery_probe.py',
    'tests/test_coarse1000_layer1_dual_seal.py',
    'tests/test_coarse1000_layer1_dual_supervisor.py',
    'tests/test_coarse1000_layer1_docker_adapter.py',
    'tests/test_coarse1000_layer1_select_worker.py',
    'tests/test_coarse1000_layer1_eval_worker.py',
    'tests/test_coarse1000_layer1_report.py',
)


def _snapshot_shared_bytes():
    """Discount only source-bound, same-path links across distinct snapshots."""
    root = EX / 'source'
    if not root.exists():
        return 0
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError('Unsafe source snapshot directory')
    configs = {}
    paths = [ROOT / 'run_config.json']
    for directory in (ROOT / 'retired_configs', EX / 'source_bindings'):
        if directory.is_symlink():
            raise RuntimeError('Unsafe source identity directory')
        if directory.is_dir():
            paths.extend(directory.glob('*.json'))
    for path in paths:
        if not path.exists():
            continue
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('Unsafe source identity binding')
        config = read_json(path)
        identity = config.get('identity') if isinstance(config, dict) else None
        if (not isinstance(identity, str) or re.fullmatch('[0-9a-f]{64}', identity) is None
                or digest({k:v for k,v in config.items() if k != 'identity'}) != identity
                or not isinstance(config.get('sources'), dict)):
            raise RuntimeError('Invalid source identity binding')
        if identity in configs and configs[identity] != config['sources']:
            raise RuntimeError('Conflicting source identity bindings')
        configs[identity] = config['sources']
    seen = {}
    duplicate = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs:
            if (Path(directory) / name).is_symlink():
                raise RuntimeError('Symbolic source snapshot directory')
        for name in files:
            p = Path(directory) / name
            info = p.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise RuntimeError('Non-regular source snapshot file')
            parts = p.relative_to(root).parts
            if len(parts) < 2:
                continue
            identity, relative = parts[0], str(Path(*parts[1:]))
            expected = configs.get(identity, {}).get(relative)
            if not isinstance(expected, str) or re.fullmatch('[0-9a-f]{64}', expected) is None:
                continue
            key = (info.st_dev, info.st_ino, relative, expected)
            if key in seen:
                if seen[key] != info.st_size or sha_file(p) != expected:
                    raise RuntimeError('Shared source snapshot size changed')
                duplicate += info.st_size
            else:
                seen[key] = info.st_size
    return duplicate


def budget(additional=0):
    """Enforce actual usage plus requested reservation, without deleting files."""
    if type(additional) is not int or additional < 0:
        raise ValueError('Reservation must be nonnegative integer bytes')
    from .gamma_gc_budget_guard_v1 import tree_bytes
    shared = _snapshot_shared_bytes()
    new = tree_bytes(ROOT) + tree_bytes(EX) - shared
    total = tree_bytes(ROOT.parent) + tree_bytes(EX.parent) - shared
    if new < 0 or total < 0:
        raise RuntimeError('Shared source accounting exceeds recorded storage')
    free = shutil.disk_usage('/opt/moe/data').free
    if (new + additional > preflight.RUN_LIMIT
            or total + additional > preflight.GLOBAL_LIMIT
            or free - additional < preflight.FLOOR):
        raise RuntimeError('56 MiB run budget, 36 GiB total, or 20 GiB reserve exceeded')
    return {'new_bytes': new, 'global_bytes': total, 'free_bytes': free,
            'reserved_additional': additional}


def reserve_remaining():
    """Keep the full remaining approved output budget available at startup."""
    current = budget()
    return budget(preflight.RUN_LIMIT - current['new_bytes'])


def sources():
    missing = [name for name in SOURCE_FILES if not (PROJECT / name).is_file()]
    if missing:
        raise RuntimeError('Required implementation files are missing: ' + ', '.join(missing))
    package=PROJECT/'moe_am'
    if package.is_symlink() or not package.is_dir():
        raise RuntimeError('Project source package is missing or unsafe')
    names=set(SOURCE_FILES)
    # Freeze the complete Python package, including dynamically imported
    # modules, rather than guessing an import graph. Ignore only generated
    # build/environment directories that are not part of the package.
    excluded={'__pycache__','.git','.venv','venv','build','dist'}
    for path in package.rglob('*.py'):
        relative=path.relative_to(PROJECT)
        if excluded.intersection(relative.parts):continue
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('Unsafe Python source path: '+str(relative))
        names.add(str(relative))
    tests=PROJECT/'tests'
    if tests.is_symlink():raise RuntimeError('Unsafe test package path')
    if tests.is_dir():
        for path in tests.glob('test_coarse1000_layer1*.py'):
            relative=path.relative_to(PROJECT)
            if path.is_symlink() or not path.is_file():
                raise RuntimeError('Unsafe experiment test path: '+str(relative))
            names.add(str(relative))
    return {name:sha_file(PROJECT/name) for name in sorted(names)}


def require_worker_ready():
    """Authorize ordinary stages only from an actual bound CPU contract run."""
    path = PROJECT / 'moe_am/coarse1000_layer1_worker.py'
    if not path.is_file():
        raise RuntimeError('Stage worker is not implemented; no experiment was started')
    from .coarse1000_layer1_authorization import verify_contract_certificate
    return verify_contract_certificate()


def protocol():
    return {'revision': preflight.REVISION, 'container_image_digest': IMAGE,
            'target_layers': list(range(1, 27)),
            'capacity': 1000, 'quota_per_category': 25, 'similarity_reference': 0.15,
            'layer1_query': ['a0', 'current_token_embedding'],
            'layer1_values': ['a1', 'dense_m0'],
            'attention_value_layers': list(range(1, 27)),
            'ffn_value_layers': list(range(0, 26)), 'seed': 17,
            'bootstrap_requests': 2000, 'first_decode_separate': True,
            'validation_scope': 'existing eighty requests; not a fresh confirmation set',
            'reference_policy': 'old 2500 selection order, first 1000',
            'sampling_coverage_excludes_same_request_and_group': True}


def status():
    """Read status only; the existence of a file is not treated as a pass."""
    state = {'preflight': preflight.inspect(), 'stages': {},
             'missing_sources': [name for name in SOURCE_FILES if not (PROJECT / name).is_file()]}
    for stage in STAGES:
        path = EX / 'receipts' / (stage + '.json')
        if path.is_file():
            receipt = read_json(path)
            state['stages'][stage] = {'passed': receipt.get('passed') is True,
                                      'receipt_sha256': sha_file(path)}
        else:
            state['stages'][stage] = {'passed': False, 'receipt_missing': True}
    state['configuration_present'] = (ROOT / 'run_config.json').is_file()
    try:
        require_worker_ready()
        state['worker_ready'] = True
    except (OSError, SyntaxError, RuntimeError):
        state['worker_ready'] = False
    state['dual_validation_enabled'] = DUAL_CONTROLLER_READY is True
    return state


def _identity():
    ordinary_authorization=require_worker_ready()
    from .spec import BASE_IMAGE
    if BASE_IMAGE != IMAGE:
        raise RuntimeError('Fixed container image digest differs')
    source = sources()
    paths = (preflight.BUILD, preflight.VALIDATION, BASELINE,
             MODEL / 'config.json', MODEL / 'model.safetensors.index.json')
    inputs = {str(path): sha_file(path) for path in paths}
    config = {'schema': 'coarse1000-layer1-v1', 'protocol': protocol(),
              'sources': source, 'input_manifest_sha256': inputs,
              'ordinary_contract_authorization':ordinary_authorization}
    config['identity'] = digest(config)
    return config


def verify_config():
    expected = _identity()
    path = ROOT / 'run_config.json'
    actual = read_json(path)
    if actual != expected:
        raise RuntimeError('Source, protocol or sealed input identity changed')
    for name, wanted in expected['sources'].items():
        p = EX / 'source' / expected['identity'] / name
        if not p.is_file() or p.is_symlink() or sha_file(p) != wanted:
            raise RuntimeError('Source snapshot is missing or changed: ' + name)
    return actual


def _safe_snapshot_path(root, name, *, create_parent=False):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise RuntimeError('Unsafe snapshot source name')
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError('Unsafe snapshot root')
    parent = root
    for part in relative.parts[:-1]:
        parent = parent / part
        if parent.is_symlink():
            raise RuntimeError('Symbolic snapshot parent')
        if create_parent:
            parent.mkdir(exist_ok=True)
        if not parent.is_dir():
            raise RuntimeError('Missing snapshot parent')
    return parent / relative.name


def _snapshot(config):
    """Freeze sources, reusing verified same-path old snapshot inodes."""
    frozen = EX / 'source' / config['identity']
    source_root = frozen.parent
    if source_root.is_symlink():
        raise RuntimeError('Unsafe snapshot root')
    source_root.mkdir(parents=True, exist_ok=True)
    if frozen.is_symlink():
        raise RuntimeError('Unsafe snapshot identity directory')
    frozen.mkdir(exist_ok=True)
    retired = ROOT / 'retired_configs'
    if retired.is_symlink():
        raise RuntimeError('Unsafe retired config directory')
    references = []
    if retired.is_dir():
        for path in sorted(retired.glob('*.json')):
            if path.is_symlink() or not path.is_file():
                raise RuntimeError('Unsafe retired config')
            old = read_json(path)
            identity = old.get('identity') if isinstance(old, dict) else None
            if (not isinstance(identity, str) or re.fullmatch('[0-9a-f]{64}', identity) is None
                    or digest({k:v for k,v in old.items() if k != 'identity'}) != identity
                    or not isinstance(old.get('sources'), dict)):
                raise RuntimeError('Retired config identity differs')
            old_root = source_root / identity
            if old_root.is_symlink() or not old_root.is_dir():
                raise RuntimeError('Retired snapshot is missing')
            references.append((old_root, old['sources']))
    plan = []
    copy_bytes = 0
    for name, wanted in config['sources'].items():
        dest = _safe_snapshot_path(frozen, name, create_parent=True)
        temporary = dest.with_name('.snapshot-part-' + hashlib.sha256(name.encode('utf-8')).hexdigest() + '.tmp')
        if temporary.is_symlink():
            raise RuntimeError('Unsafe partial snapshot')
        if temporary.exists():
            if not temporary.is_file():
                raise RuntimeError('Unsafe partial snapshot')
            # This deterministic private name is used only by this snapshot
            # identity while the controller lock is held.
            temporary.unlink()
        if dest.exists() or dest.is_symlink():
            if dest.is_symlink() or not dest.is_file() or sha_file(dest) != wanted:
                raise RuntimeError('Source snapshot collision: ' + name)
            continue
        link = None
        for old_root, old_sources in references:
            if old_sources.get(name) == wanted:
                candidate = _safe_snapshot_path(old_root, name)
                if candidate.is_symlink() or not candidate.is_file() or sha_file(candidate) != wanted:
                    raise RuntimeError('Retired source snapshot changed: ' + name)
                if candidate.stat().st_dev == frozen.stat().st_dev:
                    link = candidate
                    break
        size = (PROJECT / name).stat().st_size
        plan.append((name, wanted, dest, link, temporary))
        if link is None:
            copy_bytes += size
    # Full config binds the source SHA inventory, including an interrupted
    # partially published snapshot, for exact hard-link budget accounting.
    binding = EX / 'source_bindings' / (config['identity'] + '.json')
    encoded_bytes = len(json.dumps(config, ensure_ascii=False, sort_keys=True, indent=2).encode()) + 1
    budget(copy_bytes + (0 if binding.exists() else encoded_bytes) + 65536)
    if binding.is_symlink():
        raise RuntimeError('Unsafe source binding')
    if binding.exists():
        if read_json(binding) != config:
            raise RuntimeError('Source binding collision')
    else:
        atomic_json(binding, config)
    for name, wanted, dest, link, temporary in plan:
        if link is not None:
            os.link(link, dest, follow_symlinks=False)
        else:
            # Publish only complete SHA-checked files and never overwrite a
            # prior frozen inode, even after interruption.
            try:
                with (PROJECT / name).open('rb') as src, temporary.open('xb') as out:
                    shutil.copyfileobj(src, out)
                    out.flush(); os.fsync(out.fileno())
                if sha_file(temporary) != wanted:
                    raise RuntimeError('Partial source snapshot SHA differs: ' + name)
                os.link(temporary, dest, follow_symlinks=False)
            finally:
                temporary.unlink(missing_ok=True)
        if dest.is_symlink() or not dest.is_file() or sha_file(dest) != wanted:
            raise RuntimeError('Source snapshot copy failed: ' + name)
    budget()


def audit():
    """Preflight and freeze source identities; no model forward is run."""
    preflight.inspect()  # Validate the sealed input inventory, read-only.
    reserve_remaining()
    config = _identity()  # Refuse incomplete implementation before making files.
    if (ROOT / 'run_config.json').exists():
        return verify_config()
    ROOT.mkdir(parents=True, exist_ok=True)
    EX.mkdir(parents=True, exist_ok=True)
    _snapshot(config)
    budget(65536)
    atomic_json(ROOT / 'run_config.json', config)
    return verify_config()


def refreeze_failed_contracts(*, guard):
    """Retire a failed pre-science identity without modifying its evidence.

    Caller holds the controller and global GPU locks and has a new fixed-image
    CPU contract certificate. The guard checks live platform admission. This
    intentionally refuses recovery after any science output.
    """
    if not callable(guard):
        raise ValueError('Live admission guard is required')
    guard()
    current = ROOT / 'run_config.json'
    if current.is_symlink() or not current.is_file():
        raise RuntimeError('Frozen configuration missing')
    old = read_json(current)
    identity = old.get('identity') if isinstance(old, dict) else None
    if (not isinstance(identity, str) or re.fullmatch('[0-9a-f]{64}', identity) is None
            or digest({k:v for k,v in old.items() if k != 'identity'}) != identity
            or not isinstance(old.get('sources'), dict)):
        raise RuntimeError('Old configuration identity differs')
    new = _identity()
    if (new['identity'] == identity or old.get('protocol') != new.get('protocol')
            or old.get('input_manifest_sha256') != new.get('input_manifest_sha256')):
        raise RuntimeError('Refreeze requires changed source and identical protocol/data')
    for child in ROOT.iterdir():
        if child.name not in ('run_config.json', 'independent_contracts', 'retired_configs'):
            raise RuntimeError('Science output exists; cannot change its identity')
    receipts = EX / 'receipts'
    if receipts.exists() and (receipts.is_symlink() or not receipts.is_dir() or any(receipts.iterdir())):
        raise RuntimeError('Scientific stage receipt exists')
    jobs = EX / 'jobs'
    if jobs.is_symlink() or not jobs.is_dir():
        raise RuntimeError('Contracts job directory missing')
    for path in jobs.iterdir():
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('Unsafe job inventory')
        if (path.name != 'contracts.json'
                and re.fullmatch('contracts_[0-9a-f]{12}_[0-9a-f]{32}\\.json', path.name) is None
                and not path.name.startswith('independent_contracts_')):
            raise RuntimeError('A further scientific job exists')
    attempts = EX / 'guard' / 'attempts'
    failed = sorted(attempts.glob('coarse1000-contracts_*'))
    if not failed:
        raise RuntimeError('No failed contracts attempt to preserve')
    proofs = []
    matched_jobs = {}
    for attempt in failed:
        if attempt.is_symlink() or not attempt.is_dir():
            raise RuntimeError('Unsafe contracts attempt')
        launch_path = attempt / 'launch.json'
        if launch_path.is_symlink() or not launch_path.is_file():
            raise RuntimeError('Failed attempt evidence missing')
        launch = read_json(launch_path)
        argv = launch.get('argv')
        positions = [i for i, token in enumerate(argv) if token == '--job'] if isinstance(argv, list) else []
        if len(positions) != 1 or positions[0] + 1 >= len(argv):
            raise RuntimeError('Failed attempt job binding missing')
        job_path = Path(argv[positions[0] + 1])
        if (job_path.parent != jobs or job_path.is_symlink() or not job_path.is_file()
                or not job_path.resolve().is_relative_to(jobs.resolve())):
            raise RuntimeError('Failed attempt job path differs')
        job = read_json(job_path)
        job_identity = job.get('identity') if isinstance(job, dict) else None
        if (job.get('stage') != 'contracts' or not isinstance(job_identity, str)
                or re.fullmatch('[0-9a-f]{64}', job_identity) is None
                or (job_path.name != 'contracts.json' and not re.fullmatch(
                    'contracts_' + job_identity[:12] + '_[0-9a-f]{32}\\.json', job_path.name))):
            raise RuntimeError('Failed contracts job identity differs')
        if not (attempt / 'complete.json').exists() or not (attempt / 'terminal.json').exists():
            from .coarse1000_layer1_prestart import verify_prestart_revoked
            observed = verify_prestart_revoked(attempt, execution=EX, identity=job_identity,
                                              image=IMAGE, guard=guard)
            if (observed.get('identity') != job_identity or observed.get('attempt') != str(attempt)
                    or observed.get('job') != str(job_path)
                    or observed.get('job_sha256') != sha_file(job_path)
                    or observed.get('started') is not False or observed.get('released') is not True
                    or observed.get('scientific_success') is not False):
                raise RuntimeError('Pre-start attempt identity or release differs')
            if job_identity == identity:
                matched_jobs[str(job_path)] = observed['job_sha256']
                proofs.append({'attempt':str(attempt), 'job':str(job_path),
                               'job_sha256':observed['job_sha256'], 'prestart':observed})
            continue
        files = [attempt / name for name in ('launch.json', 'complete.json', 'terminal.json', 'release.json', 'worker.log')]
        if any(p.is_symlink() or not p.is_file() for p in files):
            raise RuntimeError('Failed attempt evidence missing')
        complete, terminal, release = (read_json(p) for p in files[1:4])
        if (launch.get('gpu') is not False
                or complete.get('passed') is not False or type(complete.get('exit_code')) is not int
                or complete['exit_code'] == 0 or complete.get('GPU') is not False
                or terminal.get('Running') is not False or terminal.get('Pid') != 0
                or type(terminal.get('Pid')) is not int or terminal.get('OOMKilled') is not False
                or terminal.get('ExitCode') != complete['exit_code'] or release.get('released') is not True
                or not isinstance(release.get('creation'), dict) or release['creation'].get('released') is not True
                or not isinstance(release.get('start'), dict) or release['start'].get('released') is not True
                or release.get('name') != launch.get('name') or release.get('attempt_tag') != launch.get('attempt_tag')):
            raise RuntimeError('Failed attempt terminal/release proof differs')
        if job_identity == identity:
            matched_jobs[str(job_path)] = sha_file(job_path)
            proofs.append({'attempt':str(attempt), 'job':str(job_path),
                           'job_sha256':matched_jobs[str(job_path)],
                           'files':{p.name:sha_file(p) for p in files}})
    if not matched_jobs:
        raise RuntimeError('No failed contracts attempt matches the old identity')
    for attempt in attempts.iterdir():
        if attempt.name.startswith('coarse1000-') and not (
                attempt.name.startswith('coarse1000-contracts_')
                or attempt.name.startswith('coarse1000-independent-contracts_')):
            raise RuntimeError('A further scientific attempt exists')
    old_root = EX / 'source' / identity
    for name, wanted in old['sources'].items():
        path = _safe_snapshot_path(old_root, name)
        if path.is_symlink() or not path.is_file() or sha_file(path) != wanted:
            raise RuntimeError('Old source snapshot changed: ' + name)
    retired = ROOT / 'retired_configs'
    if retired.is_symlink():
        raise RuntimeError('Unsafe retired configuration directory')
    guard(); budget(65536); retired.mkdir(exist_ok=True)
    target = retired / (identity + '.json')
    config_sha = sha_file(current)
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not target.is_file() or sha_file(target) != config_sha:
            raise RuntimeError('Retired configuration collision')
    else:
        os.link(current, target, follow_symlinks=False)
    record = EX / 'refreeze' / (identity + '.json')
    evidence = {'old_identity':identity, 'new_identity':new['identity'],
                'old_config_sha256':config_sha, 'job_sha256':matched_jobs,
                'failed_attempts':proofs}
    if record.is_symlink():
        raise RuntimeError('Unsafe refreeze evidence')
    if record.exists():
        if read_json(record) != evidence:
            raise RuntimeError('Refreeze evidence collision')
    else:
        atomic_json(record, evidence)
    if sha_file(target) != config_sha or sha_file(current) != config_sha:
        raise RuntimeError('Retired configuration changed')
    guard()
    current.unlink()
    return evidence


@contextmanager
def controller_lock():
    """Serialize this experiment's controllers, without touching platform jobs."""
    preflight.inspect()
    require_worker_ready()
    sources()  # Never create a study directory for an incomplete worker.
    reserve_remaining()
    EX.mkdir(parents=True, exist_ok=True)
    path = EX / 'controller.lock'
    with path.open('a', encoding='utf-8') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def verify_marker(stage, identity):
    """Verify bound stage result and all named output hashes under this root."""
    marker = ROOT / 'phases' / stage / 'complete.json'
    if marker.is_symlink() or not marker.is_file():
        raise RuntimeError('Missing stage completion marker: ' + stage)
    result = read_json(marker)
    files = result.get('outputs')
    if (result.get('passed') is not True or result.get('identity') != identity
            or result.get('stage') != stage or not isinstance(files, dict) or not files):
        raise RuntimeError('Invalid stage completion marker: ' + stage)
    for relative, expected in files.items():
        if not isinstance(relative, str) or not isinstance(expected, str) or len(expected) != 64:
            raise RuntimeError('Malformed output binding')
        path = ROOT / relative
        if (path.is_symlink() or not path.is_file()
                or not path.resolve().is_relative_to(ROOT.resolve()) or sha_file(path) != expected):
            raise RuntimeError('Output path/hash differs: ' + relative)
    return marker, result


def completed(stage, config):
    receipt = EX / 'receipts' / (stage + '.json')
    if not receipt.exists():
        return False
    r = read_json(receipt)
    marker, _ = verify_marker(stage, config['identity'])
    if (r.get('passed') is not True or r.get('identity') != config['identity']
            or r.get('marker_sha256') != sha_file(marker)):
        raise RuntimeError('Stage receipt identity differs: ' + stage)
    if stage == 'validation_evaluate':
        return verify_dual_completion(r, config)
    attempt = Path(r.get('attempt', ''))
    if not attempt.resolve().is_relative_to((EX / 'guard' / 'attempts').resolve()):
        raise RuntimeError('Stage attempt path is outside this experiment')
    terminal, release = attempt / 'terminal.json', attempt / 'release.json'
    if (not terminal.is_file() or not release.is_file()
            or r.get('terminal_sha256') != sha_file(terminal)
            or r.get('release_sha256') != sha_file(release)):
        raise RuntimeError('Stage resource evidence changed: ' + stage)
    from .speculating_experts import usable
    if not usable(attempt, stage in GPU_STAGES):
        raise RuntimeError('Stage resources are not verified as released: ' + stage)
    finish = read_json(attempt / 'complete.json')
    if finish.get('passed') is not True:
        raise RuntimeError('Original stage guard did not pass: ' + stage)
    return True


def verify_dual_completion(receipt, config):
    """Recheck both independently owned worker releases and all science SHAs.

    The future dual supervisor must write this schema only after both terminal
    states and the GPU context are independently verified. This verifier does
    not start workers or manufacture receipts.
    """
    import re
    from .coarse1000_layer1_dual_supervisor import verify_peer_metadata, verify_receipt_artifacts
    from .coarse1000_layer1_eval_worker import order_validation
    if (receipt.get('schema')!='coarse1000-dual-stage-receipt-v1'
            or receipt.get('stage')!='validation_evaluate'
            or not isinstance(receipt.get('owners'),dict)
            or set(receipt['owners'])!={'cpu','gpu'}):
        raise RuntimeError('Dual stage ownership receipt missing or malformed')
    _, marker = verify_marker('validation_evaluate', config['identity'])
    outputs=marker['outputs'];prefix='phases/validation_evaluate/'
    required={prefix+n for n in ('cpu_complete.json','gpu_complete.json','setup.json',
              'summary.csv','paired.csv','by_request.csv.gz','by_request_layer.csv.gz')}
    required.update(('selection.json','coverage.json.gz'))
    if not required.issubset(outputs):raise RuntimeError('Dual stage marker omits peer or summary output')
    cpu=read_json(ROOT/prefix/'cpu_complete.json');gpu=read_json(ROOT/prefix/'gpu_complete.json')
    cpu_outputs=cpu.get('outputs')
    if (not isinstance(cpu_outputs,dict) or any(outputs.get(k)!=v for k,v in cpu_outputs.items())):
        raise RuntimeError('Dual stage marker does not bind all CPU outputs')
    manifest_sha=config.get('input_manifest_sha256',{}).get(str(preflight.VALIDATION))
    if (not isinstance(manifest_sha,str) or sha_file(preflight.VALIDATION)!=manifest_sha):
        raise RuntimeError('Validation source manifest changed')
    rows=order_validation(read_json(preflight.VALIDATION)['traces'],seed=17)
    verify_peer_metadata(cpu,gpu,identity=config['identity'],ids=[row['id'] for row in rows])
    verify_receipt_artifacts(cpu,gpu,root=ROOT,rows=rows,identity=config['identity'],
        manifest_sha256=manifest_sha,nonce_sha256=receipt.get('nonce_sha256'),guard=lambda:None)
    ids=set();names=set();tags=set()
    for kind in ('cpu','gpu'):
        entry=receipt['owners'][kind]
        if not isinstance(entry,dict):raise RuntimeError('Dual owner record missing')
        name,tag,cid=entry.get('name'),entry.get('attempt_tag'),entry.get('container_id')
        if (not isinstance(name,str) or re.fullmatch(r'moe-am-[A-Za-z0-9_-]{1,100}',name) is None
                or not isinstance(tag,str) or re.fullmatch(r'[0-9a-f]{32}',tag) is None
                or not isinstance(cid,str) or re.fullmatch(r'[0-9a-f]{64}',cid) is None):
            raise RuntimeError('Dual owner identity malformed')
        names.add(name);tags.add(tag);ids.add(cid)
        attempt=Path(entry.get('attempt',''))
        if (attempt.is_symlink() or not attempt.is_dir()
                or not attempt.resolve().is_relative_to((EX/'guard'/'attempts').resolve())):
            raise RuntimeError('Dual owner attempt outside experiment')
        proofs={}
        for file,key in (('owner.json','owner_sha256'),('terminal.json','terminal_sha256'),
                         ('release.json','release_sha256')):
            path=attempt/file
            if path.is_symlink() or not path.is_file() or entry.get(key)!=sha_file(path):
                raise RuntimeError('Dual owner resource proof missing or changed')
            proofs[file]=read_json(path)
        owner=proofs['owner.json'];terminal=proofs['terminal.json'];release=proofs['release.json']
        if (owner.get('name')!=name or owner.get('attempt_tag')!=tag or owner.get('container_id')!=cid
                or owner.get('identity')!=config['identity'] or owner.get('kind')!=kind
                or type(terminal.get('ExitCode')) is not int or terminal['ExitCode']!=0
                or terminal.get('Running') is not False or terminal.get('Pid')!=0
                or type(terminal.get('Pid')) is not int or terminal.get('OOMKilled') is not False
                or any(release.get(k) is not True for k in ('released','terminal_verified','identity_verified',
                       'create_client_drained','start_client_drained'))
                or (kind=='gpu' and release.get('gpu_release_verified') is not True)):
            raise RuntimeError('Dual owner terminal or release proof invalid')
    if len(ids)!=2 or len(names)!=2 or len(tags)!=2:
        raise RuntimeError('Dual owner identities are not distinct')
    return True


@contextmanager
def guarded():
    """Reuse the proven monitor with this run's strictly bounded namespace."""
    from . import cpu_fast_pipeline as shared
    old = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EX, budget
    try:
        with shared.guarded() as guard:
            guard.RUN_LIMIT = preflight.RUN_LIMIT
            yield guard
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = old


def monitor_type(parent):
    """Use one complete study-budget scan per visibility-monitor cycle.

    ``guarded`` already binds BudgetMonitor's shared budget callback to this
    study's complete 56 MiB / 36 GiB / free-space check. GammaBudgetMonitor's
    second callback is therefore identical here; skip only that duplicate.
    Admission, freshness, polling, wait checks and error handling stay intact.
    """
    from .local_single_pipeline import BudgetMonitor
    if not issubclass(parent, BudgetMonitor):
        raise TypeError('Expected the existing budget monitor hierarchy')
    class StudyMonitor(parent):
        def _combine_visibility(self, state, **kwargs):
            result = BudgetMonitor._combine_visibility(self, state, **kwargs)
            if self.budget_error is None:
                result['gamma_run_budget'] = {'checked': True}
            return result
    return StudyMonitor


def run_dual_validation(config):
    """Run combined validation only after independent production acceptance."""
    if DUAL_CONTROLLER_READY is not True:
        raise RuntimeError('Combined GPU/CPU streaming supervisor is not enabled; no validation started')
    return _run_dual_validation(config)


def _run_dual_validation(config):
    """Internal wiring; callers must already hold this study's controller lock.

    Real factory and recovery gates remain independently disabled. A failed or
    uncertain attempt keeps its IPC directory and receipts for manual audit.
    """
    from .history_prediction import configure
    from .coarse1000_layer1_eval_worker import order_validation
    from . import coarse1000_layer1_dual_factory as dual_factory
    from .c4_guarded_docker_v1 import DeferredSignals
    from .coarse1000_layer1_docker_adapter import validate_ipc_directory

    reserve_remaining()
    if verify_config()!=config:raise RuntimeError('Frozen source identity changed')
    manifest_sha=config.get('input_manifest_sha256',{}).get(str(preflight.VALIDATION))
    if not isinstance(manifest_sha,str) or sha_file(preflight.VALIDATION)!=manifest_sha:
        raise RuntimeError('Validation manifest identity changed')
    rows=order_validation(read_json(preflight.VALIDATION)['traces'],seed=17)
    if len(rows)!=80:raise RuntimeError('Combined validation requires 80 ordered requests')
    with guarded() as guard:
        with monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            run_id=uuid.uuid4().hex
            attempt=monitor.directory/'attempts'/('coarse1000-validation_'+run_id)
            job_path=EX/'jobs'/('validation_evaluate_'+run_id+'.json')
            budget(65536);attempt.mkdir(parents=True,exist_ok=False)
            job={'stage':'validation_evaluate','identity':config['identity'],
                 'lease_path':str(monitor.path),'output_dir':str(ROOT),
                 'execution_dir':str(EX),'protocol':config['protocol']}
            if job_path.exists() or job_path.is_symlink():raise RuntimeError('Job identity collision')
            atomic_json(job_path,job)
            ipc_dir=Path(tempfile.mkdtemp(prefix='moe-am-validation-',dir='/dev/shm'))
            validate_ipc_directory(ipc_dir)
            atomic_json(attempt/'launch.json',{'stage':'validation_evaluate',
                'identity':config['identity'],'job_path':str(job_path),'job_sha256':sha_file(job_path),
                'validation_manifest_sha256':manifest_sha,'ipc_dir':str(ipc_dir),
                'lifecycle':'dual-create-then-start','automatic_resume':False})
            succeeded=False
            try:
                allowed=lambda: guard.guard.running_allowed(monitor.state)
                with (attempt/'workers.log').open('wb') as log, DeferredSignals() as signals:
                    result=dual_factory.run(monitor=monitor,job_path=job_path,result_root=ROOT,
                        execution_root=EX,attempt_dir=attempt,ipc_dir=ipc_dir,rows=rows,
                        manifest_sha256=manifest_sha,signals=signals,allowed=allowed,budget=budget,
                        snapshot=lambda identity: identity==config['identity'] and verify_config()==config,
                        verify_final=lambda identity: identity==config['identity'] and
                            completed('validation_evaluate',config),log=log)
                if not isinstance(result,dict) or result.get('passed') is not True:
                    raise RuntimeError('Dual factory did not verify completion')
                if verify_config()!=config or not completed('validation_evaluate',config):
                    raise RuntimeError('Combined validation receipt failed readback')
                succeeded=True
                return result
            finally:
                # After success the CPU and GPU release proofs have been read
                # back. On any failure preserve IPC and intent for recovery.
                if succeeded:
                    validate_ipc_directory(ipc_dir)
                    shutil.rmtree(ipc_dir)


def run_stage(stage, config):
    if stage not in STAGES:
        raise ValueError('Unknown stage')
    if completed(stage, config):
        return
    if (ROOT / 'phases' / stage / 'complete.json').exists():
        raise RuntimeError('Unsealed completed stage requires recovery audit: ' + stage)
    for prerequisite in STAGES[:STAGES.index(stage)]:
        if not completed(prerequisite, config):
            raise RuntimeError('Required stage not completed: ' + prerequisite)
    if stage == 'validation_evaluate':
        return run_dual_validation(config)
    if not (PROJECT / 'moe_am/coarse1000_layer1_worker.py').is_file():
        raise RuntimeError('Stage worker is not implemented; no experiment was started')
    reserve_remaining()
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_fullgpu_exit_guard_v3 import installed
    from .speculating_experts import usable
    gpu = stage in GPU_STAGES
    with guarded() as guard:
        cls = monitor_type(guard.GammaBudgetMonitor)
        if not gpu:
            cls = cpu_monitor_type(cls)
        with cls(output=ROOT, execution=EX, poll=1) as monitor:
            configure(monitor, ROOT, MODEL)
            job = {'stage': stage, 'identity': config['identity'], 'lease_path': str(monitor.path),
                   'output_dir': str(ROOT), 'execution_dir': str(EX), 'protocol': config['protocol']}
            budget(65536)
            # A failed attempt is evidence: never overwrite its job on retry.
            job_path = EX / 'jobs' / (stage + '_' + config['identity'][:12] + '_' + uuid.uuid4().hex + '.json')
            if job_path.exists() or job_path.is_symlink():
                raise RuntimeError('Stage job identity collision')
            atomic_json(job_path, job)
            argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
            if not gpu:
                argv.append('CUDA_VISIBLE_DEVICES=')
            argv += ['python3', '-m', WORKER, '--job', str(job_path)]
            if gpu:
                with installed(guard, EX / ('gpu_exit_' + stage + '.json'),
                               lambda: guard.guard.running_allowed(monitor.state)):
                    attempt = guard.run_gpu_container(monitor, argv, label='coarse1000-' + stage)
            else:
                attempt = run_cpu_container(monitor, argv, label='coarse1000-' + stage)
    if not usable(attempt, gpu) or not read_json(attempt / 'complete.json').get('passed'):
        raise RuntimeError('Worker did not complete normally with verified resource release')
    if verify_config() != config:
        raise RuntimeError('Source identity changed during stage')
    marker, _ = verify_marker(stage, config['identity'])
    budget(65536)
    atomic_json(EX / 'receipts' / (stage + '.json'), {
        'passed': True, 'stage': stage, 'identity': config['identity'],
        'marker_sha256': sha_file(marker), 'attempt': str(attempt),
        'terminal_sha256': sha_file(attempt / 'terminal.json'),
        'release_sha256': sha_file(attempt / 'release.json'), 'at': now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'refreeze', 'smoke', 'supplement', 'select', 'evaluate',
                                            'report', 'run', 'status'))
    command = parser.parse_args().command
    if command == 'status':
        print(json.dumps(status(), ensure_ascii=False, sort_keys=True))
        return
    with controller_lock():
        if command == 'refreeze':
            # Independent CPU contracts use their own lock. Do not refreeze
            # source while a separate contract worker is still executing.
            with (EX / 'independent_contracts.lock').open('a', encoding='utf-8') as independent:
                fcntl.flock(independent, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    from .history_prediction import configure
                    from .coarse1000_layer1_docker_adapter import global_experiment_lock
                    with guarded() as base_guard:
                        cls = monitor_type(base_guard.GammaBudgetMonitor)
                        with cls(output=ROOT, execution=EX, poll=1) as monitor:
                            configure(monitor, ROOT, MODEL)
                            monitor.wait(gpu=True)
                            allowed = lambda: base_guard.guard.running_allowed(monitor.state)
                            def verify_live():
                                if allowed() is not True:
                                    raise RuntimeError('Platform admission unavailable during refreeze')
                            with global_experiment_lock(allowed):
                                retired = refreeze_failed_contracts(guard=verify_live)
                                config = audit()
                finally:
                    fcntl.flock(independent, fcntl.LOCK_UN)
            print(json.dumps({'identity':config['identity'], 'retired_identity':retired['old_identity']}))
            return
        config = audit()
        if command == 'audit':
            print(json.dumps({'identity': config['identity'], 'preflight': 'passed'}))
            return
        last = {'smoke': 'smoke', 'supplement': 'supplement', 'select': 'select', 'evaluate': 'validation_evaluate',
                'report': 'report', 'run': 'report'}[command]
        for stage in STAGES:
            run_stage(stage, config)
            if stage == last:
                break


if __name__ == '__main__':
    main()
