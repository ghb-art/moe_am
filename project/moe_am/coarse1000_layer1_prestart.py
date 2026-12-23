"""Read-only proof that a CPU contracts container was never started.

The controller must hold the experiment controller and global GPU locks for
this check and any subsequent identity retirement. This helper never creates,
starts, stops or removes containers, and never writes recovery evidence itself.
An unavailable or ambiguous Docker inspection is a hard failure.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

from .common import read_json, sha_file
from .gamma_async_guard import INFLIGHT_MARKER


_HEX64 = re.compile(r'[0-9a-f]{64}')
_HEX32 = re.compile(r'[0-9a-f]{32}')


def _need(value, message):
    if not value:
        raise RuntimeError(message)


def _inspect(container_id):
    """Inspect exactly the already-bound full container ID; perform no action."""
    _need(isinstance(container_id, str) and _HEX64.fullmatch(container_id), 'Invalid bound container ID')
    try:
        proc = subprocess.run(['docker', 'inspect', '--', container_id], capture_output=True,
                              text=True, check=True, timeout=5)
        value = json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise RuntimeError('Docker inspection unavailable or invalid') from exc
    _need(isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict),
          'Docker inspection returned ambiguous containers')
    return value[0]


def verify_prestart_revoked(attempt, *, execution, identity, image, guard, inspect_container=None):
    """Verify a pre-start CPU attempt, returning read-only source-bound proof.

    Caller must hold both experiment controller and global experiment locks.
    ``guard`` performs the caller's live platform/resource check; a positive
    proof means never-started and released, not that the experiment succeeded
    or that the exact cause of the early interruption was BusinessBusy.
    """
    _need(callable(guard), 'Live guard is required')
    _need(isinstance(identity, str) and _HEX64.fullmatch(identity), 'Invalid run identity')
    _need(isinstance(image, str) and re.fullmatch(r'sha256:[0-9a-f]{64}', image), 'Invalid image identity')
    execution = Path(execution)
    attempt = Path(attempt)
    _need(execution.is_dir() and not execution.is_symlink(), 'Unsafe execution root')
    attempts = execution / 'guard' / 'attempts'
    _need(attempts.is_dir() and not attempts.is_symlink() and not attempt.is_symlink()
          and attempt.is_dir() and attempt.parent.resolve() == attempts.resolve()
          and re.fullmatch(r'coarse1000-contracts_[A-Za-z0-9_]+', attempt.name),
          'Attempt outside the contracts namespace')
    marker = execution / INFLIGHT_MARKER
    _need(not marker.exists() and not marker.is_symlink(), 'GPU release barrier is present')
    files = {name: attempt / name for name in ('launch.json', 'release.json', 'worker.log')}
    for p in files.values():
        _need(not p.is_symlink() and p.is_file(), 'Attempt evidence is missing or symbolic')
    for name in ('complete.json', 'terminal.json', 'kernel_approved.json', 'applied_limits.json', 'kernel_limits.json'):
        p = attempt / name
        _need(not p.exists() and not p.is_symlink(), 'Unexpected start or completion evidence')
    hashes = {name: sha_file(p) for name, p in files.items()}
    launch, release = read_json(files['launch.json']), read_json(files['release.json'])
    _need(isinstance(launch, dict) and isinstance(release, dict), 'Malformed attempt evidence')
    name, tag, cid = launch.get('name'), launch.get('attempt_tag'), release.get('container_id')
    _need(launch.get('gpu') is False and launch.get('lifecycle') == 'create-then-start'
          and isinstance(name, str) and re.fullmatch(r'moe-am-[A-Za-z0-9_]+', name)
          and isinstance(tag, str) and _HEX32.fullmatch(tag)
          and isinstance(cid, str) and _HEX64.fullmatch(cid), 'Invalid CPU launch binding')
    _need(release.get('name') == name and release.get('attempt_tag') == tag
          and release.get('released') is True and release.get('errors') == []
          and isinstance(release.get('creation'), dict)
          and release['creation'].get('released') is True
          and release['creation'].get('reason') == 'created_container_stopped'
          and isinstance(release.get('start'), dict) and release['start'].get('released') is True,
          'Container release proof differs')
    _need(files['worker.log'].read_text(encoding='utf-8').strip() == cid,
          'Worker log is not a create-only container ID')
    argv = launch.get('argv')
    _need(isinstance(argv, list) and all(isinstance(x, str) for x in argv)
          and argv[:2] == ['docker', 'create'] and '--gpus' not in argv
          and image in argv and 'CUDA_VISIBLE_DEVICES=' in argv
          and 'moe_am.coarse1000_layer1_worker' in argv,
          'Launch is not the fixed CPU contracts worker')
    def option(flag):
        indices = [i for i, item in enumerate(argv) if item == flag]
        _need(len(indices) == 1 and indices[0] + 1 < len(argv), 'Ambiguous launch option: ' + flag)
        return argv[indices[0] + 1]
    _need(option('--name') == name, 'Launch container name differs')
    labels = [argv[i+1] for i, item in enumerate(argv[:-1]) if item == '--label']
    _need(labels.count('moe-am-experiment=true') == 1
          and labels.count('moe-am-c4-aux-attempt=' + tag) == 1, 'Launch labels differ')
    job_path = Path(option('--job'))
    jobs = execution / 'jobs'
    _need(jobs.is_dir() and not jobs.is_symlink() and job_path.parent.resolve() == jobs.resolve()
          and not job_path.is_symlink() and job_path.is_file(), 'Job path is outside this experiment')
    _need(job_path.name == 'contracts.json' or re.fullmatch(
          r'contracts_' + identity[:12] + r'_[0-9a-f]{32}\.json', job_path.name), 'Job filename differs')
    job_hash = sha_file(job_path)
    job = read_json(job_path)
    _need(isinstance(job, dict) and job.get('stage') == 'contracts' and job.get('identity') == identity,
          'Job stage or identity differs')
    guard()
    inspector = inspect_container if inspect_container is not None else _inspect
    observed = inspector(cid)
    _need(isinstance(observed, dict), 'Malformed container observation')
    config, state, host = observed.get('Config'), observed.get('State'), observed.get('HostConfig')
    _need(isinstance(config, dict) and isinstance(state, dict) and isinstance(host, dict),
          'Incomplete container observation')
    actual_labels = config.get('Labels')
    _need(observed.get('Id') == cid and observed.get('Name') == '/' + name
          and observed.get('Image') == image and config.get('Image') == image
          and isinstance(actual_labels, dict) and actual_labels.get('moe-am-experiment') == 'true'
          and actual_labels.get('moe-am-c4-aux-attempt') == tag
          and host.get('DeviceRequests') in (None, []), 'Observed container identity or GPU devices differ')
    _need(state.get('Status') == 'created' and state.get('Running') is False
          and state.get('Paused') is False and state.get('Restarting') is False
          and type(state.get('Pid')) is int and state['Pid'] == 0
          and type(state.get('ExitCode')) is int and state['ExitCode'] == 0
          and state.get('Error') == '' and state.get('OOMKilled') is False and state.get('Dead') is False
          and state.get('StartedAt') == '0001-01-01T00:00:00Z'
          and state.get('FinishedAt') == '0001-01-01T00:00:00Z', 'Container has started or is unknown')
    guard()
    _need(not marker.exists() and not marker.is_symlink()
          and all(not p.is_symlink() and p.is_file() and sha_file(p) == hashes[n] for n, p in files.items())
          and not job_path.is_symlink() and sha_file(job_path) == job_hash,
          'Attempt evidence changed during inspection')
    observation = {'id': cid, 'name': name, 'tag': tag, 'image': image,
                   'state': state, 'labels': actual_labels, 'gpu_device_requests': host.get('DeviceRequests')}
    encoded = json.dumps(observation, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {'schema': 'coarse1000-prestart-proof-v1', 'identity': identity,
            'attempt': str(attempt), 'job': str(job_path), 'job_sha256': job_hash,
            'files_sha256': hashes, 'observation': observation,
            'observation_sha256': hashlib.sha256(encoded).hexdigest(),
            'started': False, 'released': True, 'scientific_success': False}
