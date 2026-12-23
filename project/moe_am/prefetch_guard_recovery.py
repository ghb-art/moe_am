"""Manual, evidence-preserving recovery of one specific stopped GPU attempt.

This is not an automatic retry and never changes platform services. The old
failure receipt is immutable. Only the exact original marker may be archived,
under the shared experiment lock, after fresh Docker/process/NVML checks.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from .common import atomic_json, now, read_json, sha_file
from .gamma_async_guard import BoundContainer, process_identity, remaining_owned_gpu
from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
from .local_single_pipeline import budget
from .local_prefetch_13g_v2 import verify

OLD = Path('/opt/moe/data/execution/deepseek_local_prefetch_13g_v1')
NEW = Path('/opt/moe/data/execution/deepseek_local_prefetch_13g_v2')
MARKER = OLD/'gpu_inflight_or_unknown.json'
ATTEMPT = OLD/'guard/attempts/LOCAL_RECOVERY_DISABLED'
LOCK = Path('/opt/moe/data/execution/gpu_experiment.lock')
MARKER_SHA = 'LOCAL_RECOVERY_DISABLED'
RELEASE_SHA = 'LOCAL_RECOVERY_DISABLED'
CONTAINER = 'LOCAL_RECOVERY_DISABLED'
EXPECTED_GPU = 'LOCAL_RECOVERY_DISABLED'


def _command(args):
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=2).stdout.strip()


def load_original(marker, release, terminal):
    if any(p.is_symlink() or not p.is_file() for p in (marker, release, terminal)):
        raise RuntimeError('Original marker or release evidence is missing or unsafe')
    if sha_file(marker) != MARKER_SHA or sha_file(release) != RELEASE_SHA:
        raise RuntimeError('Original attempt identity differs; manual recovery is ineligible')
    intent, previous, terminal_state = read_json(marker), read_json(release), read_json(terminal)
    if (intent.get('container_id') != CONTAINER or previous.get('container_id') != CONTAINER
            or intent.get('name') != previous.get('name')
            or intent.get('attempt_tag') != previous.get('attempt_tag')
            or previous.get('released') is not False
            or previous.get('gpu_release', {}).get('verified') is not False
            or previous.get('earlier_failure') != 'TimeoutExpired'
            or previous.get('start', {}).get('released') is not True
            or terminal_state.get('Running') is not False or terminal_state.get('Pid') != 0
            or terminal_state.get('Status') != 'exited'):
        raise RuntimeError('Original failure is not the inspected stopped-container case')
    return intent, previous, terminal_state


def live_snapshot(intent, previous, terminal):
    raise RuntimeError("Recovery for an unpublished machine is disabled")
    owner = BoundContainer(intent['name'], intent['attempt_tag'], CONTAINER)
    inspected = owner.inspect(intent['name'])
    if inspected is None:
        raise RuntimeError('Original exact container identity is unavailable')
    state, _, host = inspected
    if (state.get('Running') is not False or state.get('Status') != 'exited'
            or state.get('Pid') != 0 or state.get('Restarting') is not False
            or state.get('StartedAt') != terminal.get('StartedAt')
            or state.get('FinishedAt') != terminal.get('FinishedAt')
            or host.get('RestartPolicy', {}).get('Name') != 'no'):
        raise RuntimeError('Original container is active, changed or set to restart')
    service_text = _command(['systemctl', 'show', 'moe-local-prefetch-13g-v2.service',
                             '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Restart'])
    service = dict(line.split('=', 1) for line in service_text.splitlines())
    if service.get('ActiveState') not in ('inactive', 'failed') or service.get('MainPID') != '0' or service.get('Restart') != 'no':
        raise RuntimeError('Original experiment controller is active or can restart')
    if _command(['docker', 'ps', '--filter', 'label=moe-am-experiment=true', '--quiet', '--no-trunc']):
        raise RuntimeError('An experiment container is still running')
    pids = {intent['controller_pid']}
    for field in ('create_client', 'start_client'):
        if intent.get(field) is not None:
            pids.add(intent[field]['pid'])
    known = {}
    for row in previous['known_container_processes']:
        pids.add(row['pid'])
        known.setdefault(row['pid'], set()).add(row['start_time'])
    identities = {str(pid): process_identity(pid) for pid in sorted(pids)}
    if any(value is not None for value in identities.values()):
        raise RuntimeError('A recorded experiment or Docker client PID exists')
    if _command(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader']) != EXPECTED_GPU:
        raise RuntimeError('GPU identity is unavailable or differs')
    remaining = remaining_owned_gpu(CONTAINER, known)
    if remaining:
        raise RuntimeError('An original experiment GPU context remains')
    return {'at': now(), 'container_state': state, 'service': service,
            'recorded_processes': identities, 'remaining_owned_gpu': remaining,
            'experiment_containers_running': 0, 'gpu_uuid': EXPECTED_GPU}


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def recover(*, marker=MARKER, release=ATTEMPT/'release.json', terminal=ATTEMPT/'terminal.json',
            recovery_dir=NEW/'recovery', lock_path=LOCK, snapshot=live_snapshot, pause=time.sleep):
    """Verify and archive exactly one known marker; return a new recovery receipt."""
    marker, release, terminal, recovery_dir, lock_path = map(Path, (marker, release, terminal, recovery_dir, lock_path))
    intent, previous, terminal_state = load_original(marker, release, terminal)
    original = marker.read_bytes()
    original_sha = hashlib.sha256(original).hexdigest()
    recovery_dir.mkdir(parents=True, exist_ok=True)
    archive, verified, completed = (recovery_dir/'original_inflight_marker.json',
        recovery_dir/'release_reverified.json', recovery_dir/'archive_complete.json')
    if any(path.exists() or path.is_symlink() for path in (archive, verified, completed)):
        raise FileExistsError('Preserve existing recovery evidence; do not repeat automatically')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        observations = []
        for index in range(3):
            if sha_file(marker) != original_sha or sha_file(release) != RELEASE_SHA:
                raise RuntimeError('Original marker or failure evidence changed')
            observations.append(snapshot(intent, previous, terminal_state))
            if index != 2: pause(.5)
        # Preserve the original marker byte-for-byte; do not rewrite the old
        # failure as success. The verified receipt is durable before removal.
        fd = os.open(archive, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(original); stream.flush(); os.fsync(stream.fileno())
        _sync_directory(recovery_dir)
        receipt = {'scope': 'explicit user-requested manual reinspection of one old attempt',
            'original_marker_sha256': original_sha, 'original_release_sha256': RELEASE_SHA,
            'original_release_succeeded': False, 'new_reinspection_succeeded': True,
            'container_id': CONTAINER, 'observations': observations,
            'old_failure_receipt_modified': False, 'platform_services_modified': False,
            'archive_sha256': sha_file(archive), 'completed_at': now()}
        atomic_json(verified, receipt)
        _sync_directory(recovery_dir)
        # Last observation is performed while the same global lock is held.
        snapshot(intent, previous, terminal_state)
        if (marker.is_symlink() or sha_file(marker) != original_sha
                or sha_file(release) != RELEASE_SHA or sha_file(archive) != original_sha):
            raise RuntimeError('Recovery evidence changed before archive')
        marker.unlink()
        _sync_directory(marker.parent)
        atomic_json(completed, {'verified_receipt_sha256': sha_file(verified),
            'archived_marker_sha256': sha_file(archive), 'marker_removed': not marker.exists(),
            'old_release_sha256': sha_file(release), 'completed_at': now()})
        _sync_directory(recovery_dir)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('recover',))
    parser.parse_args()
    assert_host_io_cap()
    budget(4 << 20, execution=NEW)
    prior = verify()
    result = recover()
    if verify()['identity'] != prior['identity']:
        raise RuntimeError('Frozen v2 identity changed during recovery')
    print(json.dumps({'recovered': True, 'old_failure_preserved': True,
                      'observations': len(result['observations'])}, ensure_ascii=False))


if __name__ == '__main__': main()
