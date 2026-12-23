"""Unactivated Docker owners for a future single-lock dual supervisor.

This module does not launch containers on import and provides no production
entry point. Integration is incomplete: the parent must hold the existing
GPU experiment lock, enforce the live monitor, durably bind both in-flight
identities, authenticate and drain the IPC, and seal both terminal receipts.
Never infer real-world safety from the mock tests alone.
"""
from __future__ import annotations

import os
import fcntl
import hashlib
import json
from pathlib import Path
import re
import secrets
import subprocess
import stat
import time
import weakref
from contextlib import contextmanager

from . import gamma_async_guard as existing
from . import guard
from .common import atomic_json, now

PRODUCTION_SUPERVISOR_READY = False
SOCKET_MOUNT = '/run/moe-am-ipc'


@contextmanager
def global_experiment_lock(allowed, *, sleep=time.sleep):
    """Acquire the exact existing global GPU lock, checking admission while waiting."""
    if not callable(allowed):
        raise ValueError('The original live admission predicate is required')
    path = guard.DATA / 'execution' / 'gpu_experiment.lock'
    if path.is_symlink() or not path.parent.is_dir():
        raise RuntimeError('Global experiment lock path is unsafe or unavailable')
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'a', encoding='utf-8') as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise RuntimeError('Global experiment lock is not a regular file')
        while True:
            if allowed() is not True:
                raise RuntimeError('Platform predicate rejected while waiting for global lock')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                sleep(.25)
        try:
            if allowed() is not True:
                raise RuntimeError('Platform predicate rejected after global lock acquisition')
            yield lock
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def validate_ipc_directory(path, *, mountinfo=None, owner_uid=None):
    """Require an existing private non-symlink directory on /dev/shm tmpfs."""
    path = Path(path)
    if not path.is_absolute() or path.is_symlink():
        raise ValueError('IPC path must be an absolute non-symlink directory')
    parent = Path('/dev/shm').resolve(strict=True)
    resolved = path.resolve(strict=True)
    if resolved.parent != parent or resolved == parent:
        raise ValueError('IPC directory must be an immediate child of /dev/shm')
    info = path.stat()
    if (not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700
            or info.st_uid != (os.getuid() if owner_uid is None else owner_uid)):
        raise ValueError('IPC directory must be owner-only and owned by the supervisor')
    text = Path('/proc/self/mountinfo').read_text() if mountinfo is None else mountinfo
    matching = []
    for line in text.splitlines():
        left, sep, right = line.partition(' - ')
        fields, after = left.split(), right.split()
        if sep and len(fields) >= 5 and after and fields[4] == '/dev/shm':
            matching.append(after[0])
    if matching != ['tmpfs']:
        raise ValueError('The /dev/shm mount cannot be verified as unique tmpfs')
    return str(resolved)


def create_ipc_nonce(directory):
    """Create a one-use private raw nonce; return only its non-secret digest.

    Both peers read these bytes from the protected mount and pass their hex
    representation to the frame protocol. A pre-existing file is an error.
    """
    path = Path(validate_ipc_directory(directory)) / 'nonce'
    raw = secrets.token_bytes(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                or info.st_uid != os.getuid() or info.st_size != 32):
            raise RuntimeError('IPC nonce ownership, mode or size is invalid')
        return hashlib.sha256(raw).hexdigest()
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def validate_cpu_ready(directory, *, identity, nonce_sha256):
    """Check CPU readiness and authenticated socket before starting producer."""
    directory = Path(validate_ipc_directory(directory))
    if any(not isinstance(x, str) or re.fullmatch(r'[0-9a-f]{64}', x) is None
           for x in (identity, nonce_sha256)):
        raise ValueError('Expected identity and nonce SHA256 must be lowercase hex')
    nonce_fd = os.open(directory / 'nonce', os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(nonce_fd, 'rb') as source:
        info = os.fstat(source.fileno())
        if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                or info.st_uid != os.getuid() or info.st_size != 32
                or hashlib.sha256(source.read(33)).hexdigest() != nonce_sha256):
            raise RuntimeError('IPC nonce is no longer the private original')
    path = directory / 'cpu_ready.json'
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as source:
        info = os.fstat(source.fileno())
        if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                or info.st_uid != os.getuid() or not 0 < info.st_size <= 4096):
            raise RuntimeError('CPU readiness receipt is not a private regular file')
        record = json.loads(source.read(4097))
    if (not isinstance(record, dict) or record.get('ready') is not True
            or record.get('identity_bound') is not True
            or record.get('private_socket_verified') is not True
            or record.get('identity') != identity or record.get('nonce_sha256') != nonce_sha256
            or record.get('socket') != SOCKET_MOUNT + '/channel.sock'
            or type(record.get('pid')) is not int or record['pid'] <= 0):
        raise RuntimeError('CPU readiness identity or socket proof differs')
    socket_info = (directory / 'channel.sock').lstat()
    if (not stat.S_ISSOCK(socket_info.st_mode) or stat.S_IMODE(socket_info.st_mode) != 0o600
            or socket_info.st_uid != os.getuid()):
        raise RuntimeError('CPU IPC socket is not private')
    return record


def build_commands(monitor, gpu_argv, cpu_argv, *, gpu_name, gpu_tag, gpu_token,
                   gpu_approval, cpu_name, cpu_tag, cpu_token, cpu_approval,
                   ipc_directory):
    """Build create argv; the caller must first validate its private tmpfs path."""
    for name in (gpu_name, cpu_name):
        if not isinstance(name, str) or re.fullmatch(r'moe-am-[a-zA-Z0-9_-]{1,100}', name) is None:
            raise ValueError('Unsafe container name')
    if any(not isinstance(tag, str) or re.fullmatch(r'[0-9a-f]{32}', tag) is None
           for tag in (gpu_tag, cpu_tag)):
        raise ValueError('Attempt labels must be distinct opaque 128-bit identifiers')
    if any(not isinstance(token, str) or re.fullmatch(r'[a-zA-Z0-9_-]{1,100}', token) is None
           for token in (gpu_token, cpu_token)):
        raise ValueError('Invalid bootstrap token')
    if gpu_name == cpu_name or gpu_tag == cpu_tag or gpu_token == cpu_token:
        raise ValueError('Both owners need distinct identities')
    if not isinstance(cpu_argv, (tuple, list)) or not cpu_argv or any(
        not isinstance(x, str) or not x or '\x00' in x for x in cpu_argv
    ):
        raise ValueError('Invalid CPU argv')
    ipc = validate_ipc_directory(ipc_directory)
    mount = f'type=bind,src={ipc},dst={SOCKET_MOUNT}'
    gpu = existing.build_gpu_command(monitor, gpu_argv, name=gpu_name,
        attempt_tag=gpu_tag, token=gpu_token, approval=gpu_approval)
    image = gpu.index(guard.BASE_IMAGE)
    gpu[image:image] = ['--mount', mount]
    model_root = str(Path('/opt/moe/project/models').resolve())
    cpu = ['docker', 'create', '--name', cpu_name, '--label', 'moe-am-experiment=true',
           '--label', 'moe-am-c4-aux-attempt=' + cpu_tag,
           '--network', 'none', '--runtime', 'runc', '--cpus', '2', '--cpu-shares', '128', '--memory', '4g',
           '--memory-swap', '4g', '--pids-limit', '256', '--blkio-weight', '100',
           '--mount', 'type=bind,src=/opt/moe/project,dst=/opt/moe/project,readonly',
           '--mount', 'type=bind,src=/opt/moe/data,dst=/opt/moe/data',
           '--mount', 'type=bind,src=/opt/moe/project/data,dst=/opt/moe/project/data',
           '--mount', f'type=bind,src={model_root},dst={model_root},readonly',
           '--mount', mount, '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
           '-e', 'PYTHONDONTWRITEBYTECODE=1',
           '-e', 'PYTHONUNBUFFERED=1', '-e', 'OMP_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1',
           '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'PYTHONPATH=/opt/moe/project:/opt/moe/data/runtime_deps']
    for device in guard.DEVICES:
        cpu += ['--device-read-bps', device + ':' + str(128 << 20),
                '--device-write-bps', device + ':' + str(32 << 20)]
    for source, target, readonly in monitor.extra_mounts:
        if not readonly:
            raise ValueError('Additional model mounts must be read-only')
        cpu += ['--mount', f'type=bind,src={source},dst={target},readonly']
    cpu += [guard.BASE_IMAGE, 'python', '-m', 'moe_am.bootstrap', '--approval', str(cpu_approval),
            '--token', cpu_token, '--lease', str(monitor.path), '--', *cpu_argv]
    return gpu, cpu


def verify_cpu_devices(host):
    """Reject GPU device requests or explicit GPU device passthrough."""
    if (not isinstance(host, dict) or host.get('DeviceRequests')
            or host.get('Runtime') != 'runc'):
        raise RuntimeError('CPU worker unexpectedly requests accelerator devices')
    devices = host.get('Devices') or []
    if not isinstance(devices, list):
        raise RuntimeError('Malformed CPU device inventory')
    if any(not isinstance(item, dict) or '/nvidia' in str(item.get('PathOnHost', '')).lower()
           or '/nvidia' in str(item.get('PathInContainer', '')).lower() for item in devices):
        raise RuntimeError('CPU worker has a GPU device passthrough or malformed entry')


def verify_cpu_visibility(state):
    """Fail closed if the CPU container's actual /dev exposes NVIDIA nodes."""
    if not isinstance(state, dict) or type(state.get('Pid')) is not int or state['Pid'] <= 0:
        raise RuntimeError('CPU container PID unavailable for device visibility verification')
    # Existing helper checks that this PID belongs to its running cgroup.
    existing.container_processes(state)
    device_root = Path('/proc') / str(state['Pid']) / 'root' / 'dev'
    if not device_root.is_dir():
        raise RuntimeError('CPU container device namespace cannot be inspected')
    if list(device_root.glob('nvidia*')):
        raise RuntimeError('CPU worker can access NVIDIA device nodes')


def verify_ready_pid(record, container_state):
    """Map the CPU receipt's in-container PID to exactly one owned host PID."""
    receipt_pid=record.get('pid') if isinstance(record,dict) else None
    if type(receipt_pid) is not int or receipt_pid<=0:
        raise RuntimeError('CPU ready PID invalid')
    matches=[]
    for host_pid in existing.container_processes(container_state):
        try:
            lines=(Path('/proc')/str(host_pid)/'status').read_text().splitlines()
        except (OSError, ValueError) as exc:
            raise RuntimeError('Cannot verify CPU ready process identity') from exc
        entries=[line.split()[1:] for line in lines if line.startswith('NSpid:')]
        if len(entries)!=1 or not entries[0] or any(not p.isascii() or not p.isdigit() for p in entries[0]):
            raise RuntimeError('CPU PID namespace identity unavailable')
        if int(entries[0][-1])==receipt_pid:matches.append(host_pid)
    if len(matches)!=1:raise RuntimeError('CPU ready process is not uniquely owned')
    return matches[0]


class FileIPC:
    """File-backed IPC proof reader for a future single-lock supervisor.

    The containing directory must be created privately by the supervisor.
    This object does not launch either container or remove uncertain state.
    """
    def __init__(self, *, directory, root, rows, manifest_sha256, guard_callback):
        self.directory=Path(validate_ipc_directory(directory))
        self.root=Path(root).resolve(strict=True)
        self.rows=rows
        self.manifest_sha256=manifest_sha256
        if not callable(guard_callback):raise ValueError('Live guard is mandatory')
        self.guard=guard_callback
        self.identity=self.nonce_sha256=None
        self.aborted=False

    def prepare(self, identity):
        if self.identity is not None or self.aborted:raise RuntimeError('IPC is not reusable')
        self.guard();self.nonce_sha256=create_ipc_nonce(self.directory);self.identity=identity
        self.guard()

    def ready(self, identity, cpu_state):
        if self.identity!=identity or self.aborted:raise RuntimeError('IPC attempt identity differs')
        self.guard()
        path=self.directory/'cpu_ready.json'
        if not path.exists() and not path.is_symlink():return False
        record=validate_cpu_ready(self.directory,identity=identity,nonce_sha256=self.nonce_sha256)
        if not isinstance(cpu_state,dict) or cpu_state.get('status')!='running':
            raise RuntimeError('Bound CPU process state is unavailable')
        verify_ready_pid(record,cpu_state.get('native_state'))
        self.guard();return True

    def _read_proof(self,name):
        self.guard()
        path=self.root/'phases'/'validation_evaluate'/name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(self.root):
            raise RuntimeError('Peer completion receipt unavailable')
        with path.open('rb') as stream:raw=stream.read((2<<20)+1)
        if len(raw)>2<<20:raise RuntimeError('Peer completion receipt oversized')
        value=json.loads(raw)
        if not isinstance(value,dict):raise RuntimeError('Peer completion receipt malformed')
        return value

    def receipts(self,identity):
        if self.identity!=identity or self.aborted:raise RuntimeError('IPC attempt identity differs')
        return self._read_proof('cpu_complete.json'),self._read_proof('gpu_complete.json')

    def verify_outputs(self,cpu,gpu,identity,ids):
        from .coarse1000_layer1_dual_supervisor import verify_receipt_artifacts
        if self.identity!=identity or [r.get('id') for r in self.rows]!=ids:
            raise RuntimeError('IPC source order differs')
        return verify_receipt_artifacts(cpu,gpu,root=self.root,rows=self.rows,identity=identity,
            manifest_sha256=self.manifest_sha256,nonce_sha256=self.nonce_sha256,guard=self.guard)

    def abort(self):
        self.aborted=True


class DockerOwner:
    """Bound asynchronous Docker owner; parent supplies signal and intent guards.

    ``intent`` must synchronously persist the owner and both client identities
    before returning. The caller must hold the global lock throughout, check
    the business monitor before and after every operation, and run bounded
    cleanup for both owners on any failure. This class does not enforce those
    parent responsibilities by itself.
    """
    simulation_only = False

    def __init__(self, *, name, tag, token, command, approval, gpu, signals,
                 intent, log, allowed, approval_binding=None):
        if not callable(intent) or not callable(allowed):
            raise ValueError('Durable intent and original monitor predicate are required')
        if type(gpu) is not bool:
            raise ValueError('Owner device policy must be an explicit boolean')
        self.name, self.tag, self.token = name, tag, token
        self.command, self.approval, self.gpu = list(command), Path(approval), bool(gpu)
        if approval_binding is not None and (not gpu or not isinstance(approval_binding, dict)
                or set(approval_binding) != {'identity', 'job_sha256', 'stage'}
                or any(not isinstance(approval_binding[k], str) or
                       re.fullmatch('[0-9a-f]{64}', approval_binding[k]) is None
                       for k in ('identity', 'job_sha256'))
                or approval_binding['stage'] != 'validation_evaluate'):
            raise ValueError('Invalid GPU validation approval binding')
        self.approval_binding = dict(approval_binding) if approval_binding is not None else None
        self.signals, self.intent, self.log, self.allowed = signals, intent, log, allowed
        owner_ref=weakref.ref(self)
        class SignalAuditedContainer(existing.BoundContainer):
            def _signal(bound, signal_name):
                owner=owner_ref()
                if owner is None or signal_name not in ('TERM','KILL'):
                    raise RuntimeError('Owned signal target or type is unknown')
                if bound.container_id is None:raise RuntimeError('Cannot signal an unbound container')
                audit_error=None
                try:owner.intent(owner,'signal_'+signal_name+'_pending')
                except BaseException as exc:audit_error=exc
                # A failed disk audit must never prevent stopping our already
                # identity-bound experimental container. Its release remains
                # unknown and cannot be automatically accepted afterwards.
                try:
                    result=subprocess.run(['docker','kill','--signal',signal_name,bound.container_id],
                        capture_output=True,text=True,timeout=existing.DOCKER_SIGNAL_TIMEOUT_S)
                except (OSError,subprocess.TimeoutExpired) as exc:
                    raise RuntimeError('Docker signal outcome unknown') from exc
                final_phase='signal_'+signal_name+'_sent'
                if result.returncode:
                    current=bound.inspect(bound.name)
                    if current is None or current[0].get('Running') is not False:
                        raise RuntimeError('Docker signal failed; release state unknown')
                    final_phase='signal_'+signal_name+'_not_delivered'
                try:owner.intent(owner,final_phase)
                except BaseException as exc:
                    if audit_error is None:audit_error=exc
                if audit_error is not None:
                    # Continue the existing TERM->KILL cleanup sequence; the
                    # owner will reject release/automatic recovery afterwards.
                    owner.audit_unknown=True
        self.bound = SignalAuditedContainer(name, tag)
        self.create_client = self.start_client = None
        self.create_attempted = self.start_attempted = False
        self.known, self.observed_gpu = {}, set()
        self.verified = False
        self.stop_reason = None
        self.audit_unknown = False

    def _check(self):
        from .coarse1000_layer1_dual_supervisor import PlatformRevoked
        try: admitted=self.allowed()
        except Exception as exc:raise PlatformRevoked('Original platform predicate unavailable') from exc
        if admitted is not True:
            raise PlatformRevoked('Original platform predicate rejected or became unknown')

    def create(self):
        if self.create_attempted:
            raise RuntimeError('Create cannot be submitted twice')
        self._check(); self.intent(self, 'create_pending')
        self.create_attempted = True
        self.create_client = self.signals.spawn(self.command, stdout=self.log, stderr=self.log)
        self.intent(self, 'create_client_running'); self.signals.accepted(); self._check()

    def start(self):
        if self.create_client is None or self.create_client.poll() is None or self.create_client.returncode != 0:
            raise RuntimeError('Create client not successfully drained')
        if self.start_attempted or self.bound.container_id is None:
            raise RuntimeError('Start cannot occur before identity binding or twice')
        self._check(); self.intent(self, 'start_pending')
        self.start_attempted = True
        self.start_client = self.signals.spawn(['docker', 'start', '--attach', self.bound.container_id],
                                               stdout=self.log, stderr=self.log)
        self.intent(self, 'start_client_running'); self.signals.accepted(); self._check()

    def inspect(self):
        self._check()
        if self.create_client is None:
            raise RuntimeError('Create identity unknown')
        if self.create_client.poll() is None:
            return {'status': 'creating'}
        if self.create_client.returncode != 0:
            raise RuntimeError('Docker create failed or outcome unknown')
        info = self.bound.inspect(self.name)
        if info is None:
            raise RuntimeError('Bound container identity disappeared')
        state, _, host = info
        self.intent(self, 'inspected')
        if self.start_client is None:
            if state.get('Running') is not False or state.get('Status') != 'created':
                raise RuntimeError('Unexpected created-container state')
            return {'status': 'created'}
        if state.get('Running') is True:
            if self.start_client.poll() is not None:
                raise RuntimeError('Docker start client exited while container is running')
            if self.gpu:
                existing.track_owned(state, self.bound.container_id, self.known, self.observed_gpu)
                # Persist sampled PID/start identities before trusting release;
                # a later recovering controller needs them for the NVML check.
                self.intent(self, 'gpu_ownership_sampled')
            return {'status': 'running', 'native_state': state, 'native_host': host}
        if self.start_client.poll() is None:
            return {'status': 'starting'}
        if (state.get('Status') != 'exited' or state.get('Pid') != 0
                or state.get('Running') is not False or type(state.get('ExitCode')) is not int
                or type(state.get('OOMKilled')) is not bool):
            raise RuntimeError('Terminal state is unknown')
        return {'status': 'exited', 'exit_code': state['ExitCode'], 'oom_killed': state['OOMKilled']}

    def verify_limits(self, snapshot):
        if self.verified or snapshot.get('status') != 'running':
            raise RuntimeError('Limits must be verified once on the running bound container')
        self._check()
        state, host = snapshot['native_state'], snapshot['native_host']
        guard.verify_limits(host, self.gpu)
        if self.gpu:
            existing.validate_device_requests(host)
        else:
            verify_cpu_devices(host)
        kernel = guard.kernel_limits(state, self.gpu)
        if kernel is None:
            raise RuntimeError('Kernel limits unavailable')
        if not self.gpu:
            verify_cpu_visibility(state)
        self._check(); self.verified = True
        return {'cpu_quota': 4 if self.gpu else 2,
                'memory_limit_bytes': (64 if self.gpu else 4) << 30,
                'gpu_device_allowed': self.gpu, 'identity_verified': True,
                'kernel_verified': True, 'io_limits_verified': True}

    def approve(self):
        if not self.verified or self.bound.container_id is None or self.approval.exists():
            raise RuntimeError('Approval requires exactly one bound limit-verified container')
        self._check()
        receipt = {'token': self.token, 'approved_at': now()}
        if self.approval_binding is not None:
            if re.fullmatch('[0-9a-f]{64}', self.bound.container_id) is None:
                raise RuntimeError('GPU container ID cannot be bound to approval')
            receipt.update(self.approval_binding, role='gpu', container_id=self.bound.container_id,
                           container_name=self.name, attempt_tag=self.tag)
        atomic_json(self.approval, receipt)
        self.intent(self, 'bootstrap_approved'); self._check()

    def request_stop(self):
        # Pending create/start clients remain tracked and are drained by release.
        if self.bound.container_id is None:
            return
        info = self.bound.inspect(self.name)
        if info is None:
            raise RuntimeError('Bound container identity missing during stop')
        if info[0].get('Running') is True:
            self.bound._signal('TERM')

    def release(self):
        if self.create_client is None:
            if self.audit_unknown:
                raise RuntimeError('Signal was attempted but durable audit is unknown; prohibit recovery')
            if self.create_attempted:
                raise RuntimeError('Docker create client identity unknown; release unknown')
            return {'released': True, 'terminal_verified': True, 'identity_verified': True,
                    'create_client_drained': True, 'start_client_drained': True,
                    'gpu_release_verified': True, 'reason': 'never_created'}
        result = existing.bounded_settle(self.create_client, self.start_client, self.name,
                                          inspect=self.bound.inspect, stop=self.bound.stop)
        if self.audit_unknown:
            raise RuntimeError('Signal was attempted but durable audit is unknown; prohibit recovery')
        if self.start_attempted and self.start_client is None:
            raise RuntimeError('Docker start client identity unknown; release unknown')
        if not result.get('released') or self.bound.container_id is None:
            raise RuntimeError('Container/client release unknown')
        terminal = self.bound.inspect(self.name)
        if terminal is None or terminal[0].get('Running') is not False or terminal[0].get('Pid') != 0:
            raise RuntimeError('Bound terminal state is unknown')
        gpu_proof = (existing.wait_owned_gpu_release(self.bound.container_id, self.known)
                     if self.gpu else {'verified': True})
        if gpu_proof.get('verified') is not True:
            raise RuntimeError('Owned GPU release unknown')
        self.intent(self, 'released')
        return {'released': True, 'terminal_verified': True, 'identity_verified': True,
                'create_client_drained': self.create_client.poll() is not None,
                'start_client_drained': self.start_client is None or self.start_client.poll() is not None,
                'gpu_release_verified': gpu_proof['verified'], 'terminal': terminal[0]}
