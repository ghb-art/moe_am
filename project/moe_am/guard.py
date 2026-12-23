"""Business-first experiment admission. Never changes or stops business services."""
from __future__ import annotations
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
import uuid

from .common import atomic_json, read_json, now, BusinessBusy
from .spec import BASE_IMAGE

DATA = Path('/opt/moe/data')
DEVICES = ['/dev/disk/by-label/MOE_DATA', '/dev/disk/by-label/MOE_SYSTEM']
ADMISSION_POLICY = 'site_gpu_service_only_v1'

def gpu_services_idle(state):
    """Ordinary API connections and CPU work are not GPU-service demand."""
    reasons = []
    if state.get('error'):
        reasons.append('GPU observer error')
    health = state.get('vllm_health')
    if not isinstance(health, dict):
        return False, reasons + ['GPU manager health missing']
    if health.get('status') != 'healthy':reasons.append('GPU manager unhealthy or unknown')
    if 'error' not in health or health['error'] is not None:reasons.append('GPU manager error or unknown')
    if health.get('state') != 'unloaded':reasons.append('GPU manager is not unloaded')
    def zero_counter(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value >= 0 and int(value) == value and value == 0)
    for name in ['pending','queued','leases']:
        if not zero_counter(health.get(name)):reasons.append('GPU manager ' + name + ' active or unknown')
    for name in ['vllm_running','vllm_waiting']:
        if name in state and not zero_counter(state[name]):reasons.append(name + ' active or unknown')
    foreign = state.get('foreign_gpu_pids')
    if not isinstance(foreign, list) or foreign:
        reasons.append('Non-experiment GPU process present or unknown')
    return not reasons, reasons


def snapshot():
    """A deployment must supply its own read-only GPU health observer."""
    raise RuntimeError("Configure the site-specific resource observer before GPU scheduling.")


def running_allowed(state, at=None):
    at = time.time() if at is None else at
    return bool(state.get('idle') and not state.get('error') and at <= state.get('expires_at', 0)
                and state.get('host_available_bytes', 0) >= 24 << 30
                and state.get('data_free_bytes', 0) >= 20 << 30)

def admission_allowed(state, idle_seconds, gpu=False):
    return bool(running_allowed(state) and idle_seconds >= 60
                and (not gpu or (state.get('gpu', {}).get('free_bytes', 0) >= 38 << 30
                     and state.get('host_available_bytes', 0) >= 60 << 30)))

class Monitor:
    def __init__(self, directory=DATA / 'execution', *, poll=2):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'leases' / f'{os.getpid()}_{uuid.uuid4().hex}.json'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.poll = poll
        self.stop = threading.Event()
        self.state = {}
        self.idle_since = None
        self.not_before = 0
        self.extra_mounts = []
        self.model_mount_targets = set()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self.stop.is_set():
            state = snapshot()
            state['observed_at'] = time.time()
            state['expires_at'] = state['observed_at'] + 4
            state['data_free_bytes'] = shutil.disk_usage(DATA).free
            if running_allowed(state):
                self.idle_since = self.idle_since or time.monotonic()
            else:
                self.idle_since = None
            state['idle_seconds'] = time.monotonic() - self.idle_since if self.idle_since else 0
            self.state = state
            atomic_json(self.path, state)
            atomic_json(self.directory / 'latest_lease.json', dict(state, lease_path=str(self.path)))
            self.stop.wait(self.poll)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=6)

    def wait(self, gpu=False):
        last_print = 0
        while time.monotonic() < self.not_before or not admission_allowed(self.state, self.state.get('idle_seconds', 0), gpu):
            if time.time() - last_print >= 30:
                print(json.dumps({'phase': 'waiting_business_or_resource', 'GPU_job': gpu,
                                  'idle': self.state.get('idle', False),
                                  'idle_seconds': self.state.get('idle_seconds', 0),
                                  'error': self.state.get('error')}), flush=True)
                last_print = time.time()
            time.sleep(1)

    def rearm(self):
        # Independent latch cannot be overwritten by an in-flight snapshot.
        self.not_before = time.monotonic() + 60

def own_container_info(name):
    p = subprocess.run(['docker', 'inspect', '--format',
        '{{json .State}}|{{json .Config.Labels}}|{{json .HostConfig}}', name],
        capture_output=True, text=True)
    if p.returncode:
        if 'no such object' in p.stderr.lower() or 'no such container' in p.stderr.lower():
            return None
        raise RuntimeError('Docker inspect failed; container state unknown: ' + p.stderr[:300])
    state, labels, host = map(json.loads, p.stdout.strip().split('|'))
    if labels.get('moe-am-experiment') != 'true':
        raise RuntimeError('Refuse to control non-experiment container')
    return state, labels, host

def gpu_pids():
    p = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True, check=True, timeout=5)
    return {int(x.strip()) for x in p.stdout.splitlines() if x.strip().isdigit()}

def container_pids(state):
    root = state.get('Pid', 0)
    if not root:return set()
    try:
        relative = Path(f'/proc/{root}/cgroup').read_text().strip().split('::', 1)[1]
        return {int(x) for x in (Path('/sys/fs/cgroup') / relative.lstrip('/') / 'cgroup.procs').read_text().split()}
    except FileNotFoundError:
        return {root}

def stop_owned(name, known_pids=None, gpu=False):
    known_pids = set(known_pids or ())
    info = own_container_info(name)
    if info and info[0].get('Running'):
        known_pids.update(container_pids(info[0]))
        subprocess.run(['docker', 'kill', '--signal', 'TERM', name], capture_output=True)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            info = own_container_info(name)
            if not info or not info[0].get('Running'):
                break
            time.sleep(.1)
        if info and info[0].get('Running'):
            subprocess.run(['docker', 'kill', '--signal', 'KILL', name], check=True,
                           capture_output=True)
    info = own_container_info(name)
    if info and info[0].get('Running'):
        raise RuntimeError('Experiment container did not release; stop all retries')
    if gpu or (info and info[2].get('DeviceRequests')):
        deadline = time.monotonic() + 10
        while gpu_pids() & known_pids:
            if time.monotonic() >= deadline:
                raise RuntimeError('Own GPU context remains after exit; stop all retries')
            time.sleep(.25)

def verify_limits(host, gpu):
    expected_cpu = (4 if gpu else 2) * 10**9
    expected_mem = (64 if gpu else 4) << 30
    if host.get('NanoCpus') != expected_cpu or host.get('Memory') != expected_mem:
        raise RuntimeError('CPU/memory limit not applied')
    for key, rate in [('BlkioDeviceReadBps', 128 << 20), ('BlkioDeviceWriteBps', 32 << 20)]:
        for device in DEVICES:
            if not any(x.get('Path') == device and x.get('Rate') == rate for x in host.get(key, [])):
                raise RuntimeError('I/O cap not applied: ' + key)

def kernel_limits(state, gpu=False):
    pid = state.get('Pid', 0)
    if not pid:
        return None
    relative = Path(f'/proc/{pid}/cgroup').read_text().strip().split('::', 1)[1]
    base = Path('/sys/fs/cgroup') / relative.lstrip('/')
    values = {name: (base / name).read_text().strip() for name in ['cpu.max', 'memory.max', 'io.max']}
    quota, period = values['cpu.max'].split()
    if quota == 'max' or int(quota) != (4 if gpu else 2) * int(period):
        raise RuntimeError('Kernel CPU cap missing')
    if int(values['memory.max']) != (64 if gpu else 4) << 30:
        raise RuntimeError('Kernel memory cap missing')
    for device in DEVICES:
        dev = os.stat(device).st_rdev
        major_minor = f'{os.major(dev)}:{os.minor(dev)}'
        line = next((x for x in values['io.max'].splitlines() if x.startswith(major_minor + ' ')), '')
        fields = dict(word.split('=', 1) for word in line.split()[1:] if '=' in word)
        if fields.get('rbps') != '134217728' or fields.get('wbps') != '33554432':
            raise RuntimeError('Kernel I/O cap missing for ' + device)
    return values

def run_container(monitor, argv, *, gpu=False, label='task', mounts=(),
                  simulate_busy_after=None, expect_revoke=False, use_deps=True,
                  models_writable=False, simulate_busy_ready_file=None):
    monitor.wait(gpu=gpu)
    token = time.strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    name = 'moe-am-' + token
    attempt = monitor.directory / 'attempts' / (label + '_' + token)
    attempt.mkdir(parents=True)
    Path('/opt/moe/project/data').mkdir(exist_ok=True)
    cmd = ['docker', 'run', '--name', name, '--label', 'moe-am-experiment=true',
           '--network', 'none' if gpu else 'host', '--cpus', str(4 if gpu else 2),
           '--cpu-shares', '128', '--memory', '64g' if gpu else '4g',
           '--memory-swap', '64g' if gpu else '4g', '--pids-limit', '256',
           '--blkio-weight', '100', '--mount', 'type=bind,src=/opt/moe/project,dst=/opt/moe/project,readonly',
           '--mount', 'type=bind,src=/opt/moe/data,dst=/opt/moe/data',
           '--mount', 'type=bind,src=/opt/moe/project/data,dst=/opt/moe/project/data',
           '--mount', 'type=bind,src=' + str(Path('/opt/moe/project/models').resolve()) + ',dst=' + str(Path('/opt/moe/project/models').resolve()) + ('' if models_writable else ',readonly'),
           '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'PYTHONUNBUFFERED=1',
           '-e', 'OMP_NUM_THREADS=' + str(4 if gpu else 2),
           '-e', 'MKL_NUM_THREADS=' + str(4 if gpu else 2),
           '-e', 'OPENBLAS_NUM_THREADS=' + str(4 if gpu else 2),
           '-e', 'PYTHONPATH=/opt/moe/project' + (':/opt/moe/data/runtime_deps' if use_deps else '')]
    if gpu:
        cmd += ['--gpus', 'all']
    else:
        # Public downloads use the existing host egress path, including a
        # loopback proxy if configured. Pass names only; never log values.
        for key in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','NO_PROXY',
                    'http_proxy','https_proxy','all_proxy','no_proxy']:
            if key in os.environ:cmd += ['-e', key]
    for device in DEVICES:
        cmd += ['--device-read-bps', device + ':' + str(128 << 20),
                '--device-write-bps', device + ':' + str(32 << 20)]
    for source, target, readonly in [*monitor.extra_mounts, *mounts]:
        if models_writable and target in monitor.model_mount_targets:readonly = False
        cmd += ['--mount', f'type=bind,src={source},dst={target}' + (',readonly' if readonly else '')]
    approval = attempt / 'kernel_approved.json'
    cmd += [BASE_IMAGE, 'python', '-m', 'moe_am.bootstrap', '--approval', str(approval),
            '--token', token, '--lease', str(monitor.path), '--', *argv]
    atomic_json(attempt / 'launch.json', {'argv': cmd, 'gpu': gpu, 'time': now()})
    revoked = False
    revoke_reason = None
    started = time.monotonic()
    with (DATA / 'execution' / 'gpu_experiment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        monitor.wait(gpu=gpu)
        with (attempt / 'worker.log').open('w') as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            checked = False
            known_pids = set()
            try:
                while child.poll() is None:
                    info = own_container_info(name)
                    if info and not checked:
                        verify_limits(info[2], gpu)
                        atomic_json(attempt / 'applied_limits.json', info[2])
                        if info[0].get('Running'):
                            atomic_json(attempt / 'kernel_limits.json', kernel_limits(info[0], gpu))
                            atomic_json(approval, {'token': token, 'approved_at': now()})
                            checked = True
                    if info and info[0].get('Pid'):
                        known_pids.update(container_pids(info[0]))
                    busy = not running_allowed(monitor.state)
                    if busy:revoke_reason = 'business_busy_or_resource'
                    if simulate_busy_after is not None:
                        if simulate_busy_ready_file is None:
                            private_signal = time.monotonic() - started >= simulate_busy_after
                        else:
                            ready = Path(simulate_busy_ready_file)
                            private_signal = ready.is_file() and time.time() - ready.stat().st_mtime >= simulate_busy_after
                        if not busy and private_signal:
                            busy = True;revoke_reason = 'private_test_signal'
                    if busy:
                        revoked = True
                        stop_owned(name, known_pids, gpu)
                        child.wait(timeout=15)
                        break
                    time.sleep(.25)
            finally:
                stop_owned(name, known_pids, gpu)
                if child.poll() is None:
                    child.wait(timeout=15)
        info = own_container_info(name)
        if child.returncode == 75:
            revoked = True
            revoke_reason = revoke_reason or 'worker_business_lease_revoked'
        if info:
            atomic_json(attempt / 'terminal.json', info[0])
            if info[0].get('OOMKilled'):
                raise RuntimeError('Experiment OOM; no automatic retry')
        receipt = {'exit_code': child.returncode, 'business_revoked': revoked, 'revoke_reason': revoke_reason, 'GPU': gpu,
                   'container': name, 'passed': (revoked if expect_revoke else child.returncode == 0 and not revoked),
                   'time': now()}
        atomic_json(attempt / 'complete.json', receipt)
        if revoked and not expect_revoke:
            raise BusinessBusy('Business recovered; experiment released, retry after fresh idle')
        if not receipt['passed']:
            raise RuntimeError(f'Experiment failed: {attempt}/worker.log')
    return attempt

def retry_container(monitor, argv, **kwargs):
    while True:
        try:
            return run_container(monitor, argv, **kwargs)
        except BusinessBusy:
            # Admission checks the same continuous idle period again. Reset for
            # test-induced or very brief revocation too; never bypass the guard.
            monitor.rearm()
            print(json.dumps({'phase': 'business_preempted_retry_wait'}), flush=True)
