"""Fail-closed, create-then-start GPU admission for gamma async experiments.

Only the labelled container created by this module is ever stopped.  The
business observer, lease freshness, visibility checks and 60 second admission
window remain the existing ``BudgetMonitor`` policy.  A second budget counts
the new experiment's results *and* external execution artifacts, including
partial outputs.  This module never changes business services or GPU settings.

GPU ownership is observed from both the container's cgroup and NVML's current
compute-PID list.  PID start times prevent a later, unrelated reuse from being
mistaken for the experiment.  Unknown process identity or an unverified Docker
release is fatal and must not trigger an automatic retry.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

from . import guard
from .c4_guarded_docker_v1 import BoundContainer as _SharedBoundContainer, DeferredSignals, settle_both
from .common import BusinessBusy, atomic_json, now
from .local_single_pipeline import BudgetMonitor, budget

OUTPUT = Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_gamma_async_system_v1')
RUN_LIMIT = 3 << 30
DOCKER_INSPECT_TIMEOUT_S = 1.0
DOCKER_SIGNAL_TIMEOUT_S = 2.0
NVML_TIMEOUT_S = 1.0
CLEANUP_TIMEOUT_S = 15.0
INFLIGHT_MARKER = 'gpu_inflight_or_unknown.json'


def _inflight_path(execution):
    path = Path(execution)/INFLIGHT_MARKER
    if path.is_symlink():
        raise RuntimeError('Unsafe GPU in-flight marker; prohibit startup')
    return path


def _assert_no_inflight(execution):
    path = _inflight_path(execution)
    if path.exists():
        raise RuntimeError('Unresolved prior GPU container/start state; prohibit startup: '+str(path))


def _intent(execution, *, name, tag, container_id, phase, create_child=None, start_child=None):
    """Durable barrier survives controller death and records bound attempt."""
    def child_identity(child):
        value = getattr(child, 'pid', None)
        if type(value) is not int or value <= 0:
            return None
        return {'pid':value, 'identity':process_identity(value)}
    path = _inflight_path(execution)
    atomic_json(path, {'name':name, 'attempt_tag':tag, 'container_id':container_id,
                       'phase':phase, 'controller_pid':os.getpid(),
                       'create_client':child_identity(create_child),
                       'start_client':child_identity(start_child), 'updated_at':now(),
                       'policy':'unknown state prohibits all later GPU startup'})
    # atomic_json fsyncs file content; persist the directory entry as well so
    # a host crash cannot silently drop a successfully written startup barrier.
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return path


def bounded_settle(create_child, start_child, name, *, inspect, stop,
                   timeout=CLEANUP_TIMEOUT_S):
    """Bound client-drain polling without claiming a pending start was cancelled.

    Docker inspect/signal calls have their own deadlines.  A timeout raises and
    leaves the durable in-flight marker in place, including the bound identity.
    """
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError('Cleanup timeout must be positive')
    deadline = time.monotonic()+timeout
    def bounded_sleep(seconds):
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Docker client drain timed out; start state unknown')
        time.sleep(min(seconds, remaining))
    return settle_both(create_child, start_child, name, inspect=inspect, stop=stop,
                       sleep=bounded_sleep)


class BoundContainer(_SharedBoundContainer):
    """Exact attempt ownership with bounded Docker control operations.

    A Docker client timeout does not prove the daemon cancelled its operation:
    the caller must mark release unknown and prohibit retry.  We never fall
    back to a name or PID that was not verified for this attempt.
    """

    def inspect(self, name):
        if name != self.name:
            raise ValueError('Container name differs from bound attempt')
        query = self.container_id or self.name
        try:
            result = subprocess.run(['docker', 'inspect', '--format',
                '{{json .Id}}|{{json .Name}}|{{json .State}}|{{json .Config.Labels}}|{{json .HostConfig}}',
                query], capture_output=True, text=True, timeout=DOCKER_INSPECT_TIMEOUT_S)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('Docker inspect timed out; container state unknown') from exc
        if result.returncode:
            if 'no such object' in result.stderr.lower() or 'no such container' in result.stderr.lower():
                return None
            raise RuntimeError('Docker inspect failed; container state unknown')
        try:
            cid, actual, state, labels, host = map(json.loads, result.stdout.strip().split('|'))
        except (ValueError, TypeError) as exc:
            raise RuntimeError('Docker inspect returned malformed identity') from exc
        if (actual != '/'+self.name or not isinstance(labels, dict)
                or labels.get('moe-am-experiment') != 'true'
                or labels.get('moe-am-c4-aux-attempt') != self.tag
                or not isinstance(cid, str) or re.fullmatch('[0-9a-f]{64}', cid) is None
                or self.container_id is not None and cid != self.container_id):
            raise RuntimeError('Container name, ID or attempt label differs; refuse action')
        self.container_id = cid
        return state, labels, host

    def _signal(self, signal_name):
        if self.container_id is None:
            raise RuntimeError('Cannot signal an unbound container')
        try:
            result = subprocess.run(['docker', 'kill', '--signal', signal_name, self.container_id],
                                    capture_output=True, text=True, timeout=DOCKER_SIGNAL_TIMEOUT_S)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('Docker signal timed out; release state unknown') from exc
        if result.returncode:
            # Exit may race the signal. Only a successful, bounded inspection
            # showing this same container stopped permits this case.
            current = self.inspect(self.name)
            if current is None or current[0].get('Running') is not False:
                raise RuntimeError('Docker signal failed; release state unknown')

    def stop(self, name):
        info = self.inspect(name)
        if info is None:
            raise RuntimeError('Bound container absent; release state unknown')
        if info[0].get('Running'):
            self._signal('TERM')
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                info = self.inspect(name)
                if info is None:
                    raise RuntimeError('Bound container disappeared during release')
                if info[0].get('Running') is False:
                    break
                time.sleep(.1)
            if info[0].get('Running'):
                self._signal('KILL')
        final = self.inspect(name)
        if final is None or final[0].get('Running') is not False:
            raise RuntimeError('Bound container not released; release state unknown')


def _tree_bytes(root):
    """Count regular files only, rejecting symlinks in experimental outputs."""
    root = Path(root)
    if root.is_symlink():
        raise ValueError('Experiment directory must not be a symlink')
    if not root.exists():
        return 0
    if not root.is_dir():
        raise ValueError('Experiment output must be a directory')
    total = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs:
            if (Path(directory)/name).is_symlink():
                raise ValueError('Symlinked experiment subdirectory')
        for name in files:
            path = Path(directory)/name
            try:
                if path.is_symlink() or not path.is_file():
                    raise ValueError('Non-regular experiment output')
                total += path.stat().st_size
            except FileNotFoundError:
                # Atomic rename or removal of a temporary file during sampling.
                continue
    return total


def run_budget(*, output=OUTPUT, execution=EXECUTION, additional=0, check_shared=True):
    """Apply both old global budget and the new run's independent 3 GiB cap."""
    if type(additional) is not int or additional < 0 or type(check_shared) is not bool:
        raise ValueError('Invalid budget allowance')
    output, execution = Path(output), Path(execution)
    if output.resolve().parent != Path('/opt/moe/data/results').resolve():
        raise ValueError('Expected a dedicated child of the results root')
    if execution.resolve().parent != Path('/opt/moe/data/execution').resolve():
        raise ValueError('Expected a dedicated child of the execution root')
    if output.name != OUTPUT.name or execution.name != EXECUTION.name:
        raise ValueError('Unexpected experiment identity')
    output_bytes, execution_bytes = _tree_bytes(output), _tree_bytes(execution)
    if output_bytes + execution_bytes + additional > RUN_LIMIT:
        raise RuntimeError('This experiment reached its 3 GiB budget')
    shared = budget(additional, execution=execution) if check_shared else {}
    return {**shared, 'run_output_bytes': output_bytes, 'run_execution_bytes': execution_bytes,
            'run_total_bytes': output_bytes+execution_bytes, 'run_limit_bytes': RUN_LIMIT}


class GammaBudgetMonitor(BudgetMonitor):
    """Existing GPU/visibility monitor plus a fail-closed per-run budget."""
    def __init__(self, *, output=OUTPUT, execution=EXECUTION, **kwargs):
        self.output = Path(output)
        self.gamma_execution = Path(execution)
        expected_directory = self.gamma_execution/'guard'
        if ('directory' in kwargs and Path(kwargs['directory']).resolve() != expected_directory.resolve()):
            raise ValueError('Guard artifacts must remain inside this run budget')
        kwargs['directory'] = expected_directory
        super().__init__(execution=self.gamma_execution, **kwargs)

    def _combine_visibility(self, state, **kwargs):
        result = super()._combine_visibility(state, **kwargs)
        try:
            # BudgetMonitor already checked the shared 24 GiB / 20 GiB budget
            # in this cycle. Avoid scanning the entire result tree twice.
            result['gamma_run_budget'] = run_budget(output=self.output, execution=self.gamma_execution,
                                                    check_shared=False)
        except (OSError, ValueError, RuntimeError) as exc:
            self.budget_error = str(exc)
            result['idle'] = False
            result['gpu_service_blockers'] = list(result.get('gpu_service_blockers', [])) + [
                'Gamma experiment storage budget: ' + str(exc)]
        return result

    def wait(self, gpu=False):
        run_budget(output=self.output, execution=self.gamma_execution)
        result = super().wait(gpu=gpu)
        run_budget(output=self.output, execution=self.gamma_execution)
        return result


def validate_device_requests(host):
    """Do not approve bootstrap unless the GPU runtime was requested."""
    requests = host.get('DeviceRequests') if isinstance(host, dict) else None
    if not isinstance(requests, list) or not requests:
        raise RuntimeError('Docker GPU device request is missing')
    if not any(isinstance(item, dict) and isinstance(item.get('Capabilities'), list)
               and any(isinstance(group, list) and 'gpu' in group for group in item['Capabilities'])
               for item in requests):
        raise RuntimeError('Docker GPU capability is missing')


def _pid_start_time(text):
    """Parse /proc/PID/stat field 22 even when comm contains spaces or ')'."""
    end = text.rfind(')')
    if end < 0:
        raise ValueError('Malformed process stat')
    fields = text[end+1:].split()
    if len(fields) <= 19 or not fields[19].isdigit():
        raise ValueError('Missing process start time')
    return int(fields[19])


def process_identity(pid):
    """Return stable start-time and cgroup, or None if a process disappeared."""
    if type(pid) is not int or pid <= 0:
        raise ValueError('Invalid process ID')
    root = Path('/proc')/str(pid)
    try:
        first = _pid_start_time((root/'stat').read_text())
        group = (root/'cgroup').read_text()
        second = _pid_start_time((root/'stat').read_text())
    except FileNotFoundError:
        return None
    if first != second:
        raise RuntimeError('GPU process identity changed during observation')
    return {'start_time': first, 'cgroup': group}


def gpu_processes():
    """A malformed NVML response is unknown, not an empty GPU process set."""
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, timeout=NVML_TIMEOUT_S, check=True)
    lines = [x.strip() for x in result.stdout.splitlines() if x.strip()]
    if any(not x.isascii() or not x.isdigit() or int(x) <= 0 for x in lines):
        raise RuntimeError('NVML returned an unknown GPU process list')
    return {int(x) for x in lines}


def container_processes(state):
    """Enumerate all process IDs in the owned cgroup and its descendants."""
    pid = state.get('Pid') if isinstance(state, dict) else None
    if type(pid) is not int or pid <= 0:
        raise RuntimeError('Running container lacks a host PID')
    text = (Path('/proc')/str(pid)/'cgroup').read_text()
    paths = [line[3:] for line in text.splitlines() if line.startswith('0::')]
    if len(paths) != 1:
        raise RuntimeError('Cannot identify the container cgroup')
    relative = Path(paths[0].lstrip('/'))
    if '..' in relative.parts:
        raise RuntimeError('Unsafe cgroup path')
    base = Path('/sys/fs/cgroup')/relative
    if not base.is_dir():
        raise RuntimeError('Owned cgroup disappeared while container was running')
    result = set()
    for directory, _, files in os.walk(base, followlinks=False):
        if 'cgroup.procs' not in files:
            raise RuntimeError('Cannot enumerate owned cgroup processes')
        try:
            rows = (Path(directory)/'cgroup.procs').read_text().split()
        except FileNotFoundError:
            # A transient child cgroup can disappear; fail closed rather than
            # silently missing a GPU owner.
            raise RuntimeError('Owned child cgroup disappeared during enumeration')
        if any(not x.isascii() or not x.isdigit() for x in rows):
            raise RuntimeError('Malformed owned process list')
        result.update(map(int, rows))
    if pid not in result:
        raise RuntimeError('Container root PID is not in its cgroup')
    return result


def track_owned(state, container_id, known, observed_gpu):
    """Update own PID/start-time map and record actual GPU-owning processes."""
    if not re.fullmatch(r'[0-9a-f]{64}', container_id or ''):
        raise ValueError('Container identity not bound')
    owned = container_processes(state)
    for pid in owned:
        identity = process_identity(pid)
        if identity is None:
            # The process exited after cgroup enumeration. It no longer needs
            # tracking; current NVML entries are checked separately below.
            continue
        if container_id not in identity['cgroup']:
            raise RuntimeError('Enumerated process is not in bound container')
        known.setdefault(pid, set()).add(identity['start_time'])
    for pid in gpu_processes():
        identity = process_identity(pid)
        if identity is None:
            # A disappearing PID is safe only if NVML no longer lists it.
            if pid in gpu_processes():
                raise RuntimeError('Listed GPU process has unknown identity')
            continue
        if container_id in identity['cgroup']:
            known.setdefault(pid, set()).add(identity['start_time'])
            observed_gpu.add((pid, identity['start_time']))


def remaining_owned_gpu(container_id, known):
    """Check both observed identities and current bound-container cgroups."""
    remaining = []
    for pid in gpu_processes():
        identity = process_identity(pid)
        if identity is None:
            if pid in gpu_processes():
                raise RuntimeError('Listed GPU process has unknown identity')
            continue
        if (container_id in identity['cgroup']
                or identity['start_time'] in known.get(pid, set())):
            remaining.append((pid, identity['start_time']))
    return sorted(remaining)


def wait_owned_gpu_release(container_id, known, *, timeout=10., poll=.25):
    deadline = time.monotonic()+timeout
    while True:
        remaining = remaining_owned_gpu(container_id, known)
        if not remaining:
            return {'verified': True, 'remaining_owned_gpu': [], 'checked_at': now()}
        if time.monotonic() >= deadline:
            raise RuntimeError('Owned GPU contexts remain after container exit; no retry')
        time.sleep(poll)


def build_gpu_command(monitor, argv, *, name, attempt_tag, token, approval):
    """Build argv without shell expansion; mounts are read-only where required."""
    if (not isinstance(argv, (tuple, list)) or not argv
            or any(not isinstance(item, str) or not item or '\x00' in item for item in argv)):
        raise ValueError('Worker command must be a nonempty string argv')
    project_model = str(Path('/opt/moe/project/models').resolve())
    command = ['docker','create','--name',name,'--label','moe-am-experiment=true',
        '--label','moe-am-c4-aux-attempt='+attempt_tag,
        '--network','none','--cpus','4','--cpu-shares','128','--memory','64g','--memory-swap','64g',
        '--pids-limit','256','--blkio-weight','100',
        '--mount','type=bind,src=/opt/moe/project,dst=/opt/moe/project,readonly',
        '--mount','type=bind,src=/opt/moe/data,dst=/opt/moe/data',
        '--mount','type=bind,src=/opt/moe/project/data,dst=/opt/moe/project/data',
        '--mount',f'type=bind,src={project_model},dst={project_model},readonly',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONUNBUFFERED=1',
        '-e','OMP_NUM_THREADS=4','-e','MKL_NUM_THREADS=4','-e','OPENBLAS_NUM_THREADS=4',
        '-e','PYTHONPATH=/opt/moe/project:/opt/moe/data/runtime_deps','--gpus','all']
    for device in guard.DEVICES:
        command += ['--device-read-bps',device+':'+str(128<<20),
                    '--device-write-bps',device+':'+str(32<<20)]
    for source, target, readonly in monitor.extra_mounts:
        if not readonly:
            raise ValueError('Additional GPU experiment mounts must be read-only')
        command += ['--mount',f'type=bind,src={source},dst={target},readonly']
    command += [guard.BASE_IMAGE,'python','-m','moe_am.bootstrap','--approval',str(approval),
                '--token',token,'--lease',str(monitor.path),'--',*argv]
    return command


def run_gpu_container(monitor, argv, *, label):
    """Run one guarded GPU worker; no automatic retries or foreign controls."""
    if not isinstance(monitor, GammaBudgetMonitor):
        raise TypeError('GammaBudgetMonitor is required')
    if not isinstance(label, str) or re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,80}', label) is None:
        raise ValueError('Invalid attempt label')
    _assert_no_inflight(monitor.gamma_execution)
    monitor.wait(gpu=True)
    run_budget(output=monitor.output, execution=monitor.gamma_execution)
    token = time.strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    name, tag = 'moe-am-'+token, uuid.uuid4().hex
    owner = BoundContainer(name,tag)
    attempt = monitor.directory/'attempts'/(label+'_'+token)
    attempt.mkdir(parents=True, exist_ok=False)
    approval = attempt/'kernel_approved.json'
    cmd = build_gpu_command(monitor,argv,name=name,attempt_tag=tag,token=token,approval=approval)
    atomic_json(attempt/'launch.json', {'argv':cmd,'gpu':True,'time':now(),
                'lifecycle':'create-then-start','name':name,'attempt_tag':tag})
    create_child = start_child = None
    known, observed_gpu = {}, set()
    released = {'released':False,'reason':'not_started'}
    release_gpu = {'verified':False,'reason':'not_checked'}
    revoked = False
    failure = None
    with (guard.DATA/'execution'/'gpu_experiment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        monitor.wait(gpu=True)
        run_budget(output=monitor.output, execution=monitor.gamma_execution)
        _assert_no_inflight(monitor.gamma_execution)
        # Written before any Docker create/start.  A controller SIGKILL or host
        # crash therefore leaves a durable, identity-bearing startup barrier.
        intent_path = _intent(monitor.gamma_execution, name=name, tag=tag,
                              container_id=None, phase='create_pending')
        with (attempt/'worker.log').open('w') as log, DeferredSignals() as sig:
            try:
                create_child = sig.spawn(cmd, stdout=log, stderr=subprocess.STDOUT)
                _intent(monitor.gamma_execution, name=name, tag=tag, container_id=None,
                        phase='create_client_running', create_child=create_child)
                sig.accepted()
                while create_child.poll() is None:
                    if not guard.running_allowed(monitor.state): revoked = True
                    time.sleep(.25)
                if create_child.returncode != 0:
                    raise RuntimeError('Docker create failed; inspect retained attempt')
                if revoked:
                    raise BusinessBusy('Business became active during container creation')
                if owner.inspect(name) is None:
                    raise RuntimeError('Bound created container is missing')
                _intent(monitor.gamma_execution, name=name, tag=tag,
                        container_id=owner.container_id, phase='created', create_child=create_child)
                monitor.wait(gpu=True)
                _intent(monitor.gamma_execution, name=name, tag=tag,
                        container_id=owner.container_id, phase='start_pending', create_child=create_child)
                start_child = sig.spawn(['docker','start','--attach',owner.container_id],
                                        stdout=log,stderr=subprocess.STDOUT)
                _intent(monitor.gamma_execution, name=name, tag=tag,
                        container_id=owner.container_id, phase='start_client_running',
                        create_child=create_child, start_child=start_child)
                sig.accepted()
                checked = False
                last_ownership_sample = 0.
                while start_child.poll() is None:
                    # Do not delay a known business revocation behind Docker
                    # inspection or an NVML ownership sample.
                    if not guard.running_allowed(monitor.state):
                        revoked = True
                        break
                    info = owner.inspect(name)
                    if info is None:
                        raise RuntimeError('Bound container identity disappeared')
                    if not checked:
                        guard.verify_limits(info[2],True)
                        validate_device_requests(info[2])
                        atomic_json(attempt/'applied_limits.json',info[2])
                        if info[0].get('Running'):
                            atomic_json(attempt/'kernel_limits.json',guard.kernel_limits(info[0],True))
                            atomic_json(approval,{'token':token,'approved_at':now()})
                            checked = True
                    if info[0].get('Running') and time.monotonic()-last_ownership_sample >= 1.:
                        if not guard.running_allowed(monitor.state):
                            revoked = True
                            break
                        track_owned(info[0],owner.container_id,known,observed_gpu)
                        last_ownership_sample = time.monotonic()
                    if not guard.running_allowed(monitor.state):
                        revoked = True
                        break
                    time.sleep(.25)
            except BaseException as exc:
                failure = exc
            finally:
                sig.deferred = True
                try:
                    released = bounded_settle(create_child,start_child,name,inspect=owner.inspect,stop=owner.stop)
                    released.update({'name':name,'attempt_tag':tag,'container_id':owner.container_id})
                    if not released.get('released'):
                        raise RuntimeError('Owned Docker release unknown; prohibit retry')
                    # A successfully created but never started container has no
                    # GPU context, yet verify anyway to catch unknown ownership.
                    release_gpu = wait_owned_gpu_release(owner.container_id,known)
                except BaseException as exc:
                    # An earlier BusinessBusy must never mask an unknown
                    # release: external controllers may retry BusinessBusy.
                    # Unknown cleanup therefore has priority over all earlier
                    # failures and cannot be interpreted as safe to resume.
                    earlier = None if failure is None else type(failure).__name__
                    failure = RuntimeError('Owned Docker/GPU release unknown; prohibit retry')
                    failure.__cause__ = exc
                    released['earlier_failure'] = earlier
                    released['gpu_release_error'] = repr(exc)
                released['observed_owned_gpu_processes'] = [
                    {'pid':pid,'start_time':start} for pid,start in sorted(observed_gpu)]
                released['known_container_processes'] = [
                    {'pid':pid,'start_time':start} for pid in sorted(known) for start in sorted(known[pid])]
                released['gpu_release'] = release_gpu
                atomic_json(attempt/'release.json',released)
                if released.get('released') and release_gpu.get('verified'):
                    # Only clear after clients, exact container, GPU contexts
                    # and the durable release receipt all verify as finished.
                    if intent_path.is_symlink() or not intent_path.is_file():
                        failure = RuntimeError('GPU in-flight marker missing; prohibit retry')
                    else:
                        intent_path.unlink()
            try:
                sig.accepted()
            except BaseException as exc:
                if failure is None: failure = exc
        info = owner.inspect(name) if owner.container_id else None
        if info:
            atomic_json(attempt/'terminal.json',info[0])
            if info[0].get('OOMKilled') and failure is None:
                failure = RuntimeError('Experiment OOM; no automatic retry')
        exit_code = start_child.returncode if start_child is not None else None
        if exit_code == 75:
            revoked = True
        passed = (failure is None and not revoked and exit_code == 0 and released.get('released')
                  and release_gpu.get('verified'))
        atomic_json(attempt/'complete.json', {'exit_code':exit_code,'business_revoked':revoked,
                    'GPU':True,'container':name,'container_id':owner.container_id,'passed':bool(passed),
                    'failure':None if failure is None else type(failure).__name__,'time':now()})
        if failure is not None:
            raise failure
        if revoked:
            raise BusinessBusy('Business recovered; owned experiment was stopped; inspect before retry')
        if not passed:
            raise RuntimeError('Experiment failed; inspect '+str(attempt/'worker.log'))
    return attempt
