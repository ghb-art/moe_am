"""Handle disappearing processes and wait for actual owned-container release."""
from contextlib import contextmanager
import time
import traceback

from .common import atomic_json, now


@contextmanager
def installed(guard, evidence, allowed, *, clock=time.monotonic, sleep=time.sleep):
    original_bound, original_track = guard.BoundContainer, guard.track_owned
    original_identity, original_processes = guard.process_identity, guard.container_processes
    owners, observations = {}, []
    vanished = {'count': 0, 'last_pid': None}

    def identity(pid):
        try:
            return original_identity(pid)
        except (FileNotFoundError, ProcessLookupError):
            vanished.update(count=vanished['count'] + 1, last_pid=pid)
            return None

    def processes(state):
        try:
            return original_processes(state)
        except (FileNotFoundError, ProcessLookupError) as error:
            # This function only reads the owned root/cgroup, not NVML. Let
            # the exact-owner exit observer decide; never return an empty set.
            raise RuntimeError('Container root PID is not in its cgroup') from error

    class Bound(original_bound):
        def inspect(self, name):
            try:
                result = super().inspect(name)
            except Exception:
                observations.append({'at': now(), 'inspect_error': traceback.format_exc(limit=8)})
                raise
            if result is not None:
                owners[self.container_id] = self
                if result[0].get('Running') is True:
                    self.last_running = result[0]
            return result

        def _signal(self, signal_name):
            try:
                return super()._signal(signal_name)
            except RuntimeError as error:
                if str(error) != 'Docker signal timed out; release state unknown':
                    raise
                # A signal cannot start a future container. Let the inherited
                # stop() poll, escalate to KILL, and require actual termination.
                result = self.inspect(self.name)
                if result is None or type(result[0].get('Running')) is not bool:
                    raise
                observations.append({'at': now(), 'signal_timeout': signal_name,
                    'container_id': self.container_id, 'rechecked_state': result[0]})

        def stop(self, name):
            # Creation/start settlement can call stop twice. Both use the
            # same deadline and still inspect after the start client ends.
            if not hasattr(self, 'stop_deadline'):
                self.stop_deadline = clock() + guard.CLEANUP_TIMEOUT_S
            term_at, killed = None, False
            while True:
                if self.stop_deadline - clock() < guard.DOCKER_INSPECT_TIMEOUT_S + .02:
                    raise RuntimeError('Bound container not released within cleanup deadline')
                info = self.inspect(name)
                if info is None or type(info[0].get('Running')) is not bool:
                    raise RuntimeError('Bound container release state unknown')
                if info[0]['Running'] is False:
                    return
                signal = 'TERM' if term_at is None else ('KILL' if not killed and clock() - term_at >= 2 else None)
                if signal is not None:
                    if self.stop_deadline - clock() < guard.DOCKER_SIGNAL_TIMEOUT_S + guard.DOCKER_INSPECT_TIMEOUT_S + .02:
                        raise RuntimeError('Insufficient cleanup time for owned-container signal')
                    if signal == 'TERM': term_at = clock()
                    else: killed = True
                    self._signal(signal)
                sleep(.05)

    def permission():
        if allowed() is not True:
            raise guard.BusinessBusy('Business needs GPU or observation is stale')

    def track(state, container_id, known, observed_gpu):
        try:
            return original_track(state, container_id, known, observed_gpu)
        except RuntimeError as error:
            if str(error) != 'Container root PID is not in its cgroup':
                observations.append({'at': now(), 'monitor_error': traceback.format_exc(limit=8)})
                raise
        except BaseException:
            observations.append({'at': now(), 'monitor_error': traceback.format_exc(limit=8)})
            raise
        owner, pid = owners.get(container_id), state.get('Pid')
        if (owner is None or owner.container_id != container_id
                or state is not getattr(owner, 'last_running', None)
                or type(pid) is not int or len(known.get(pid, ())) != 1):
            raise RuntimeError('Exit observation lacks the original container/PID')
        start = clock()
        row = {'at': now(), 'container_id': container_id, 'pid': pid,
               'reason': 'root left cgroup; wait for actual Docker exit', 'terminal': None}
        observations.append(row)
        try:
            while True:
                permission()
                if guard.CLEANUP_TIMEOUT_S - (clock() - start) < guard.DOCKER_INSPECT_TIMEOUT_S + .02:
                    raise RuntimeError('Container exit observation timed out')
                result = owner.inspect(owner.name)
                permission()
                if clock() - start > guard.CLEANUP_TIMEOUT_S or result is None:
                    raise RuntimeError('Container exit is unknown or timed out')
                current = result[0]
                if current.get('Running') is False:
                    if (current.get('Status') not in ('exited', 'dead') or current.get('Pid') != 0
                            or type(current.get('ExitCode')) is not int):
                        raise RuntimeError('Incomplete Docker exit state')
                    row['terminal'] = current
                    return  # Original guard still checks exit code, cleanup and NVML.
                if current.get('Running') is not True or current.get('Pid') != pid:
                    raise RuntimeError('Container PID changed during exit observation')
                identity = guard.process_identity(pid)
                if identity is not None and identity['start_time'] not in known[pid]:
                    raise RuntimeError('Container PID was reused')
                sleep(.05)
        except BaseException as error:
            row['error'] = repr(error)
            raise
        finally:
            row['seconds'] = clock() - start

    guard.BoundContainer, guard.track_owned = Bound, track
    guard.process_identity, guard.container_processes = identity, processes
    try:
        yield
    finally:
        guard.BoundContainer, guard.track_owned = original_bound, original_track
        guard.process_identity, guard.container_processes = original_identity, original_processes
        atomic_json(evidence, {'exit_observations': observations,
            'vanished_processes': vanished,
            'note': 'No success inferred here; original exit/cleanup/NVML checks remain active'})
