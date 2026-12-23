"""Authenticate a completed worker's bounded container-finalization phase.

Root-PID mismatch alone is always fatal. A sealed current-stage worker, a
previously tracked dead root, exact bound Docker identity and fresh permission
permit a bounded Docker-finalization window. It uses the cleanup timeout value;
the original cleanup remains a separate bounded phase afterwards. No success
is inferred from the worker receipt: the original guard
still requires exit zero, exact Docker cleanup and NVML release afterwards.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import re
import time

from .common import atomic_json, digest, now


def dead_root(guard, pid, starts):
    if len(starts) != 1:
        raise RuntimeError('Finalization needs exactly one previously tracked root identity')
    current = guard.process_identity(pid)
    if current is None:
        return {'state': 'absent', 'pid': pid, 'expected_start_time': next(iter(starts))}
    if current['start_time'] not in starts:
        raise RuntimeError('Container root PID has been reused')
    try:
        stat = (Path('/proc')/str(pid)/'stat').read_text()
    except FileNotFoundError:
        return {'state': 'absent', 'pid': pid, 'expected_start_time': current['start_time']}
    fields = stat[stat.rfind(')') + 1:].split()
    if len(fields) <= 19 or not fields[19].isdigit() or int(fields[19]) != current['start_time']:
        raise RuntimeError('Container root identity changed during finalization check')
    final = guard.process_identity(pid)
    if final is None:
        return {'state': 'absent', 'pid': pid, 'expected_start_time': current['start_time']}
    if final != current or fields[0] not in ('Z', 'X'):
        raise RuntimeError('Container root is live or has unknown state')
    return {'state': fields[0], 'pid': pid, 'expected_start_time': current['start_time']}


def checked_seal(callback):
    proof = callback()
    if proof is None:
        raise RuntimeError('Worker has no verified completion receipt')
    if (not isinstance(proof, dict) or proof.get('passed') is not True
            or proof.get('resources_closed') is not True
            or any(not isinstance(proof.get(key), str) or not proof[key]
                   for key in ('identity', 'stage'))
            or any(not isinstance(proof.get(key), str)
                   or re.fullmatch('[0-9a-f]{64}', proof[key]) is None
                   for key in ('receipt_sha256', 'lifecycle_sha256'))):
        raise RuntimeError('Worker completion/lifecycle evidence is incomplete')
    return proof


class ExitFinalization:
    def __init__(self, guard, evidence, allowed, worker_complete, *,
                 monotonic=time.monotonic, sleep=time.sleep, root_state=dead_root):
        if not callable(allowed) or not callable(worker_complete):
            raise ValueError('Fresh business permission and worker seal validators are required')
        if worker_complete() is not None:
            raise RuntimeError('Guard cannot adopt a preexisting completed stage')
        self.guard, self.evidence = guard, Path(evidence)
        self.allowed, self.worker_complete = allowed, worker_complete
        self.clock, self.sleep, self.root_state = monotonic, sleep, root_state
        self.original_track = guard.track_owned
        self.owners, self.rows = {}, []
        original_bound = guard.BoundContainer
        registry = self
        class Bound(original_bound):
            def inspect(self, name):
                result = super().inspect(name)
                if result is not None:
                    other = registry.owners.get(self.container_id)
                    if other is not None and other is not self:
                        raise RuntimeError('Container identity belongs to another owner')
                    registry.owners[self.container_id] = self
                    if result[0].get('Running') is True:
                        self._last_running_state = result[0]
                return result
        self.bound_class = Bound

    def save(self):
        atomic_json(self.evidence, {
            'scope': 'completed-worker finalization only; original cleanup and GPU release mandatory',
            'maximum_finalization_seconds': self.guard.CLEANUP_TIMEOUT_S,
            'original_cleanup_timeout_seconds': self.guard.CLEANUP_TIMEOUT_S,
            'timeout_scope': 'two separate bounded phases; business checks continue during finalization',
            'docker_inspect_timeout_seconds': self.guard.DOCKER_INSPECT_TIMEOUT_S,
            'shrinks_docker_query_timeout': False, 'observations': self.rows})

    def _permission(self):
        if self.allowed() is not True:
            raise self.guard.BusinessBusy('Business permission stale, unknown or revoked during finalization')

    def track(self, state, container_id, known, observed_gpu):
        try:
            return self.original_track(state, container_id, known, observed_gpu)
        except RuntimeError as original:
            if str(original) != 'Container root PID is not in its cgroup':
                raise
            start = self.clock()
            record = {'at': now(), 'container_id': container_id,
                'original_error': str(original), 'polls': [], 'accepted_terminal': False}
            self.rows.append(record)
            try:
                self._permission()
                owner = self.owners.get(container_id)
                pid = state.get('Pid')
                if (owner is None or not isinstance(owner, self.bound_class)
                        or owner.container_id != container_id
                        or state is not getattr(owner, '_last_running_state', None)
                        or type(pid) is not int or pid <= 0):
                    raise RuntimeError('Finalization lacks the exact inspected container/root owner') from original
                starts = known.get(pid, set())
                record['root'] = self.root_state(self.guard, pid, starts)
                proof = checked_seal(self.worker_complete)
                seal_digest = digest(proof)
                record.update(name=owner.name, attempt_tag=owner.tag, worker_seal=proof)
                deadline = start + self.guard.CLEANUP_TIMEOUT_S
                while True:
                    self._permission()
                    if digest(checked_seal(self.worker_complete)) != seal_digest:
                        raise RuntimeError('Completed worker evidence changed during finalization')
                    remaining = deadline - self.clock()
                    # A whole normal Docker RPC must fit. Do not turn the last
                    # few milliseconds into an artificial inspect timeout.
                    if remaining < self.guard.DOCKER_INSPECT_TIMEOUT_S + .02:
                        record['query_not_started_remaining_seconds'] = remaining
                        raise RuntimeError('Completed container did not terminate within its cleanup budget') from original
                    poll = {'elapsed_seconds': self.clock() - start}
                    record['polls'].append(poll)
                    result = owner.inspect(owner.name)
                    self._permission()
                    if self.clock() > deadline:
                        raise RuntimeError('Container finalization exceeded cleanup budget') from original
                    if result is None or owner.container_id != container_id:
                        raise RuntimeError('Exact Docker identity disappeared during finalization') from original
                    terminal = result[0]
                    poll['state'] = terminal
                    if terminal.get('Running') is False:
                        if (terminal.get('Status') not in ('exited', 'dead')
                                or terminal.get('Pid') != 0 or type(terminal.get('ExitCode')) is not int):
                            raise RuntimeError('Incomplete Docker terminal evidence') from original
                        if digest(checked_seal(self.worker_complete)) != seal_digest:
                            raise RuntimeError('Worker evidence changed at Docker termination') from original
                        self._permission()
                        if self.clock() > deadline:
                            raise RuntimeError('Final completion validation exceeded cleanup budget') from original
                        record['accepted_terminal'] = True
                        record['action'] = 'Return to original guard; cleanup, exit code and NVML still decide acceptance'
                        return None
                    if terminal.get('Running') is not True or terminal.get('Pid') != pid:
                        raise RuntimeError('Container running identity changed during finalization') from original
                    self.root_state(self.guard, pid, starts)
                    self.sleep(.05)
            except BaseException as error:
                record['failure'] = repr(error)
                raise
            finally:
                record['duration_seconds'] = self.clock() - start
                self.save()


@contextmanager
def installed(guard, evidence, allowed, *, worker_complete):
    before = guard.BoundContainer, guard.track_owned
    wrapper = ExitFinalization(guard, evidence, allowed, worker_complete)
    guard.BoundContainer, guard.track_owned = wrapper.bound_class, wrapper.track
    try:
        yield wrapper
    finally:
        guard.BoundContainer, guard.track_owned = before
        wrapper.save()
