"""Bounded, evidence-preserving terminal reinspection for a new GPU experiment.

Only the precise root-PID enumeration error is eligible.  Docker must confirm
the same bound container terminal within one second while business permission
stays fresh.  Original Docker cleanup and NVML release remain mandatory.
"""
from __future__ import annotations
import contextlib
from pathlib import Path
import time
from .common import atomic_json, now


class ExitRecheck:
    def __init__(self, guard, evidence, allowed, *, monotonic=time.monotonic, sleep=time.sleep):
        if not callable(allowed):
            raise ValueError('Fresh business permission callback required')
        self.guard, self.evidence, self.allowed = guard, Path(evidence), allowed
        self.clock, self.sleep = monotonic, sleep
        self.owners, self.rows = {}, []
        self.original_track = guard.track_owned
        base = guard.BoundContainer
        registry = self
        class Bound(base):
            def inspect(self, name):
                result = super().inspect(name)
                if result is not None:
                    cid = self.container_id
                    other = registry.owners.get(cid)
                    if other is not None and other is not self:
                        raise RuntimeError('A container ID belongs to a different bound owner')
                    registry.owners[cid] = self
                    if result[0].get('Running') is True:
                        self._last_running_state = result[0]
                return result
        self.bound_class = Bound

    def save(self):
        atomic_json(self.evidence, {'scope': 'new full-GPU experiment only; prior guards unchanged',
                    'maximum_reinspection_seconds': 1.0, 'observations': self.rows})

    def track(self, state, container_id, known, observed_gpu):
        try:
            return self.original_track(state, container_id, known, observed_gpu)
        except RuntimeError as original:
            if str(original) != 'Container root PID is not in its cgroup':
                raise
            start = self.clock()
            record = {'at': now(), 'container_id': container_id, 'original_error': str(original),
                      'previous_pid': state.get('Pid'), 'polls': [], 'accepted_terminal': False}
            self.rows.append(record)
            try:
                owner = self.owners.get(container_id)
                if (owner is None or not isinstance(owner, self.bound_class) or owner.container_id != container_id
                        or state is not getattr(owner, '_last_running_state', None)
                        or type(state.get('Pid')) is not int or state['Pid'] <= 0):
                    raise RuntimeError('Exit reinspection lacks the exact inspected container/PID owner') from original
                record.update(name=owner.name, attempt_tag=owner.tag)
                deadline = start + 1.0
                while self.clock() < deadline:
                    permitted = self.allowed() is True
                    poll = {'elapsed_seconds': self.clock()-start, 'business_allowed_before': permitted}
                    record['polls'].append(poll)
                    if not permitted:
                        raise RuntimeError('Business permission unknown, stale or revoked during exit reinspection') from original
                    remaining = deadline-self.clock()
                    if remaining <= 0:
                        break
                    old_timeout = self.guard.DOCKER_INSPECT_TIMEOUT_S
                    try:
                        # Only this main-thread bounded Docker operation uses
                        # the narrowed timeout; restore it even on failure.
                        self.guard.DOCKER_INSPECT_TIMEOUT_S = min(old_timeout, remaining)
                        result = owner.inspect(owner.name)
                    finally:
                        self.guard.DOCKER_INSPECT_TIMEOUT_S = old_timeout
                    poll['business_allowed_after'] = self.allowed() is True
                    poll['state'] = None if result is None else result[0]
                    self.save()
                    if self.clock() > deadline:
                        raise RuntimeError('Exit reinspection exceeded its one-second deadline') from original
                    if not poll['business_allowed_after']:
                        raise RuntimeError('Business permission changed during exit reinspection') from original
                    if result is None or owner.container_id != container_id:
                        raise RuntimeError('Bound Docker identity unknown during exit reinspection') from original
                    terminal = result[0]
                    if terminal.get('Running') is False:
                        if (terminal.get('Status') not in ('exited', 'dead') or terminal.get('Pid') != 0
                                or type(terminal.get('ExitCode')) is not int):
                            raise RuntimeError('Incomplete terminal state in exit reinspection') from original
                        record['accepted_terminal'] = True
                        record['action'] = 'End ownership poll only; original cleanup and GPU release still required'
                        return None
                    if terminal.get('Running') is not True:
                        raise RuntimeError('Unknown Docker running state during exit reinspection') from original
                    self.sleep(min(.05, max(0., deadline-self.clock())))
                raise RuntimeError('Container did not become terminal within one-second exit reinspection') from original
            except BaseException as error:
                record['failure'] = repr(error)
                raise
            finally:
                record['duration_seconds'] = self.clock()-start
                self.save()


@contextlib.contextmanager
def installed(guard, evidence, allowed):
    before = guard.BoundContainer, guard.track_owned
    wrapper = ExitRecheck(guard, evidence, allowed)
    guard.BoundContainer, guard.track_owned = wrapper.bound_class, wrapper.track
    try:
        yield wrapper
    finally:
        guard.BoundContainer, guard.track_owned = before
