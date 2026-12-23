"""Narrow terminal-exit recheck for the diagnostic's existing GPU guard.

Only an authenticated container that has just become terminal may cease
ownership polling after the original root-PID enumeration error.  The original
Docker cleanup and NVML GPU-release checks always run and are unchanged.
"""
from __future__ import annotations
import contextlib
from pathlib import Path
from .common import atomic_json, now


class ExitRecheck:
    def __init__(self, guard, evidence):
        self.guard, self.evidence = guard, Path(evidence)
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
                        raise RuntimeError('Container ID was bound to a different owner')
                    registry.owners[cid] = self
                    if result[0].get('Running') is True:
                        self._last_running_state = result[0]
                return result
        self.bound_class = Bound

    def track(self, state, container_id, known, observed_gpu):
        try:
            return self.original_track(state, container_id, known, observed_gpu)
        except RuntimeError as error:
            if str(error) != 'Container root PID is not in its cgroup':
                raise
            owner = self.owners.get(container_id)
            if (owner is None or owner.container_id != container_id
                    or not isinstance(owner, self.bound_class)
                    or state is not getattr(owner, '_last_running_state', None)
                    or type(state.get('Pid')) is not int or state['Pid'] <= 0):
                raise RuntimeError('Exit recheck has no exact inspected container/PID owner') from error
            # Existing inspect validates exact CID, name, attempt labels and
            # bounded Docker response before returning this terminal state.
            result = owner.inspect(owner.name)
            if result is None or owner.container_id != container_id or result[0].get('Running') is not False:
                raise
            terminal = result[0]
            if (terminal.get('Status') not in ('exited', 'dead') or type(terminal.get('ExitCode')) is not int
                    or terminal.get('Pid') != 0):
                raise RuntimeError('Exit recheck terminal state is incomplete') from error
            self.rows.append({'observed_at': now(), 'container_id': container_id,
                'name': owner.name, 'attempt_tag': owner.tag, 'previous_running_pid': state['Pid'],
                'original_error': str(error), 'terminal': terminal,
                'action': 'stop ending ownership poll only; original cleanup and GPU release still mandatory'})
            atomic_json(self.evidence, {'scope': 'new diagnostic guard only', 'rechecks': self.rows})
            return None


@contextlib.contextmanager
def installed(guard, evidence):
    old_bound, old_track = guard.BoundContainer, guard.track_owned
    wrapper = ExitRecheck(guard, evidence)
    guard.BoundContainer, guard.track_owned = wrapper.bound_class, wrapper.track
    try:
        yield wrapper
    finally:
        guard.BoundContainer, guard.track_owned = old_bound, old_track
