"""Control-only bounded natural-exit recovery for this coarse-bank campaign.

The frozen worker and its scientific receipts are untouched. A terminal
observation only lets the original guard perform exit-code and GPU-release
checks; it is never an experiment success or release decision.
"""
from contextlib import contextmanager
import math
import re
import time


EXIT_RACE = 'Container root PID is not in its cgroup'
MAX_GRACE_SECONDS = 2.0


def _state(value, started_at, previous_pid):
    if (not isinstance(value, dict) or value.get('StartedAt') != started_at
            or type(value.get('Running')) is not bool
            or type(value.get('Pid')) is not int
            or value['Pid'] not in (0, previous_pid)
            or value.get('Restarting') is not False
            or type(value.get('ExitCode')) is not int
            or value.get('Error', '') != ''
            or value.get('Dead', False) is not False
            or value.get('Paused', False) is not False):
        raise RuntimeError('Coarse exit-race state/generation is malformed or changed')
    if value['Running']:
        if value.get('Status') != 'running':
            raise RuntimeError('Coarse exit-race running state is unknown')
        return False
    if value.get('Status') != 'exited' or value['Pid'] != 0:
        raise RuntimeError('Coarse exit-race terminal state is unknown')
    return True


@contextmanager
def exit_race_control(*, guard=None, clock=None, sleep=None):
    """Scope one exact owned GPU attempt; retry only the exact exit race."""
    if guard is None:
        from . import gamma_async_guard as guard
    clock, sleep = clock or time.monotonic, sleep or time.sleep
    original_track, original_owner = guard.track_owned, guard.BoundContainer
    if (getattr(original_track, '_coarse_exit_race', False)
            or getattr(original_track, '_qwen36_exit_control', False)):
        raise RuntimeError('Coarse exit control cannot be nested')
    owners, observations = [], []

    def make_owner(*args, **kwargs):
        if owners:
            raise RuntimeError('Coarse exit control covers only one owned GPU attempt')
        owner = original_owner(*args, **kwargs)
        owners.append((owner, owner.name, owner.tag))
        return owner

    def track(state, container_id, known, observed_gpu):
        try:
            return original_track(state, container_id, known, observed_gpu)
        except RuntimeError as error:
            if type(error) is not RuntimeError or error.args != (EXIT_RACE,):
                raise
            if len(owners) != 1 or re.fullmatch('[0-9a-f]{64}', container_id or '') is None:
                raise RuntimeError('Coarse exit-race owner identity is not bound') from error
            owner, name, tag = owners[0]
            if owner.container_id != container_id or owner.name != name or owner.tag != tag:
                raise RuntimeError('Coarse exit-race owner identity is not bound') from error
            previous_pid = state.get('Pid') if isinstance(state, dict) else None
            started_at = state.get('StartedAt') if isinstance(state, dict) else None
            if (type(previous_pid) is not int or previous_pid <= 0
                    or not isinstance(started_at, str) or not started_at
                    or started_at.startswith('0001-')):
                raise RuntimeError('Coarse exit-race previous generation is unknown') from error
            if _state(state, started_at, previous_pid):
                raise RuntimeError('Coarse exit-race previous snapshot was not Running') from error
            began = clock()
            deadline = began + MAX_GRACE_SECONDS
            observation = {'container_id': container_id, 'name': name,
                'attempt_tag': tag, 'StartedAt': started_at,
                'previous_root_pid': previous_pid, 'inspections': 0,
                'grace_limit_seconds': MAX_GRACE_SECONDS,
                'accepted_terminal': False, 'experiment_success_not_decided': True}
            observations.append(observation)
            try:
                while True:
                    remaining = deadline - clock()
                    if remaining <= 0:
                        raise error
                    if (owner.container_id != container_id or owner.name != name or owner.tag != tag):
                        raise RuntimeError('Coarse exit-race owner identity changed') from error
                    timeout = guard.DOCKER_INSPECT_TIMEOUT_S
                    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                        raise RuntimeError('Coarse exit-race inspection timeout is unknown') from error
                    guard.DOCKER_INSPECT_TIMEOUT_S = min(timeout, remaining, .5)
                    try:
                        current = owner.inspect(name)
                    finally:
                        guard.DOCKER_INSPECT_TIMEOUT_S = timeout
                    observation['inspections'] += 1
                    # Inspection errors propagate immediately; no retry of a
                    # timeout, unknown identity or ownership/NVML exception.
                    if (not isinstance(current, tuple) or len(current) != 3
                            or owner.container_id != container_id
                            or owner.name != name or owner.tag != tag):
                        raise RuntimeError('Coarse exit-race terminal identity is unknown') from error
                    fresh, labels, host = current
                    if (not isinstance(labels, dict) or not isinstance(host, dict)
                            or labels.get('moe-am-experiment') != 'true'
                            or labels.get('moe-am-c4-aux-attempt') != tag):
                        raise RuntimeError('Coarse exit-race attempt labels are unknown or changed') from error
                    terminal = _state(fresh, started_at, previous_pid)
                    observation['last_running'] = fresh['Running']
                    observation['last_pid'] = fresh['Pid']
                    if clock() >= deadline:
                        raise error
                    if terminal:
                        observation.update(accepted_terminal=True, ExitCode=fresh['ExitCode'],
                            OOMKilled=fresh.get('OOMKilled'),
                            reason='Same bound generation reached exited/Pid0 within bounded natural-exit grace')
                        return None  # Preserve track_owned's original contract.
                    sleep(min(.05, max(0., deadline - clock())))
            finally:
                observation['elapsed_seconds'] = max(0., clock() - began)

    track._coarse_exit_race = True
    guard.BoundContainer, guard.track_owned = make_owner, track
    try:
        yield observations
    finally:
        guard.track_owned, guard.BoundContainer = original_track, original_owner
        owners.clear()


@contextmanager
def campaign_exit_race_control(*, qwen_module=None):
    """Install only in the owning campaign parent; Docker workers stay original.

    The existing launch function imports the Qwen control symbol at runtime.
    Temporarily replacing that symbol avoids editing frozen orchestration or
    scientific source files. Each inner context remains one owned attempt.
    """
    if qwen_module is None:
        from . import qwen36_exit_control as qwen_module
    original = qwen_module.exit_race_control
    if original is exit_race_control:
        raise RuntimeError('Coarse campaign exit control cannot be nested')
    qwen_module.exit_race_control = exit_race_control
    try:
        yield
    finally:
        qwen_module.exit_race_control = original
