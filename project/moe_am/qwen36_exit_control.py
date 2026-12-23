"""Qwen-only handling of one ownership-sampling race at natural exit.

This does not decide experiment success or GPU release. It only permits the
existing controller to finish its normal terminal and release checks when its
previous Running snapshot outlived the container root process.
"""
from contextlib import contextmanager


EXIT_RACE = 'Container root PID is not in its cgroup'


@contextmanager
def exit_race_control():
    """Wrap exactly one guarded GPU attempt and yield exit-race observations.

    The existing BoundContainer performs ID/name/attempt-label verification.
    Only its exact root-not-in-cgroup exception is eligible; every other
    ownership error, including NVML errors, remains untouched.
    """
    from . import gamma_async_guard as guard
    original_track, original_owner = guard.track_owned, guard.BoundContainer
    if getattr(original_track, '_qwen36_exit_control', False):
        raise RuntimeError('Qwen exit control cannot be nested')
    owners = []
    observations = []

    def make_owner(*args, **kwargs):
        if owners:
            raise RuntimeError('Qwen exit control covers only one GPU attempt')
        owner = original_owner(*args, **kwargs)
        owners.append(owner)
        return owner

    def track(state, container_id, known, observed_gpu):
        try:
            return original_track(state, container_id, known, observed_gpu)
        except RuntimeError as error:
            if type(error) is not RuntimeError or error.args != (EXIT_RACE,):
                raise
            if len(owners) != 1 or owners[0].container_id != container_id:
                raise RuntimeError('Qwen exit-race owner identity is not bound') from error
            owner = owners[0]
            previous_start = state.get('StartedAt') if isinstance(state, dict) else None
            if not isinstance(previous_start, str) or not previous_start:
                raise RuntimeError('Qwen exit-race generation is unknown') from error
            # Reuse the already bound inspector, with a shorter deadline only
            # for this exceptional recheck. No polling or general retry loop.
            timeout = guard.DOCKER_INSPECT_TIMEOUT_S
            guard.DOCKER_INSPECT_TIMEOUT_S = min(timeout, .75)
            try:
                current = owner.inspect(owner.name)
            finally:
                guard.DOCKER_INSPECT_TIMEOUT_S = timeout
            if current is None or owner.container_id != container_id:
                raise RuntimeError('Qwen exit-race terminal identity is unknown') from error
            terminal = current[0]
            if (not isinstance(terminal, dict)
                    or terminal.get('StartedAt') != previous_start
                    or terminal.get('Running') is not False
                    or type(terminal.get('Pid')) is not int or terminal['Pid'] != 0
                    or terminal.get('Status') != 'exited'
                    or terminal.get('Restarting') is not False
                    or type(terminal.get('ExitCode')) is not int):
                raise error
            observations.append({'container_id':container_id, 'previous_root_pid':state.get('Pid'),
                'StartedAt':previous_start, 'ExitCode':terminal['ExitCode'],
                'reason':'root disappeared after Running snapshot; same bound container is exited',
                'experiment_success_not_decided':True})
            # None is the original track_owned return contract. In particular,
            # this is not an accepted request or a successful attempt receipt.
            return None

    track._qwen36_exit_control = True
    guard.BoundContainer, guard.track_owned = make_owner, track
    try:
        yield observations
    finally:
        guard.track_owned, guard.BoundContainer = original_track, original_owner
        owners.clear()
