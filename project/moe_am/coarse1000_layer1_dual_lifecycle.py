"""Simulation-only lifecycle core for a future two-container IPC supervisor.

No Docker, socket, platform-service or filesystem operations are implemented
here. A production adapter is NOT supplied or validated; do not use this
module as evidence that a real two-container lifecycle is safe.

Test owners must implement nonblocking ``create``, ``start``, ``inspect``,
``verify_limits``, ``approve``, ``request_stop`` and ``release``. An adapter
must bind exact identities and keep pending create/start clients inside its
release accounting, including failures and timeouts. Release must return a
dict containing ``released: True``; the GPU owner additionally proves
``gpu_release_verified: True``. Unknown states fail closed.
"""
from __future__ import annotations

import time

PRODUCTION_ADAPTER_IMPLEMENTED = False


class LifecycleError(RuntimeError):
    """A stage or cleanup failed; the test lifecycle cannot be accepted."""


def run_simulated(*, lock, monitor, allowed, cpu, gpu, ipc, expected_requests=80,
                  startup_timeout=30.0, run_timeout=3600.0,
                  clock=time.monotonic, sleep=time.sleep):
    """Exercise one admitted two-worker lifecycle with injected test doubles.

    ``monitor.wait(gpu=True)`` must enforce the existing 60-second admission;
    ``allowed(monitor.state)`` must preserve the original live predicate. Both
    test owners must expose ``simulation_only is True``; there is deliberately
    no production runner or implicit fallback to Docker.
    """
    if (getattr(cpu, 'simulation_only', None) is not True
            or getattr(gpu, 'simulation_only', None) is not True):
        raise LifecycleError('Only explicit simulation doubles may be used')
    if (type(expected_requests) is not int or expected_requests < 1
            or startup_timeout <= 0 or run_timeout <= 0):
        raise ValueError('Invalid expected request count or timeout')
    if not callable(allowed):
        raise ValueError('An unchanged platform admission predicate is required')
    history = []

    def check():
        if allowed(monitor.state) is not True:
            raise LifecycleError('Platform lease revoked, stale or unknown')

    def wait_for(owner, wanted):
        deadline = clock() + startup_timeout
        while True:
            check()
            state = owner.inspect()
            check()
            if not isinstance(state, dict):
                raise LifecycleError('Unknown owner identity/state')
            status = state.get('status')
            if status == wanted:
                return state
            if status not in ('creating', 'created', 'starting', 'running'):
                raise LifecycleError('Owner exited or became unknown before ' + wanted)
            if clock() >= deadline:
                raise LifecycleError('Owner timed out before ' + wanted)
            sleep(.1)

    def create_and_start(owner, name):
        check()
        owner.create()  # Submission must retain pending-client identity.
        history.append(name + ':create')
        wait_for(owner, 'created')
        check()
        owner.start()  # Bootstrap cannot proceed until approve().
        history.append(name + ':start')
        state = wait_for(owner, 'running')
        limits = owner.verify_limits(state)  # Raises on unknown host or kernel limits.
        quota, memory, devices = ((2, 4 << 30, False) if name == 'cpu'
                                  else (4, 64 << 30, True))
        if (not isinstance(limits, dict) or limits.get('cpu_quota') != quota
                or limits.get('memory_limit_bytes') != memory
                or limits.get('gpu_device_allowed') is not devices
                or any(limits.get(k) is not True for k in
                       ('identity_verified', 'kernel_verified', 'io_limits_verified'))):
            raise LifecycleError(name + ' worker limit/identity proof incomplete')
        check()
        owner.approve()
        history.append(name + ':approved')

    error = None
    cleanup = {}
    success = False
    with lock:
        try:
            monitor.wait(gpu=True)
            check()
            create_and_start(cpu, 'cpu')
            deadline = clock() + startup_timeout
            while True:
                check()
                state = cpu.inspect()
                if not isinstance(state, dict) or state.get('status') != 'running':
                    raise LifecycleError('CPU consumer exited before IPC was ready')
                ready = ipc.ready()
                check()
                if (isinstance(ready, dict) and ready.get('ready') is True
                        and ready.get('identity_bound') is True
                        and ready.get('private_socket_verified') is True):
                    break
                if ready is not False:
                    raise LifecycleError('IPC readiness unknown')
                if clock() >= deadline:
                    raise LifecycleError('IPC readiness timed out')
                sleep(.1)
            history.append('ipc:ready')
            create_and_start(gpu, 'gpu')
            deadline = clock() + run_timeout
            while True:
                check()
                states = [cpu.inspect(), gpu.inspect()]
                check()
                for name, state in zip(('cpu', 'gpu'), states):
                    if not isinstance(state, dict) or state.get('status') not in ('running', 'exited'):
                        raise LifecycleError(name + ' worker state unknown')
                    if state['status'] == 'exited' and (type(state.get('exit_code')) is not int
                                                         or state['exit_code'] != 0
                                                         or state.get('oom_killed') is not False):
                        raise LifecycleError(name + ' worker failed or OOM status unknown')
                if all(s['status'] == 'exited' for s in states):
                    break
                if clock() >= deadline:
                    raise LifecycleError('Worker drain timed out')
                sleep(.1)
            check()
            proof = ipc.proof()
            if (not isinstance(proof, dict) or proof.get('passed') is not True
                    or proof.get('identity_bound') is not True
                    or proof.get('sequence_valid') is not True
                    or proof.get('ack_after_seal') is not True
                    or proof.get('raw_full_validation_persisted') is not False
                    or proof.get('pending') != 0
                    or proof.get('expected_requests') != expected_requests
                    or proof.get('acked_requests') != expected_requests
                    or proof.get('unique_requests') != expected_requests):
                raise LifecycleError('IPC request/ACK proof is incomplete')
            history.append('ipc:drained')
            success = True
        except BaseException as exc:
            error = exc
        finally:
            if not success:
                # Submit both stops before awaiting either release.
                for name, target in (('ipc', ipc), ('gpu', gpu), ('cpu', cpu)):
                    try:
                        (target.abort if name == 'ipc' else target.request_stop)()
                        history.append(name + ':stop')
                    except BaseException as exc:
                        cleanup[name + '_stop_error'] = repr(exc)
            for name, owner in (('gpu', gpu), ('cpu', cpu)):
                try:
                    result = owner.release()
                    cleanup[name] = result
                    if (not isinstance(result, dict) or result.get('released') is not True
                            or any(result.get(k) is not True for k in
                                   ('terminal_verified', 'identity_verified',
                                    'create_client_drained', 'start_client_drained'))
                            or (name == 'gpu' and result.get('gpu_release_verified') is not True)):
                        cleanup[name + '_error'] = 'release or GPU context unknown'
                except BaseException as exc:
                    cleanup[name + '_error'] = repr(exc)
            if any(k.endswith('_error') for k in cleanup):
                raise LifecycleError('Cleanup or ownership unknown; do not retry: ' + repr(cleanup)) from error
    if error is not None:
        raise LifecycleError('Two-worker lifecycle did not complete: ' + str(error)) from error
    return {'passed': True, 'simulation_only': True, 'history': history,
            'ipc': proof, 'release': cleanup}
