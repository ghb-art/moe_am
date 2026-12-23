"""Supervise the two real validation owners with one shared GPU lock.

This sequencing core is not, on its own, an experiment receipt.  Its caller
must construct the real Docker owners, authenticated IPC and durable seal.
The same sequence supports the two-request smoke and the full 80 requests.
"""
from __future__ import annotations

import re
import time

from moe_am.coarse1000_layer1_dual_supervisor import PlatformRevoked, SupervisorError


def check_peers(cpu, gpu, *, identity, mode, ids):
    """Check the common facts before the IPC adapter verifies actual files."""
    expected = 2 if mode == 'smoke' else 80 if mode == 'full' else 0
    if (not isinstance(ids, list) or len(ids) != expected or
            len(set(ids)) != expected or any(not isinstance(x, str) or not x for x in ids)):
        raise SupervisorError('Unexpected validation request inventory')
    for role, proof in (('cpu', cpu), ('gpu', gpu)):
        if (not isinstance(proof, dict) or proof.get('passed') is not True or
                proof.get('identity') != identity or proof.get('mode') != mode or
                proof.get('ordered_ids') != ids or
                type(proof.get('request_count')) is not int or proof['request_count'] != expected or
                type(proof.get('ack_count')) is not int or proof['ack_count'] != expected or
                type(proof.get('pending')) is not int or proof['pending'] != 0 or
                proof.get('raw_a0_persisted') is not False or
                proof.get('owner_release_verified') is not False):
            raise SupervisorError('Incomplete peer evidence: ' + role)
    if cpu.get('cuda_initialized') is not False or cpu.get('model_forward') is not False:
        raise SupervisorError('CPU peer unexpectedly initialized CUDA or ran the model')
    if gpu.get('ack_after_seal') is not True:
        raise SupervisorError('GPU peer did not verify sealed CPU acknowledgments')
    if mode == 'smoke' and gpu.get('smoke_a0_bitwise_verified') is not True:
        raise SupervisorError('Smoke a0 was not compared to the sealed reference')
    if mode == 'smoke' and cpu.get('smoke_prediction_oracle_verified') is not True:
        raise SupervisorError('Smoke predictor was not independently checked')
    return True


def supervise(*, lock, monitor, allowed, cpu, gpu, ipc, identity, mode, ids,
              budget, snapshot, seal, clock=time.monotonic, sleep=time.sleep,
              container_timeout=30., ready_timeout=900., run_timeout=7200.):
    """Run/drain exactly one owner pair; seal only after both releases.

    All supplied callbacks must bind the actual frozen sources, original
    monitor, real Docker identity and checked output artifacts.  This function
    does not make test doubles into production proof.
    """
    if not isinstance(identity, str) or re.fullmatch('[0-9a-f]{64}', identity) is None:
        raise ValueError('Invalid validation identity')
    expected = 2 if mode == 'smoke' else 80 if mode == 'full' else 0
    if (not isinstance(ids, list) or len(ids) != expected or len(set(ids)) != expected
            or any(not isinstance(x, str) or not x for x in ids)):
        raise ValueError('Unexpected ordered request identities')
    if (not all(callable(x) for x in (allowed, budget, snapshot, seal)) or
            min(container_timeout, ready_timeout, run_timeout) <= 0):
        raise ValueError('Missing supervision guard or invalid timeout')
    events = []

    def check():
        try:
            admitted = allowed()
        except Exception as exc:
            raise PlatformRevoked('Platform state unavailable') from exc
        if admitted is not True:
            raise PlatformRevoked('Platform lease revoked, stale or unknown')
        budget()

    def source_check():
        check()
        if snapshot(identity) is not True:
            raise SupervisorError('Frozen source or input identity changed')
        check()

    def wait_for(owner, expected_status):
        deadline = clock() + container_timeout
        while True:
            check(); state = owner.inspect(); check()
            if not isinstance(state, dict):
                raise SupervisorError('Container status unavailable')
            if state.get('status') == expected_status:
                return state
            if state.get('status') not in ('creating', 'created', 'starting', 'running'):
                raise SupervisorError('Container exited before ' + expected_status)
            if clock() >= deadline:
                raise SupervisorError('Container startup timed out')
            sleep(.1)

    def start(owner, role):
        check(); owner.create(); events.append(role + ':create')
        wait_for(owner, 'created')
        check(); owner.start(); events.append(role + ':start')
        state = wait_for(owner, 'running')
        proof = owner.verify_limits(state)
        cores, mem, gpu_access = (2, 4 << 30, False) if role == 'cpu' else (4, 64 << 30, True)
        if (not isinstance(proof, dict) or proof.get('cpu_quota') != cores or
                proof.get('memory_limit_bytes') != mem or proof.get('gpu_device_allowed') is not gpu_access or
                any(proof.get(k) is not True for k in ('identity_verified', 'kernel_verified', 'io_limits_verified'))):
            raise SupervisorError('Container identity or limits unavailable: ' + role)
        check(); owner.approve(); events.append(role + ':approved')

    monitor.wait(gpu=True); check()
    with lock:
        error = None; cleanup = {}; proven = False; receipts = None
        try:
            monitor.wait(gpu=True); source_check()
            ipc.prepare(identity); check(); start(cpu, 'cpu')
            deadline = clock() + ready_timeout
            while True:
                check(); state = cpu.inspect()
                if not isinstance(state, dict) or state.get('status') != 'running':
                    raise SupervisorError('CPU peer exited before readiness')
                ready = ipc.ready(identity, state); check()
                if ready is True:
                    break
                if ready is not False:
                    raise SupervisorError('CPU readiness is unknown')
                if clock() >= deadline:
                    raise SupervisorError('CPU peer readiness timed out')
                sleep(.1)
            events.append('ipc:ready'); start(gpu, 'gpu')
            deadline = clock() + run_timeout
            while True:
                check(); states = [cpu.inspect(), gpu.inspect()]; check()
                for state in states:
                    if not isinstance(state, dict) or state.get('status') not in ('running', 'exited'):
                        raise SupervisorError('Peer state unknown')
                    if state['status'] == 'exited' and (type(state.get('exit_code')) is not int or
                            state['exit_code'] != 0 or state.get('oom_killed') is not False):
                        raise SupervisorError('Peer exited abnormally or OOM')
                if all(state['status'] == 'exited' for state in states):
                    break
                if clock() >= deadline:
                    raise SupervisorError('Peers did not drain before timeout')
                sleep(.1)
            source_check(); receipts = ipc.receipts(identity)
            if not isinstance(receipts, (tuple, list)) or len(receipts) != 2:
                raise SupervisorError('Peer evidence unavailable')
            check_peers(*receipts, identity=identity, mode=mode, ids=ids)
            if ipc.verify_outputs(*receipts, identity, ids) is not True:
                raise SupervisorError('Peer files or source identities differ')
            events.append('ipc:receipts_verified'); proven = True
        except BaseException as exc:
            error = exc
        finally:
            if not proven:
                for name, target in (('ipc', ipc), ('gpu', gpu), ('cpu', cpu)):
                    try:
                        if name != 'ipc' and isinstance(error, PlatformRevoked):
                            target.stop_reason = 'platform_unknown'
                        (target.abort if name == 'ipc' else target.request_stop)()
                    except BaseException as exc:
                        cleanup[name + '_stop_error'] = repr(exc)
            for name, owner in (('gpu', gpu), ('cpu', cpu)):
                try:
                    result = owner.release(); cleanup[name] = result
                    if (not isinstance(result, dict) or any(result.get(k) is not True for k in
                            ('released', 'terminal_verified', 'identity_verified',
                             'create_client_drained', 'start_client_drained')) or
                            (name == 'gpu' and result.get('gpu_release_verified') is not True)):
                        cleanup[name + '_error'] = 'release proof incomplete'
                except BaseException as exc:
                    cleanup[name + '_error'] = repr(exc)
            if any(k.endswith('_error') for k in cleanup):
                raise SupervisorError('Cleanup unknown; prohibit restart: ' + repr(cleanup)) from error
        if error is not None:
            raise SupervisorError('Lifecycle failed: ' + str(error)) from error
        source_check()
        if seal(identity, receipts, cleanup, events) is not True:
            raise SupervisorError('Durable completion readback failed')
        return {'passed': True, 'events': events, 'release': cleanup}
