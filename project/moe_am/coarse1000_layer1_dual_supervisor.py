"""Dormant dual-worker lifecycle; no containers start through the public API.

The dependency-injected core is unit-testable without Docker. It supplies a
strict sequencing contract for the future production adapter, not evidence of
successful GPU execution. Final integration and a real guard audit are pending.
"""
from __future__ import annotations

import re
import time
import gzip
import hashlib
import json
from pathlib import Path

PRODUCTION_SUPERVISOR_READY = False


class SupervisorError(RuntimeError):
    pass


class PlatformRevoked(SupervisorError):
    """The existing platform predicate rejected or became unavailable."""


def verify_peer_metadata(cpu,gpu,*,identity,ids):
    if not isinstance(ids,list) or len(ids)!=80 or len(set(ids))!=80:
        raise SupervisorError('Expected 80 unique ordered requests')
    for proof,stage in ((cpu,'validation_evaluate_cpu'),(gpu,'validation_evaluate_gpu')):
        if (not isinstance(proof,dict) or proof.get('passed') is not True
                or proof.get('stage')!=stage or proof.get('identity')!=identity
                or type(proof.get('requests')) is not int or proof['requests']!=80
                or proof.get('ordered_ids')!=ids
                or type(proof.get('ack_count')) is not int or proof['ack_count']!=80
                or type(proof.get('unique_acked')) is not int or proof['unique_acked']!=80
                or type(proof.get('pending')) is not int or proof['pending']!=0
                or proof.get('raw_validation_a0_persisted') is not False):
            raise SupervisorError('Incomplete ordered 80-request peer receipt: '+stage)
    if (cpu.get('cuda_initialized') is not False or cpu.get('model_forward') is not False
            or gpu.get('ack_after_seal') is not True):
        raise SupervisorError('Peer computation or ACK proof differs')
    return True


def verify_receipt_artifacts(cpu, gpu, *, root, rows, identity, manifest_sha256,
                             nonce_sha256, guard):
    """Independently bind 80 producer ACKs to CPU files and source coordinates."""
    root=Path(root).resolve(strict=True)
    prefix='phases/validation_evaluate/'
    if (not isinstance(rows,list) or len(rows)!=80 or not callable(guard)
            or gpu.get('validation_manifest_sha256')!=manifest_sha256
            or gpu.get('nonce_sha256')!=nonce_sha256
            or gpu.get('gpu_context_release_verified') is not False):
        raise SupervisorError('Producer manifest, nonce or release scope differs')
    records=gpu.get('acknowledged');outputs=cpu.get('outputs')
    if not isinstance(records,list) or len(records)!=80 or not isinstance(outputs,dict):
        raise SupervisorError('Producer ACKs or CPU outputs missing')
    fixed={prefix+n for n in ('by_request_layer.csv.gz','by_request.csv.gz','summary.csv','paired.csv')}
    names=[]
    for row in rows:
        rid=row.get('id')
        if not isinstance(rid,str) or not rid:raise SupervisorError('Malformed validation source ID')
        names.append(prefix+'requests/'+hashlib.sha256(rid.encode()).hexdigest()[:24]+'.json.gz')
    if len(set(names))!=80 or set(outputs)!=fixed|set(names):
        raise SupervisorError('CPU output inventory differs from the 80 requests')

    def checked(relative, digest):
        guard()
        if not isinstance(digest,str) or re.fullmatch(r'[0-9a-f]{64}',digest) is None:
            raise SupervisorError('Malformed output SHA')
        path=root/relative
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise SupervisorError('Output path is missing or outside the experiment')
        h=hashlib.sha256()
        with path.open('rb') as stream:
            while True:
                guard();block=stream.read(1<<20)
                if not block:break
                h.update(block)
        if h.hexdigest()!=digest:raise SupervisorError('CPU output SHA mismatch')
        return path

    for name in sorted(fixed):checked(name,outputs[name])
    for index,(row,ack,name) in enumerate(zip(rows,records,names,strict=True)):
        if (not isinstance(ack,dict) or ack.get('request_id')!=row.get('id')
                or ack.get('source_trace_sha256')!=row.get('trace_sha256')
                or ack.get('n_decode')!=row.get('n_decode')
                or ack.get('cpu_request_receipt_sha256')!=outputs[name]
                or any(not isinstance(ack.get(k),str) or re.fullmatch(r'[0-9a-f]{64}',ack[k]) is None
                       for k in ('source_trace_sha256','transient_a0_sha256','input_token_sha256'))):
            raise SupervisorError('Producer ACK coordinates or request file SHA mismatch')
        path=checked(name,outputs[name])
        with gzip.open(path,'rb') as stream:
            raw=stream.read((2<<20)+1)
        if len(raw)>2<<20:raise SupervisorError('Compact request proof is oversized')
        data=json.loads(raw);summary=data.get('summary',{})
        if (data.get('schema')!='coarse1000-validation-request-v1' or data.get('identity')!=identity
                or type(data.get('stream_index')) is not int or data['stream_index']!=index
                or summary.get('request_id')!=row['id'] or summary.get('category')!=row.get('category')
                or summary.get('source_trace_sha256')!=row['trace_sha256']
                or summary.get('transient_a0_sha256')!=ack['transient_a0_sha256']):
            raise SupervisorError('CPU and GPU request receipts disagree')
    setup=checked(prefix+'setup.json',gpu.get('setup_sha256'))
    setup_data=json.loads(setup.read_text())
    if (setup_data.get('passed') is not True or setup_data.get('stage')!='validation_evaluate'
            or setup_data.get('identity')!=identity):
        raise SupervisorError('GPU setup proof differs')
    return True


def run_guarded(**kwargs):
    """Fail closed until the independently reviewed production integration exists."""
    if PRODUCTION_SUPERVISOR_READY is not True:
        raise SupervisorError('Dual-container production supervisor is not enabled')
    return _run(**kwargs)


def _run(*, lock, monitor, allowed, cpu, gpu, ipc, identity, expected_ids,
         budget, snapshot, seal, clock=time.monotonic, sleep=time.sleep,
         startup_timeout=30.0, run_timeout=3600.0):
    """Supervise two already-constructed owners under a single injected lock.

    Callbacks must be real durable, independently checked operations in any
    future adapter. This core must not be used directly as a production API.
    """
    if not isinstance(identity,str) or re.fullmatch(r'[0-9a-f]{64}',identity) is None:
        raise ValueError('Invalid immutable source identity')
    if (not isinstance(expected_ids,(tuple,list)) or len(expected_ids)!=80
            or len(set(expected_ids))!=80 or any(not isinstance(x,str) or not x for x in expected_ids)):
        raise ValueError('Exactly 80 unique ordered request IDs required')
    if not all(callable(v) for v in (allowed,budget,snapshot,seal)):
        raise ValueError('Missing independent admission or proof callback')
    if startup_timeout <= 0 or run_timeout <= 0:
        raise ValueError('Invalid timeout')
    ids=list(expected_ids)
    events=[]

    def check():
        try: admitted=allowed()
        except Exception as exc:
            raise PlatformRevoked('Platform lease could not be checked') from exc
        if admitted is not True:
            raise PlatformRevoked('Platform lease revoked, stale or unknown')
        budget()

    def source_check():
        check()
        if snapshot(identity) is not True:
            raise SupervisorError('Immutable source or data identity differs')
        check()

    def wait_state(owner, expected):
        deadline=clock()+startup_timeout
        while True:
            check(); state=owner.inspect(); check()
            if not isinstance(state,dict): raise SupervisorError('Owner state unknown')
            status=state.get('status')
            if status==expected: return state
            if status not in ('creating','created','starting','running'):
                raise SupervisorError('Owner exited before '+expected)
            if clock()>=deadline: raise SupervisorError('Owner startup timed out')
            sleep(.1)

    def start(owner, name):
        check(); owner.create(); events.append(name+':create')
        wait_state(owner,'created')
        check(); owner.start(); events.append(name+':start')
        state=wait_state(owner,'running')
        proof=owner.verify_limits(state)
        quota,memory,gpu_allowed=((2,4<<30,False) if name=='cpu' else (4,64<<30,True))
        if (not isinstance(proof,dict) or proof.get('cpu_quota')!=quota
                or proof.get('memory_limit_bytes')!=memory
                or proof.get('gpu_device_allowed') is not gpu_allowed
                or any(proof.get(k) is not True for k in
                       ('identity_verified','kernel_verified','io_limits_verified'))):
            raise SupervisorError('Worker identity or resource limits not proven: '+name)
        check(); owner.approve(); events.append(name+':approved')

    def validate_receipts(cpu_proof,gpu_proof):
        verify_peer_metadata(cpu_proof,gpu_proof,identity=identity,ids=ids)
        if ipc.verify_outputs(cpu_proof,gpu_proof,identity,ids) is not True:
            raise SupervisorError('Peer identity, seal or source/output SHA verification failed')

    monitor.wait(gpu=True)  # Existing 60-second admission before the lock.
    check()
    with lock:
        error=None; cleanup={}; proven=False; receipts=None
        try:
            monitor.wait(gpu=True)  # Re-admit after obtaining the shared GPU lock.
            source_check()
            ipc.prepare(identity)  # private tmpfs, one-use raw nonce; no scientific output
            check(); start(cpu,'cpu')
            deadline=clock()+startup_timeout
            while True:
                check(); state=cpu.inspect()
                if not isinstance(state,dict) or state.get('status')!='running':
                    raise SupervisorError('CPU consumer exited before ready')
                ready=ipc.ready(identity,state)
                check()
                if ready is True: break
                if ready is not False: raise SupervisorError('CPU readiness unknown')
                if clock()>=deadline: raise SupervisorError('CPU readiness timeout')
                sleep(.1)
            events.append('ipc:ready')
            start(gpu,'gpu')
            deadline=clock()+run_timeout
            while True:
                check(); states=[cpu.inspect(),gpu.inspect()]; check()
                for state in states:
                    if not isinstance(state,dict) or state.get('status') not in ('running','exited'):
                        raise SupervisorError('Worker state unknown')
                    if state['status']=='exited' and (state.get('exit_code')!=0 or
                       type(state.get('exit_code')) is not int or state.get('oom_killed') is not False):
                        raise SupervisorError('Worker exited abnormally or OOM')
                if all(state['status']=='exited' for state in states): break
                if clock()>=deadline: raise SupervisorError('Two-worker drain timeout')
                sleep(.1)
            source_check(); receipts=ipc.receipts(identity)
            if not isinstance(receipts,(tuple,list)) or len(receipts)!=2:
                raise SupervisorError('Peer receipts unavailable')
            validate_receipts(*receipts)
            events.append('ipc:receipts_verified'); proven=True
        except BaseException as exc:
            error=exc
        finally:
            if not proven:
                for name,target in (('ipc',ipc),('gpu',gpu),('cpu',cpu)):
                    try:
                        if name!='ipc' and isinstance(error,PlatformRevoked):
                            target.stop_reason='platform_unknown'
                        (target.abort if name=='ipc' else target.request_stop)()
                    except BaseException as exc: cleanup[name+'_stop_error']=repr(exc)
            for name,owner in (('gpu',gpu),('cpu',cpu)):
                try:
                    result=owner.release();cleanup[name]=result
                    if (not isinstance(result,dict) or any(result.get(k) is not True for k in
                           ('released','terminal_verified','identity_verified','create_client_drained','start_client_drained'))
                            or (name=='gpu' and result.get('gpu_release_verified') is not True)):
                        cleanup[name+'_error']='release proof incomplete'
                except BaseException as exc: cleanup[name+'_error']=repr(exc)
            if any(k.endswith('_error') for k in cleanup):
                raise SupervisorError('Cleanup unknown; prohibit restart: '+repr(cleanup)) from error
        if error is not None: raise SupervisorError('Lifecycle failed: '+str(error)) from error
        source_check()
        # The only completion marker is written after BOTH terminal/release proofs.
        result=seal(identity,receipts,cleanup,events)
        if result is not True: raise SupervisorError('Completion seal was not durably verified')
        return {'passed':True,'events':events,'release':cleanup}
