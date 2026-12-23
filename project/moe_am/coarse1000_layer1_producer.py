"""Authenticated native GPU producer for one-request-at-a-time validation.

The controller owns admission, the private tmpfs, both containers and release
checks. This process never writes validation a0 tensors to disk and never
publishes the combined stage marker. A producer receipt means only that all
80 CPU ACKs were received and independently checked against sealed request
receipts; CUDA context release must be verified after this process exits.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat

from .common import check_lease, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1')
IPC = Path('/run/moe-am-ipc')
STAGE = 'validation_evaluate'
HEX64 = re.compile(r'^[0-9a-f]{64}$')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_cpu_ready(ready, *, identity, nonce_sha, socket_path):
    """Check the CPU listener's handshake before connecting the GPU worker."""
    require(isinstance(ready, dict) and ready.get('ready') is True
            and ready.get('identity_bound') is True
            and ready.get('private_socket_verified') is True
            and ready.get('identity') == identity and ready.get('nonce_sha256') == nonce_sha
            and ready.get('socket') == str(socket_path)
            and type(ready.get('pid')) is int and ready['pid'] > 0,
            'CPU ready handshake, run identity, nonce, socket or PID differs')


def verify_acknowledgments(rows, completed, *, identity, request_dir, guard=lambda: None):
    """Bind each ACK to the CPU's exact already-sealed compact request file."""
    require(isinstance(rows, list) and len(rows) == 80 and len(completed) == 80
            and isinstance(identity, str) and HEX64.fullmatch(identity),
            'Eighty ordered source requests and a fixed identity are mandatory')
    ids = [r['id'] for r in rows]
    require(len(set(ids)) == 80, 'Validation request IDs must be unique')
    output = []
    for index, (row, ack) in enumerate(zip(rows, completed, strict=True)):
        guard()
        rid = row['id']
        require(ack.get('request_id') == rid and ack.get('source_trace_sha256') == row['trace_sha256']
                and ack.get('n_decode') == row['n_decode']
                and all(isinstance(ack.get(k), str) and HEX64.fullmatch(ack[k])
                        for k in ('source_trace_sha256', 'transient_a0_sha256', 'input_token_sha256')),
                'Producer ACK source, token count or digest differs')
        name = hashlib.sha256(rid.encode('utf-8')).hexdigest()[:24] + '.json.gz'
        path = Path(request_dir) / name
        require(path.is_file() and not path.is_symlink(), 'CPU ACK has no sealed request receipt')
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            receipt = json.load(stream)
        summary = receipt.get('summary', {})
        require(receipt.get('schema') == 'coarse1000-validation-request-v1'
                and receipt.get('identity') == identity and receipt.get('stream_index') == index
                and summary.get('request_id') == rid
                and summary.get('source_trace_sha256') == row['trace_sha256']
                and summary.get('transient_a0_sha256') == ack['transient_a0_sha256'],
                'ACK does not bind the exact CPU-sealed request')
        output.append({**ack, 'cpu_request_receipt_sha256': sha_file(path)})
    return output


def _checked_ready(directory, *, identity, nonce_sha):
    ready_path = directory / 'cpu_ready.json'
    require(ready_path.is_file() and not ready_path.is_symlink(), 'CPU ready marker missing or symbolic')
    info = ready_path.stat()
    require(info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o600,
            'CPU ready marker is not owner-only')
    endpoint = directory / 'channel.sock'
    require(not endpoint.is_symlink(), 'CPU socket cannot be a symlink')
    st = endpoint.lstat()
    require(stat.S_ISSOCK(st.st_mode) and st.st_uid == os.getuid()
            and stat.S_IMODE(st.st_mode) == 0o600, 'CPU socket identity/mode differs')
    ready = read_json(ready_path)
    validate_cpu_ready(ready, identity=identity, nonce_sha=nonce_sha, socket_path=endpoint)
    return endpoint


def verify_host_approval(job, job_path, approval_path, token, attempt_tag, *, execution_root,
                         hostname=None):
    """Bind the producer to the host-verified GPU owner and exact frozen job.

    Docker's default hostname is an additional accidental-misrouting check,
    not an authentication boundary against a privileged host user.  The host
    must already have checked actual container devices and resource limits.
    """
    execution = Path(execution_root).resolve(strict=True)
    job_path, approval_path = Path(job_path), Path(approval_path)
    require(isinstance(token, str) and re.fullmatch('[0-9a-f]{32}', token) is not None
            and isinstance(attempt_tag, str) and re.fullmatch('[0-9a-f]{32}', attempt_tag) is not None,
            'Host approval token or attempt identity is invalid')
    require(not job_path.is_symlink() and job_path.is_file()
            and job_path.resolve().is_relative_to(execution / 'jobs'),
            'Producer job is not in the protected jobs directory')
    require(not approval_path.is_symlink() and not approval_path.parent.is_symlink()
            and approval_path.name == 'gpu_approval.json'
            and approval_path.parent.resolve(strict=True).is_relative_to(execution / 'guard' / 'attempts'),
            'GPU approval is not in the protected attempt directory')
    require(read_json(job_path) == job, 'Producer job changed after it was read')
    try:
        fd = os.open(approval_path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, 'r', encoding='utf-8') as source:
            info = os.fstat(source.fileno())
            require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                    and info.st_uid == os.getuid() and 0 < info.st_size <= 8192,
                    'GPU approval is not a private regular file')
            approval = json.load(source)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError('GPU host approval unavailable or invalid') from exc
    require(isinstance(approval, dict) and approval.get('token') == token
            and approval.get('role') == 'gpu' and approval.get('attempt_tag') == attempt_tag
            and approval.get('identity') == job.get('identity')
            and approval.get('stage') == STAGE and job.get('stage') == STAGE
            and approval.get('job_sha256') == sha_file(job_path)
            and isinstance(approval.get('approved_at'), str)
            and bool(approval['approved_at']), 'GPU host approval does not bind this job and attempt')
    cid, name = approval.get('container_id'), approval.get('container_name')
    require(isinstance(cid, str) and re.fullmatch('[0-9a-f]{64}', cid) is not None
            and name == 'moe-am-gpu-' + attempt_tag,
            'GPU host approval container identity is invalid')
    if hostname is None:
        hostname = socket.gethostname()
    require(isinstance(hostname, str) and hostname == cid[:12],
            'GPU container hostname cannot be matched to its approved container')
    return approval


def run(job, *, job_path, host_approval, approval_token, attempt_tag,
        ipc_dir='/run/moe-am-ipc'):
    """Connect one producer, run native replay and save only compact proof."""
    from . import coarse1000_layer1_worker as gpu
    from . import coarse_1000_layer1 as controller
    from . import coarse1000_layer1_dual_factory as factory
    from . import coarse1000_layer1_dual_supervisor as supervisor
    from . import coarse1000_layer1_dual_recovery as recovery
    from .coarse1000_layer1_eval_worker import (_private_ipc_directory, _nonce,
        _publish_once, _canonical, order_validation)

    require(controller.DUAL_CONTROLLER_READY is True and factory.FACTORY_PRODUCTION_READY is True
            and supervisor.PRODUCTION_SUPERVISOR_READY is True
            and recovery.RECOVERY_PRODUCTION_READY is True,
            'The complete supervised worker/IPC integration is not approved')
    require(job.get('stage') == STAGE, 'Only the combined validation stage is allowed')
    verify_host_approval(job, job_path, host_approval, approval_token, attempt_tag,
                         execution_root=controller.EX)
    gpu.validate_job(job)
    config = controller.verify_config()
    guard = lambda: check_lease(job['lease_path'])
    guard(); controller.budget(2 << 20)
    for phase in ('contracts', 'smoke', 'supplement', 'select', 'values'):
        require(controller.completed(phase, config), 'Missing sealed prerequisite: ' + phase)
    output = ROOT / 'phases' / STAGE / 'gpu_complete.json'
    require(not output.exists() and not output.is_symlink(),
            'Existing GPU producer receipt requires supervised recovery')
    directory = _private_ipc_directory(ipc_dir)
    secret, nonce_sha = _nonce(directory)
    endpoint = _checked_ready(directory, identity=job['identity'], nonce_sha=nonce_sha)
    manifest_sha = sha_file(gpu.VALIDATION)
    _, source = gpu.manifests()
    rows = order_validation(source['traces'], seed=17)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(1.0)
        guard()
        peer.connect(str(endpoint))
        completed = gpu.native_stage(job, ipc_socket=peer, ipc_secret=secret)
    guard()
    require(sha_file(gpu.VALIDATION) == manifest_sha,
            'Validation manifest changed during GPU replay')
    _, nonce_after = _nonce(directory)
    require(nonce_after == nonce_sha, 'IPC nonce changed during request stream')
    acknowledged = verify_acknowledgments(rows, completed, identity=job['identity'],
        request_dir=ROOT / 'phases' / STAGE / 'requests', guard=guard)
    setup = ROOT / 'phases' / STAGE / 'setup.json'
    require(setup.is_file() and not setup.is_symlink(), 'GPU setup proof is missing')
    setup_data = read_json(setup)
    require(setup_data.get('passed') is True and setup_data.get('identity') == job['identity']
            and setup_data.get('stage') == STAGE, 'GPU setup identity differs')
    proof = {'passed': True, 'stage': 'validation_evaluate_gpu', 'identity': job['identity'],
             'requests': len(rows), 'ordered_ids': [r['id'] for r in rows],
             'ack_count': len(acknowledged), 'unique_acked': len({r['request_id'] for r in acknowledged}),
             'pending': 0, 'ack_after_seal': True, 'acknowledged': acknowledged,
             'validation_manifest_sha256': manifest_sha, 'nonce_sha256': nonce_sha,
             'setup_sha256': sha_file(setup), 'raw_validation_a0_persisted': False,
             'gpu_context_release_verified': False,
             'release_scope': 'supervisor must verify worker exit and context release'}
    require(proof['ack_count'] == proof['unique_acked'] == proof['requests'] == 80,
            'Incomplete or duplicate ACK stream')
    guard(); _publish_once(output, _canonical(proof), guard=guard, budget=controller.budget)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    parser.add_argument('--ipc-dir', default=str(IPC))
    parser.add_argument('--host-approval', required=True)
    parser.add_argument('--approval-token', required=True)
    parser.add_argument('--attempt-tag', required=True)
    args = parser.parse_args()
    run(read_json(args.job), job_path=args.job, host_approval=args.host_approval,
        approval_token=args.approval_token, attempt_tag=args.attempt_tag, ipc_dir=args.ipc_dir)


if __name__ == '__main__':
    main()
