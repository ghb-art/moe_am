"""Build, but do not launch, two guarded Docker owners and a shared IPC.

Production integration is deliberately disabled. The factory does not alter
site, create containers, start workers, or claim that resources were released.
The caller must provide the original monitor and keep the shared GPU lock for
the entire lifecycle. Durable marker recovery/finalization remains required.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import uuid

from . import guard
from . import gamma_async_guard as original
from .coarse1000_layer1_docker_adapter import DockerOwner, FileIPC, build_commands, global_experiment_lock
from .coarse1000_layer1_dual_intent import DualIntent
from .common import sha_file

FACTORY_PRODUCTION_READY = False
IPC_PATH='/run/moe-am-ipc'


class CoordinatedIPC(FileIPC):
    """Start persistent dual-owner barrier only inside the supervisor lock."""
    def __init__(self,*args,intent,**kwargs):
        super().__init__(*args,**kwargs);self.intent=intent
    def prepare(self,identity):
        self.guard();self.intent.begin();self.guard()
        super().prepare(identity)


def build(*, monitor, job_path, result_root, execution_root, attempt_dir, ipc_dir,
          rows, manifest_sha256, signals, allowed, budget, snapshot, log, seal=None, verify_final=None,
          id_factory=lambda:uuid.uuid4().hex):
    """Construct dependency objects; no Docker create/start is performed.

    The caller pre-creates the private temporary IPC directory and a unique
    experiment attempt directory. `seal` must be a future independently audited
    durable stage finalizer; this function does not remove the in-flight marker.
    """
    root=Path(result_root).resolve(strict=True)
    execution=Path(execution_root).resolve(strict=True)
    attempt=Path(attempt_dir).resolve(strict=True)
    job=Path(job_path).resolve(strict=True)
    if (Path(attempt_dir).is_symlink() or not attempt.is_dir()
            or not attempt.is_relative_to(execution/'guard'/'attempts')
            or Path(job_path).is_symlink() or not job.is_file()
            or not job.is_relative_to(execution/'jobs')):
        raise ValueError('Attempt and job must be in their exact experiment trees')
    if Path(getattr(monitor,'gamma_execution','')).resolve()!=execution:
        raise ValueError('Monitor execution namespace differs')
    job_data=json.loads(job.read_text())
    identity=job_data.get('identity')
    if (job_data.get('stage')!='validation_evaluate' or not isinstance(identity,str)
            or re.fullmatch('[0-9a-f]{64}',identity) is None
            or job_data.get('output_dir')!=str(root) or job_data.get('execution_dir')!=str(execution)
            or job_data.get('lease_path')!=str(monitor.path)):
        raise ValueError('Combined validation job binding differs')
    if (not isinstance(rows,list) or len(rows)!=80 or len({row.get('id') for row in rows})!=80
            or any(not isinstance(row.get('id'),str) or not row['id'] for row in rows)
            or not isinstance(manifest_sha256,str) or re.fullmatch('[0-9a-f]{64}',manifest_sha256) is None):
        raise ValueError('Fixed ordered validation manifest is invalid')
    if not all(callable(x) for x in (allowed,budget,snapshot)) or (seal is not None and not callable(seal)):
        raise ValueError('Admission, budget, identity and seal callbacks are mandatory')
    budget()
    if snapshot(identity) is not True:raise RuntimeError('Frozen source binding differs')
    # Refuse old unknown experiments before even constructing the pair.
    original._assert_no_inflight(execution)
    tags=[id_factory() for _ in range(4)]
    if len(set(tags))!=4 or any(not isinstance(t,str) or re.fullmatch('[0-9a-f]{32}',t) is None for t in tags):
        raise ValueError('Four distinct opaque owner identifiers are required')
    cpu_tag,gpu_tag,cpu_token,gpu_token=tags
    cpu_name='moe-am-cpu-'+cpu_tag;gpu_name='moe-am-gpu-'+gpu_tag
    cpu_approval=attempt/'cpu_approval.json';gpu_approval=attempt/'gpu_approval.json'
    if cpu_approval.exists() or gpu_approval.exists():raise RuntimeError('Stale owner approval exists')
    cpu_argv=['python3','-m','moe_am.coarse1000_layer1_eval_worker','--job',str(job),'--ipc-dir',IPC_PATH]
    gpu_argv=['python3','-m','moe_am.coarse1000_layer1_producer','--job',str(job),'--ipc-dir',IPC_PATH,
              '--host-approval',str(gpu_approval),'--approval-token',gpu_token,'--attempt-tag',gpu_tag]
    gpu_cmd,cpu_cmd=build_commands(monitor,gpu_argv,cpu_argv,
        gpu_name=gpu_name,gpu_tag=gpu_tag,gpu_token=gpu_token,gpu_approval=gpu_approval,
        cpu_name=cpu_name,cpu_tag=cpu_tag,cpu_token=cpu_token,cpu_approval=cpu_approval,
        ipc_directory=ipc_dir)
    ledger=DualIntent(execution,identity=identity,cpu_name=cpu_name,cpu_tag=cpu_tag,
                      gpu_name=gpu_name,gpu_tag=gpu_tag)
    cpu=DockerOwner(name=cpu_name,tag=cpu_tag,token=cpu_token,command=cpu_cmd,approval=cpu_approval,
                    gpu=False,signals=signals,intent=ledger.record,log=log,allowed=allowed)
    gpu=DockerOwner(name=gpu_name,tag=gpu_tag,token=gpu_token,command=gpu_cmd,approval=gpu_approval,
                    gpu=True,signals=signals,intent=ledger.record,log=log,allowed=allowed,
                    approval_binding={'identity':identity,'job_sha256':sha_file(job),
                                      'stage':'validation_evaluate'})
    ipc=CoordinatedIPC(directory=ipc_dir,root=root,rows=rows,manifest_sha256=manifest_sha256,
                       guard_callback=allowed_check(allowed,budget),intent=ledger)
    if seal is None:
        from .coarse1000_layer1_dual_seal import make_sealer
        if not callable(verify_final):raise ValueError('Dual completion readback verifier is mandatory')
        def seal_check(additional):
            if allowed() is not True:raise RuntimeError('Platform lease unavailable')
            budget(additional)
        seal=make_sealer(root=root,execution=execution,attempt=attempt,owners={'cpu':cpu,'gpu':gpu},
                         rows=rows,manifest_sha256=manifest_sha256,check=seal_check,
                         snapshot=snapshot,verify_final=verify_final)
    return dict(lock=global_experiment_lock(allowed),monitor=monitor,allowed=allowed,cpu=cpu,gpu=gpu,
                ipc=ipc,identity=identity,expected_ids=[row['id'] for row in rows],budget=budget,
                snapshot=snapshot,seal=seal),ledger


def allowed_check(allowed,budget):
    def check():
        from .coarse1000_layer1_dual_supervisor import PlatformRevoked
        try:admitted=allowed()
        except Exception as exc:raise PlatformRevoked('Platform lease unavailable') from exc
        if admitted is not True:raise PlatformRevoked('Platform lease unavailable')
        budget()
    return check


def run(**kwargs):
    """No production launch until full controller, cleanup and image audit pass."""
    if FACTORY_PRODUCTION_READY is not True:
        raise RuntimeError('Dual Docker factory production integration is not enabled')
    if kwargs.get('seal') is not None:
        raise RuntimeError('Production execution cannot inject a substitute sealer')
    from . import coarse1000_layer1_dual_recovery as recovery
    if recovery.RECOVERY_PRODUCTION_READY is not True:
        raise RuntimeError('Dual recovery is not certified; no workers started')
    from .coarse1000_layer1_dual_supervisor import run_guarded
    specification,ledger=build(**kwargs)
    result=run_guarded(**specification)
    if not isinstance(result,dict) or result.get('passed') is not True:
        raise RuntimeError('Dual workers were not verified')
    # The supervisor's source-bound receipt exists, but the in-flight barrier
    # stays in place until a fresh, separately guarded exact-owner/NVML audit.
    from .coarse1000_layer1_recovery_probe import RecoveryProbe
    from .common import sha_file
    allowed,budget,snapshot=kwargs['allowed'],kwargs['budget'],kwargs['snapshot']
    check=allowed_check(allowed,budget);check()
    marker=ledger.snapshot();marker_sha=sha_file(ledger.path)
    owners={k:{field:marker['owners'][k].get(field) for field in ('name','attempt_tag','container_id')}
            for k in ('cpu','gpu')}
    directory=Path(kwargs['execution_root'])/'recovery'
    if directory.is_symlink():raise RuntimeError('Unsafe recovery directory')
    budget(65536);directory.mkdir(parents=True,exist_ok=True)
    probe=RecoveryProbe(marker=marker,guard=check)
    recovered=recovery.recover(execution=kwargs['execution_root'],recovery_dir=directory,
        identity=specification['identity'],expected_owners=owners,expected_marker_sha256=marker_sha,
        lock=global_experiment_lock(allowed),allowed=allowed,budget=budget,verify_current=probe,
        mode='sealed_success',verify_sealed=lambda identity,_sha: snapshot(identity) is True
            and kwargs['verify_final'](identity) is True)
    if not isinstance(recovered,dict) or recovered.get('passed') is not True:
        raise RuntimeError('Dual resource release recovery not verified')
    return result
