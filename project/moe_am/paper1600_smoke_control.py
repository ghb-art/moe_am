"""Launch and independently accept one guarded real 895-slot smoke.

Importing or testing this module never launches a process or changes platform
services. The science output and controller's actual resource-release proof
are distinct files. A failed, revoked, or unverified attempt is never accepted.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import uuid

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .paper_wildchat_supervisor import ROOT, EXECUTION, budget


def _need(ok, message):
    if not ok: raise ValueError(message)


def _path(path, root):
    path = Path(path)
    _need(not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(Path(root).resolve()),
          'Missing, unsafe or out-of-scope receipt: '+str(path))
    return path


def accept(attempt, job_path, *, config_sha256, source_identity):
    """Accept only this worker's actual normal terminal and GPU release."""
    from .paper1600_smoke_ownership import verify_attempt
    from .paper1600_source_manifest import verify
    from .paper1600_smoke_worker import check_old80
    attempt=Path(attempt)
    _need(not attempt.is_symlink() and attempt.is_dir()
          and attempt.resolve().is_relative_to((EXECUTION/'guard'/'attempts').resolve()),
          'Attempt is not owned by this experiment')
    report=_path(ROOT/'smoke'/'complete.json',ROOT)
    cfg=_path(ROOT/'config.json',ROOT)
    _need(sha_file(cfg)==config_sha256 and verify(read_json(cfg))==source_identity,
          'Frozen configuration or complete source identity changed')
    owner=verify_attempt(attempt,job_path,stage='smoke',arm=None,config_sha256=config_sha256,
                         source_identity=source_identity)
    smoke=read_json(report); old80=check_old80()
    _need(smoke.get('schema')=='paper1600-real-smoke-v1' and smoke.get('passed') is True
          and smoke.get('config_sha256')==config_sha256 and smoke.get('source_identity')==source_identity
          and smoke.get('old80_receipt_sha256')==old80['result_sha256']
          and type(smoke.get('request_count')) is int and smoke['request_count']>=2
          and type(smoke.get('nonempty_decode_requests')) is int and smoke['nonempty_decode_requests']>=2
          and all(smoke.get(k) is True for k in ('generation_equal','native_gate_equal',
                    'real_branch_residual_verified','actual_cache_and_input_verified',
                    'expert_slot_engine_closed_in_worker')), 'Real smoke evidence does not match this attempt')
    target=ROOT/'smoke'/'accept.json'
    _need(not target.exists() and not target.is_symlink(), 'A smoke acceptance receipt already exists')
    receipt=dict(schema='paper1600-smoke-owner-accept-v1',passed=True,config_sha256=config_sha256,
        source_identity=source_identity,smoke_sha256=sha_file(report),
        old80_receipt_sha256=old80['result_sha256'],at=now(),**owner)
    budget(1 << 16);atomic_json(target,receipt)
    return receipt


def verify_owner(config_sha256,source_identity):
    """Recheck the exact job, launch, hint, terminal and GPU release."""
    from .paper1600_smoke_ownership import verify_attempt
    from .paper1600_source_manifest import verify
    from .paper1600_smoke_worker import check_old80
    cfg=_path(ROOT/'config.json',ROOT)
    _need(sha_file(cfg)==config_sha256 and verify(read_json(cfg))==source_identity,
          'Frozen configuration or complete source identity changed')
    path=_path(ROOT/'smoke'/'accept.json',ROOT);receipt=read_json(path)
    report=_path(ROOT/'smoke'/'complete.json',ROOT);smoke=read_json(report);old80=check_old80()
    _need(receipt.get('schema')=='paper1600-smoke-owner-accept-v1' and receipt.get('passed') is True
          and receipt.get('config_sha256')==config_sha256 and receipt.get('source_identity')==source_identity
          and receipt.get('smoke_sha256')==sha_file(report) and receipt.get('old80_receipt_sha256')==old80['result_sha256']
          and smoke.get('passed') is True and smoke.get('config_sha256')==config_sha256
          and smoke.get('source_identity')==source_identity and smoke.get('old80_receipt_sha256')==old80['result_sha256'],
          'Native smoke owner does not bind this result')
    owner=verify_attempt(receipt.get('attempt',''),receipt.get('job_path',''),stage='smoke',arm=None,
                         config_sha256=config_sha256,source_identity=source_identity)
    _need(all(receipt.get(k)==v for k,v in owner.items()),'Native smoke owner evidence changed')
    return receipt


def worker(job):
    """Run only in the guarded experiment container, with one CPU thread."""
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads':1})
    import gc
    import torch
    torch.set_num_threads(1)
    from .paper1600_smoke_worker import run
    run(job, lambda:check_lease(job['lease_path']))
    gc.collect();torch.cuda.synchronize();check_lease(job['lease_path'])
    budget(1 << 14)
    atomic_json(job['completion_hint'],dict(nonce=job['attempt_nonce'],identity=job['identity'],
                                            stage='smoke',resources_closed=True,at=now()))


def launch():
    """Wait under the original platform monitor and start one GPU container."""
    from .paper1600_source_manifest import verify
    from .paper1600_smoke_worker import REVISION,MODEL,check_old80
    from .history_prediction import configure
    from .paper_wildchat_supervisor import guarded_budget
    from .rolling_exit import installed as exit_control
    cfg=_path(ROOT/'config.json',ROOT);config=read_json(cfg);config_sha=sha_file(cfg)
    _need(config.get('model_revision')==REVISION,'Unexpected model revision')
    source_identity=verify(config);check_old80();budget(0)
    for name in ('complete.json','accept.json'):
        path=ROOT/'smoke'/name
        _need(not path.exists() and not path.is_symlink(),
              'Prior smoke artifact requires review; do not restart or overwrite')
    identity=digest({'stage':'smoke','config_sha256':config_sha,'source_identity':source_identity})
    nonce=uuid.uuid4().hex; hint=EXECUTION/'tmp'/('smoke_done_'+nonce+'.json')
    with guarded_budget() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        job=dict(stage='smoke',threads=1,model_revision=REVISION,model_path=MODEL,
            config_path=str(cfg),config_sha256=config_sha,identity=identity,
            lease_path=str(monitor.path),attempt_nonce=nonce,completion_hint=str(hint))
        job_path=EXECUTION/'tmp'/('smoke_job_'+nonce+'.json');budget(1 << 16);atomic_json(job_path,job)
        with exit_control(guard,EXECUTION/('smoke_exit_'+nonce+'.json'),
                          lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                          nonce=nonce,identity=identity,stage='smoke'):
            attempt=guard.run_gpu_container(monitor,['python3','-m','moe_am.paper1600_smoke_control',
                                            'worker','--job',str(job_path)],label='paper1600-smoke')
    return accept(attempt,job_path,config_sha256=config_sha,source_identity=source_identity)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('launch','worker'))
    parser.add_argument('--job');args=parser.parse_args()
    if args.command=='worker':
        if not args.job:raise SystemExit('Missing admitted worker job')
        from .common import BusinessBusy
        try:worker(read_json(args.job))
        except BusinessBusy:raise SystemExit(75)
    else:
        import json
        print(json.dumps(launch(),ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
