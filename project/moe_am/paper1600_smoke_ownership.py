"""Bind a smoke result to its own real job, launch, hint, and GPU release."""
from __future__ import annotations
from pathlib import Path

from .common import digest,read_json,sha_file
from .paper_wildchat_supervisor import EXECUTION


def _need(ok,message):
    if not ok:raise ValueError(message)


def _file(path,root):
    p=Path(path)
    _need(not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(Path(root).resolve()),
          'Missing or unsafe smoke owner evidence: '+str(p))
    return p


def verify_attempt(attempt,job_path,*,stage,arm,config_sha256,source_identity):
    """Actual terminal/release is checked before returning any owner fields."""
    from .paper1600_run_control import _attempt
    if stage=='smoke':
        _need(arm is None,'Native smoke has no predictor arm')
        identity=digest({'stage':'smoke','config_sha256':config_sha256,'source_identity':source_identity})
        module='moe_am.paper1600_smoke_control'
    elif stage=='predictor' and arm in ('local','fate'):
        identity=digest({'stage':'predictor-smoke','arm':arm,'config_sha256':config_sha256,'source_identity':source_identity})
        module='moe_am.paper1600_predictor_smoke_control'
    else:raise ValueError('Invalid smoke owner stage')
    job_path=_file(job_path,EXECUTION/'tmp');job=read_json(job_path)
    expected_stage='smoke' if stage=='smoke' else 'predictor-'+arm
    _need(job.get('stage')==expected_stage and job.get('identity')==identity
          and job.get('config_sha256')==config_sha256 and (stage=='smoke' or job.get('arm')==arm)
          and isinstance(job.get('attempt_nonce'),str) and len(job['attempt_nonce'])==32,
          'Smoke job is not bound to its frozen config/stage/nonce')
    attempt=Path(attempt); proof=_attempt(attempt,job_path)
    launch=read_json(_file(attempt/'launch.json',attempt));argv=launch.get('argv')
    _need(isinstance(argv,list) and any(argv[i:i+3]==['-m',module,'worker'] for i in range(len(argv)-2))
          and any(argv[i:i+2]==['--job',str(job_path)] for i in range(len(argv)-1)),
          'Actual container command does not run this smoke job')
    hint_path=_file(job.get('completion_hint',''),EXECUTION/'tmp'); hint=read_json(hint_path)
    _need(hint.get('nonce')==job['attempt_nonce'] and hint.get('identity')==identity
          and hint.get('stage')==expected_stage and hint.get('resources_closed') is True,
          'Smoke completion hint is absent, stale or foreign')
    proof['worker.log']=sha_file(_file(attempt/'worker.log',attempt))
    return dict(attempt=str(attempt),attempt_sha256=proof,job_path=str(job_path),
                job_sha256=sha_file(job_path),worker_hint_path=str(hint_path),
                worker_hint_sha256=sha_file(hint_path),
                terminal_json_sha256=proof['terminal.json'],release_json_sha256=proof['release.json'],
                complete_json_sha256=proof['complete.json'])
