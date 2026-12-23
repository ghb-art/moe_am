"""Evidence-bound v3 profiling using the unchanged 13G v2 worker.

The controller launches this in a dedicated GPU worker.  Only module globals
in *this process* are rebound, so the original worker writes to a separate
v3 result tree. No old source, result, receipt or platform service is edited.
Both an independently audited v2 request panel and a successful guarded v3
microbenchmark are required before any real-model profile can start.
"""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path

from .common import atomic_json, check_lease, now, read_json, sha_file

ROOT=Path('/opt/moe/data/results/deepseek_gamma_13g_micro_v3')
EXECUTION=Path('/opt/moe/data/execution/deepseek_gamma_13g_micro_v3')
PROJECT=Path('/opt/moe/project')
REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
PROFILE_PROTOCOL={'request_id':'gsm8k:test:642','max_new_tokens':9,
    'arms':['Pure','A-S','B-S','B-A','B-C'],
    'scope':'independent cold-LRU run, profiling only; no reuse of prior 32G overlap'}


def _checked(path, expected=None):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or (expected is not None and sha_file(path)!=expected):
        raise ValueError('Missing, unsafe or changed artifact: '+str(path))
    return path


def _valid_sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def validate_job(job,*,root=ROOT,execution=EXECUTION):
    if (not isinstance(job,dict) or job.get('stage')!='profile' or job.get('gpu') is not True
            or job.get('model_revision')!=REVISION or not job.get('identity') or not job.get('lease_path')
            or not job.get('model_path') or Path(job.get('output_dir','')).resolve()!=Path(root).resolve()
            or Path(job.get('execution_dir','')).resolve()!=Path(execution).resolve()
            or Path(job.get('run_config_path','')).resolve()!=(Path(root)/'system_config.json').resolve()
            or Path(root).is_symlink() or Path(execution).is_symlink()):
        raise ValueError('Expected v3 profile job under the guarded namespace')
    return True


def validate_config(job,config):
    plan=config.get('memory_plan',{})
    if (config.get('identity')!=job['identity'] or config.get('model_revision')!=REVISION
            or Path(config.get('model_path','')).resolve()!=Path(job['model_path']).resolve()
            or config.get('profile_protocol')!=PROFILE_PROTOCOL
            or plan.get('total_gpu_sampled_target_bytes')!=13_000_000_000
            or plan.get('allocator_limit_bytes')!=11_000_000_000
            or plan.get('external_context_reserve_bytes')!=2_000_000_000
            or plan.get('expert_slots')!=256 or plan.get('hard_process_limit') is not False):
        raise ValueError('Frozen v3 profile or sampled memory policy differs')
    return True


def require_uncommitted_profile(*,root=ROOT):
    """Never promote a prior unguarded worker completion on a fresh attempt."""
    marker=Path(root)/'profile'/'complete.json'
    if marker.exists() or marker.is_symlink():
        raise RuntimeError('Prior profile completion requires its own verified controller receipt; do not rerun the worker')
    return True


def verify_micro(identity,*,root=ROOT,execution=EXECUTION,stage_verifier=None):
    """Require worker, controller, guard completion and GPU release evidence."""
    root,execution=Path(root),Path(execution)
    if stage_verifier is None:
        from .gamma_13g_system_v3 import verify_stage as stage_verifier
    stage=stage_verifier('micro',identity)
    if not isinstance(stage,dict) or stage.get('passed') is not True or stage.get('identity')!=identity:
        raise ValueError('v3 micro worker did not pass')
    marker=_checked(root/'micro'/'complete.json')
    receipt_path=_checked(root/'receipts'/'micro.json');receipt=read_json(receipt_path)
    if (receipt.get('passed') is not True or receipt.get('stage')!='micro'
            or receipt.get('identity')!=identity or receipt.get('stage_sha256')!=sha_file(marker)
            or not _valid_sha(receipt.get('attempt_sha256')) or not _valid_sha(receipt.get('release_sha256'))):
        raise ValueError('Micro controller receipt differs')
    attempt=Path(receipt.get('attempt',''))
    if (attempt.is_symlink() or not attempt.is_dir()
            or not attempt.resolve().is_relative_to((execution/'guard'/'attempts').resolve())):
        raise ValueError('Unsafe micro guarded attempt')
    completed=read_json(_checked(attempt/'complete.json',receipt.get('attempt_sha256')))
    release=read_json(_checked(attempt/'release.json',receipt.get('release_sha256')))
    if (completed.get('passed') is not True or completed.get('GPU') is not True
            or completed.get('exit_code')!=0 or completed.get('business_revoked') is not False
            or release.get('released') is not True
            or release.get('container_id')!=completed.get('container_id')
            or release.get('name')!=completed.get('container')
            or release.get('gpu_release',{}).get('verified') is not True
            or release.get('gpu_release',{}).get('remaining_owned_gpu')!=[]):
        raise ValueError('Micro guard success or GPU release not verified')
    return {'complete_sha256':sha_file(marker),'controller_receipt_sha256':sha_file(receipt_path),
            'guard_attempt_sha256':sha_file(attempt/'complete.json'),
            'guard_release_sha256':sha_file(attempt/'release.json')}


def verify_v2_request():
    """Keep the v2 guard failure explicit; use only the independent audit."""
    from .gamma_13g_recovery_v2 import RECOVERY, ROOT as V2_ROOT, verify_audit
    result=verify_audit()
    if (not isinstance(result,dict) or result.get('passed') is not True
            or result.get('stage')!='request_independent_audit'
            or result.get('checked',{}).get('trials')!=75
            or result.get('checked',{}).get('events')!=96000
            or result.get('host_guard',{}).get('outer_guard_attempt_passed') is not False):
        raise ValueError('Independent v2 request audit is incomplete')
    return {'audit_sha256':sha_file(_checked(RECOVERY/'request_audit.json')),
            'worker_complete_sha256':sha_file(_checked(V2_ROOT/'request'/'complete.json')),
            'v2_identity':result['identity'],
            'scope':'independent request audit passed; original outer guard remains failed'}


def verify_profile_contract(job,request,micro,*,root=ROOT,project=PROJECT):
    """Bind the later profile sources/tests without rewriting the micro identity."""
    root,project=Path(root),Path(project)
    record=read_json(_checked(root/'receipts'/'profile_contracts.json'))
    sources=record.get('sources')
    if (record.get('passed') is not True or record.get('identity')!=job['identity']
            or record.get('skipped')!=0 or type(record.get('tests')) is not int or record['tests']<1
            or record.get('config_sha256')!=sha_file(_checked(job['run_config_path']))
            or record.get('v2_request_audit_sha256')!=request['audit_sha256']
            or record.get('micro_complete_sha256')!=micro['complete_sha256']
            or record.get('micro_controller_receipt_sha256')!=micro['controller_receipt_sha256']
            or not isinstance(sources,dict)
            or not {'moe_am/gamma_13g_profile_v3.py','tests/test_gamma_13g_profile_v3.py'}.issubset(sources)
            or not _valid_sha(record.get('test_log_sha256'))):
        raise ValueError('Profile-only contract does not bind prerequisites and source identity')
    for rel,digest in sources.items():
        if not isinstance(rel,str) or Path(rel).is_absolute() or not _valid_sha(digest):
            raise ValueError('Unsafe profile source path or digest')
        src=project/rel;snapshot=root/'profile_source_snapshot'/rel
        if (not src.resolve().is_relative_to(project.resolve())
                or not snapshot.resolve().is_relative_to((root/'profile_source_snapshot').resolve())):
            raise ValueError('Profile source escapes its allowed root')
        _checked(src,digest);_checked(snapshot,digest)
    _checked(record.get('test_log',''),record.get('test_log_sha256'))
    return {'contract_sha256':sha_file(root/'receipts'/'profile_contracts.json'),
            'sources':sources,'tests':record['tests']}


@contextmanager
def isolated_v2_namespace(worker,guard,*,identity,request_evidence,root=ROOT,execution=EXECUTION):
    """Borrow the audited v2 implementation without changing its files."""
    old=(worker.ROOT,worker.EXECUTION,worker._previous,guard.OUTPUT,guard.EXECUTION)
    if (old[0].name!='deepseek_gamma_13g_system_v2' or old[1].name!='deepseek_gamma_13g_system_v2'
            or old[3].name!=old[0].name or old[4].name!=old[1].name):
        raise RuntimeError('Unexpected original v2 namespace')
    previous=old[2]
    def gated_previous(stage,asked_identity):
        if stage=='request':
            if asked_identity!=identity or not request_evidence.get('audit_sha256'):
                raise ValueError('Unverified external request prerequisite')
            return {'passed':True,'identity':identity,'stage':'request',
                    'independent_v2_audit_sha256':request_evidence['audit_sha256']}
        return previous(stage,asked_identity)
    try:
        worker.ROOT,worker.EXECUTION,worker._previous=Path(root),Path(execution),gated_previous
        guard.OUTPUT,guard.EXECUTION=Path(root),Path(execution)
        yield
    finally:
        worker.ROOT,worker.EXECUTION,worker._previous,guard.OUTPUT,guard.EXECUTION=old


def run(job):
    validate_job(job);check_lease(job['lease_path'])
    require_uncommitted_profile()
    config_path=_checked(job['run_config_path']);config=read_json(config_path);validate_config(job,config)
    contract=read_json(_checked(ROOT/'receipts'/'contracts.json'))
    if (contract.get('passed') is not True or contract.get('identity')!=job['identity']
            or contract.get('config_sha256')!=sha_file(config_path)):
        raise ValueError('v3 source/config contract is not bound')
    request=verify_v2_request();micro=verify_micro(job['identity'])
    profile_contract=verify_profile_contract(job,request,micro)
    from . import gamma_13g_experiment_v2 as worker
    from . import gamma_13g_guard_v2 as guard
    evidence={'request_audit':request,'micro':micro,'profile_contract':profile_contract,
        'source_sha256':{'adapter':sha_file(__file__),'v2_worker':sha_file(worker.__file__),
                         'v2_guard':sha_file(guard.__file__)},
        'scope':'v3 profile; unchanged v2 256-slot cold demand LRU, real model and observers; v2 request guard failure remains documented',
        'identity':job['identity']}
    with isolated_v2_namespace(worker,guard,identity=job['identity'],request_evidence=request):
        result=worker.run(job)
        if (not isinstance(result,dict) or result.get('passed') is not True
                or result.get('stage')!='profile' or result.get('identity')!=job['identity']):
            raise ValueError('Borrowed profile worker did not pass')
        relative=Path(result.get('attempt',''))
        if relative.is_absolute() or not (ROOT/relative).resolve().is_relative_to((ROOT/'profile'/'attempts').resolve()):
            raise ValueError('Unsafe borrowed worker attempt')
        path=ROOT/relative/'v3_prerequisite_evidence.json'
        if path.exists():raise FileExistsError('Refuse to replace bridge evidence')
        guard.run_budget(additional=1<<20);check_lease(job['lease_path'])
        evidence['completed_at']=now();atomic_json(path,evidence)
        updated={**result,'outputs':{**result['outputs'],str(path.relative_to(ROOT)):sha_file(path)}}
        check_lease(job['lease_path']);atomic_json(ROOT/'profile'/'complete.json',updated)
        return updated
