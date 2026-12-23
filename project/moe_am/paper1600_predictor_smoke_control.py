"""Guarded one-arm real predictor smoke and independent owner acceptance."""
from __future__ import annotations
import argparse
from pathlib import Path
import uuid

from .common import atomic_json,check_lease,digest,now,read_json,sha_file
from .paper_wildchat_supervisor import ROOT,EXECUTION,budget


def _need(ok,message):
    if not ok:raise ValueError(message)


def _file(path,root):
    path=Path(path)
    _need(not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(Path(root).resolve()),
          'Missing or unsafe receipt: '+str(path))
    return path


def _validate_output(arm,config_sha,source_identity):
    from .paper1600_reference_worker import verify_smoke_owner
    from .paper1600_smoke_worker import check_old80,REVISION
    path=_file(ROOT/'smoke_predictor'/arm/'complete.json',ROOT)
    native_path=_file(ROOT/'smoke'/'complete.json',ROOT)
    native=read_json(native_path);verify_smoke_owner(native,config_sha,source_identity)
    old=check_old80();value=read_json(path)
    _need(value.get('schema')=='paper1600-predictor-smoke-v1' and value.get('passed') is True
          and value.get('arm')==arm and value.get('model_revision')==REVISION and value.get('config_sha256')==config_sha
          and value.get('source_identity')==source_identity and value.get('native_smoke_sha256')==sha_file(native_path)
          and value.get('old80_receipt_sha256')==old['result_sha256']
          and value.get('prediction_and_native_audit_passed') is True
          and value.get('expert_slot_engine_closed_in_worker') is True,
          'Predictor smoke content or native predecessor differs')
    rows=value.get('requests');_need(isinstance(rows,list) and 2<=len(rows)<=8 and value.get('request_count')==len(rows)
          and value.get('nonempty_decode_requests')==sum(type(x.get('decode_steps')) is int and x['decode_steps']>0 for x in rows)
          and value['nonempty_decode_requests']>=2, 'Predictor smoke request coverage differs')
    _need([x.get('id') for x in rows]==[x.get('id') for x in native.get('requests',[])],
          'Predictor smoke inputs differ from accepted native smoke')
    for row, prior in zip(rows,native['requests']):
        n=row.get('decode_steps');audit=row.get('audit',{})
        _need(type(n) is int and 0<=n<=8 and row.get('prediction_events')==n*26
              and n==prior.get('decode_steps') and row.get('generated_token_ids')==prior.get('generated_token_ids')
              and row.get('stop_reason')==prior.get('stop_reason')
              and row.get('exact_candidate_state_ids_and_native_outputs') is True and audit.get('passed') is True
              and audit.get('decode_steps_audited')==n and audit.get('full_decode_steps')==n
              and audit.get('prediction_state_hash_checks')==n*26 and audit.get('full_request_executed') is True,
              'Predictor smoke event coverage differs')
        if arm=='local':
            _need(isinstance(row.get('lru64_history_sha256'),str) and len(row['lru64_history_sha256'])==64,
                  'Local smoke has no real fine-cache comparison')
    sample=value.get('sampled_gpu',{})
    _need(type(sample.get('sampled_peak_bytes')) is int and sample['sampled_peak_bytes']<=24_000_000_000
          and type(sample.get('samples')) is int and sample['samples']>0, 'Invalid sampled GPU evidence')
    return value,path


def accept(arm,attempt,job_path,*,config_sha256,source_identity):
    from .paper1600_source_manifest import verify
    from .paper1600_smoke_ownership import verify_attempt
    _need(arm in ('local','fate'),'Invalid predictor arm')
    attempt=Path(attempt)
    _need(not attempt.is_symlink() and attempt.is_dir()
          and attempt.resolve().is_relative_to((EXECUTION/'guard'/'attempts').resolve()), 'Foreign attempt')
    cfg=_file(ROOT/'config.json',ROOT)
    _need(sha_file(cfg)==config_sha256 and verify(read_json(cfg))==source_identity,'Frozen source identity changed')
    owner=verify_attempt(attempt,job_path,stage='predictor',arm=arm,config_sha256=config_sha256,
                         source_identity=source_identity)
    value,report=_validate_output(arm,config_sha256,source_identity)
    target=ROOT/'smoke_predictor'/arm/'accept.json'
    _need(not target.exists() and not target.is_symlink(),'Predictor owner receipt already exists')
    receipt=dict(schema='paper1600-predictor-smoke-owner-v1',passed=True,arm=arm,
        config_sha256=config_sha256,source_identity=source_identity,smoke_sha256=sha_file(report),
        native_smoke_sha256=value['native_smoke_sha256'],at=now(),**owner)
    budget(1<<16);atomic_json(target,receipt)
    return receipt


def verify_owner(arm,config_sha256,source_identity):
    """Read-only predecessor check for the reference/system controllers."""
    from .paper1600_smoke_ownership import verify_attempt
    from .paper1600_source_manifest import verify
    _need(arm in ('local','fate'),'Invalid predictor arm')
    cfg=_file(ROOT/'config.json',ROOT)
    _need(sha_file(cfg)==config_sha256 and verify(read_json(cfg))==source_identity,
          'Frozen source identity changed')
    path=_file(ROOT/'smoke_predictor'/arm/'accept.json',ROOT);receipt=read_json(path)
    value,report=_validate_output(arm,config_sha256,source_identity)
    attempt=Path(receipt.get('attempt',''))
    _need(receipt.get('schema')=='paper1600-predictor-smoke-owner-v1' and receipt.get('passed') is True
          and receipt.get('arm')==arm and receipt.get('config_sha256')==config_sha256
          and receipt.get('source_identity')==source_identity and receipt.get('smoke_sha256')==sha_file(report)
          and receipt.get('native_smoke_sha256')==value['native_smoke_sha256']
          and not attempt.is_symlink() and attempt.is_dir()
          and attempt.resolve().is_relative_to((EXECUTION/'guard'/'attempts').resolve()), 'Predictor owner identity differs')
    owner=verify_attempt(attempt,receipt.get('job_path',''),stage='predictor',arm=arm,
                         config_sha256=config_sha256,source_identity=source_identity)
    _need(all(receipt.get(k)==v for k,v in owner.items()),'Predictor owner proof changed')
    return receipt


def worker(job):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads':1})
    import gc
    import torch
    torch.set_num_threads(1)
    from .paper1600_predictor_smoke import run
    run(job,lambda:check_lease(job['lease_path']))
    gc.collect();torch.cuda.synchronize();check_lease(job['lease_path']);budget(1<<14)
    atomic_json(job['completion_hint'],dict(nonce=job['attempt_nonce'],identity=job['identity'],
        stage='predictor-'+job['arm'],resources_closed=True,at=now()))


def launch(arm):
    from .paper1600_source_manifest import verify
    from .paper1600_smoke_worker import MODEL,REVISION,check_old80
    from .paper1600_reference_worker import verify_smoke_owner
    from .history_prediction import configure
    from .paper_wildchat_supervisor import guarded_budget
    from .rolling_exit import installed as exit_control
    _need(arm in ('local','fate'),'Invalid predictor arm')
    cfg=_file(ROOT/'config.json',ROOT);config=read_json(cfg);config_sha=sha_file(cfg);source=verify(config)
    native=read_json(_file(ROOT/'smoke'/'complete.json',ROOT))
    verify_smoke_owner(native,config_sha,source);check_old80()
    for name in ('complete.json','accept.json'):
        p=ROOT/'smoke_predictor'/arm/name
        _need(not p.exists() and not p.is_symlink(),'Prior predictor smoke needs manual review')
    ident=digest({'stage':'predictor-smoke','arm':arm,'config_sha256':config_sha,'source_identity':source})
    nonce=uuid.uuid4().hex;hint=EXECUTION/'tmp'/('predictor_'+arm+'_done_'+nonce+'.json')
    with guarded_budget() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        job=dict(stage='predictor-'+arm,arm=arm,threads=1,model_revision=REVISION,model_path=MODEL,
                 config_path=str(cfg),config_sha256=config_sha,identity=ident,lease_path=str(monitor.path),
                 attempt_nonce=nonce,completion_hint=str(hint))
        # Full independent input reconstruction is performed inside the
        # resource-limited worker, before it assembles or allocates the model.
        path=EXECUTION/'tmp'/('predictor_'+arm+'_job_'+nonce+'.json');budget(1<<16);atomic_json(path,job)
        with exit_control(guard,EXECUTION/('predictor_'+arm+'_exit_'+nonce+'.json'),
                          lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,nonce=nonce,
                          identity=ident,stage='predictor-'+arm):
            attempt=guard.run_gpu_container(monitor,['python3','-m','moe_am.paper1600_predictor_smoke_control',
                'worker','--job',str(path)],label='paper1600-predictor-'+arm)
    return accept(arm,attempt,path,config_sha256=config_sha,source_identity=source)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('launch','worker'))
    p.add_argument('--arm',choices=('local','fate'));p.add_argument('--job');args=p.parse_args()
    if args.command=='worker':
        if not args.job:raise SystemExit('Missing admitted worker job')
        from .common import BusinessBusy
        try:worker(read_json(args.job))
        except BusinessBusy:raise SystemExit(75)
    else:
        if not args.arm:raise SystemExit('Choose a predictor arm')
        import json
        print(json.dumps(launch(args.arm),ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
