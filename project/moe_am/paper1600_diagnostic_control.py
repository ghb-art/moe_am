"""Guarded independent real readiness/audit streams, one worker per arm.

This controller is separate from formal timing. It admits no work on import;
its per-arm owner receipt exists only after the exact container terminates and
GPU release and every committed diagnostic record have been independently
verified. Short profiling is a separate, currently unimplemented stage.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import uuid

from .common import atomic_json,check_lease,digest,now,read_json,sha_file
from .paper_wildchat_supervisor import ROOT,EXECUTION,budget

ARMS=('demand','local','fate')


def _need(ok,message):
    if not ok:raise ValueError(message)


def stage_for(arm):
    _need(arm in ARMS,'Unknown diagnostic arm')
    return dict(id='diagnostic_'+arm,kind='diagnostic',scope='ablation16',
                arm=arm,run_id='diagnostic',cold=False)


def _validate_diagnostic(diag,steps,arm):
    _need(type(steps) is int and 0<=steps<=64 and arm in ARMS and isinstance(diag,dict),
          'Invalid diagnostic geometry')
    audit=diag.get('audit',{});n=min(steps,8);native=audit.get('native',{})
    expected={k:n*(27 if k in ('a','ffn') else 26) for k in ('a','ffn','residual','logits','weights','ids')}
    extra={'embedding':n,'z0':n,'source_norm':n*26,'input_ids':n}
    _need(audit.get('passed') is True and audit.get('decode_steps_audited')==n
          and audit.get('full_decode_steps')==steps and audit.get('full_request_executed') is True
          and audit.get('prediction_state_hash_checks')==(0 if arm=='demand' else n*26)
          and native.get('native_fields')==expected and native.get('additional_fields')==extra,
          'Bitwise native/prediction audit coverage differs')
    if arm=='local':
        _need(audit.get('first_layer_input_checks')==n*3 and audit.get('incremental_residual_checks')==n*25,
              'Local first-layer/incremental audit coverage differs')
    readiness=diag.get('readiness',{})
    checks=readiness.get('checkpoints');native_rows=readiness.get('native');copies=readiness.get('copies')
    predictions=readiness.get('predictions')
    _need(readiness.get('passed') is True and readiness.get('diagnostic_only') is True
          and readiness.get('synchronization_used') is False and readiness.get('steps')==steps
          and isinstance(checks,list) and len(checks)==steps*25
          and isinstance(native_rows,list) and len(native_rows)==steps*25*6
          and isinstance(predictions,list) and len(predictions)==(0 if arm=='demand' else steps*25*6) and isinstance(copies,list)
          and len(copies)==readiness.get('physical_prefetch_copies')
          and readiness.get('actual_selection_used_for_copy_classification') is False,
          'Readiness checkpoint/copy coverage differs')
    if arm=='demand':
        _need(not copies and readiness.get('physical_prefetch_copies')==0,
              'Demand diagnostic must not invent prediction readiness')
    _need(all(row.get('status') in ('ready','incomplete','lost','unknown') for row in copies),
          'Unknown physical-copy readiness status')
    expected={(t,layer) for t in range(steps) for layer in range(2,27)}
    coordinates={(x.get('step'),x.get('layer')):x for x in checks}
    _need(len(coordinates)==len(checks) and set(coordinates)==expected,
          'Readiness checkpoint coordinates are incomplete or duplicated')
    valid_status=('cached_ready','transfer_inflight','queued_or_missing','evicted_after_completed','unknown')
    ranked={(x.get('step'),x.get('layer'),x.get('rank')):x for x in native_rows}
    _need(len(ranked)==len(native_rows) and set(ranked)=={(t,l,r) for t,l in expected for r in range(1,7)},
          'Native expert readiness coordinates are incomplete or duplicated')
    for (t,layer),check in coordinates.items():
        ids=check.get('actual_ids')
        _need(isinstance(ids,list) and len(ids)==6 and len(set(ids))==6,
              'Native readiness checkpoint has invalid expert IDs')
        rows=[ranked[t,layer,r] for r in range(1,7)]
        _need(all(row.get('expert')==ids[i] and row.get('status') in valid_status for i,row in enumerate(rows))
              and check.get('all_native_six_ready') is all(row['status']=='cached_ready' for row in rows),
              'Native expert readiness does not match its checkpoint')
    copy_ids=[row.get('physical_copy_id') for row in copies]
    _need(all(type(i) is int and i>=0 for i in copy_ids) and len(set(copy_ids))==len(copy_ids),
          'Physical copy IDs are invalid or duplicated')


def _artifact(stage,context):
    from . import paper1600_run_control as control,paper1600_stream as stream
    from .paper1600_diagnostic_worker import _function
    original=control._system_artifact
    clone=_function(original,[("root=ROOT/'system'/stage['scope']/stage['run_id']/stage['arm']",
                                "root=ROOT/'diagnostics'/stage['scope']/stage['run_id']/stage['arm']",1)])
    result=clone(stage,context)
    rows,_=control._rows('ablation16',context)
    root=ROOT/'diagnostics'/'ablation16'/stage['run_id']/stage['arm']
    cfg=read_json(control._file(root/'stream.json',ROOT))
    for start in range(0,len(rows),80):
        folder=stream._block_path(root,start,len(rows))
        commit=stream._read_completed(folder,cfg['identity'],start,rows[start:start+80])
        _need(commit is not None,'Diagnostic block is not committed')
        for index in range(start,min(start+80,len(rows))):
            name='requests/%04d/diagnostic.json.gz'%index
            _need(name in commit['files'],'Diagnostic was not sealed with its request')
            with gzip.open(control._file(folder/name,ROOT),'rb') as source:
                body=source.read((32<<20)+1)
            _need(len(body)<=32<<20,'Diagnostic request is oversized')
            diag=json.loads(body);summary=read_json(control._file(folder/('requests/%04d/summary.json'%index),ROOT))
            _validate_diagnostic(diag,summary.get('decode_steps'),stage['arm'])
    return result


def accept(arm,context,attempt,job_path):
    from . import paper1600_run_control as control
    stage=stage_for(arm);job_path=Path(job_path)
    job=read_json(control._file(job_path,EXECUTION))
    expected=control.make_job(stage,context,job.get('lease_path',''))
    _need(job.get('controller_stage')==stage and all(job.get(k)==v for k,v in expected.items())
          and job.get('identity')==digest({'stage':stage,'config':context['config_sha256'],
                                           'source':context['source_identity']}),
          'Diagnostic job differs from frozen stage')
    proof=control._attempt(attempt,job_path);artifact=_artifact(stage,context)
    hint=control._file(job.get('completion_hint',''),EXECUTION/'tmp'); h=read_json(hint)
    _need(h.get('nonce')==job.get('attempt_nonce') and h.get('identity')==job['identity']
          and h.get('stage')==stage['id'] and h.get('kind')=='diagnostic' and h.get('resources_closed') is True
          and h.get('reference_scope')=='ablation16' and h.get('stream_id')==job['stream_id']
          and h.get('arm')==arm and h.get('completed')==16, 'Diagnostic worker hint differs')
    proof['worker.log']=sha_file(control._file(Path(attempt)/'worker.log',attempt))
    receipt=dict(schema='paper1600-stream-owner-v1',stage=stage,config_sha256=context['config_sha256'],
        source_identity=context['source_identity'],evaluation_sha256=context['evaluation']['evaluation_sha256'],
        reference_scope='ablation16',stream_id=job['stream_id'],arm=arm,run_id=stage['run_id'],
        stream_directory=str(Path(artifact['path']).parent),order_sha256=job['order_sha256'],cold=False,
        completed_request_count=16,round=None,method_position=None,attempt=str(attempt),attempt_sha256=proof,
        job_path=str(job_path),job_sha256=sha_file(job_path),worker_hint_path=str(hint),
        worker_hint_sha256=sha_file(hint),artifact=artifact)
    owner=ROOT/'owners'/(stage['id']+'.json')
    if owner.exists():_need(read_json(control._file(owner,ROOT))==receipt,'Existing diagnostic owner differs')
    else:budget(1<<16);atomic_json(owner,receipt)
    return receipt


def verify_owner(arm,context):
    from .paper1600_run_control import _file
    owner=ROOT/'owners'/(stage_for(arm)['id']+'.json')
    if not owner.exists():return False
    saved=read_json(_file(owner,ROOT));job=_file(saved['job_path'],EXECUTION)
    _need(sha_file(job)==saved.get('job_sha256'),'Diagnostic owner job changed')
    _need(accept(arm,context,saved['attempt'],job)==saved,'Diagnostic owner no longer verifies')
    return True


def worker(job_path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads':1})
    import torch
    torch.set_num_threads(1)
    from .paper1600_run_control import _file
    from .paper1600_diagnostic_worker import run
    job=read_json(_file(job_path,EXECUTION));stage=stage_for(job.get('arm'))
    _need(job.get('controller_stage')==stage,'Diagnostic job stage differs')
    check_lease(job['lease_path']);result=run(job,lambda:check_lease(job['lease_path']))
    _need(result.get('diagnostic_only') is True and result.get('completed')==16,
          'Actual diagnostic worker did not complete')
    torch.cuda.synchronize();check_lease(job['lease_path']);budget(1<<14)
    atomic_json(job['completion_hint'],dict(nonce=job['attempt_nonce'],identity=job['identity'],stage=stage['id'],
        kind='diagnostic',resources_closed=True,reference_scope='ablation16',stream_id=job['stream_id'],
        completed=16,arm=stage['arm'],at=now()))


def launch(arm,context):
    """Launch only from a caller with an already independently verified context."""
    from . import paper1600_run_control as control
    from .history_prediction import configure
    from .paper_wildchat_supervisor import guarded_budget
    from .rolling_exit import installed as exit_control
    stage=stage_for(arm)
    _need(isinstance(context,dict) and context.get('config_sha256') and context.get('source_identity')
          and context.get('evaluation',{}).get('passed') is True, 'Verified scientific context is required')
    if verify_owner(arm,context):return read_json(ROOT/'owners'/(stage['id']+'.json'))
    nonce=uuid.uuid4().hex;identity=digest({'stage':stage,'config':context['config_sha256'],
                                            'source':context['source_identity']})
    with guarded_budget() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,control.MODEL_PATH)
        hint=EXECUTION/'tmp'/('done_'+nonce+'.json')
        job=control.make_job(stage,context,monitor.path)
        job.update(controller_stage=stage,attempt_nonce=nonce,identity=identity,completion_hint=str(hint))
        path=EXECUTION/'jobs'/(stage['id']+'_'+nonce+'.json');budget(1<<20);atomic_json(path,job)
        with exit_control(guard,EXECUTION/'tmp'/('exit_'+nonce+'.json'),
                lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                nonce=nonce,identity=identity,stage=stage['id']):
            attempt=guard.run_gpu_container(monitor,['python3','-m','moe_am.paper1600_diagnostic_control',
                'worker','--job',str(path)],label='paper1600-'+stage['id'])
    return accept(arm,context,attempt,path)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('worker','launch'))
    p.add_argument('--job');p.add_argument('--arm',choices=ARMS);args=p.parse_args()
    if args.command=='worker':
        _need(bool(args.job),'Missing admitted diagnostic job')
        from .common import BusinessBusy
        try:worker(args.job)
        except BusinessBusy:raise SystemExit(75)
    else:
        _need(bool(args.arm),'Missing diagnostic arm')
        from .paper1600_run_control import preflight
        print(json.dumps(launch(args.arm,preflight()),ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
