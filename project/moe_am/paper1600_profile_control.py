"""Guard and independently accept one short profile per actual model arm."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import uuid

from .common import atomic_json,check_lease,digest,now,read_json,sha_file
from .paper_wildchat_supervisor import ROOT,EXECUTION,budget

ARMS=('demand','local','fate')


def _need(ok,message):
    if not ok:raise ValueError(message)


def stage_for(arm):
    _need(arm in ARMS,'Unknown profile arm')
    return dict(id='profile_'+arm,kind='profile',arm=arm)


def _artifact(arm,context):
    from .paper1600_profile_worker import summarize_events,TRACE_LIMIT
    from .paper1600_smoke_control import verify_owner as native_owner
    from .paper1600_predictor_smoke_control import verify_owner as predictor_owner
    from .paper1600_run_control import _file
    native_owner(context['config_sha256'],context['source_identity'])
    for method in ('local','fate'):predictor_owner(method,context['config_sha256'],context['source_identity'])
    root=ROOT/'profile'/arm;summary=_file(root/'complete.json',ROOT);value=read_json(summary)
    trace=value.get('trace',{});path=_file(root/'trace.json.gz',ROOT)
    source=_file(root/'source_request.json',ROOT);original=read_json(source)
    _need(value.get('schema')=='paper1600-short-profile-v1' and value.get('passed') is True
          and value.get('arm')==arm and value.get('formal_timing') is False
          and value.get('config_sha256')==context['config_sha256']
          and value.get('source_identity')==context['source_identity']
          and trace.get('path')==str(path) and trace.get('sha256')==sha_file(path)
          and trace.get('bytes')==path.stat().st_size and 0<trace['bytes']<=TRACE_LIMIT
          and value.get('source_request_sha256')==sha_file(source), 'Profile source/trace identity differs')
    requests=original.get('requests');steps=value.get('decode_steps')
    source_schema='paper1600-real-smoke-v1' if arm=='demand' else 'paper1600-predictor-smoke-v1'
    _need(original.get('schema')==source_schema and original.get('passed') is True
          and original.get('config_sha256')==context['config_sha256']
          and original.get('source_identity')==context['source_identity']
          and (arm=='demand' or original.get('arm')==arm), 'Profile source execution is not validated')
    _need(isinstance(requests,list) and len(requests)==1 and requests[0].get('id')==value.get('input_id')
          and type(steps) is int and 1<=steps<=8 and requests[0].get('decode_steps')==steps,
          'Profile is not one bounded real decode request')
    native=read_json(_file(ROOT/'smoke'/'complete.json',ROOT))
    first=next((row for row in native.get('requests',[]) if type(row.get('decode_steps')) is int
                and row['decode_steps']>0),None)
    _need(isinstance(first,dict) and value.get('input_id')==first.get('id')
          and steps==first.get('decode_steps')
          and requests[0].get('generated_token_ids')==first.get('generated_token_ids')
          and requests[0].get('stop_reason')==first.get('stop_reason'),
          'Profile input/generation differs from the fixed first nonempty smoke request')
    if arm=='demand':
        _need(requests[0].get('same_generation') is True and requests[0].get('same_native_gate') is True,
              'Native profiling run failed paired capture validation')
    else:
        _need(requests[0].get('prediction_events')==steps*26
              and requests[0].get('exact_candidate_state_ids_and_native_outputs') is True,
              'Predictor profiling run failed paired event validation')
    layers=trace.get('layer_gpu_events')
    _need(isinstance(layers,list) and len(layers)==steps*27 and
          {(x.get('decode_step'),x.get('physical_layer')) for x in layers}==
          {(t,l) for t in range(steps) for l in range(27)} and
          all(type(x.get('gpu_elapsed_ms')) in (int,float) and math.isfinite(x['gpu_elapsed_ms'])
              and x['gpu_elapsed_ms']>=0 for x in layers), 'Incomplete physical-layer CUDA event intervals')
    sample=original.get('sampled_gpu',{})
    _need(type(sample.get('sampled_peak_bytes')) is int and sample['sampled_peak_bytes']<=24_000_000_000
          and type(sample.get('samples')) is int and sample['samples']>0,'Invalid profile GPU sample')
    with gzip.open(path,'rb') as f:raw=f.read(TRACE_LIMIT+1)
    _need(0<len(raw)<=TRACE_LIMIT and len(raw)==trace.get('raw_bytes'),'Profile trace decoded size differs')
    data=json.loads(raw);events=summarize_events(data.get('traceEvents'))
    _need(events==trace.get('events'),'Trace interval summary does not match actual trace')
    return dict(summary_path=str(summary),summary_sha256=sha_file(summary),trace_path=str(path),
                trace_sha256=sha_file(path),source_request_path=str(source),source_request_sha256=sha_file(source),
                arm=arm,input_id=value['input_id'],decode_steps=steps,formal_timing=False)


def accept(arm,context,attempt,job_path):
    from . import paper1600_run_control as control
    stage=stage_for(arm);job_path=Path(job_path);job=read_json(control._file(job_path,EXECUTION))
    identity=digest({'stage':stage,'config':context['config_sha256'],'source':context['source_identity']})
    _need(job.get('controller_stage')==stage and job.get('identity')==identity and job.get('arm')==arm
          and job.get('config_sha256')==context['config_sha256'],'Profile job identity differs')
    proof=control._attempt(attempt,job_path);launch=read_json(control._file(Path(attempt)/'launch.json',attempt))
    argv=launch.get('argv',[])
    _need(any(argv[i:i+3]==['-m','moe_am.paper1600_profile_control','worker'] for i in range(len(argv)-2)),
          'Container did not run the profile worker')
    artifact=_artifact(arm,context);hint=control._file(job.get('completion_hint',''),EXECUTION/'tmp');h=read_json(hint)
    _need(h.get('nonce')==job.get('attempt_nonce') and h.get('identity')==identity and h.get('stage')==stage['id']
          and h.get('kind')=='profile' and h.get('arm')==arm and h.get('resources_closed') is True,
          'Profile completion hint differs')
    proof['worker.log']=sha_file(control._file(Path(attempt)/'worker.log',attempt))
    result=dict(schema='paper1600-profile-owner-v1',passed=True,stage=stage,arm=arm,
        config_sha256=context['config_sha256'],source_identity=context['source_identity'],
        evaluation_sha256=context['evaluation']['evaluation_sha256'],attempt=str(attempt),attempt_sha256=proof,
        job_path=str(job_path),job_sha256=sha_file(job_path),worker_hint_path=str(hint),
        worker_hint_sha256=sha_file(hint),artifact=artifact)
    owner=ROOT/'owners'/(stage['id']+'.json')
    if owner.exists():_need(read_json(control._file(owner,ROOT))==result,'Existing profile owner differs')
    else:budget(1<<16);atomic_json(owner,result)
    return result


def verify_owner(arm,context):
    from .paper1600_run_control import _file
    path=ROOT/'owners'/(stage_for(arm)['id']+'.json')
    if not path.exists():return False
    saved=read_json(_file(path,ROOT));job=_file(saved['job_path'],EXECUTION)
    _need(sha_file(job)==saved.get('job_sha256'),'Profile owner job changed')
    _need(accept(arm,context,saved['attempt'],job)==saved,'Profile owner no longer verifies')
    return True


def worker(job_path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads':1})
    import torch
    torch.set_num_threads(1)
    from .paper1600_run_control import _file
    from .paper1600_profile_worker import run
    job=read_json(_file(job_path,EXECUTION));stage=stage_for(job.get('arm'))
    _need(job.get('controller_stage')==stage,'Profile job stage differs')
    check_lease(job['lease_path']);result=run(job,lambda:check_lease(job['lease_path']))
    _need(result.get('passed') is True and result.get('formal_timing') is False,'Actual profiler worker did not return')
    torch.cuda.synchronize();check_lease(job['lease_path']);budget(1<<14)
    atomic_json(job['completion_hint'],dict(nonce=job['attempt_nonce'],identity=job['identity'],stage=stage['id'],
        kind='profile',resources_closed=True,arm=stage['arm'],at=now()))


def launch(arm,context):
    from . import paper1600_run_control as control
    from .history_prediction import configure
    from .paper_wildchat_supervisor import guarded_budget
    from .rolling_exit import installed as exit_control
    stage=stage_for(arm)
    _need(isinstance(context,dict) and context.get('config_sha256') and context.get('source_identity')
          and context.get('evaluation',{}).get('passed') is True,'Verified scientific context is required')
    if verify_owner(arm,context):return read_json(ROOT/'owners'/(stage['id']+'.json'))
    nonce=uuid.uuid4().hex;identity=digest({'stage':stage,'config':context['config_sha256'],'source':context['source_identity']})
    with guarded_budget() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,control.MODEL_PATH);hint=EXECUTION/'tmp'/('done_'+nonce+'.json')
        job=dict(model_revision=control.MODEL_REVISION,model_path=str(control.MODEL_PATH),threads=1,arm=arm,
            config_path=str(ROOT/'config.json'),config_sha256=context['config_sha256'],lease_path=str(monitor.path),
            controller_stage=stage,attempt_nonce=nonce,identity=identity,completion_hint=str(hint))
        path=EXECUTION/'jobs'/(stage['id']+'_'+nonce+'.json');budget(1<<20);atomic_json(path,job)
        with exit_control(guard,EXECUTION/'tmp'/('exit_'+nonce+'.json'),lambda:guard.guard.running_allowed(monitor.state),
                          hint_path=hint,nonce=nonce,identity=identity,stage=stage['id']):
            attempt=guard.run_gpu_container(monitor,['python3','-m','moe_am.paper1600_profile_control',
                'worker','--job',str(path)],label='paper1600-'+stage['id'])
    return accept(arm,context,attempt,path)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('worker','launch'))
    p.add_argument('--job');p.add_argument('--arm',choices=ARMS);args=p.parse_args()
    if args.command=='worker':
        _need(bool(args.job),'Missing admitted profile job')
        from .common import BusinessBusy
        try:worker(args.job)
        except BusinessBusy:raise SystemExit(75)
    else:
        _need(bool(args.arm),'Missing profile arm')
        from .paper1600_run_control import preflight
        print(json.dumps(launch(args.arm,preflight()),ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
