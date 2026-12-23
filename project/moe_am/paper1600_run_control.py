"""Fail-closed serial controller for the independent WildChat1600 study.

The plan and the checks are CPU-only. GPU workers can only run via the
existing business-priority guard and an actual lease. A worker's own output
is never a proof of its Docker terminal state or GPU-context release.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import uuid

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .paper_wildchat_supervisor import ROOT, EXECUTION, budget
from .paper1600_system_worker import MODEL_PATH, MODEL_REVISION

ARMS = ('demand', 'local', 'fate')
SCOPES = ('main', 'repeat80', 'ablation16')
LIMITED_COMMAND = (
    "systemd-run --unit=moe-paper1600-controller --property=WorkingDirectory=/opt/moe/project "
    "--property=CPUQuota=200% --property=MemoryMax=4G --property=Nice=15 "
    "--property='IOReadBandwidthMax=/dev/disk/by-label/MOE_SYSTEM 128M' "
    "--property='IOWriteBandwidthMax=/dev/disk/by-label/MOE_SYSTEM 32M' "
    "--property='IOReadBandwidthMax=/dev/disk/by-label/MOE_DATA 128M' "
    "--property='IOWriteBandwidthMax=/dev/disk/by-label/MOE_DATA 32M' "
    "/usr/bin/python3 -m moe_am.paper1600_run_control run"
)
SCIENTIFIC_CONFIG = {
    'schema':'paper1600-scientific-config-v1',
    'model_revision':MODEL_REVISION,
    'dataset_revision':'264a684493dd7740541fa23a5310580a86b6f609',
    'precision':'bfloat16','routing':'native','attention':'eager','decoding':'greedy',
    'batch_size':1,'max_new_tokens':65,'natural_eos':True,'seed':17,
    'arms':['demand','local','fate_bf16_core_adaptation'],
    'local_prediction':'cpu_joint_one_layer_top6_gamma_only',
    'fate_prediction':'cpu_source_norm_to_next_gate_top6',
    'coarse_records':1000,'coarse_selection_sha256':'8d1e57457d0f22f7fdd9490c58e37ff6bf0e948e08410094a308274342f4dd89',
    'fine_capacity':64,'fine_policy':'LRU','cross_request_history':'warm',
    'expert_slot_policy':'per_layer_lru','expert_slots_by_layer':[64]+[34]*6+[33]*19,
    'expert_slots_total':895,'expert_payload_bytes':15_484_846_080,
    'gpu_sample_target_bytes':24_000_000_000,'allocator_limit_bytes':22_000_000_000,
    'categories':['knowledge','math','code','writing','summary','translation','planning','chat'],
    'category_order':'contiguous','block_size':80,'history_flush':'per_stream',
    'prefetch_h2d_streams':1,'prefetch_inflight_max':2,'demand_priority':True,
    'result_limit_bytes':1<<30,'global_results_limit_bytes':36<<30,'free_disk_reserve_bytes':20<<30,
}


def need(condition, message):
    if not condition: raise ValueError(message)


def require_controller_limits():
    """Fail closed unless this controller actually has CPU/RAM/I/O caps."""
    import os
    from . import guard
    from .coarse1000_layer1_authorization import _kernel
    try:
        actual=guard.kernel_limits({'Pid':os.getpid()},gpu=False)
        _kernel(actual,guard.DEVICES,gpu=False)
        need(os.getpriority(os.PRIO_PROCESS,0)>=15,'Controller CPU priority is not low')
    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:
        raise RuntimeError('Controller needs actual 2 CPU / 4 GiB / I/O caps and nice >= 15; '
                           'start with: '+LIMITED_COMMAND) from exc
    return actual


def stages():
    result = [dict(id='smoke', kind='smoke')]
    result += [dict(id='predictor_smoke_'+arm,kind='predictor_smoke',arm=arm)
               for arm in ('local','fate')]
    result += [dict(id='reference_'+s, kind='reference', scope=s) for s in SCOPES]
    result += [dict(id='main_'+a, kind='system', scope='main', arm=a, run_id='main_once', cold=False) for a in ARMS]
    order = list(ARMS); random.Random(17).shuffle(order)
    for index in range(3):
        for arm in order[index:]+order[:index]:
            result.append(dict(id=f'repeat_r{index+1}_{arm}', kind='system', scope='repeat80', arm=arm,
                               run_id=f'repeat_round_{index+1:02d}', cold=False, round=index+1))
    for cold in (False, True):
        for arm in ARMS:
            result.append(dict(id=f'ablation_{"cold" if cold else "warm"}_{arm}', kind='system',
                               scope='ablation16', arm=arm,
                               run_id='ablation_cold' if cold else 'ablation_warm', cold=cold))
    result += [dict(id='diagnostic_'+arm,kind='diagnostic',scope='ablation16',
                    arm=arm,run_id='diagnostic',cold=False) for arm in ARMS]
    result += [dict(id='profile_'+arm,kind='profile',arm=arm) for arm in ARMS]
    result += [dict(id='report',kind='report')]
    return result


def _file(path, parent):
    path=Path(path)
    need(not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(Path(parent).resolve()),
         'Missing or unsafe file: '+str(path))
    return path


def preflight():
    """Recompute the frozen review, source inventory and old80 evidence."""
    from .paper1600_source_manifest import verify
    from .paper1600_data_seal import lightweight_verify
    from .paper1600_smoke_worker import check_old80
    from .paper1600_contract_control import verify_owner as verify_contracts
    cfg=_file(ROOT/'config.json',ROOT); config=read_json(cfg)
    need(all(config.get(k)==v for k,v in SCIENTIFIC_CONFIG.items()),'Frozen scientific settings differ')
    source_identity=verify(config)
    verify_contracts()
    evidence=lightweight_verify(config)
    need(evidence.get('passed') is True and set(evidence.get('streams',{}))==set(SCOPES),
         'Frozen independent data review is incomplete')
    old=check_old80()
    need(MODEL_PATH.is_dir() and not MODEL_PATH.is_symlink(),'Fixed model path unavailable')
    budget(0)
    return dict(config=config,config_sha256=sha_file(cfg),source_identity=source_identity,
                evaluation=evidence,old80=old)


def freeze_config():
    """Freeze only after genuine source-replayed input review and old80."""
    require_controller_limits()
    from .paper1600_data_seal import verify_before_freeze,lightweight_verify
    from .paper1600_smoke_worker import check_old80
    from .paper1600_source_manifest import freeze,verify
    from .paper1600_contract_control import verify_owner as verify_contracts
    from .paper1600_predictor_smoke_control import launch,verify_owner
    need(callable(launch) and callable(verify_owner),'Predictor smoke has not been integrated')
    data=_file(ROOT/'inputs'/'frozen_evaluation.json',ROOT/'inputs')
    draft=dict(SCIENTIFIC_CONFIG,evaluation={'manifest_path':str(data),'manifest_sha256':sha_file(data)})
    verify_before_freeze(draft);check_old80();verify_contracts();budget(0)
    target=ROOT/'config.json'
    need(not target.exists() and not target.is_symlink(),'Refuse to overwrite frozen scientific config')
    frozen=freeze(budget=budget)
    data_owner=_file(ROOT/'data_verification_v4'/'accept.json',ROOT)
    config=dict(draft,**frozen,data_owner_path=str(data_owner),data_owner_sha256=sha_file(data_owner))
    verify(config);lightweight_verify(config)
    budget(1<<20);atomic_json(target,config)
    return {'config_path':str(target),'config_sha256':sha_file(target),
            'source_identity':frozen['source_identity']}


def ensure_preflight():
    """Admit CPU data verification before freezing the scientific config."""
    cfg=ROOT/'config.json'
    if not cfg.exists():
        # Do not start any new container until the independently reviewed
        # evaluation was actually published and old80/contracts are complete.
        _file(ROOT/'inputs'/'frozen_evaluation.json',ROOT/'inputs')
        from .paper1600_smoke_worker import check_old80
        from .paper1600_contract_control import verify_owner as verify_contracts
        from .paper1600_data_seal import run as verify_data
        check_old80();verify_contracts()
        verify_data()
        freeze_config()
    return preflight()


def status():
    """Read-only status; file presence alone is not accepted as proof."""
    try:
        value=preflight()
        ready={'passed':True,'config_sha256':value['config_sha256'],
               'evaluation_sha256':value['evaluation']['evaluation_sha256']}
    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:
        ready={'passed':False,'reason':str(exc)}
    items=[]
    for stage in stages():
        if stage['kind']=='smoke': path=ROOT/'smoke'/'accept.json'
        elif stage['kind']=='predictor_smoke':path=ROOT/'smoke_predictor'/stage['arm']/'accept.json'
        elif stage['kind'] in ('reference','system','diagnostic','profile'):path=ROOT/'owners'/(stage['id']+'.json')
        elif stage['kind']=='report':path=ROOT/'report'/'final'/'complete.json'
        else:path=None
        items.append({'id':stage['id'],'state':('not_implemented' if path is None else
                      'receipt_present_not_verified' if path.is_file() and not path.is_symlink() else 'pending')})
    return {'preflight':ready,'stages':items,'complete':False,
            'note':'Presence is not acceptance; run independently revalidates all receipts.'}


def _rows(scope, context):
    from .paper1600_system_worker import _read_rows
    evidence=context['evaluation']['streams'][scope]
    path=_file(evidence['path'],ROOT/'inputs');need(sha_file(path)==evidence['rows_sha256'],'Rows changed')
    rows=_read_rows(path)
    from .paper1600_reference import order_sha256
    need(order_sha256([r['id'] for r in rows])==evidence['order_sha256'],'Order changed')
    return rows,evidence


def make_job(stage, context, lease):
    scope=stage['scope']; rows,e=_rows(scope,context); order=e['order_sha256']
    job=dict(model_revision=MODEL_REVISION,model_path=str(MODEL_PATH),threads=1,
        config_path=str(ROOT/'config.json'),config_sha256=context['config_sha256'],
        rows_path=e['path'],rows_sha256=e['rows_sha256'],reference_scope=scope,
        stream_id=scope+':'+order,order_sha256=order,lease_path=str(lease),
        source_sha256=context['config']['source_sha256'],old80_sha256=context['old80']['result_sha256'],
        smoke_sha256=sha_file(_file(ROOT/'smoke'/'complete.json',ROOT)))
    if stage['kind']=='reference':
        job['audit_ids']=[r['id'] for r in rows] if scope=='ablation16' else []
    else:
        reference=_file(ROOT/'accuracy'/scope/'complete.json',ROOT)
        job.update(arm=stage['arm'],run_id=stage['run_id'],cold=stage['cold'],
                   reference_complete_sha256=sha_file(reference))
    return job


def _reference_binding(scope, context, evidence, smoke_sha):
    return dict(config_sha256=context['config_sha256'],rows_sha256=evidence['rows_sha256'],
        old80_sha256=context['old80']['result_sha256'],smoke_sha256=smoke_sha,
        source_sha256=context['config']['source_sha256'],reference_scope=scope,
        order_sha256=evidence['order_sha256'])


def _system_binding(stage, context, evidence, reference_sha):
    return dict(config_sha256=context['config_sha256'],model_revision=MODEL_REVISION,
        reference_complete_sha256=reference_sha,rows_sha256=evidence['rows_sha256'],
        order_sha256=evidence['order_sha256'],stream_id=stage['scope']+':'+evidence['order_sha256'],
        cold=stage['cold'],cold_scope=('expert_slots_only; fine_history_remains_warm' if stage['cold'] else 'none'))


def _reference_artifact(stage, context):
    from .paper1600_reference import seal_stream
    from . import paper1600_stream as stream
    rows,e=_rows(stage['scope'],context); root=ROOT/'accuracy'/stage['scope']
    done=_file(root/'complete.json',ROOT)
    binding=_reference_binding(stage['scope'],context,e,sha_file(_file(ROOT/'smoke'/'complete.json',ROOT)))
    identity=stream._identity('local',rows,binding)
    cfg=read_json(_file(root/'stream.json',ROOT))
    need(cfg==dict(schema=stream.SCHEMA,identity=identity,arm='local',binding=binding,
                   request_count=len(rows),block_size=80),'Reference stream identity differs')
    commits=[];last=None
    for start in range(0,len(rows),80):
        folder=stream._block_path(root,start,len(rows))
        last=stream._read_completed(folder,identity,start,rows[start:start+80])
        need(last is not None,'Reference block is not fully committed')
        commits.append(sha_file(_file(folder/'commit.json',ROOT)))
    checkpoint=_file(folder/'checkpoint'/'checkpoint.json',ROOT)
    need(sha_file(checkpoint)==last['checkpoint_manifest_sha256'],'Final reference checkpoint changed')
    expected=seal_stream(root,rows,scope=stage['scope'],audit_ids=[r['id'] for r in rows] if stage['scope']=='ablation16' else [],reserve=lambda _:None,binding=binding)
    need(expected==read_json(done) and expected['stream_id']==stage['scope']+':'+e['order_sha256'],
         'Reference receipt does not match frozen requests')
    return {'path':str(done),'sha256':sha_file(done),'stream_identity':identity,
            'stream_sha256':sha_file(root/'stream.json'),'commit_sha256':commits,'requests':len(rows)}


def _system_artifact(stage, context):
    from . import paper1600_stream as stream
    from .paper1600_reference import request_folder
    from .paper_wildchat_events import unpack
    rows,e=_rows(stage['scope'],context);refroot=ROOT/'accuracy'/stage['scope']
    reference=_file(refroot/'complete.json',ROOT)
    root=ROOT/'system'/stage['scope']/stage['run_id']/stage['arm']
    binding=_system_binding(stage,context,e,sha_file(reference))
    identity=stream._identity(stage['arm'],rows,binding)
    cfg=read_json(_file(root/'stream.json',ROOT))
    need(cfg==dict(schema=stream.SCHEMA,identity=identity,arm=stage['arm'],binding=binding,
                   request_count=len(rows),block_size=80),'System stream identity differs')
    commits=[]
    for start in range(0,len(rows),80):
        folder=stream._block_path(root,start,len(rows))
        value=stream._read_completed(folder,identity,start,rows[start:start+80])
        need(value is not None,'System block not fully committed')
        commits.append(sha_file(_file(folder/'commit.json',ROOT)))
        for index in range(start,min(start+80,len(rows))):
            row=rows[index];summary=read_json(_file(folder/'requests'/f'{index:04d}'/'summary.json',ROOT))
            ref=request_folder(refroot,row['id'],index,len(rows));meta=read_json(_file(ref/'metadata.json',ROOT))
            rid,cat,events=unpack(_file(ref/'local.pwc',ROOT).read_bytes())
            native=hashlib.sha256(b''.join(struct.pack('<6q',*event['native_selected_experts']) for event in events)).hexdigest()
            need(rid==row['id'] and cat==row['category'] and summary.get('request_id')==rid
                 and summary.get('arm')==stage['arm'] and summary.get('generated_token_ids')==meta['generated_token_ids']
                 and summary.get('stop_reason')==meta['stop_reason'] and summary.get('native_expert_sha256')==native
                 and summary.get('decode_steps')==meta.get('decode_steps')==len(events)//26,
                 'Real generation, stop or native route differs from reference')
    checkpoint=_file(folder/'checkpoint'/'checkpoint.json',ROOT)
    need(sha_file(checkpoint)==value['checkpoint_manifest_sha256'],'Final system checkpoint changed')
    return {'path':str(root/'stream.json'),'sha256':sha_file(root/'stream.json'),
            'stream_identity':identity,'commit_sha256':commits,'requests':len(rows)}


def _attempt(attempt, job_path):
    """Actual success/owned identity/terminal/confirmed release, not a hint."""
    from .speculating_experts import usable
    attempt=Path(attempt); base=EXECUTION/'guard'/'attempts'
    need(not attempt.is_symlink() and attempt.is_dir() and attempt.resolve().is_relative_to(base.resolve()),
         'Worker attempt is outside the owned guard')
    launch=read_json(_file(attempt/'launch.json',attempt))
    complete=read_json(_file(attempt/'complete.json',attempt))
    release=read_json(_file(attempt/'release.json',attempt))
    need(str(job_path) in launch.get('argv',[]) and launch.get('gpu') is True
         and complete.get('passed') is True and complete.get('GPU') is True
         and complete.get('business_revoked') is False and usable(attempt,True)
         and isinstance(launch.get('name'),str) and re.fullmatch(r'moe-am-[A-Za-z0-9_-]+',launch['name'])
         and isinstance(launch.get('attempt_tag'),str) and re.fullmatch(r'[0-9a-f]{32}',launch['attempt_tag'])
         and release.get('name')==complete.get('container')==launch['name']
         and release.get('attempt_tag')==launch['attempt_tag']
         and isinstance(release.get('container_id'),str) and re.fullmatch(r'[0-9a-f]{64}',release['container_id'])
         and release.get('container_id')==complete.get('container_id')
         and release.get('creation',{}).get('released') is True
         and release.get('start',{}).get('released') is True,
         'Worker was not actually successful or GPU release was not verified')
    return {name:sha_file(_file(attempt/name,attempt)) for name in ('launch.json','terminal.json','release.json','complete.json')}


def _artifact(stage, context):
    return _reference_artifact(stage,context) if stage['kind']=='reference' else _system_artifact(stage,context)


def _timing_evidence(stage, hint, job, artifact):
    """Bind the actual final-attempt timing; do not invent interrupted time."""
    directory=Path(artifact['path']).parent/'attempt_timing'
    path=_file(hint.get('attempt_timing_path',''),directory)
    need(sha_file(path)==hint.get('attempt_timing_sha256'),'Attempt timing changed')
    timing=read_json(path)
    setup=_file(timing.get('attempt_setup_path',''),Path(artifact['path']).parent/'setup')
    need(sha_file(setup)==timing.get('attempt_setup_sha256')==hint.get('attempt_setup_sha256')
         and str(setup)==hint.get('attempt_setup_path'),
         'This attempt setup evidence is missing or changed')
    start,end=hint.get('start_position'),hint.get('end_position')
    need(type(start) is int and type(end) is int and 0<=start<=end==artifact['requests']
         and timing.get('identity')==artifact['stream_identity'] and timing.get('arm')==stage['arm']
         and timing.get('completed')==end and timing.get('reference_scope')==stage['scope']
         and timing.get('stream_id')==job['stream_id']
         and type(hint.get('checkpoint_restores_this_attempt')) is int
         and hint['checkpoint_restores_this_attempt']==int(start>0),
         'Attempt timing or recovery position differs')
    prior=hint.get('prior_attempt_timings')
    need(isinstance(prior,dict),'Previous recorded attempt timings are missing')
    for name,sha in prior.items():
        old=_file(name,directory);need(old!=path and sha_file(old)==sha,'Prior attempt timing changed')
    return {'path':str(path),'sha256':sha_file(path),'start_position':start,'end_position':end,
            'setup_path':str(setup),'setup_sha256':sha_file(setup),
            'checkpoint_restores_this_attempt':int(start>0),'prior_attempt_timings':prior,
            'interrupted_unsealed_time':'not measured by successful attempt timing'}


def accept(stage, context, attempt, job_path):
    """Write a controller receipt only after actual release and science checks."""
    owner=ROOT/'owners'/(stage['id']+'.json');job_path=Path(job_path)
    job=read_json(_file(job_path,EXECUTION if stage['kind']=='system' else ROOT/'jobs'))
    need(job.get('controller_stage')==stage and job.get('config_sha256')==context['config_sha256'],
         'Attempt job is not bound to this stage/config')
    wanted=make_job(stage,context,job.get('lease_path',''))
    need(all(job.get(key)==value for key,value in wanted.items())
         and job.get('identity')==digest({'stage':stage,'config':context['config_sha256'],
                                          'source':context['source_identity']}),
         'Attempt job parameters differ from frozen stage')
    proof=_attempt(attempt,job_path); artifact=_artifact(stage,context)
    hint=_file(job.get('completion_hint',''),EXECUTION/'tmp');actual=read_json(hint)
    expected_stream=stage['scope']+':'+context['evaluation']['streams'][stage['scope']]['order_sha256']
    need(actual.get('nonce')==job.get('attempt_nonce') and actual.get('identity')==job['identity']
         and actual.get('stage')==stage['id'] and actual.get('resources_closed') is True
         and actual.get('kind')==stage['kind'] and actual.get('reference_scope')==stage['scope']
         and actual.get('stream_id')==expected_stream and actual.get('completed')==artifact['requests']
         and (stage['kind']=='reference' or actual.get('arm')==stage['arm']),
         'Worker completed-result hint is absent or belongs to another stream')
    timing=_timing_evidence(stage,actual,job,artifact) if stage['kind']=='system' else None
    proof['worker.log']=sha_file(_file(Path(attempt)/'worker.log',attempt))
    position=None
    if stage.get('scope')=='repeat80' and stage.get('kind')=='system':
        group=[x for x in stages() if x.get('scope')=='repeat80' and x.get('kind')=='system'
               and x.get('round')==stage.get('round')]
        position=[x['id'] for x in group].index(stage['id'])+1
    receipt=dict(schema='paper1600-stream-owner-v1',stage=stage,config_sha256=context['config_sha256'],
        source_identity=context['source_identity'],evaluation_sha256=context['evaluation']['evaluation_sha256'],
        reference_scope=stage['scope'],stream_id=expected_stream,arm=stage.get('arm'),
        run_id=stage.get('run_id'),stream_directory=str(Path(artifact['path']).parent),
        order_sha256=context['evaluation']['streams'][stage['scope']]['order_sha256'],
        cold=stage.get('cold',False),completed_request_count=artifact['requests'],
        round=stage.get('round'),method_position=position,
        attempt=str(attempt),attempt_sha256=proof,job_path=str(job_path),job_sha256=sha_file(job_path),
        worker_hint_path=str(hint),worker_hint_sha256=sha_file(hint),artifact=artifact,attempt_timing=timing)
    if owner.exists():need(read_json(_file(owner,ROOT))==receipt,'Existing owner receipt differs')
    else:budget(1<<16);atomic_json(owner,receipt)
    return receipt


def verify_owner(stage, context):
    path=ROOT/'owners'/(stage['id']+'.json')
    if not path.exists(): return False
    saved=read_json(_file(path,ROOT));job=Path(saved['job_path'])
    need(sha_file(_file(job,EXECUTION if stage['kind']=='system' else ROOT/'jobs'))==saved.get('job_sha256'),
         'Owned job changed')
    need(accept(stage,context,saved['attempt'],job)==saved,'Owned stage no longer verifies')
    return True


def report_manifest(context):
    """Construct the report adapter from actual owners; never make receipts."""
    from .paper1600_report import RUNS
    need(context['config_sha256']==sha_file(_file(ROOT/'config.json',ROOT)),
         'Frozen config changed before report')
    refs={};systems={s:{r:{} for r in RUNS[s]} for s in SCOPES}
    for stage in stages():
        if stage['kind'] not in ('reference','system'):continue
        need(verify_owner(stage,context),'Report needs an accepted scientific stream: '+stage['id'])
        owner=_file(ROOT/'owners'/(stage['id']+'.json'),ROOT);value=read_json(owner)
        directory=value['stream_directory'];entry={'directory':directory,'owner':str(owner),'owner_sha256':sha_file(owner)}
        if stage['kind']=='reference':
            entry['complete_sha256']=value['artifact']['sha256'];refs[stage['scope']]=entry
        else:
            run=('full' if stage['scope']=='main' else str(stage['round']-1)
                 if stage['scope']=='repeat80' else 'cold' if stage['cold'] else 'warm')
            systems[stage['scope']][run][stage['arm']]=entry
    diagnostics={}
    from .paper1600_diagnostic_control import verify_owner as verify_diagnostic
    for arm in ARMS:
        need(verify_diagnostic(arm,context),'Report needs an accepted diagnostic: '+arm)
        owner=_file(ROOT/'owners'/('diagnostic_'+arm+'.json'),ROOT);value=read_json(owner)
        stage=value.get('stage',{})
        need(stage.get('kind')=='diagnostic' and stage.get('scope')=='ablation16'
             and stage.get('arm')==arm and stage.get('run_id')=='diagnostic'
             and value.get('config_sha256')==context['config_sha256'],
             'Diagnostic owner does not match this study: '+arm)
        diagnostics[arm]={'directory':value['stream_directory'],'owner':str(owner),'owner_sha256':sha_file(owner)}
    rows={scope:{'path':context['evaluation']['streams'][scope]['path'],
                 'sha256':context['evaluation']['streams'][scope]['rows_sha256']} for scope in SCOPES}
    return {'schema':'paper1600-report-input-v1','config_path':str(ROOT/'config.json'),
            'config_sha256':context['config_sha256'],'rows':rows,'reference':refs,
            'system':systems,'diagnostic':diagnostics}


def profile_manifest(context):
    """Demand actual independently owned profiling for every comparison arm."""
    try:
        from .paper1600_profile_control import verify_owner as verify_profile
    except ModuleNotFoundError as exc:
        if exc.name not in ('moe_am.paper1600_profile_control','paper1600_profile_control'):raise
        raise RuntimeError('Profile control is not implemented; final report is blocked') from exc
    result={}
    for arm in ARMS:
        need(verify_profile(arm,context),'Profile owner is missing or unverified: '+arm)
        owner=_file(ROOT/'owners'/('profile_'+arm+'.json'),ROOT)
        summary=_file(ROOT/'profile'/arm/'complete.json',ROOT)
        trace=_file(ROOT/'profile'/arm/'trace.json.gz',ROOT)
        result[arm]=dict(owner=str(owner),owner_sha256=sha_file(owner),
                         summary=str(summary),summary_sha256=sha_file(summary),
                         trace=str(trace),trace_sha256=sha_file(trace))
    return result


def report_stage(context):
    """Publish only after real profiling and a profile-aware report verifier."""
    require_controller_limits()
    from . import paper1600_report as report
    profile=profile_manifest(context)
    need('profile' in report.manifest_contract(),
         'Report does not yet verify profiler evidence; final report is blocked')
    manifest=report_manifest(context);manifest['profile']=profile
    output=ROOT/'report'/'final';done=output/'complete.json'
    if done.exists():
        receipt=read_json(_file(done,ROOT));saved=read_json(_file(output/'input_manifest.json',ROOT))
        required={'summary.md','input_manifest.json','accuracy_overall.csv','accuracy_paired.csv',
                  'system_metrics.csv','system_paired.csv','stream_wall.csv','readiness_diagnostic.csv',
                  'profile_trace_events.csv','profile_cpu_intervals.csv','profile_layer_events.csv'}
        need(receipt.get('schema')=='paper1600-report-v1' and receipt.get('passed') is True
             and saved==manifest and isinstance(receipt.get('outputs'),dict)
             and required<=set(receipt['outputs']),
             'Existing report does not match actual verified evidence')
        for name,want in receipt['outputs'].items():
            need(isinstance(name,str) and Path(name).name==name
                 and sha_file(_file(output/name,output))==want,'Existing report artifact changed')
        return receipt
    need(not output.is_symlink() and (not output.exists() or not any(output.iterdir())),
         'Incomplete report requires inspection; never overwrite partial results')
    report.publish(manifest,output,reserve=budget)
    # Verify the just-written durable receipt and every output before any
    # caller may mark the overall experiment complete.
    need(done.is_file() and not done.is_symlink(),'Report publish returned without a durable receipt')
    return report_stage(context)


def _current_sealed_position(root, job):
    """Read actual committed blocks before this worker's recovery begins."""
    from . import paper1600_stream as stream
    from .paper1600_system_worker import _read_rows
    root=Path(root);cfg_path=root/'stream.json'
    if not cfg_path.exists():
        # Model setup may have emitted setup evidence before stream.json was
        # created; no committed or unsealed request block may predate it.
        need(not root.is_symlink() and (not root.exists() or all(
            p.name in ('setup','attempt_timing') and p.is_dir() and not p.is_symlink()
            for p in root.iterdir())),'Unidentified existing system stream')
        return 0
    need(not cfg_path.is_symlink() and cfg_path.is_file(),'Unsafe existing stream identity')
    rows=_read_rows(job['rows_path']);need(sha_file(job['rows_path'])==job['rows_sha256'],'Rows changed')
    binding=dict(config_sha256=job['config_sha256'],model_revision=MODEL_REVISION,
        reference_complete_sha256=job['reference_complete_sha256'],rows_sha256=job['rows_sha256'],
        order_sha256=job['order_sha256'],stream_id=job['stream_id'],cold=job['cold'],
        cold_scope=('expert_slots_only; fine_history_remains_warm' if job['cold'] else 'none'))
    identity=stream._identity(job['arm'],rows,binding)
    cfg=read_json(cfg_path)
    need(cfg==dict(schema=stream.SCHEMA,identity=identity,arm=job['arm'],binding=binding,
                   request_count=len(rows),block_size=80),'Prior system stream identity differs')
    position=0;gap=False
    for start in range(0,len(rows),80):
        record=stream._read_completed(stream._block_path(root,start,len(rows)),identity,start,rows[start:start+80])
        if record is None:gap=True
        else:
            need(not gap,'Prior stream has a committed block after a gap')
            position+=len(record['request_ids'])
    return position


def worker(job_path, kind):
    """Real model work inside the guard; a finalization hint is not success."""
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads':1})
    import torch
    torch.set_num_threads(1)
    path=Path(job_path);job=read_json(_file(path,ROOT/'jobs' if kind=='reference' else EXECUTION))
    check_lease(job['lease_path'])
    if kind=='reference':
        from .paper1600_reference_worker import run
        result=run(job,lambda:check_lease(job['lease_path']))['reference']
        need(result['passed'] is True,'Actual reference worker incomplete')
        completed=result['request_count']
    elif kind=='system':
        # Environment and Torch are already initialized exactly once above.
        # Calling system_entry.worker here would configure the environment a
        # second time after importing Torch and fail before model execution.
        from .paper1600_system_worker import run
        root=ROOT/'system'/job['reference_scope']/job['run_id']/job['arm']
        timing_dir=root/'attempt_timing'
        prior={str(p):sha_file(p) for p in sorted(timing_dir.glob('*.json'))} if timing_dir.is_dir() else {}
        need(all(not Path(p).is_symlink() for p in prior),'Unsafe prior attempt timing')
        start=_current_sealed_position(root,job)
        result=run(job,lambda:check_lease(job['lease_path']))
        need(isinstance(result,dict) and result.get('arm')==job['arm']
             and result.get('reference_scope')==job['reference_scope'],
             'Actual system worker did not return the expected stream')
        completed=result['completed']
        after={str(p):sha_file(p) for p in sorted(timing_dir.glob('*.json'))}
        added=set(after)-set(prior)
        need(len(added)==1 and all(after.get(k)==v for k,v in prior.items()),
             'Actual attempt did not produce one immutable timing record')
        timing_path=next(iter(added))
        timing=read_json(timing_path)
        setup=_file(timing.get('attempt_setup_path',''),root/'setup')
        need(sha_file(setup)==timing.get('attempt_setup_sha256'),
             'System worker setup evidence changed')
    else: raise ValueError('Unknown worker kind')
    torch.cuda.synchronize();check_lease(job['lease_path'])
    extra=({} if kind=='reference' else {'attempt_timing_path':timing_path,
        'attempt_timing_sha256':after[timing_path],'start_position':start,'end_position':completed,
        'checkpoint_restores_this_attempt':int(start>0),'prior_attempt_timings':prior,
        'attempt_setup_path':str(setup),'attempt_setup_sha256':sha_file(setup)})
    budget(1<<14);atomic_json(job['completion_hint'],dict(nonce=job['attempt_nonce'],identity=job['identity'],
        stage=job['controller_stage']['id'],resources_closed=True,kind=kind,
        reference_scope=result['reference_scope'],stream_id=result['stream_id'],
        completed=completed,arm=result.get('arm'),at=now(),**extra))


def _launch(stage,context):
    from .history_prediction import configure
    from .paper_wildchat_supervisor import guarded_budget
    from .rolling_exit import installed as exit_control
    nonce=uuid.uuid4().hex; identity=digest({'stage':stage,'config':context['config_sha256'],
                                            'source':context['source_identity']})
    with guarded_budget() as guard, guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL_PATH)
        hint=EXECUTION/'tmp'/('done_'+nonce+'.json')
        job=make_job(stage,context,monitor.path)
        job.update(controller_stage=stage,attempt_nonce=nonce,identity=identity,completion_hint=str(hint))
        folder=ROOT/'jobs' if stage['kind']=='reference' else EXECUTION/'jobs'
        path=folder/(stage['id']+'_'+nonce+'.json');budget(1<<20);atomic_json(path,job)
        with exit_control(guard,EXECUTION/'tmp'/('exit_'+nonce+'.json'),
                lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                nonce=nonce,identity=identity,stage=stage['id']):
            attempt=guard.run_gpu_container(monitor,['python3','-m','moe_am.paper1600_run_control',
                'worker','--kind',stage['kind'],'--job',str(path)],label='paper1600-'+stage['id'])
    return accept(stage,context,attempt,path)


def run(*,until='report'):
    end={'smoke':'predictor_smoke_fate','accuracy':'reference_ablation16',
         'system':'ablation_cold_fate','report':'report'}
    need(until in end,'Unknown requested stage')
    require_controller_limits()
    budget(1<<14)
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'run_control.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        context=ensure_preflight()  # no GPU admission before verified CPU owner/config
        from .paper1600_smoke_control import launch as smoke_launch
        from .paper1600_reference_worker import verify_smoke_owner
        from .paper1600_predictor_smoke_control import launch as predictor_launch, verify_owner as verify_predictor
        from .paper1600_diagnostic_control import launch as diagnostic_launch, verify_owner as verify_diagnostic
        from .paper1600_profile_control import launch as profile_launch, verify_owner as verify_profile
        plan=stages()
        for index,stage in enumerate(plan):
            print(json.dumps({'stage':stage['id'],'status':'checking'},ensure_ascii=False),flush=True)
            if stage['kind']=='smoke':
                p=ROOT/'smoke'/'complete.json'
                if not (ROOT/'smoke'/'accept.json').exists(): smoke_launch()
                verify_smoke_owner(read_json(_file(p,ROOT)),context['config_sha256'],context['source_identity'])
            elif stage['kind']=='predictor_smoke':
                if not (ROOT/'smoke_predictor'/stage['arm']/'accept.json').exists():
                    predictor_launch(stage['arm'])
                verify_predictor(stage['arm'],context['config_sha256'],context['source_identity'])
            elif stage['kind'] in ('reference','system'):
                if not verify_owner(stage,context): _launch(stage,context)
            elif stage['kind']=='diagnostic':
                if not verify_diagnostic(stage['arm'],context): diagnostic_launch(stage['arm'],context)
                need(verify_diagnostic(stage['arm'],context),'Diagnostic ownership not verified')
            elif stage['kind']=='profile':
                if not verify_profile(stage['arm'],context): profile_launch(stage['arm'],context)
                need(verify_profile(stage['arm'],context),'Profile ownership not verified')
            elif stage['kind']=='report':
                result=report_stage(context)
                need(result.get('passed') is True,'Report was not actually published')
                return {'complete':True,'report':str(ROOT/'report'/'final'/'summary.md')}
            else:
                print(json.dumps({'stage':stage['id'],'status':'not_implemented',
                    'message':'This required stage is not yet implemented and accepted.'}),flush=True)
                return {'complete':False,'next_stage':stage['id']}
            if stage['id']==end[until]:
                return {'complete':False,'phase_complete':until,
                        'next_stage':plan[index+1]['id'] if index+1<len(plan) else None}
        return {'complete':False,'next_stage':'diagnostic'}


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('plan','status','freeze','run','worker'))
    p.add_argument('--job');p.add_argument('--kind',choices=('reference','system'));args=p.parse_args()
    if args.command=='plan': print(json.dumps(stages(),ensure_ascii=False,indent=2))
    elif args.command=='status':print(json.dumps(status(),ensure_ascii=False,sort_keys=True))
    elif args.command=='freeze':print(json.dumps(freeze_config(),ensure_ascii=False,sort_keys=True))
    elif args.command=='run': print(json.dumps(run(),ensure_ascii=False,sort_keys=True))
    else:
        need(args.job and args.kind,'worker requires its job and kind');worker(args.job,args.kind)


if __name__=='__main__':main()
