"""Recover sealed per-request CPU timings after the known CSV key-order failure.

This does not execute the predictor, model or GPU; old code and original
failed-attempt evidence are read-only. A separate CPU guard must admit the
worker and the controller seal is published only after worker release.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import tempfile

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import fine_policy_cpu_control as control
from . import fine_policy_stream as stream
from . import wildchat_400_capture_control as capture

ROOT=control.ROOT
EX=control.EX
HERE=Path(__file__)
TEST=Path('/opt/moe/project/tests/test_fine_policy_timing_recovery.py')
HASH=re.compile(r'^[0-9a-f]{64}$')


def require(test,message):
    if not test:raise ValueError(message)


def _parse_time(value):
    return datetime.datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()


def _failed_attempt(attempt,round_index):
    root=(EX/'guard/attempts').resolve();attempt=Path(attempt).resolve(strict=True)
    require(attempt.parent==root and attempt.name.startswith(f'fine500-cpu-timing{round_index}_full_'),
            'Not the matching controlled timing attempt')
    terminal=read_json(attempt/'terminal.json');release=read_json(attempt/'release.json')
    launch=read_json(attempt/'launch.json');argv=launch.get('argv',[])
    expected=['python3','-m','moe_am.fine_policy_cpu_control','worker','--stage',f'timing{round_index}_full']
    require(launch.get('gpu') is False and release.get('attempt_tag')==launch.get('attempt_tag')
            and release.get('name')==launch.get('name') and
            any(argv[i:i+len(expected)]==expected for i in range(len(argv)-len(expected)+1)),
            'Failure evidence is not bound to the original CPU stage')
    require(terminal['ExitCode']==1 and not terminal['Running'] and not terminal['Pid']
            and not terminal['OOMKilled'] and release.get('released') is True and not release.get('errors'),
            'Failed worker terminal or exact resource release not confirmed')
    text=(attempt/'worker.log').read_text(encoding='utf-8')
    require('"requests": 360, "total": 400, "reconstructed": true' in text
            and '"requests": 400, "total": 400, "reconstructed": false' in text
            and text.count('Traceback (most recent call last):')==1
            and text.rstrip().endswith('ValueError: CSV row schema changed')
            and '_timing_aggregate_paired' in text and '_csv_once' in text,
            'Not the exact known CSV schema-order failure after 400 requests')
    return attempt,terminal,release


def _number(value, *, nullable=False):
    return (nullable and value is None) or (type(value) in (int,float) and math.isfinite(value) and value>=0)


def validate_records(rows,records,quality_records,binding,round_index,partial_hashes,*,split=360):
    """Check all receipt identities, policy chains, scopes and timing schemas."""
    require(len(rows)==len(records)==len(quality_records) and 0<split<len(rows), 'Incomplete record set')
    require(binding['rows_sha256']==digest(rows) and binding['ordered_ids']==[r['id'] for r in rows],
            'Frozen input stream differs')
    prior={p:None for p in stream.POLICIES}
    req_fields={'request_id','category','policy','analysis_split','round','scope','n_events','decode_tokens',
                'core_mean_us','core_p50_us','core_p95_us','ready_mean_us','ready_p50_us','ready_p95_us',
                'token_mean_ms','token_p50_ms','token_p95_ms','token_sum_ms','request_setup_ms','request_retire_ms'}
    layer_fields={'request_id','category','policy','analysis_split','round','scope','target_layer','n_events',
                  'core_mean_us','core_p50_us','core_p95_us','ready_mean_us','ready_p50_us','ready_p95_us'}
    for i,(row,rec,qual) in enumerate(zip(rows,records,quality_records)):
        require(rec['passed'] and rec['phase']=='timing' and rec['schema']==stream.SCHEMA
                and rec['position']==i and rec['request_id']==row['id'] and rec['category']==row['category']
                and rec['source_sha256']==digest(row) and rec['binding_sha256']==digest(binding)
                and rec['round']==round_index and rec['measured'] is True
                and rec['policy_order']==list(stream.policy_order(i,seed=17,round_index=round_index)),
                'Request identity, measured status or policy order differs')
        require(qual['request_id']==row['id'] and qual['position']==i and qual['source_sha256']==digest(row),
                'Quality stream does not match the input request')
        require((row['analysis_split']==stream.EXPLORATION if i<split else
                 row['analysis_split']==stream.CONFIRMATION), 'Confirmation crossed the locked boundary')
        require(set(rec['policies'])==set(qual['policies'])==set(stream.POLICIES), 'Policy set changed')
        for policy in stream.POLICIES:
            item=rec['policies'][policy];reference=qual['policies'][policy]
            require(item['decode_steps']==reference['decode_steps']==row['n_decode'], 'Decode count changed')
            for key in ('state_before_sha256','state_after_sha256'):
                require(HASH.fullmatch(item[key]) is not None and item[key]==reference[key],
                        'Policy state differs from independently sealed quality stream')
            require(prior[policy] is None or prior[policy]==item['state_before_sha256'],
                    'Policy history state chain is broken')
            prior[policy]=item['state_after_sha256']
            scopes={'first_decode':min(row['n_decode'],1),'main':max(row['n_decode']-1,0)}
            requests=item['requests'];layers=item['layers']
            require(len(requests)==2 and len(layers)==2*len(stream.replay.TARGETS), 'Missing timing summaries')
            require({x['scope'] for x in requests}==set(scopes), 'Request scopes differ')
            require({(x['scope'],x['target_layer']) for x in layers}==
                    {(s,l) for s in scopes for l in stream.replay.TARGETS}, 'Layer or scope coverage differs')
            for obj in requests+layers:
                scope=obj['scope'];ntokens=scopes[scope]
                require(set(obj)==(req_fields if 'target_layer' not in obj else layer_fields), 'Timing field set differs')
                require(obj['request_id']==row['id'] and obj['category']==row['category'] and obj['policy']==policy
                        and obj['analysis_split']==row['analysis_split'] and obj['round']==round_index,
                        'Timing summary attribution differs')
                expected=ntokens if 'target_layer' in obj else ntokens*len(stream.replay.TARGETS)
                require(obj['n_events']==expected,'Timing event count differs')
                for k in ('core_mean_us','core_p50_us','core_p95_us','ready_mean_us','ready_p50_us','ready_p95_us'):
                    require(_number(obj[k]) if ntokens else obj[k] is None,'Invalid event timing value')
                if 'target_layer' not in obj:
                    require(obj['decode_tokens']==ntokens and _number(obj['request_setup_ms'])
                            and _number(obj['request_retire_ms']), 'Invalid request timing accounting')
                    for k in ('token_mean_ms','token_p50_ms','token_p95_ms','token_sum_ms'):
                        require(_number(obj[k]) if ntokens else obj[k] is None,'Invalid token timing value')
                    if ntokens:
                        require(math.isclose(obj['token_mean_ms']*ntokens,obj['token_sum_ms'],rel_tol=1e-12,abs_tol=1e-9),
                                'Token sum and mean disagree')
    return {'records':len(records),'prefix_sha_count':len(partial_hashes),
            'policy_state_comparisons':len(records)*len(stream.POLICIES)*2,
            'limitations':'The last 40 request files were not pre-sealed before the failure; their timestamps, structure, source and state can be checked, but per-event timings cannot be independently reconstructed.'}


def recover_worker(round_index,attempt,lease):
    check_lease(lease);capture.budget(4<<20);plan=control._verify_plan()
    require(type(round_index) is int and 0<=round_index<3,'Invalid round')
    stage=f'timing{round_index}_full';job=plan['jobs'][stage]
    output=Path(job['output']);binding=read_json(output/'binding.json')
    require(binding['phase']=='timing' and binding['timing']['round']==round_index
            and binding['model_identity']==job['model_identity'] and binding['bank_identity']==job['bank_manifest_sha256'],
            'Timing binding differs from the frozen job')
    require(sha_file(job['request_manifest'])==job['request_manifest_sha256'], 'Manifest changed')
    rows=stream.ordered_rows(stream._read_manifest(job['request_manifest']))
    require(len(rows)==400 and binding['exploration_count']==360, 'Unexpected request-stage sizes')
    stream._verify_policy_lock(job['policy_lock'],binding)
    partial=stream._partial_completed(output,binding,360)
    require(partial is not None and len(partial['request_receipts'])==360, 'Exploration seal missing')
    oldseal=read_json(EX/f'policy_cpu_timing{round_index}_explore.json')
    require(oldseal['passed'] and oldseal['artifact_sha256']==sha_file(output/'exploration_complete.json'),
            'Controller exploration seal differs')
    qdir=control.QUALITY;qbinding=read_json(qdir/'binding.json');qcomplete=stream._completed(qdir,qbinding)
    qseal=read_json(EX/'policy_cpu_quality_full.json')
    require(qcomplete and qcomplete['request_count']==400 and qseal['passed']
            and qseal['artifact_sha256']==sha_file(qdir/'complete.json')
            and stream._lock_binding_fields(qbinding)==stream._lock_binding_fields(binding),
            'Independent complete quality reference differs')
    attempt,terminal,release=_failed_attempt(attempt,round_index)
    expected=[f'{i:04d}_{stream._file_token(row)}.json' for i,row in enumerate(rows)]
    require({p.name for p in (output/'requests').glob('*.json')}==set(expected), 'Missing or extra request receipt')
    require(set(partial['request_receipts'])==set(expected[:360]), 'Exploration receipt set differs')
    records=[];quality=[];request_shas={}
    started,finished=_parse_time(terminal['StartedAt']),_parse_time(terminal['FinishedAt'])
    for i,(row,name) in enumerate(zip(rows,expected)):
        check_lease(lease);path=output/'requests'/name;request_shas[name]=sha_file(path)
        if i<360:require(request_shas[name]==partial['request_receipts'][name],'Sealed exploration request changed')
        else:
            require(started-1<=path.stat().st_mtime<=finished+1,'Confirmation request timestamp outside failed attempt')
            for path_key,sha_key in (('metadata_path','metadata_sha256'),('trace_path','trace_sha256')):
                source=Path(row[path_key]);require(source.is_file() and not source.is_symlink()
                    and sha_file(source)==row[sha_key], 'Fresh source trajectory or metadata changed')
        records.append(read_json(path))
        qname=f'{i:04d}_{stream._file_token(row)}.json'
        require(qname in qcomplete['request_receipts'], 'Quality receipt missing')
        quality.append(read_json(qdir/'requests'/qname))
    audit=validate_records(rows,records,quality,binding,round_index,partial['request_receipts'])
    # Reading every JSON through the canonical JSON loader normalizes dict key
    # ordering; the unmodified original aggregator now sees identical schemas.
    check_lease(lease);outputs=stream._timing_aggregate_paired(output,records)
    for name,expected in request_shas.items():
        require(sha_file(output/'requests'/name)==expected,'A request changed during aggregation')
    proof={'passed':True,'stage':stage,'failed_attempt':str(attempt),'failed_exit_code':terminal['ExitCode'],
           'failed_worker_sha256':sha_file(attempt/'worker.log'),'failed_terminal_sha256':sha_file(attempt/'terminal.json'),
           'failed_release_sha256':sha_file(attempt/'release.json'),'manifest_sha256':sha_file(job['request_manifest']),
           'locked_policy_sha256':sha_file(job['policy_lock']),'exploration_sha256':sha_file(output/'exploration_complete.json'),
           'quality_sha256':sha_file(qdir/'complete.json'),'request_receipts':request_shas,'outputs':outputs,
           'audit':audit,'method':'original timing aggregator applied to sealed JSON rows; no predictor or GPU rerun',
           'recovery_source_sha256':sha_file(HERE),'at':now()}
    proofpath=EX/'recovery'/f'{stage}_proof.json'
    if proofpath.exists():
        old=read_json(proofpath);require({k:v for k,v in old.items() if k!='at'}=={k:v for k,v in proof.items() if k!='at'},
                                        'Existing recovery proof differs')
    else:atomic_json(proofpath,proof)
    receipt={'passed':True,'schema':stream.SCHEMA,'phase':'timing','policies':list(stream.POLICIES),
        'binding_sha256':digest(binding),'request_count':400,'measured_requests':400,
        'request_receipts':request_shas,'outputs':outputs,'round':round_index,
        'warmup_decode_steps_per_policy':min(binding['timing']['warmup_steps'],
                                             next(r['n_decode'] for r in rows[:360] if r['n_decode']>0)),
        'first_decode_separate':True,'policy_order':'per-request and per-round rotation of seeded base',
        'confirmation_limit':'fresh confirmation follows exploration in the same continuous fine-history stream; not an independent empty-cache run',
        'core_boundary':partial['core_boundary'],'ready_boundary':partial['ready_boundary'],
        'token_boundary':partial['token_boundary'],'excluded':partial['excluded'],
        'instrumentation':partial['instrumentation'],'actual_model_decode_overhead_measured':False,
        'confirmation_seen':True,'stage':'full_stream','recovered_after_csv_order_failure':True,
        'recovery_proof_sha256':sha_file(proofpath),'at':now()}
    target=output/'complete.json'
    if target.exists():
        old=read_json(target);require({k:v for k,v in old.items() if k!='at'}=={k:v for k,v in receipt.items() if k!='at'},
                                      'Existing timing completion differs')
    else:atomic_json(target,receipt)
    check_lease(lease);control._verify_plan();capture.budget();return receipt


def _identity():
    return {'source_sha256':sha_file(HERE),'tests_sha256':sha_file(TEST),
            'frozen_plan_sha256':sha_file(control.PLAN)}


def _publish_once(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        require(read_json(path)==value,'Existing recovery seal differs');return
    fd,temp=tempfile.mkstemp(prefix='.recovery-seal-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(value,f,sort_keys=True,indent=2,ensure_ascii=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.link(temp,path)
        directory=os.open(path.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:Path(temp).unlink(missing_ok=True)


def launch(round_index=None,failed_attempt=None,*,contracts=False):
    """Admit and seal one explicit CPU-only recovery or its fixture contracts."""
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    control._verify_plan();capture.budget(4<<20);identity=_identity()
    label='contracts' if contracts else f'timing{round_index}_full'
    if not contracts:
        require(type(round_index) is int and 0<=round_index<3 and failed_attempt is not None,'Round and attempt required')
        failed_attempt,terminal,release=_failed_attempt(failed_attempt,round_index)
        checked=read_json(EX/'recovery/contracts.json')
        require(checked['passed'] and checked['identity']==identity,'Matching recovery contracts required')
    old=shared.ROOT,shared.EXECUTION,shared.space
    shared.ROOT,shared.EXECUTION,shared.space=ROOT,EX,capture.budget
    try:
        with installed(evidence_path=EX/'recovery'/f'{label}_ownership.json'),shared.guarded() as guard:
            guard.RUN_LIMIT=capture.CAP
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EX,poll=1) as monitor:
                configure(monitor,ROOT,control.MODEL)
                env=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
                     'OPENBLAS_NUM_THREADS=1','MAX_JOBS=1']
                if contracts:
                    code=("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                          "s=unittest.TestLoader().loadTestsFromName('test_fine_policy_timing_recovery');"
                          "sys.exit(not unittest.TextTestRunner(verbosity=2).run(s).wasSuccessful())")
                    argv=env+['python3','-c',code]
                else:
                    argv=env+['python3','-m','moe_am.fine_policy_timing_recovery','worker',
                              '--round',str(round_index),'--attempt',str(failed_attempt),'--lease',str(monitor.path)]
                recovery_attempt=run_cpu_container(monitor,argv,label='fine500-recover-'+label)
        require(usable(recovery_attempt,False) and _identity()==identity,
                'Recovery worker, code identity or resource release failed')
        control._verify_plan()
        detail={'passed':True,'identity':identity,'at':now(),'recovery_attempt':str(recovery_attempt),
                'recovery_worker_sha256':sha_file(recovery_attempt/'worker.log'),
                'recovery_release_sha256':sha_file(recovery_attempt/'release.json'),'budget':capture.budget()}
        if contracts:
            atomic_json(EX/'recovery/contracts.json',detail);return detail
        stage=f'timing{round_index}_full';artifact=control._stage_artifact(stage)
        require(stream._completed(artifact.parent,read_json(artifact.parent/'binding.json')) is not None,
                'Recovered timing completion is not sealed')
        proof=EX/'recovery'/f'{stage}_proof.json'
        require(read_json(proof)['failed_exit_code']==1,'Original failed exit must remain explicit')
        detail.update(stage=stage,original_attempt=str(failed_attempt),original_exit_code=1,
                      original_worker_sha256=sha_file(failed_attempt/'worker.log'),
                      original_release_sha256=sha_file(failed_attempt/'release.json'),
                      recovery_proof_sha256=sha_file(proof),artifact_sha256=sha_file(artifact),
                      sources=read_json(control.PLAN)['sources'],attempt=str(recovery_attempt),
                      worker_sha256=sha_file(recovery_attempt/'worker.log'),
                      release_sha256=sha_file(recovery_attempt/'release.json'),
                      recovery_only=True)
        _publish_once(EX/f'policy_cpu_{stage}.json',detail)
        return detail
    finally:shared.ROOT,shared.EXECUTION,shared.space=old


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('contracts','recover','worker'))
    parser.add_argument('--round',type=int);parser.add_argument('--attempt');parser.add_argument('--lease')
    args=parser.parse_args()
    if args.command=='contracts':result=launch(contracts=True)
    elif args.command=='recover':result=launch(args.round,args.attempt)
    else:
        require(args.round is not None and args.attempt and args.lease,'Admitted worker arguments required')
        result=recover_worker(args.round,args.attempt,args.lease)
    print({'passed':result['passed'],'recovery_only':True},flush=True)


if __name__=='__main__':main()
