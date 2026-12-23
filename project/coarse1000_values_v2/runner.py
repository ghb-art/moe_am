"""Replay native dense m0 for the union of new and baseline representatives.

Uses the original model, decode token IDs, memory monitor and study budget.
It writes only new v2 value sidecars and does not create an old stage marker.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
import uuid

from moe_am import coarse_1000_layer1 as study
from moe_am import coarse1000_layer1_worker as old
from moe_am.common import atomic_json, check_lease, digest, now, read_json, sha_file
from coarse1000_resume_v2 import runner as continuation

PACKAGE=Path(__file__).resolve().parent
FILES=('__init__.py','runner.py','test_runner.py')
BASE=study.EX/'values_v2'
RESULT=study.ROOT/'supplement'/'values_v2'
DATA=study.ROOT/'supplement'/'selected_m0_v2'
TESTS=('coarse1000_values_v2.test_runner',)


def require(value, message):
    if not value: raise RuntimeError(message)


def source_hashes():
    require(PACKAGE.is_dir() and not PACKAGE.is_symlink(), 'Unsafe values source directory')
    output={}
    for name in FILES:
        file=PACKAGE/name
        require(file.is_file() and not file.is_symlink(), 'Values source missing: '+name)
        output[name]=sha_file(file)
    return output


def upstream():
    """Read and recheck all three immutable predecessor identities."""
    from coarse1000_select_v2 import runner as select
    legacy=study.verify_config()
    for name in ('contracts','smoke'):
        require(study.completed(name,legacy), 'Old verified prerequisite missing: '+name)
    prior=continuation.current_config(); continuation.verify_snapshot(prior)
    resume_receipt=continuation.resume_receipt(prior)
    candidate=select.read_config(); select_receipt=select.verify_selection_receipt(candidate)
    require(select_receipt['continuation_identity']==prior['identity'] and
            select_receipt['build_manifest_sha256']==sha_file(old.BUILD), 'Selection upstream differs')
    require(sha_file(old.OLD)==legacy['input_manifest_sha256'][str(old.OLD)], 'Baseline selection changed')
    path=Path(select_receipt['selection_path'])
    require(path.is_file() and not path.is_symlink() and
            sha_file(path)==select_receipt['selection_sha256'], 'New selection changed')
    return legacy,prior,resume_receipt,candidate,select_receipt


def current_config():
    legacy,prior,resume_receipt,candidate,selected=upstream()
    body={'schema':'coarse1000-values-v2','legacy_identity':legacy['identity'],
          'legacy_config_sha256':sha_file(study.ROOT/'run_config.json'),
          'continuation_identity':prior['identity'], 'continuation_receipt_sha256':sha_file(
              continuation.RESULT/('owner_receipt_'+prior['identity']+'.json')),
          'selection_identity':candidate['identity'], 'selection_sha256':selected['selection_sha256'],
          'selection_path':selected['selection_path'], 'baseline_sha256':sha_file(old.OLD),
          'build_manifest_sha256':sha_file(old.BUILD), 'revision':old.REVISION,
          'storage':'native BF16 dense m0, only union coordinates; legacy data read-only',
          'source_sha256':source_hashes()}
    return dict(body,identity=digest(body))


def prepare():
    study.reserve_remaining(); config=current_config(); path=BASE/'config.json'
    if path.exists():
        require(path.is_file() and not path.is_symlink() and read_json(path)==config,'Values config changed')
    else:
        study.budget(sum((PACKAGE/n).stat().st_size for n in FILES)+(128<<10))
        BASE.mkdir(parents=True,exist_ok=True)
        directory=BASE/'source'/config['identity']; directory.mkdir(parents=True,exist_ok=True)
        for name,expected in config['source_sha256'].items():
            target=directory/name
            if target.exists():
                require(target.is_file() and not target.is_symlink() and sha_file(target)==expected,
                        'Values snapshot collision')
                continue
            fd,tmp=tempfile.mkstemp(prefix='.'+name+'.',suffix='.partial',dir=directory)
            try:
                with os.fdopen(fd,'wb') as out,(PACKAGE/name).open('rb') as inp:
                    shutil.copyfileobj(inp,out);out.flush();os.fsync(out.fileno())
                require(sha_file(tmp)==expected,'Values snapshot differs')
                os.link(tmp,target,follow_symlinks=False)
            finally:Path(tmp).unlink(missing_ok=True)
        atomic_json(path,config)
    verify_snapshot(config);return config


def verify_snapshot(config):
    require(config==current_config(),'Values source or predecessor identity changed')
    for name,expected in config['source_sha256'].items():
        path=BASE/'source'/config['identity']/name
        require(path.is_file() and not path.is_symlink() and sha_file(path)==expected,
                'Values source snapshot changed: '+name)


def read_config():
    """Read the frozen values identity without creating data or loading Torch."""
    path=BASE/'config.json'
    require(path.is_file() and not path.is_symlink(),'Values config missing')
    config=read_json(path);verify_snapshot(config);return config


def validate_job(job,config,kind):
    require(isinstance(job,dict) and job.get('kind')==kind and job.get('stage')=='values' and
            job.get('identity')==config['legacy_identity'] and job.get('values_identity')==config['identity'] and
            job.get('values_source_sha256')==config['source_sha256'] and job.get('protocol')==study.protocol() and
            isinstance(job.get('attempt_id'),str) and re.fullmatch('[0-9a-f]{32}',job['attempt_id']) is not None,
            'Values job identity differs')
    old.validate_job(job);verify_snapshot(config)


def selected_rows(config):
    """Validate precise candidate/baseline union before any replay."""
    candidate=read_json(config['selection_path']); baseline=read_json(old.OLD); build,_=old.manifests()
    require(candidate.get('source_manifest_sha256')==config['build_manifest_sha256'] and
            baseline.get('source_manifest_sha256')==config['build_manifest_sha256'],
            'Selection manifests differ')
    coordinates=old.selected_coordinates(candidate,baseline,build)
    grouped={}
    for rid,step in coordinates:grouped.setdefault(rid,[]).append(step)
    require(bool(coordinates) and len(coordinates)<=2000,'Selected union size invalid')
    return build['traces'],coordinates,grouped


def binding(config,row):
    return {'schema':'coarse1000-selected-m0-v2','model_revision':old.REVISION,
            'values_identity':config['identity'],'legacy_identity':config['legacy_identity'],
            'continuation_identity':config['continuation_identity'],
            'selection_sha256':config['selection_sha256'],'baseline_sha256':config['baseline_sha256'],
            'request_id':row['id'],'source_trace_sha256':row['trace_sha256']}


def run_values(job,config,model,gate,memory):
    import torch
    from safetensors.torch import load_file,save_file
    from moe_am.coarse1000_layer1_supplement import replay_request,commit_request
    rows,coordinates,groups=selected_rows(config);guard=lambda:check_lease(job['lease_path'])
    receipts=[]
    for row in rows:
        if row['id'] not in groups:continue
        guard();memory();steps,ids=old._source_coordinates(row,guard);wanted=groups[row['id']]
        existing=old._existing_receipt(DATA,row,binding(config,row),guard)
        if existing:
            path,receipt=existing;saved=load_file(str(path),device='cpu')
            require(set(saved)=={'decode_steps','input_token_ids','dense_m0'} and
                    saved['decode_steps'].tolist()==wanted and torch.equal(saved['input_token_ids'],ids[wanted]) and
                    saved['dense_m0'].shape==(len(wanted),2048) and saved['dense_m0'].dtype==torch.bfloat16,
                    'Committed m0 coordinates/dtype differ')
        else:
            trace,metadata=old.source_request(row,'build',guard)
            out=replay_request(model,trace,metadata,gate,source_schema='wildchat_build',lease=job['lease_path'])
            payload={'decode_steps':out['decode_steps'][wanted].contiguous(),
                     'input_token_ids':out['input_token_ids'][wanted].contiguous(),
                     'dense_m0':out['dense_m0'][wanted].contiguous()}
            sealed=commit_request(DATA,row['id'],binding(config,row),payload,lease=job['lease_path'],
                                  budget=study.budget,save_tensor=save_file)
            path=Path(sealed['path']);old._verify_tensor_file(path,payload,guard=guard)
            receipt=DATA/(hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.json')
            del trace,metadata,out,payload
        receipts.append({'request_id':row['id'],'source_trace_sha256':row['trace_sha256'],
                         'decode_steps':wanted,'receipt_sha256':sha_file(receipt)})
        print('selected m0 requests:',len(receipts),'/',len(groups),flush=True)
    require(len(receipts)==len(groups),'Selected source requests missing')
    return {'passed':True,'identity':config['identity'],'selected_coordinate_count':len(coordinates),
            'request_count':len(groups),'receipts':receipts,'selection_sha256':config['selection_sha256'],
            'baseline_sha256':config['baseline_sha256'],'old_values_stage_complete':False}


def verify_saved(config,result):
    require(isinstance(result,dict) and result.get('passed') is True and result.get('identity')==config['identity'] and
            result.get('old_values_stage_complete') is False and
            result.get('selection_sha256')==config['selection_sha256'] and
            result.get('baseline_sha256')==config['baseline_sha256'],'Values result invalid')
    rows,coordinates,groups=selected_rows(config);by_id={r['id']:r for r in rows}
    entries=result.get('receipts')
    require(isinstance(entries,list) and len(entries)==len(groups) and
            result.get('selected_coordinate_count')==len(coordinates) and
            result.get('request_count')==len(groups),'Values receipt count differs')
    seen=set()
    for entry in entries:
        rid=entry.get('request_id');row=by_id.get(rid)
        require(row is not None and rid in groups and rid not in seen and
                entry.get('decode_steps')==groups[rid] and entry.get('source_trace_sha256')==row['trace_sha256'],
                'Values receipt coordinate/source differs')
        found=old._existing_receipt(DATA,row,binding(config,row),lambda:None)
        require(found is not None and sha_file(found[1])==entry.get('receipt_sha256'),
                'Values receipt or data changed: '+rid)
        seen.add(rid)
    require(seen==set(groups),'Missing selected values receipts')
    return True


def validate_worker(job,config,kind):
    from moe_am.coarse1000_layer1_authorization import verify_worker_runtime
    validate_job(job,config,kind);verify_worker_runtime('contracts' if kind=='contracts' else 'values',job)


def worker_contracts(job,config):
    validate_worker(job,config,'contracts')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU test must hide CUDA')
    result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    require(result.testsRun>0 and not result.errors and not result.failures and not result.skipped,'Contracts failed')
    import torch
    require(not torch.cuda.is_initialized(),'CPU contracts initialized CUDA')
    check_lease(job['lease_path']);study.budget(65536)
    path=BASE/('contracts_proof_'+config['identity']+'.json')
    proof={'passed':True,'identity':config['identity'],'tests':result.testsRun,'skipped':0,'cuda_initialized':False}
    if path.exists():require(not path.is_symlink() and read_json(path)==proof,'Contract proof collision')
    else:atomic_json(path,proof)


def worker_values(job,config):
    validate_worker(job,config,'values');verify_contract(config)
    import torch
    from moe_am.history_capture_v2 import decoder_spec,load_native,runtime_precision,validate_architecture
    from moe_am.local_single_cpu_core import CpuGateBank
    from moe_am.gamma_async_cpu_index import CpuGammaGate
    from moe_am.wildchat_collect import _memory_guard,_parameter_device_bytes
    study.budget(1<<20);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('highest')
    expected=read_json(old.SOURCE/'collection/build/identity.json')
    require(runtime_precision()==expected['binding']['precision'],'Original precision differs')
    native={'model_key':'deepseek','model_path':str(study.MODEL),'revision':old.REVISION,
            'lease_path':job['lease_path'],'gpu_memory_gib':34,'cpu_memory_gib':48}
    memory=_memory_guard(job['lease_path'],study.ROOT);model=tokenizer=modules=gate=None
    try:
        torch.cuda.reset_peak_memory_stats();model,tokenizer,loading,proof=load_native(native)
        memory();spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
        require(spec['source_sha256']==expected['binding']['model_source_sha256'],'Native decoder source differs')
        gate=CpuGammaGate(CpuGateBank.from_checkpoint(study.MODEL,layers=(1,2)))
        result=run_values(job,config,model,gate,memory)
        torch.cuda.synchronize();memory();check_lease(job['lease_path']);verify_snapshot(config)
        RESULT.mkdir(parents=True,exist_ok=True);study.budget(1<<20)
        path=RESULT/('worker_complete_'+config['identity']+'_'+job['attempt_id']+'.json')
        output={'passed':True,'identity':config['identity'],'attempt_id':job['attempt_id'],'result':result,
                'native_source_sha256':spec['source_sha256'],'precision':runtime_precision(),
                'official_proof':proof,'parameter_device_bytes':_parameter_device_bytes(model)}
        if path.exists():require(not path.is_symlink() and read_json(path)==output,'Values proof collision')
        else:atomic_json(path,output)
    finally:
        if torch.cuda.is_initialized():torch.cuda.synchronize()
        modules=gate=tokenizer=model=None;gc.collect();memory.stop()


def verify_owner(config,kind):
    verify_snapshot(config)
    folder=BASE if kind=='contracts' else RESULT
    receipt=folder/(('contracts_receipt_' if kind=='contracts' else 'owner_receipt_')+config['identity']+'.json')
    require(receipt.is_file() and not receipt.is_symlink(),'Values owner receipt missing')
    data=read_json(receipt);aid=data.get('attempt_id')
    require(data.get('passed') is True and data.get('identity')==config['identity'] and
            isinstance(aid,str) and re.fullmatch('[0-9a-f]{32}',aid) is not None,'Values receipt identity differs')
    proof=BASE/('contracts_proof_'+config['identity']+'.json') if kind=='contracts' else RESULT/(
        'worker_complete_'+config['identity']+'_'+aid+'.json')
    require(proof.is_file() and not proof.is_symlink() and sha_file(proof)==data.get('proof_sha256'),
            'Values worker proof changed')
    body=read_json(proof);require(body.get('passed') is True and body.get('identity')==config['identity'],
                                  'Values worker proof invalid')
    if kind=='contracts':
        require(type(body.get('tests')) is int and body['tests']>0 and body.get('skipped')==0 and
                body.get('cuda_initialized') is False,'Values contract proof invalid')
    else:
        require(body.get('attempt_id')==aid,'Values worker attempt differs');verify_saved(config,body['result'])
    attempt=Path(data.get('attempt',''))
    require(attempt.is_dir() and not attempt.is_symlink() and
            attempt.resolve().is_relative_to((study.EX/'guard'/'attempts').resolve()),'Unsafe values attempt')
    for name,field in (('terminal.json','terminal_sha256'),('release.json','release_sha256'),
                       ('complete.json','complete_sha256')):
        file=attempt/name;require(file.is_file() and not file.is_symlink() and sha_file(file)==data.get(field),
                                  'Values owner proof changed: '+name)
    terminal,release,complete=(read_json(attempt/n) for n in ('terminal.json','release.json','complete.json'))
    require(type(terminal.get('ExitCode')) is int and terminal['ExitCode']==0 and terminal.get('Running') is False and
            type(terminal.get('Pid')) is int and terminal['Pid']==0 and terminal.get('OOMKilled') is False and
            release.get('released') is True and complete.get('passed') is True and
            complete.get('business_revoked') is False and complete.get('GPU') is (kind=='values') and
            (kind!='values' or release.get('gpu_release',{}).get('verified') is True),
            'Values owner did not release normally')
    job=Path(data.get('job_path',''))
    require(job.is_file() and not job.is_symlink() and job.resolve().is_relative_to((BASE/'jobs').resolve()) and
            sha_file(job)==data.get('job_sha256'),'Values job changed')
    job_data=read_json(job);require(job_data.get('values_identity')==config['identity'] and
        job_data.get('attempt_id')==aid and job_data.get('kind')==kind,'Values job identity differs')
    return data


def verify_contract(config):return verify_owner(config,'contracts')


def verify_values_receipt(config):
    """Check owner release and every per-request BF16 value sidecar."""
    return verify_owner(config,'values')


def host_run(kind):
    from moe_am.history_prediction import configure
    from moe_am.cpu_incremental_cpu_guard import cpu_monitor_type
    from moe_am.c4_guarded_docker_v1 import run_cpu_container
    from moe_am.gamma_fullgpu_exit_guard_v3 import installed
    from moe_am.speculating_experts import usable
    with study.controller_lock():
        config=prepare();folder=BASE if kind=='contracts' else RESULT
        receipt=folder/(('contracts_receipt_' if kind=='contracts' else 'owner_receipt_')+config['identity']+'.json')
        if receipt.exists():return verify_owner(config,kind)
        if kind=='values':verify_contract(config)
        with study.guarded() as guard:
            cls=study.monitor_type(guard.GammaBudgetMonitor)
            if kind=='contracts':cls=cpu_monitor_type(cls)
            with cls(output=study.ROOT,execution=study.EX,poll=1) as monitor:
                configure(monitor,study.ROOT,study.MODEL);aid=uuid.uuid4().hex
                job={'kind':kind,'stage':'values','identity':config['legacy_identity'],'lease_path':str(monitor.path),
                     'output_dir':str(study.ROOT),'execution_dir':str(study.EX),'protocol':study.protocol(),
                     'attempt_id':aid,'values_identity':config['identity'],'values_source_sha256':config['source_sha256']}
                study.budget(65536);job_path=BASE/'jobs'/(kind+'_'+aid+'.json');atomic_json(job_path,job)
                argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
                if kind=='contracts':argv.append('CUDA_VISIBLE_DEVICES=')
                argv+=['python3','-m','coarse1000_values_v2.runner','worker','--job',str(job_path)]
                if kind=='contracts':attempt=run_cpu_container(monitor,argv,label='coarse1000-values-v2-contracts')
                else:
                    with installed(guard,study.EX/'gpu_exit_values_v2.json',
                                   lambda:guard.guard.running_allowed(monitor.state)):
                        attempt=guard.run_gpu_container(monitor,argv,label='coarse1000-values-v2')
        require(usable(attempt,kind=='values') and read_json(attempt/'complete.json').get('passed') is True,
                'Values owner did not finish with verified release')
        verify_snapshot(config)
        proof=BASE/('contracts_proof_'+config['identity']+'.json') if kind=='contracts' else RESULT/(
            'worker_complete_'+config['identity']+'_'+aid+'.json')
        require(proof.is_file() and not proof.is_symlink() and read_json(proof).get('passed') is True,
                'Values worker proof missing')
        if kind=='values':verify_saved(config,read_json(proof)['result'])
        data={'passed':True,'identity':config['identity'],'attempt_id':aid,'attempt':str(attempt),
              'proof_sha256':sha_file(proof),'terminal_sha256':sha_file(attempt/'terminal.json'),
              'release_sha256':sha_file(attempt/'release.json'),'complete_sha256':sha_file(attempt/'complete.json'),
              'job_path':str(job_path),'job_sha256':sha_file(job_path),'at':now()}
        study.budget(65536);require(not receipt.exists() and not receipt.is_symlink(),'Values receipt collision')
        atomic_json(receipt,data);return verify_owner(config,kind)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('contracts','values','worker'))
    parser.add_argument('--job');args=parser.parse_args()
    if args.command=='worker':
        require(args.job is not None,'Worker job required');config=read_json(BASE/'config.json');job=read_json(args.job)
        if job.get('kind')=='contracts':worker_contracts(job,config)
        elif job.get('kind')=='values':worker_values(job,config)
        else:raise RuntimeError('Unknown values worker')
    else:
        require(args.job is None,'Host does not accept worker job');print(host_run(args.command),flush=True)


if __name__=='__main__':main()
