"""Guarded CPU-only mixed-key selection; never writes old phase markers."""
from __future__ import annotations

import argparse
import gzip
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
from .binding import make_binding

PACKAGE=Path(__file__).resolve().parent
BASE=study.EX/'selection_v2'
RESULT=study.ROOT/'selection_v2'
FILES=('__init__.py','binding.py','core.py','adapter.py','runner.py','test_core.py','test_runner.py','test_adapter.py')
MIXED=(study.PROJECT/'coarse1000_resume_v2/mixed_join.py')
MIXED_TEST=(study.PROJECT/'coarse1000_resume_v2/test_mixed_join.py')
TEST_MODULES=('coarse1000_select_v2.test_core','coarse1000_select_v2.test_runner',
              'coarse1000_select_v2.test_adapter','coarse1000_resume_v2.test_mixed_join')


def require(condition, message):
    if not condition: raise RuntimeError(message)


def source_hashes():
    require(not PACKAGE.is_symlink() and PACKAGE.is_dir(),'Unsafe selection package')
    result={}
    for name in FILES:
        path=PACKAGE/name
        require(not path.is_symlink() and path.is_file(),'Missing selection source: '+name)
        result['coarse1000_select_v2/'+name]=sha_file(path)
    for path in (MIXED,MIXED_TEST):
        require(not path.is_symlink() and path.is_file(),'Missing mixed join source')
        result[str(path.relative_to(study.PROJECT))]=sha_file(path)
    return dict(sorted(result.items()))


def current_config():
    legacy=study.verify_config()
    resume=continuation.current_config();continuation.verify_snapshot(resume)
    continuation.contract_receipt(resume); continuation.resume_receipt(resume)
    owner_path=continuation.RESULT/('owner_receipt_'+resume['identity']+'.json')
    smoke_marker,_=study.verify_marker('smoke',legacy['identity'])
    marker=read_json(smoke_marker);setup=study.ROOT/'phases/smoke/setup.json'
    require(not setup.is_symlink() and setup.is_file()
            and marker.get('outputs',{}).get('phases/smoke/setup.json')==sha_file(setup),
            'Original smoke model proof changed')
    model_sha=read_json(setup)['official_proof']['receipt_sha256']
    hashes=source_hashes()
    evidence=make_binding(legacy_identity=legacy['identity'],
        legacy_config_sha256=sha_file(study.ROOT/'run_config.json'),resume_identity=resume['identity'],
        resume_owner_sha256=sha_file(owner_path),build_manifest_sha256=sha_file(old.BUILD),
        validation_manifest_sha256=sha_file(old.VALIDATION),
        frozen_select_sha256=legacy['sources']['moe_am/coarse1000_layer1_select.py'],
        mixed_join_sha256=hashes['coarse1000_resume_v2/mixed_join.py'],adapter_sha256=digest(hashes),
        smoke_marker_sha256=sha_file(smoke_marker),model_receipt_sha256=model_sha)
    require(legacy['input_manifest_sha256'].get(str(old.BUILD))==evidence['build_manifest_sha256']
            and legacy['input_manifest_sha256'].get(str(old.VALIDATION))==evidence['validation_manifest_sha256'],
            'Original dataset manifests changed')
    return {'schema':'coarse1000-select-v2-config-v1','identity':evidence['identity'],
            'legacy_identity':legacy['identity'],'continuation_identity':resume['identity'],
            'continuation_owner_sha256':sha_file(owner_path),
            'build_manifest_sha256':evidence['build_manifest_sha256'],
            'validation_manifest_sha256':evidence['validation_manifest_sha256'],
            'model_receipt_sha256':model_sha,'source_sha256':hashes,'evidence':evidence}


def prepare():
    study.reserve_remaining();config=current_config();path=BASE/'config.json'
    if path.exists():
        require(not path.is_symlink() and read_json(path)==config,'Selection config changed')
    else:
        study.budget(sum((study.PROJECT/name).stat().st_size for name in config['source_sha256'])+(128<<10))
        BASE.mkdir(parents=True,exist_ok=True);directory=BASE/'source'/config['identity']
        directory.mkdir(parents=True,exist_ok=True)
        for name,expected in config['source_sha256'].items():
            source=study.PROJECT/name;dest=directory/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                require(not dest.is_symlink() and dest.is_file() and sha_file(dest)==expected,'Selection source collision')
                continue
            fd,tmp=tempfile.mkstemp(prefix='.'+dest.name+'.',suffix='.partial',dir=dest.parent)
            try:
                with os.fdopen(fd,'wb') as out,source.open('rb') as src:
                    shutil.copyfileobj(src,out);out.flush();os.fsync(out.fileno())
                require(sha_file(tmp)==expected,'Selection snapshot changed')
                os.link(tmp,dest,follow_symlinks=False)
            finally:Path(tmp).unlink(missing_ok=True)
        atomic_json(path,config)
    verify_snapshot(config);return config


def verify_snapshot(config):
    require(config==current_config(),'Selection identity or upstream evidence changed')
    for name,expected in config['source_sha256'].items():
        path=BASE/'source'/config['identity']/name
        require(not path.is_symlink() and path.is_file() and sha_file(path)==expected,
                'Selection snapshot missing or changed: '+name)
    return True


def read_config():
    """Read a previously frozen config; no Torch import, no output writes."""
    path=BASE/'config.json'
    require(not path.is_symlink() and path.is_file(),'Selection config missing')
    config=read_json(path);verify_snapshot(config);return config


def validate_job(job,config,kind):
    require(isinstance(job,dict) and job.get('kind')==kind and job.get('stage')=='select'
            and job.get('identity')==config['legacy_identity']
            and job.get('selection_identity')==config['identity']
            and job.get('selection_source_sha256')==config['source_sha256']
            and job.get('protocol')==study.protocol()
            and isinstance(job.get('attempt_id'),str)
            and re.fullmatch('[0-9a-f]{32}',job['attempt_id']) is not None,
            'Selection job identity differs')
    old.validate_job(job);verify_snapshot(config)


def worker_contracts(job,config):
    from moe_am.coarse1000_layer1_authorization import verify_worker_runtime
    validate_job(job,config,'contracts')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU test must hide CUDA')
    verify_worker_runtime('select',job)
    results=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromNames(TEST_MODULES))
    require(results.testsRun>0 and not results.errors and not results.failures and not results.skipped,
            'Selection fixed-image contracts failed or skipped')
    import torch
    require(not torch.cuda.is_initialized(),'CPU contracts initialized CUDA')
    check_lease(job['lease_path']);study.budget(65536)
    path=BASE/('contracts_proof_'+config['identity']+'.json')
    doc={'schema':'coarse1000-select-v2-contract-v1','identity':config['identity'],
         'passed':True,'tests':results.testsRun,'skipped':0,'cuda_initialized':False}
    if path.exists():require(not path.is_symlink() and read_json(path)==doc,'Contract proof collision')
    else:atomic_json(path,doc)
    return path


def _verify_owner(receipt,config,kind):
    attempt=Path(receipt.get('attempt',''))
    require(not attempt.is_symlink() and attempt.is_dir()
            and attempt.resolve().is_relative_to((study.EX/'guard/attempts').resolve()),'CPU owner path invalid')
    for name,key in (('terminal.json','terminal_sha256'),('release.json','release_sha256'),
                     ('complete.json','complete_sha256')):
        path=attempt/name
        require(not path.is_symlink() and path.is_file() and sha_file(path)==receipt.get(key),
                'CPU owner evidence changed: '+name)
    terminal,release,complete=(read_json(attempt/name) for name in ('terminal.json','release.json','complete.json'))
    require(type(terminal.get('ExitCode')) is int and terminal['ExitCode']==0
            and terminal.get('Running') is False and type(terminal.get('Pid')) is int and terminal['Pid']==0
            and terminal.get('OOMKilled') is False and release.get('released') is True
            and complete.get('passed') is True and complete.get('GPU') is False
            and complete.get('business_revoked') is False,'CPU owner did not release normally')
    job=Path(receipt.get('job_path',''))
    require(not job.is_symlink() and job.is_file() and job.resolve().is_relative_to((BASE/'jobs').resolve())
            and sha_file(job)==receipt.get('job_sha256'),'Selection owner job changed')
    doc=read_json(job)
    require(doc.get('kind')==kind and doc.get('selection_identity')==config['identity']
            and doc.get('identity')==config['legacy_identity']
            and doc.get('attempt_id')==receipt.get('attempt_id'),'Selection owner job identity differs')


def contract_receipt(config):
    path=BASE/('contracts_receipt_'+config['identity']+'.json')
    require(not path.is_symlink() and path.is_file(),'Selection CPU contracts missing')
    data=read_json(path);proof=BASE/('contracts_proof_'+config['identity']+'.json')
    require(data.get('passed') is True and data.get('identity')==config['identity']
            and not proof.is_symlink() and proof.is_file() and sha_file(proof)==data.get('proof_sha256'),
            'Selection contracts receipt changed')
    details=read_json(proof)
    require(details.get('schema')=='coarse1000-select-v2-contract-v1'
            and details.get('identity')==config['identity'] and details.get('passed') is True
            and type(details.get('tests')) is int and details['tests']>0
            and details.get('skipped')==0 and details.get('cuda_initialized') is False,
            'Selection contract proof invalid')
    _verify_owner(data,config,'contracts');return data


def worker_select(job,config):
    import torch
    from moe_am.coarse1000_layer1_authorization import verify_worker_runtime
    from moe_am.coarse1000_layer1_select_worker import _encoded,_atomic_replace,_publish_exact
    from .adapter import compute
    validate_job(job,config,'select');contract_receipt(config)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized(),
            'Selection worker must be CPU only')
    verify_worker_runtime('select',job)
    guard=lambda:check_lease(job['lease_path'])
    checkpoint_path=RESULT/'checkpoint.json'
    state=None
    if checkpoint_path.exists():
        require(not checkpoint_path.is_symlink() and checkpoint_path.is_file(),'Unsafe checkpoint')
        env=read_json(checkpoint_path);state=env.get('state')
        require(env.get('schema')=='coarse1000-select-v2-checkpoint-v1'
                and env.get('identity')==config['identity'] and isinstance(state,dict)
                and env.get('state_sha256')==digest(state),'Selection checkpoint binding differs')
    def checkpoint(value):
        envelope={'schema':'coarse1000-select-v2-checkpoint-v1','identity':config['identity'],
                  'state_sha256':digest(value),'state':value}
        _atomic_replace(checkpoint_path,_encoded(envelope),guard=guard,budget=study.budget)
    result,coverage=compute(config,guard=guard,budget=study.budget,checkpoint=checkpoint,resume_state=state)
    guard();verify_snapshot(config)
    coverage_bytes=gzip.compress(_encoded(coverage),compresslevel=6,mtime=0)
    import hashlib
    coverage_sha=hashlib.sha256(coverage_bytes).hexdigest()
    result.update(coverage_file='coverage.json.gz',coverage_sha256=coverage_sha,
                  continuation_identity=config['continuation_identity'])
    path=RESULT/'selection.json';cov=RESULT/'coverage.json.gz'
    _publish_exact(cov,coverage_bytes,guard=guard,budget=study.budget)
    _publish_exact(path,_encoded(result),guard=guard,budget=study.budget)
    proof=RESULT/('worker_complete_'+config['identity']+'_'+job['attempt_id']+'.json')
    _publish_exact(proof,_encoded({'schema':'coarse1000-select-v2-worker-v1','passed':True,
        'identity':config['identity'],'attempt_id':job['attempt_id'],
        'selection_sha256':sha_file(path),'coverage_sha256':sha_file(cov),
        'selected_count':result['selected_count'],'cuda_initialized':False}),guard=guard,budget=study.budget)
    return proof


def verify_selection_receipt(config):
    """Check released CPU owner, selection and coverage; never import Torch."""
    verify_snapshot(config);contract_receipt(config)
    path=RESULT/('owner_receipt_'+config['identity']+'.json')
    require(not path.is_symlink() and path.is_file(),'Selection owner receipt missing')
    data=read_json(path);attempt_id=data.get('attempt_id')
    require(data.get('passed') is True and data.get('identity')==config['identity']
            and isinstance(attempt_id,str) and re.fullmatch('[0-9a-f]{32}',attempt_id) is not None,
            'Selection receipt identity differs')
    proof=RESULT/('worker_complete_'+config['identity']+'_'+attempt_id+'.json')
    require(not proof.is_symlink() and proof.is_file() and sha_file(proof)==data.get('proof_sha256'),
            'Selection worker proof changed')
    doc=read_json(proof);selection=RESULT/'selection.json';coverage=RESULT/'coverage.json.gz'
    require(doc.get('schema')=='coarse1000-select-v2-worker-v1' and doc.get('passed') is True
            and doc.get('identity')==config['identity'] and doc.get('attempt_id')==attempt_id
            and doc.get('cuda_initialized') is False,'Selection worker proof invalid')
    for file,key in ((selection,'selection_sha256'),(coverage,'coverage_sha256')):
        require(not file.is_symlink() and file.is_file() and sha_file(file)==doc.get(key),
                'Selection output changed: '+file.name)
    selected=read_json(selection)
    require(selected.get('passed') is True and selected.get('run_identity')==config['identity']
            and selected.get('selection_evidence')==config['evidence']
            and selected.get('source_manifest_sha256')==config['build_manifest_sha256']
            and selected.get('continuation_identity')==config['continuation_identity']
            and selected.get('coverage_sha256')==doc['coverage_sha256']
            and type(selected.get('selected_count')) is int and 0<selected['selected_count']<=1000
            and selected['selected_count']==doc.get('selected_count')
            and len(selected.get('representatives',[]))==selected['selected_count'],
            'Selection output identity or geometry differs')
    _verify_owner(data,config,'select')
    return {**data,'selection_path':str(selection),'selection_sha256':doc['selection_sha256'],
            'coverage_sha256':doc['coverage_sha256'],
            'continuation_identity':config['continuation_identity'],
            'build_manifest_sha256':config['build_manifest_sha256']}


def host_run(kind):
    from moe_am.history_prediction import configure
    from moe_am.cpu_incremental_cpu_guard import cpu_monitor_type
    from moe_am.c4_guarded_docker_v1 import run_cpu_container
    from moe_am.speculating_experts import usable
    with study.controller_lock():
        config=prepare()
        if kind=='contracts' and (BASE/('contracts_receipt_'+config['identity']+'.json')).exists():
            return contract_receipt(config)
        if kind=='select':
            contract_receipt(config)
            if (RESULT/('owner_receipt_'+config['identity']+'.json')).exists():
                return verify_selection_receipt(config)
        with study.guarded() as guard:
            cls=cpu_monitor_type(study.monitor_type(guard.GammaBudgetMonitor))
            with cls(output=study.ROOT,execution=study.EX,poll=1) as monitor:
                configure(monitor,study.ROOT,study.MODEL)
                attempt_id=uuid.uuid4().hex
                job={'kind':kind,'stage':'select','identity':config['legacy_identity'],
                     'lease_path':str(monitor.path),'output_dir':str(study.ROOT),
                     'execution_dir':str(study.EX),'protocol':study.protocol(),
                     'attempt_id':attempt_id,'selection_identity':config['identity'],
                     'selection_source_sha256':config['source_sha256']}
                study.budget(65536);job_path=BASE/'jobs'/(kind+'_'+uuid.uuid4().hex+'.json')
                atomic_json(job_path,job)
                argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                      'CUDA_VISIBLE_DEVICES=','PYTHONDONTWRITEBYTECODE=1',
                      'python3','-m','coarse1000_select_v2.runner','worker','--job',str(job_path)]
                attempt=run_cpu_container(monitor,argv,label='coarse1000-select-v2-'+kind)
        require(usable(attempt,False) and read_json(attempt/'complete.json').get('passed') is True,
                'Selection CPU owner did not exit normally')
        verify_snapshot(config)
        if kind=='contracts':
            proof=BASE/('contracts_proof_'+config['identity']+'.json')
            receipt=BASE/('contracts_receipt_'+config['identity']+'.json')
        else:
            proof=RESULT/('worker_complete_'+config['identity']+'_'+attempt_id+'.json')
            receipt=RESULT/('owner_receipt_'+config['identity']+'.json')
        require(not proof.is_symlink() and proof.is_file() and read_json(proof).get('passed') is True,
                'Selection worker proof missing')
        data={'passed':True,'identity':config['identity'],'attempt':str(attempt),'attempt_id':attempt_id,
              'proof_sha256':sha_file(proof),'terminal_sha256':sha_file(attempt/'terminal.json'),
              'release_sha256':sha_file(attempt/'release.json'),'complete_sha256':sha_file(attempt/'complete.json'),
              'job_path':str(job_path),'job_sha256':sha_file(job_path),'at':now()}
        study.budget(65536);require(not receipt.exists() and not receipt.is_symlink(),'Selection receipt already exists')
        atomic_json(receipt,data)
        return contract_receipt(config) if kind=='contracts' else verify_selection_receipt(config)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('contracts','select','worker'));parser.add_argument('--job')
    args=parser.parse_args()
    if args.command=='worker':
        require(args.job is not None,'Worker job missing')
        config=read_config();job=read_json(args.job)
        if job.get('kind')=='contracts':worker_contracts(job,config)
        elif job.get('kind')=='select':worker_select(job,config)
        else:raise RuntimeError('Unknown selection worker kind')
    else:
        require(args.job is None,'Host does not accept a job')
        print(host_run(args.command),flush=True)

if __name__=='__main__':main()
