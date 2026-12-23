"""Independent fixed-image CPU validation and lightweight immutable data proof.

The worker reruns full grouping, tokenization, review and stream selection once
under the 2 CPU / 4 GiB guard. Later consumers only check every bound file and
source hash plus the real CPU container proof; they do not rebuild the data.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import re
import uuid

from .common import atomic_json, check_lease, digest, read_json, sha_file
from .paper_wildchat_supervisor import ROOT, EXECUTION, budget

DATA=ROOT/'inputs'
OUTPUT=ROOT/'data_verification_v4'
MODEL_REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'


def need(ok,message):
    if not ok:raise ValueError(message)


def regular(path):
    path=Path(path)
    need(path.is_absolute() and not path.is_symlink() and path.is_file(),'Missing/unsafe evidence: '+str(path))
    return path


def input_inventory():
    """Derive exact review membership and all real input/file hash bindings."""
    from . import paper1600_dataset_verify as data, paper_wildchat_data as original
    from .wildchat_spec import MODEL
    manifest_path=regular(DATA/'frozen_evaluation.json');manifest=read_json(manifest_path)
    need(manifest.get('schema')=='paper1600-frozen-evaluation-v1'
         and manifest.get('model_revision')==MODEL_REVISION,'Frozen evaluation identity differs')
    paths={}
    missing=object()
    def include(path,expected=missing):
        file=regular(path);name=str(file);actual=sha_file(file)
        if expected is not missing:
            need(isinstance(expected,str) and re.fullmatch(r'[0-9a-f]{64}',expected) is not None
                 and actual==expected,'Input SHA differs or is missing: '+name)
        if name in paths:need(paths[name]==actual,'Conflicting input identity: '+name)
        paths[name]=actual
    include(manifest_path)
    for key in ('source_files','review_files','conflict_files'):
        items=manifest.get(key)
        need(isinstance(items,dict) and items,'Incomplete frozen input evidence: '+key)
        for name,want in items.items():include(name,want)
    from . import paper1600_merge_control_v3 as merge_control
    owner=merge_control.verify_owner()
    owner_path=merge_control.CONTROL/'accepted.json'
    need(manifest['source_files'].get(str(owner_path))==sha_file(owner_path),
         'Frozen data does not bind the completed merge owner')
    for name,want in owner['attempt_sha256'].items():
        need(name in ('launch.json','terminal.json','complete.json','worker.log'),
             'Unexpected merge attempt artifact')
        include(Path(owner['attempt'])/name,want)
    actual_reviews={str(path):sha_file(regular(path)) for path in data._review_files()}
    need(manifest['review_files']==actual_reviews,'Input review membership changed')
    actual_conflicts={str(data.REVIEW/name):sha_file(regular(data.REVIEW/name)) for name in data.CONFLICT_FILES}
    need(manifest['conflict_files']==actual_conflicts,'Same-task conflict evidence changed')
    streams=manifest.get('streams')
    need(isinstance(streams,dict) and set(streams)==set(data.SCOPES),'Frozen stream scopes differ')
    for scope,item in streams.items():
        expected=DATA/(scope+'.jsonl')
        need(item.get('path')==str(expected),'Frozen stream path differs')
        include(expected,item.get('rows_sha256'))
    prep=read_json(regular(DATA/'preparation.json'))
    source_hashes=prep.get('source',{}).get('source_sha256')
    need(isinstance(source_hashes,dict) and set(source_hashes)=={str(p) for p in original.source_files().values()},
         'Original source inventory incomplete')
    for name,want in source_hashes.items():include(name,want)
    for which in ('chat_recall','chat_recall_extended'):
        config=read_json(regular(DATA/which/'config.json'))
        bound=config.get('source_sha256');protected=config.get('protected_gsm8k',{}).get('files')
        need(isinstance(bound,dict) and bound and isinstance(protected,dict) and len(protected)==3,
             'Recall source/GSM8K protection inventory incomplete')
        for items in (bound,protected):
            for name,want in items.items():include(name,want)
        tok=config.get('tokenizer',{});model=Path(MODEL).resolve()
        need(tok.get('path')==str(model) and tok.get('revision')==MODEL_REVISION
             and isinstance(tok.get('files_sha256'),dict) and tok['files_sha256'],
             'Tokenizer identity differs')
        include(model/'.moe_am_verified.json',tok.get('receipt_sha256'))
        for name,want in tok['files_sha256'].items():
            need(Path(name).name==name,'Unsafe tokenizer metadata path');include(model/name,want)
    return {'paths':dict(sorted(paths.items())),'review_members':sorted(actual_reviews),
            'conflict_members':sorted(actual_conflicts),'evaluation_sha256':sha_file(manifest_path),
            'streams':streams}


def worker(lease,nonce):
    import torch
    from .paper1600_source_manifest import current,native_artifacts
    from .paper1600_dataset_verify import validate_frozen_evaluation
    need(re.fullmatch(r'[0-9a-f]{32}',nonce or '') is not None,'Invalid attempt nonce')
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
         and torch.__version__=='2.11.0+cu130','Expected fixed CPU-only image')
    torch.set_num_threads(1);check_lease(lease)
    source=current();native=native_artifacts();before=input_inventory()
    config={'model_revision':MODEL_REVISION,'evaluation':{'manifest_path':str(DATA/'frozen_evaluation.json'),
             'manifest_sha256':before['evaluation_sha256']}}
    result=validate_frozen_evaluation(config)
    need(result.get('passed') is True and result.get('evaluation_sha256')==before['evaluation_sha256'],
         'Full independent data verification failed')
    check_lease(lease);after=input_inventory()
    need(after==before and current()==source and native_artifacts()==native and not torch.cuda.is_initialized(),
         'Input, source, native artifact or CUDA state changed during verification')
    proof={'schema':'paper1600-fixed-image-data-proof-v1','passed':True,'nonce':nonce,
           'cuda_initialized':False,'torch':torch.__version__,'source_sha256':source,
           'source_identity':digest(source),'native_artifact_sha256':native,'input_inventory':before,
           'evaluation':result}
    path=OUTPUT/('worker_'+nonce+'.json')
    need(not path.exists() and not path.is_symlink(),'Data proof already exists')
    budget(2<<20);atomic_json(path,proof)
    return path


def _attempt(attempt,nonce):
    from .speculating_experts import usable
    from .spec import BASE_IMAGE
    from . import guard
    from .coarse1000_layer1_authorization import _kernel
    attempt=Path(attempt)
    need(not attempt.is_symlink() and attempt.is_dir()
         and attempt.resolve().is_relative_to((EXECUTION/'guard'/'attempts').resolve()),'Invalid data verification owner')
    names=('terminal.json','release.json','complete.json','launch.json','applied_limits.json',
           'kernel_limits.json','kernel_approved.json','worker.log')
    for name in names:regular(attempt/name)
    launch=read_json(attempt/'launch.json');done=read_json(attempt/'complete.json')
    release=read_json(attempt/'release.json');argv=launch.get('argv')
    need(isinstance(argv,list) and 'moe_am.paper1600_data_seal' in argv and BASE_IMAGE in argv
         and '--gpus' not in argv and '--nonce' in argv and argv.index('--nonce')+1<len(argv)
         and argv[argv.index('--nonce')+1]==nonce and '--cpus' in argv and argv[argv.index('--cpus')+1]=='2'
         and '--memory' in argv and argv[argv.index('--memory')+1]=='4g'
         and '--approval' in argv and '--token' in argv and argv.index('--approval')+1<len(argv)
         and argv.index('--token')+1<len(argv) and argv[argv.index('--approval')+1]==str(attempt/'kernel_approved.json')
         and read_json(attempt/'kernel_approved.json').get('token')==argv[argv.index('--token')+1]
         and launch.get('gpu') is False and done.get('GPU') is False and done.get('passed') is True
         and done.get('business_revoked') is False and done.get('container')==launch.get('name')
         and release.get('name')==launch.get('name') and release.get('attempt_tag')==launch.get('attempt_tag')
         and release.get('creation',{}).get('released') is True and release.get('start',{}).get('released') is True
         and usable(attempt,False),'CPU data verification did not finish/release under fixed constraints')
    guard.verify_limits(read_json(attempt/'applied_limits.json'),False)
    _kernel(read_json(attempt/'kernel_limits.json'),guard.DEVICES,gpu=False)
    return {name:sha_file(attempt/name) for name in names}


def verify_receipt(owner,*,config=None):
    """Verify every owner, immutable dependency and prevalidated result."""
    from .paper1600_source_manifest import current,native_artifacts
    need(isinstance(owner,dict) and owner.get('schema')=='paper1600-data-owner-v1'
         and owner.get('passed') is True and re.fullmatch(r'[0-9a-f]{32}',owner.get('nonce','')),
         'Data verification owner is invalid')
    need(_attempt(owner['attempt'],owner['nonce'])==owner.get('attempt_sha256'),'CPU owner evidence changed')
    proofpath=regular(OUTPUT/('worker_'+owner['nonce']+'.json'))
    need(sha_file(proofpath)==owner.get('worker_sha256'),'Data validation worker evidence changed')
    proof=read_json(proofpath)
    need(proof.get('schema')=='paper1600-fixed-image-data-proof-v1' and proof.get('passed') is True
         and proof.get('nonce')==owner['nonce'] and proof.get('torch')=='2.11.0+cu130'
         and proof.get('cuda_initialized') is False and proof.get('source_sha256')==current()
         and proof.get('source_identity')==digest(proof['source_sha256'])
         and proof.get('native_artifact_sha256')==native_artifacts() and proof.get('input_inventory')==input_inventory(),
         'Validated source, review membership or input evidence changed')
    result=proof.get('evaluation')
    need(isinstance(result,dict) and result.get('passed') is True
         and result.get('evaluation_sha256')==proof['input_inventory']['evaluation_sha256']
         and result.get('streams')==proof['input_inventory'].get('streams')
         and isinstance(result.get('streams'),dict) and set(result['streams'])=={'main','repeat80','ablation16'},
         'Validated evaluation identity is incomplete')
    if config is not None:
        need(config.get('model_revision')==MODEL_REVISION and config.get('evaluation')=={
            'manifest_path':str(DATA/'frozen_evaluation.json'),
            'manifest_sha256':result['evaluation_sha256']},'Config differs from validated input')
        if 'source_sha256' in config:
            need(config['source_sha256']==proof['source_sha256']
                 and config.get('source_identity')==proof['source_identity']
                 and config.get('native_artifact_sha256')==proof['native_artifact_sha256'],
                 'Config differs from source/native inventory validated by CPU')
    return result


def lightweight_verify(config):
    need(isinstance(config,dict) and isinstance(config.get('source_sha256'),dict)
         and isinstance(config.get('native_artifact_sha256'),dict),'Frozen source config required')
    path=regular(OUTPUT/'accept.json')
    need(config.get('data_owner_path')==str(path) and config.get('data_owner_sha256')==sha_file(path),
         'Config is not bound to the CPU data verification owner')
    return verify_receipt(read_json(path),config=config)


def verify_before_freeze(config):
    return verify_receipt(read_json(regular(OUTPUT/'accept.json')),config=config)


def _run():
    from .paper_wildchat_supervisor import guarded_budget
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .history_prediction import configure
    if (OUTPUT/'accept.json').exists():
        return verify_before_freeze({'model_revision':MODEL_REVISION,'evaluation':{
            'manifest_path':str(DATA/'frozen_evaluation.json'),'manifest_sha256':sha_file(DATA/'frozen_evaluation.json')}})
    nonce=uuid.uuid4().hex
    with guarded_budget() as guard:
        cls=cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EXECUTION,poll=1) as monitor:
            configure(monitor,ROOT,'/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
            attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3','-m','moe_am.paper1600_data_seal',
                'worker','--lease',str(monitor.path),'--nonce',nonce],label='paper1600-data-verify')
    path=regular(OUTPUT/('worker_'+nonce+'.json'))
    owner={'schema':'paper1600-data-owner-v1','passed':True,'nonce':nonce,'attempt':str(attempt),
           'attempt_sha256':_attempt(attempt,nonce),'worker_sha256':sha_file(path)}
    verify_receipt(owner);budget(1<<20)
    need(not (OUTPUT/'accept.json').exists() and not (OUTPUT/'accept.json').is_symlink(),
         'Concurrent data owner appeared; do not overwrite')
    atomic_json(OUTPUT/'accept.json',owner)
    return owner


def run():
    """One validation owner at a time; recovery never rewrites an owner."""
    budget(1<<14);EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'data_verification.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _run()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','worker'))
    parser.add_argument('--lease');parser.add_argument('--nonce');args=parser.parse_args()
    if args.command=='worker':
        need(args.lease and args.nonce,'A real CPU lease and nonce are required');print(worker(args.lease,args.nonce))
    else: print(run())


if __name__=='__main__':main()
