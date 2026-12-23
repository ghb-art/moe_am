"""Bounded resumable official Qwen3.6 assets, independent from science edits."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
import urllib.error

from .common import BusinessBusy,atomic_json,check_lease,now,read_json,sha_file
from . import qwen36_spec as spec


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    old=base.ROOT,base.EXECUTION,base.space
    base.ROOT,base.EXECUTION,base.space=spec.ROOT,spec.EXECUTION,spec.budget
    try:
        with base.guarded() as guard:yield guard
    finally:base.ROOT,base.EXECUTION,base.space=old


def prepare_inputs(lease):
    from transformers import AutoConfig,AutoTokenizer
    old=read_json(spec.SOURCE_MANIFEST);source=Path(old['prompt_path'])
    if sha_file(source)!=old['prompts_sha256']:raise ValueError('Original GSM8K text source changed')
    groups={str(x['id']):x['document_group'] for x in old['traces']}
    cfg=AutoConfig.from_pretrained(str(spec.MODEL_PATH),local_files_only=True,trust_remote_code=False)
    text=cfg.text_config
    if (text.num_hidden_layers,text.hidden_size,text.num_experts,text.num_experts_per_tok)!=(40,2048,256,8):
        raise ValueError('Pinned Qwen3.6 structure differs')
    tokenizer=AutoTokenizer.from_pretrained(str(spec.MODEL_PATH),local_files_only=True,trust_remote_code=False)
    rows=[]
    for line in source.read_text().splitlines():
        check_lease(lease);item=json.loads(line);prompt=item['prompt'];ids=tokenizer.encode(prompt,add_special_tokens=True)
        if not ids or len(ids)>512:raise ValueError('Original full question violates512 limit: '+item['id'])
        if __import__('hashlib').sha256(prompt.encode()).hexdigest()!=item['text_sha256']:raise ValueError('Question text SHA differs')
        rows.append({**item,'input_ids':ids,'prompt_length':len(ids),'document_group':groups[str(item['id'])],
            'tokenizer_repo':spec.REPO,'tokenizer_revision':spec.REVISION,'add_special_tokens':True})
    if len(rows)!=50 or len({x['id'] for x in rows})!=50:raise ValueError('Expected original50 questions')
    path=spec.ROOT/'prompts.jsonl';temporary=path.with_suffix('.jsonl.partial')
    temporary.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));temporary.replace(path)
    atomic_json(spec.ROOT/'input_audit.json',{'passed':True,'requests':50,'source_path':str(source),
        'source_sha256':sha_file(source),'prompt_path':str(path),'prompts_sha256':sha_file(path),
        'input_lengths':{r['id']:len(r['input_ids']) for r in rows},'model_revision':spec.REVISION,
        'text_config':text.to_dict(),'chat_template':False,'answers_or_tests_added':False,'at':now()})


def ensure(kind,lease):
    from . import assets
    from .joint_assets import retry_delay,wait_for_retry
    from .qwen36_transport import download
    endpoint=assets.normalize_download_endpoint(os.environ.get('MOE_AM_DOWNLOAD_ENDPOINT','https://huggingface.co'))
    no_proxy=os.environ.get('MOE_AM_DOWNLOAD_NO_PROXY','0')
    if no_proxy not in ('0','1'):raise ValueError('MOE_AM_DOWNLOAD_NO_PROXY must be0 or1')
    old=assets.MODELS,assets.RATE,assets.download
    assets.MODELS={'qwen36':{'repo':spec.REPO,'revision':spec.REVISION,'path':str(spec.MODEL_PATH)}}
    assets.RATE=16<<20
    assets.download=download
    try:
        for attempt in range(13):
            try:
                return assets.ensure(['qwen36'],kind,lease,download_endpoint=endpoint,no_proxy=no_proxy=='1')
            except urllib.error.HTTPError as e:
                if e.code not in (429,500,502,503,504) or attempt==12:raise
                wait=retry_delay(e,attempt);e.close()
                print(json.dumps({'phase':'download_retry','status':e.code,'attempt':attempt+1,'seconds':wait}),flush=True)
                wait_for_retry(wait,lease)
            except (urllib.error.URLError,TimeoutError,ConnectionError) as e:
                if attempt==12:raise
                print(json.dumps({'phase':'download_retry','error':type(e).__name__,'attempt':attempt+1}),flush=True)
                wait_for_retry(min(300.,30.*(attempt+1)),lease)
    finally:assets.MODELS,assets.RATE,assets.download=old


def worker(lease):
    import torch
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():raise ValueError('Asset preparation must remain CPU-only')
    for name in ('tmp','hf_cache'):(spec.EXECUTION/name).mkdir(parents=True,exist_ok=True)
    os.environ['TMPDIR']=str(spec.EXECUTION/'tmp');os.environ['HF_HOME']=str(spec.EXECUTION/'hf_cache')
    metadata=ensure('metadata',lease)
    atomic_json(spec.ROOT/'metadata_assets.json',{'passed':True,'models':metadata,'at':now()})
    prepare_inputs(lease)
    models=ensure('weights',lease)
    if torch.cuda.is_initialized():raise ValueError('Asset downloader initializedCUDA')
    atomic_json(spec.ROOT/'assets_complete.json',{'passed':True,'models':models,
        'verification_sha256':sha_file(spec.MODEL_PATH/'.moe_am_verified.json'),'input_audit_sha256':sha_file(spec.ROOT/'input_audit.json'),
        'max_rate_mib':16,'single_connection':True,'cuda_initialized':False,
        'download_endpoint':os.environ.get('MOE_AM_DOWNLOAD_ENDPOINT','https://huggingface.co'),
        'download_no_proxy':os.environ.get('MOE_AM_DOWNLOAD_NO_PROXY','0')=='1',
        'rate_accounting':'Network and disk time included; no extra full-block sleep','at':now()})


def run():
    from .history_prediction import configure
    from .c4_guarded_docker_v1 import run_cpu_container
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    spec.ROOT.mkdir(parents=True,exist_ok=True);spec.EXECUTION.mkdir(parents=True,exist_ok=True)
    if not read_json(spec.EXECUTION/'cleanup_complete.json').get('passed'):raise ValueError('Authorized old-weight cleanup receipt required')
    before={name:sha_file(Path(__file__).with_name(name)) for name in
        ('qwen36_assets.py','qwen36_spec.py','qwen36_cleanup.py','qwen36_transport.py')}
    atomic_json(spec.EXECUTION/'asset_sources.json',{'sources':before,'repo':spec.REPO,'revision':spec.REVISION,'at':now()})
    with guarded() as guard:
        cls=cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=spec.ROOT,execution=spec.EXECUTION,poll=1) as monitor:
            configure(monitor,spec.ROOT,spec.MODEL_PATH)
            # Keep every existing model mount read-only. Grant write access
            # only to this new, explicitly authorized checkpoint directory.
            checkpoint=str(spec.MODEL_PATH.resolve())
            monitor.extra_mounts.append((checkpoint,checkpoint,False))
            atomic_json(spec.ROOT/'asset_status.json',{'phase':'waiting_or_downloading','lease_path':str(monitor.path),'at':now()})
            while True:
                try:
                    attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=',
                        'OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                        'python3','-m','moe_am.qwen36_assets','worker','--lease-path',str(monitor.path)],label='qwen36-assets')
                    break
                except BusinessBusy:monitor.rearm()
    if not read_json(spec.ROOT/'assets_complete.json').get('passed'):raise ValueError('Assets did not complete')
    if before!={n:sha_file(Path(__file__).with_name(n)) for n in before}:raise ValueError('Asset source changed')
    atomic_json(spec.ROOT/'asset_release.json',{'passed':True,'attempt':str(attempt),'sources':before,'at':now()})
    atomic_json(spec.ROOT/'asset_status.json',{'phase':'complete','at':now()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','worker'));p.add_argument('--lease-path');a=p.parse_args()
    if a.command=='worker':worker(a.lease_path)
    else:run()
