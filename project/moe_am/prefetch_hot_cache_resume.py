"""Operational fresh-manifest schema adapter for the failed hot-cache profile.

The original diagnostic sources/configuration/audit remain unchanged. This
adapter fills two provenance fields at the retained runner boundary and does
not alter request text, IDs, generation, prediction or profiling boundaries.
Import and tests perform no model/GPU work or launch.
"""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import shutil
import unittest

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_hot_cache_profile_v1')
EX=Path('/opt/moe/data/execution/deepseek_hot_cache_profile_v1')
RECOVERY=EX/'recovery/fresh_source_v1'
FAILED=EX/'guard/attempts/hot-cache-profile_20261113T185229_4326b0d6'
BASE=Path('/opt/moe/project')
FILES=('moe_am/prefetch_hot_cache_resume.py','tests/test_prefetch_hot_cache_resume.py')
RID='gsm8k:test:203'


def require(ok,message):
    if not ok:raise ValueError(message)


def normalized_fresh(fresh,confirmation,source):
    """Pure schema change; confirmation points to the ORIGINAL50 manifest."""
    require(fresh['request_ids']==[RID] and len(fresh['requests'])==1
        and fresh['requests'][0]['id']==RID,'Only the frozen diagnostic request203 is permitted')
    selected=[row for row in confirmation['requests'] if row['id']==RID]
    require(len(selected)==1 and fresh['requests']==selected,'Diagnostic selection differs from frozen confirmation')
    source_path,source_sha=confirmation['source_manifest_path'],confirmation['source_manifest_sha256']
    require(isinstance(source_path,str) and isinstance(source_sha,str) and len(source_sha)==64,
            'Confirmation lacks original input source identity')
    traces={row['id']:row for row in source['traces']}
    require(source['passed'] is True and source['request_count']==50 and len(traces)==50,
            'Expected the same complete original50 trajectory manifest')
    row=fresh['requests'][0];trace=traces[RID]
    require(all(row[name]==trace[name] for name in
        ('document_group','trace_path','trace_sha256','metadata_path','metadata_sha256')),
        'Selected request is not its original native trajectory')
    require(type(row['n_decode']) is int and row['n_decode']==64 and isinstance(row['input_ids'],list),
            'Selected decode/input metadata is incomplete')
    for name,wanted in (('source_manifest_path',source_path),('source_manifest_sha256',source_sha)):
        require(name not in fresh or fresh[name]==wanted,'Conflicting existing original source field')
    return dict(fresh,source_manifest_path=source_path,source_manifest_sha256=source_sha)


@contextmanager
def source_adapter(runner,fresh,normalized):
    """Patch the single imported helper binding, restoring it on all exits."""
    original=runner.prepare_selected_requests;calls=[]
    def prepare(records,incoming):
        require(incoming==fresh,'Runner read a different frozen diagnostic input manifest')
        result=original(records,normalized);calls.append(True);return result
    with patch.object(runner,'prepare_selected_requests',prepare):yield calls


def _preflight():
    """Read-only schema/provenance checks, before any model loading."""
    cfg_path=ROOT/'config.json';cfg=read_json(cfg_path);payload=dict(cfg);identity=payload.pop('identity')
    require(identity==digest(payload),'Original diagnostic configuration identity changed')
    for path,wanted in {**cfg['retained'],**cfg['sources']}.items():
        require(sha_file(path)==wanted,'Frozen diagnostic source changed: '+path)
    audit=ROOT/'phases/audit.json';seal=ROOT/'receipts/audit.json';receipt=read_json(seal)
    require(receipt['passed'] and receipt['identity']==identity and receipt['output_sha256']==sha_file(audit),
            'Original completed annotation audit cannot be reused')
    from .speculating_experts import usable
    audit_attempt=Path(receipt['attempt'])
    require(usable(audit_attempt,False) and receipt['terminal_sha256']==sha_file(audit_attempt/'terminal.json')
        and receipt['release_sha256']==sha_file(audit_attempt/'release.json'),'Original CPU audit release changed')
    terminal=read_json(FAILED/'terminal.json');release=read_json(FAILED/'release.json')
    require(terminal['ExitCode']==1 and not terminal['Running'] and not terminal['Pid'] and not terminal['OOMKilled']
        and release['released'] and release['gpu_release']['verified'],'Failed profile resource release is unverified')
    log=(FAILED/'worker.log').read_text()
    require("KeyError: 'source_manifest_path'" in log,'This adapter is only for the known missing-source schema failure')
    fresh_path=Path(cfg['input_manifest']);require(sha_file(fresh_path)==cfg['input_sha256'],'Original diagnostic input changed')
    fresh=read_json(fresh_path);confirmation_path=Path(fresh['source_manifest'])
    require(sha_file(confirmation_path)==fresh['source_sha256'],'Frozen confirmation source changed')
    confirmation=read_json(confirmation_path);source_path=Path(confirmation['source_manifest_path'])
    require(sha_file(source_path)==confirmation['source_manifest_sha256'],'Original50 source manifest changed')
    source=read_json(source_path);normalized=normalized_fresh(fresh,confirmation,source)
    require(source['model_revision']==cfg['revision'],'Original model identity changed')
    prompt_path=Path(source['prompt_path']);require(sha_file(prompt_path)==source['prompts_sha256'],'Original prompts changed')
    prompts=[json.loads(line) for line in prompt_path.read_text().splitlines() if line.strip()]
    require(len(prompts)==50 and {p['id'] for p in prompts}=={r['id'] for r in source['traces']},
            'Original full50 prompt/trajectory IDs differ')
    chosen=fresh['requests'][0];meta=read_json(chosen['metadata_path'])
    require(sha_file(chosen['metadata_path'])==chosen['metadata_sha256']
        and meta['input_ids']==chosen['input_ids'] and sha_file(chosen['trace_path'])==chosen['trace_sha256'],
        'Selected native metadata/IDs/trajectory changed')
    inputs={str(cfg_path):sha_file(cfg_path),str(audit):sha_file(audit),str(seal):sha_file(seal),
        str(fresh_path):sha_file(fresh_path),str(confirmation_path):sha_file(confirmation_path),
        str(source_path):sha_file(source_path),str(prompt_path):sha_file(prompt_path),
        chosen['metadata_path']:chosen['metadata_sha256'],chosen['trace_path']:chosen['trace_sha256']}
    failed={str(FAILED/name):sha_file(FAILED/name) for name in
        ('terminal.json','release.json','complete.json','launch.json','worker.log')}
    return cfg,fresh,normalized,dict(inputs=inputs,failed_attempt=failed,audit_reused=True,
        source_fields_added=['source_manifest_path','source_manifest_sha256'],original_requests_unchanged=True)


def config():
    from . import prefetch_hot_cache_profile as original
    cfg,fresh,normalized,evidence=_preflight();original.budget(128<<10)
    sources={str(BASE/name):sha_file(BASE/name) for name in FILES}
    value=dict(sources=sources,original_identity=cfg['identity'],original_config_sha256=sha_file(ROOT/'config.json'),
        evidence=evidence,normalized_sha256=digest(normalized),audit_rerun=False,
        scope='Operational schema recovery only; same two diagnostic requests and exact fixed capture48..55')
    value['identity']=digest(value);path=RECOVERY/'control_config.json'
    if path.exists():require(read_json(path)==value,'Frozen operational adapter changed')
    else:
        atomic_json(path,value);atomic_json(RECOVERY/'normalized_fresh.json',normalized)
        for name in FILES:
            dest=RECOVERY/'source'/value['identity']/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/name,dest);dest.chmod(0o444)
        failed_memory=ROOT/'profile/memory.json'
        if failed_memory.exists():
            shutil.copyfile(failed_memory,RECOVERY/'failed_memory.json');(RECOVERY/'failed_memory.json').chmod(0o444)
    require(read_json(RECOVERY/'normalized_fresh.json')==normalized,'Normalized provenance evidence changed')
    return value,cfg,fresh,normalized


def worker(lease):
    import torch
    from . import prefetch_hot_cache_profile as original,prefetch_fused_grid_gpu as runner
    torch.set_num_threads(1);check_lease(lease);control,cfg,fresh,normalized=config()
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_prefetch_hot_cache_resume'))
    require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),'Adapter CPU contracts failed')
    with source_adapter(runner,fresh,normalized) as calls:original.worker('profile',lease)
    require(len(calls)==1,'Schema adapter did not join original inputs exactly once')
    require(config()[0]==control,'Operational source/input identity changed')
    phase=ROOT/'phases/profile.json';value=read_json(phase)
    require(value['passed'] and value['identity']==cfg['identity'] and value['result']['requests']==2
        and value['result']['formal_requests']==0,'Recovered diagnostic scope changed')
    atomic_json(RECOVERY/'worker_complete.json',dict(passed=True,identity=control['identity'],
        original_identity=cfg['identity'],output_sha256=sha_file(phase),tests=tests.testsRun,
        source_join_calls=len(calls),audit_reused=True,audit_rerun=False,at=now()))


def launch():
    from . import prefetch_hot_cache_profile as original
    from .history_prediction import configure
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    control,cfg,_,_=config();phase=ROOT/'phases/profile.json';seal=ROOT/'receipts/profile.json'
    if seal.exists():
        receipt=read_json(seal)
        require(receipt['identity']==cfg['identity'] and receipt['output_sha256']==sha_file(phase)
            and receipt['operational_identity']==control['identity'],'Recovered diagnostic receipt changed')
        return receipt
    require(not phase.exists(),'A completed unsealed diagnostic awaits release audit; do not rerun it')
    with installed(evidence_path=RECOVERY/'ownership.json'),original.guarded() as guard:
        with guard.GammaBudgetMonitor(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,original.MODEL)
            argv=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                  'python3','-m','moe_am.prefetch_hot_cache_resume','run','--worker','--lease-path',str(monitor.path)]
            with exit_control(guard,RECOVERY/'profile_exit.json',lambda:check_lease(monitor.path) or True):
                attempt=guard.run_gpu_container(monitor,argv,label='hot-cache-resume-profile')
    require(usable(attempt,True),'Recovered diagnostic normal exit/GPU release unverified')
    proof=read_json(RECOVERY/'worker_complete.json')
    require(proof['passed'] and proof['identity']==control['identity'] and proof['output_sha256']==sha_file(phase),
            'Recovered diagnostic worker receipt differs')
    receipt=dict(passed=True,identity=cfg['identity'],operational_identity=control['identity'],attempt=str(attempt),gpu=True,
        output_sha256=sha_file(phase),worker_sha256=sha_file(RECOVERY/'worker_complete.json'),
        terminal_sha256=sha_file(attempt/'terminal.json'),release_sha256=sha_file(attempt/'release.json'),
        original_failed_attempt_preserved=True,audit_rerun=False)
    atomic_json(seal,receipt);atomic_json(RECOVERY/'release_receipt.json',receipt);return receipt


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','status'))
    parser.add_argument('--worker',action='store_true');parser.add_argument('--lease-path');args=parser.parse_args()
    if args.worker:return worker(args.lease_path)
    if args.command=='run':value=launch()
    else:
        path=RECOVERY/'release_receipt.json';value=read_json(path) if path.exists() else dict(complete=False,prepared_only=True)
    print(json.dumps(value))


if __name__=='__main__':main()
