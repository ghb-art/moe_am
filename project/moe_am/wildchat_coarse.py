"""Resumable WildChat capture, fixed-BF16-bank selection and validation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import time
import unittest

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from . import wildchat_spec as s

REUSED = ('common.py','coarse_selection.py','coarse_sources.py','coarse_replay.py',
          'history_capture_v2.py','history_evaluation.py','history_bitwidth_kernel.cpp',
          'history_bitwidth_native.py','joint_collector.py','joint_adapters.py','collector.py',
          'local_single_cpu_core.py','gamma_async_cpu_index.py','gamma_async_guard.py',
          'cpu_incremental_cpu_guard.py','qwen36_exit_control.py','history_bitwidth_codec.py',
          'cpu_native_core.py','cache_transfer_probe.py','deepseek_13gb_native_smoke_v5.py','adapters.py')
_VERIFIED = {}


def sources():
    base=Path(__file__).parent
    paths=set(base.glob('wildchat_*.py')) | {base/name for name in REUSED}
    paths.update((base.parent/'tests').glob('test_wildchat_*.py'))
    return {str(p):sha_file(p) for p in sorted(paths)}


def snapshot_sources():
    """Preserve even preparation-only revisions before their first execution."""
    hashes=sources();folder=s.EXECUTION/'revisions'/digest(hashes)
    for name, expected in hashes.items():
        target=folder/Path(name).relative_to('/opt/moe/project')
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(name,target)
        if sha_file(target)!=expected:raise RuntimeError('Source revision snapshot differs: '+name)
    if sources()!=hashes:raise RuntimeError('Source changed while recording revision')
    atomic_json(folder/'inventory.json',{'at':now(),'sources':hashes})
    return hashes


def status(phase=None, **kwargs):
    if phase:
        atomic_json(s.ROOT/'status.json',{'phase':phase,'updated_at':now(),**kwargs})
    result=read_json(s.ROOT/'status.json') if (s.ROOT/'status.json').exists() else {'phase':'not_started'}
    result['committed_requests']={kind:len(list((s.ROOT/'collection'/kind/'trace_metadata').glob('*.json')))
                                  for kind in ('smoke','validation','build')}
    result['stage_selection_complete']={str(n):(s.ROOT/'selection'/str(n)/'complete.json').is_file() for n in s.STAGES}
    result['stage_validation_complete']={str(n):(s.ROOT/'validation'/str(n)/'complete.json').is_file() for n in s.STAGES}
    return result


def audit():
    cleanup=s.EXECUTION/'cleanup/complete.json'
    return {'model':'deepseek-ai/DeepSeek-V2-Lite','revision':s.REVISION,
            'model_path':str(s.MODEL.resolve()),'source':s.DATA_REPO,'source_revision':s.DATA_REVISION,
            'build_requests':1000,'validation_requests':80,'categories':s.CATEGORY_LABELS,
            'stages':s.STAGES,'representatives':s.REPRESENTATIVES,'native_value_dtype':'BF16',
            'key_dtype':'FP32','coarse_bytes_limit':s.COARSE_BYTES,'new_limit_bytes':s.NEW_LIMIT,
            'global_limit_bytes':s.GLOBAL_LIMIT,'disk_reserve_bytes':s.DISK_RESERVE,
            'cleanup':read_json(cleanup) if cleanup.exists() else {'passed':False},
            'disk_free_bytes':shutil.disk_usage('/data').free,'sources':sources(),
            'state':status(),'at':now()}


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    old=base.ROOT,base.EXECUTION,base.space
    base.ROOT,base.EXECUTION,base.space=s.ROOT,s.EXECUTION,s.budget
    try:
        with base.guarded() as guard:
            guard.RUN_LIMIT=s.NEW_LIMIT
            yield guard
    finally:base.ROOT,base.EXECUTION,base.space=old


def protocol():
    return {'model':'deepseek-ai/DeepSeek-V2-Lite','revision':s.REVISION,'dataset':s.DATA_REPO,
            'dataset_revision':s.DATA_REVISION,'seed':s.SEED,'categories':s.CATEGORIES,
            'build_per_category':125,'validation_per_category':10,
            'candidate_groups_per_category':dict(s.CANDIDATE_MINIMUMS),
            'formal_input_review':'input-only semantic review, fixed seed17 reserves; preserve quotas/splits/stage ranks',
            'stages':s.STAGES,'max_input_tokens':512,'max_new_tokens':65,'true_decode_max':64,
            'attention_backend':'eager','dtype':'bfloat16','batch_size':1,'chat_template':False,
            'source_layers':list(range(1,27)),'target_layers':s.LAYERS,'value_format':'native BF16',
            'key_format':'original centered L2-unit FP32 Gate patterns',
            'selection':'exact lazy facility-location, class/request/token/layer equal,FP64',
            'candidate_policy':'u>=1,all25target keys and paired values valid',
            'coarse_records':1024,'validation_route':'CPU BF16 gamma-only + FP32 Gate + native Top6',
            'online_fine_bank':False,'bootstrap_repetitions':2000,'svg_only':True,
            'gpu_sample_limit_bytes':34<<30,'gpu_container_cpus':4,'gpu_container_memory_bytes':64<<30,
            'cpu_container_cpus':2,'cpu_container_memory_bytes':4<<30,
            'new_limit_bytes':s.NEW_LIMIT,'global_limit_bytes':s.GLOBAL_LIMIT,
            'disk_reserve_bytes':s.DISK_RESERVE,'coarse_bytes_limit':s.COARSE_BYTES}


def verify_contracts():
    test=read_json(s.ROOT/'cpu_tests.json')
    if not test.get('passed') or test['sources']!=sources():
        raise RuntimeError('Current source must pass actual fixed-image contracts')
    return test


def freeze():
    verify_contracts()
    from .wildchat_data import verify_prepared
    prepared=verify_prepared()
    inputs={name:sha_file(s.ROOT/'inputs'/name) for name in ('build.jsonl','validation.jsonl')}
    body={'sources':sources(),'protocol':protocol(),'inputs':inputs,
          'preparation_sha256':sha_file(s.ROOT/'prepare_complete.json')}
    identity=digest(body);p=s.ROOT/'run_config.json'
    if p.exists():
        if read_json(p)['identity']!=identity:raise RuntimeError('Frozen WildChat scientific identity changed')
    else:
        s.budget(2<<20)
        atomic_json(p,{'identity':identity,**body,'at':now()})
        for source in body['sources']:
            f=Path(source);dest=s.EXECUTION/'source'/f.relative_to('/opt/moe/project')
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest)
    return identity


def phase_key(command,kind=None,stage=None):
    return '-'.join(str(x) for x in (command,kind,stage) if x is not None)


def verify_file(path, expected):
    path=Path(path)
    if path.is_symlink() or not path.is_file():raise RuntimeError('Missing/plain scientific artifact: '+str(path))
    st=path.stat();key=(str(path),st.st_ino,st.st_size,st.st_mtime_ns)
    actual=_VERIFIED.get(key)
    if actual is None:
        actual=sha_file(path);_VERIFIED[key]=actual
    if actual!=expected:raise RuntimeError('Scientific artifact SHA differs: '+str(path))


def scientific_receipt(command,kind=None,stage=None):
    """Validate sealed scientific outputs on resume, without rerunning work."""
    if command=='contracts':p=s.ROOT/'cpu_tests.json'
    elif command=='prepare':p=s.ROOT/'prepare_complete.json'
    elif command in ('smoke','collect'):
        actual='smoke' if command=='smoke' else kind
        p=s.ROOT/'collection'/actual/('complete_'+str(stage).zfill(4)+'.json' if actual=='build' else 'complete.json')
    elif command in ('select','validate'):
        p=s.ROOT/('selection' if command=='select' else 'validation')/str(stage)/'complete.json'
    elif command=='report':p=s.ROOT/'report/publication.json'
    else:raise ValueError('Unknown scientific receipt')
    value=read_json(p)
    if not value.get('passed'):raise RuntimeError('Incomplete scientific receipt: '+str(p))
    for name, item in value.get('outputs',{}).items():
        if isinstance(item,str):verify_file(p.parent/name,item)
        else:verify_file(item['path'],item['sha256'])
    if command in ('smoke','collect'):
        verify_file(value['manifest_path'],value['manifest_sha256'])
        for row in read_json(value['manifest_path'])['traces']:
            verify_file(row['trace_path'],row['trace_sha256'])
            verify_file(row['metadata_path'],row['metadata_sha256'])
    if command=='select' and value.get('final_bank'):
        folder=Path(value['final_bank']['path']);m=folder/'manifest.json'
        verify_file(m,value['final_bank']['manifest_sha256'])
        for name, row in read_json(m)['files'].items():verify_file(folder/name,row['sha256'])
    if command=='validate':
        verify_file(p.parent/'by_request_layer.csv',value['metrics_sha256'])
        import hashlib
        for rid, expected in value['request_receipts'].items():
            proof=p.parent/'requests'/hashlib.sha256(rid.encode()).hexdigest()[:24]/'complete.json'
            verify_file(proof,expected)
            for name, expected in read_json(proof)['outputs'].items():verify_file(proof.parent/name,expected)
    return p


def worker(command,kind,stage,lease):
    import torch
    check_lease(lease);s.budget()
    torch.set_num_threads(4 if command in ('smoke','collect') else 1)
    before=sources();started=time.monotonic()
    if command=='contracts':
        modules=s.TESTS+('tests.test_coarse_sources','tests.test_coarse_selection',
                        'tests.test_coarse_layout','tests.test_coarse_history')
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(modules))
        if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():
            raise RuntimeError('WildChat CPU contracts failed/skipped or initializedCUDA')
        atomic_json(s.ROOT/'cpu_tests.json',{'passed':True,'tests':result.testsRun,'sources':before,
                    'cuda_initialized':False,'at':now()})
    elif command=='prepare':
        verify_contracts()
        from .wildchat_data import prepare
        prepare(lease=lease);freeze()
    elif command in ('smoke','collect'):
        freeze()
        from .wildchat_collect import collect
        collect('smoke' if command=='smoke' else kind,stage=stage,lease=lease)
    elif command=='select':
        freeze()
        from .wildchat_bank import select
        select(stage,lease=lease)
    elif command=='validate':
        freeze()
        from .wildchat_bank import validate
        validate(stage,lease=lease)
    elif command=='report':
        freeze()
        from .wildchat_report import report
        report(lease=lease)
    else:raise ValueError('Unknown worker stage')
    if sources()!=before:raise RuntimeError('Source changed during scientific worker')
    if command not in ('smoke','collect') and torch.cuda.is_initialized():
        raise RuntimeError('CPU-only stage initializedCUDA')
    key=phase_key(command,kind,stage)
    atomic_json(s.ROOT/'worker_receipts'/(key+'.json'),{'passed':True,'at':now(),'phase':key,
                'sources':before,'wall_seconds':time.monotonic()-started})


def launch(command,kind=None,stage=None):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_async_guard import run_gpu_container
    from .qwen36_exit_control import exit_race_control
    key=phase_key(command,kind,stage);gpu=command in ('smoke','collect')
    snapshot_sources()
    seal=s.ROOT/'receipts'/(key+'.json')
    if seal.exists():
        value=read_json(seal)
        if not value.get('passed') or value['sources']!=sources():
            raise RuntimeError('Sealed phase identity differs: '+key)
        proof=s.ROOT/'worker_receipts'/(key+'.json')
        if sha_file(proof)!=value['worker_receipt_sha256']:
            raise RuntimeError('Sealed worker receipt differs: '+key)
        actual=scientific_receipt(command,kind,stage)
        verify_file(actual,value['scientific_receipt_sha256'])
        return
    with guarded() as guard:
        parent=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with parent(output=s.ROOT,execution=s.EXECUTION,poll=1) as monitor:
            configure(monitor,s.ROOT,s.MODEL)
            if s.FONT.exists():monitor.extra_mounts.append((str(s.FONT),str(s.FONT),True))
            for directory in ('tmp','mplconfig','hf_cache'):(s.EXECUTION/directory).mkdir(exist_ok=True)
            threads='4' if gpu else '1'
            argv=['env','OMP_NUM_THREADS='+threads,'MKL_NUM_THREADS='+threads,'OPENBLAS_NUM_THREADS='+threads,
                  'TMPDIR='+str(s.EXECUTION/'tmp'),'MPLCONFIGDIR='+str(s.EXECUTION/'mplconfig'),
                  'HF_HOME='+str(s.EXECUTION/'hf_cache')]
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.wildchat_coarse',command,'--worker','--lease-path',str(monitor.path)]
            if kind is not None:argv+=['--kind',kind]
            if stage is not None:argv+=['--stage',str(stage)]
            while True:
                status('waiting_gpu' if gpu else 'waiting_cpu',stage=key)
                try:
                    if gpu:
                        with exit_race_control() as observations:
                            try:attempt=run_gpu_container(monitor,argv,label='wildchat-'+key)
                            finally:atomic_json(s.EXECUTION/'latest_exit_observation.json',observations)
                    else:attempt=run_cpu_container(monitor,argv,label='wildchat-'+key)
                    break
                except BusinessBusy:
                    status('waiting_business',stage=key);monitor.rearm()
    proof=s.ROOT/'worker_receipts'/(key+'.json')
    result=read_json(proof)
    if not result.get('passed') or result['sources']!=sources():raise RuntimeError('Stage proof missing/differs')
    scientific=scientific_receipt(command,kind,stage)
    atomic_json(seal,{'passed':True,'at':now(),'phase':key,'sources':sources(),'attempt':str(attempt),
                     'worker_receipt_sha256':sha_file(proof),'scientific_receipt_sha256':sha_file(scientific)})


def run(command='run',kind=None,stage=None):
    s.ROOT.mkdir(parents=True,exist_ok=True);s.EXECUTION.mkdir(parents=True,exist_ok=True)
    from .wildchat_cleanup import cleanup
    cleanup();s.budget()
    if command not in ('contracts',):launch('contracts')
    if command=='run':
        launch('prepare');launch('smoke');launch('collect',kind='validation')
        for n in s.STAGES:
            launch('collect',kind='build',stage=n);launch('select',stage=n);launch('validate',stage=n)
        launch('report')
        atomic_json(s.ROOT/'complete.json',{'passed':True,'at':now(),'identity':freeze(),
                    'automatic_resume':False})
        status('complete',automatic_resume=False)
    else:
        if command not in ('contracts','prepare'):freeze()
        launch(command,kind=kind,stage=stage)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('audit','prepare','smoke','collect','select','validate','report','run','status','contracts'))
    p.add_argument('--kind',choices=('build','validation'));p.add_argument('--stage',type=int,choices=s.STAGES)
    p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.command in ('select','validate') and a.stage is None:p.error('select/validate requires --stage')
    if a.command=='collect' and a.kind is None:p.error('collect requires --kind')
    if a.command=='collect' and a.kind=='build' and a.stage is None:p.error('build collection requires --stage')
    if a.worker:worker(a.command,a.kind,a.stage,a.lease_path)
    elif a.command=='status':print(json.dumps(status(),ensure_ascii=False,indent=2))
    elif a.command=='audit':print(json.dumps(audit(),ensure_ascii=False,indent=2))
    else:
        try:run(a.command,a.kind,a.stage)
        except BaseException as error:
            status('stopped_error',error=repr(error),automatic_resume=False)
            raise


if __name__=='__main__':main()
