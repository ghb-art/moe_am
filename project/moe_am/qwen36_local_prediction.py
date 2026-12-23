"""Qwen3.6 fixed INT8 history / FP32-key reproduction, guarded end to end."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import time
import unittest

from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file
from . import qwen36_spec as s

FILES=('qwen36_spec.py','qwen36_assets.py','qwen36_transport.py','qwen36_cleanup.py','qwen36_local_prediction.py',
       'qwen36_collect.py','qwen36_cpu.py','qwen36_cpu_native.py','qwen36_cpu_kernel.cpp',
       'qwen36_evaluate.py','qwen36_report.py')
TESTS=('tests.test_qwen36_assets','tests.test_qwen36_transport','tests.test_qwen36_pipeline','tests.test_qwen36_collect',
       'tests.test_qwen36_cpu','tests.test_qwen36_evaluate','tests.test_qwen36_report')
DEPS=('adapters.py','collector.py','assets.py','common.py','guard.py','joint_guard.py',
      'gamma_async_guard.py','c4_guarded_docker_v1.py','history_bitwidth_codec.py')


def source_path(name):
    return Path('/opt/moe/project')/(name.replace('.','/')+'.py') if name.startswith('tests.') else Path(__file__).with_name(name)


def sources():return {n:sha_file(source_path(n)) for n in (*FILES,*TESTS,*DEPS)}


def freeze():
    assets=read_json(s.ROOT/'assets_complete.json');inputs=read_json(s.ROOT/'input_audit.json')
    if not assets.get('passed') or not inputs.get('passed'):raise ValueError('Verified assets and full50 questions required')
    if sha_file(s.MODEL_PATH/'.moe_am_verified.json')!=assets['verification_sha256']:raise ValueError('Model verification changed')
    if sha_file(s.ROOT/'prompts.jsonl')!=inputs['prompts_sha256']:raise ValueError('Qwen input IDs changed')
    build=read_json(s.EXECUTION/'native_build/build.json')
    if not build.get('passed') or sha_file(build['extension'])!=build['extension_sha256']:
        raise ValueError('Validated Qwen CPU extension required')
    content={'sources':sources(),'repo':s.REPO,'revision':s.REVISION,'model_path':str(s.MODEL_PATH.resolve()),
        'asset_proof_sha256':sha_file(s.ROOT/'assets_complete.json'),'input_audit_sha256':sha_file(s.ROOT/'input_audit.json'),
        'native_build_sha256':sha_file(s.EXECUTION/'native_build/build.json'),
        'requests':50,'seed':17,'maximum_new_tokens':65,'maximum_decode_steps':64,'variable_decode':True,
        'layers':40,'hidden_size':2048,'experts':256,'top_k':8,'targets':s.TARGETS,
        'history_value_bits':8,'history_key_bits':32,'flag_bits':2,'prediction':'one-layer single joint retrieval gamma-only',
        'CPU_gate':'FP32','effective_gain':'1+native_norm.weight.float(); productFP32 thenBF16',
        'true_route':'native BF16 Gate, FP32 softmax and native Top8/weight normalization',
        'GPU_sampled_limit':s.GPU_LIMIT,'GPU_weight_limit':s.WEIGHT_GPU_LIMIT,'CPU_weight_limit':s.CPU_WEIGHT_LIMIT,
        'result_limit':2<<30,'global_result_limit':32<<30,'disk_reserve':20<<30,
        'benchmark_requests':5,'benchmark_rounds':3,'CPU_threads':1,
        'scope':'Accuracy and CPU replay only; no expert cache, prefetch, throughput or task scoring'}
    identity=digest(content);path=s.ROOT/'run_config.json'
    if path.exists():
        if read_json(path)['identity']!=identity:raise ValueError('Frozen Qwen reproduction source changed')
    else:
        s.budget(2<<20);atomic_json(path,{'identity':identity,**content,'at':now()})
        folder=s.EXECUTION/'source';folder.mkdir(exist_ok=True)
        for name in (*FILES,*TESTS,*DEPS):shutil.copyfile(source_path(name),folder/source_path(name).name)
    return identity


def status(phase=None,**fields):
    if phase is not None:atomic_json(s.ROOT/'status.json',{'phase':phase,'at':now(),**fields})
    p=s.ROOT/'status.json';value=read_json(p) if p.exists() else {'phase':'not_started'}
    value['weight_shards_verified']=len(list(s.MODEL_PATH.glob('*.safetensors')))
    value['weight_partial_bytes']=sum(p.stat().st_size for p in s.MODEL_PATH.glob('*.incomplete'))
    value['collected_requests']=len(list((s.ROOT/'requests').glob('*/complete.json')))
    value['accuracy_requests']=len(list((s.ROOT/'accuracy/requests').glob('*/complete.json')))
    value['benchmark_requests']=len(list((s.ROOT/'benchmark').glob('*/*/complete.json')))
    print(json.dumps(value),flush=True);return value


def wait_assets():
    status('waiting_assets')
    while not (s.ROOT/'asset_release.json').exists():
        if (s.ROOT/'assets_complete.json').exists():
            time.sleep(1);continue
        active=subprocess.run(['systemctl','list-units','--type=service','--state=active,activating',
            '--plain','--no-legend','moe-qwen36-assets-*.service'],capture_output=True,text=True)
        units=[line.split()[0] for line in active.stdout.splitlines() if line.strip()]
        if len(units)>1:raise RuntimeError('Multiple Qwen asset controllers are active')
        if not units:
            raise RuntimeError('Asset controller is not running; inspect its preserved worker log')
        time.sleep(10)
    if not read_json(s.ROOT/'asset_release.json').get('passed'):raise ValueError('Asset release not verified')


def monitor_type(parent,gpu):
    class QwenMonitor(parent):
        def __init__(self,*args,**kwargs):
            self.qwen_limit_fault=None;self.qwen_sample_peak=0;self.qwen_samples=0
            kwargs['poll']=1;super().__init__(*args,**kwargs)

        def _combine_visibility(self,state,**kwargs):
            state=super()._combine_visibility(state,**kwargs)
            if gpu:
                device=state.get('gpu') or {};total=device.get('total_bytes');free=device.get('free_bytes')
                if type(total) is int and type(free) is int and 0<=free<=total:
                    # Reuse the existing GPU observation. total-free includes
                    # driver reservation, giving a conservative upper bound.
                    used=total-free;self.qwen_samples+=1;self.qwen_sample_peak=max(self.qwen_sample_peak,used)
                    state['qwen_gpu_used_upper_bound_bytes']=used
                    if used>s.GPU_LIMIT:self.qwen_limit_fault='Sampled34GiB GPU target exceeded'
                if self.qwen_limit_fault:
                    state['idle']=False;state['gpu_service_blockers']=list(state.get('gpu_service_blockers',[]))+[self.qwen_limit_fault]
            return state
    return QwenMonitor


def stage(command,gpu=False):
    from .qwen36_assets import guarded
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_async_guard import run_gpu_container
    with guarded() as guard:
        parent=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        cls=monitor_type(parent,gpu)
        with cls(output=s.ROOT,execution=s.EXECUTION) as monitor:
            configure(monitor,s.ROOT,s.MODEL_PATH)
            args=['env','OMP_NUM_THREADS='+('4' if gpu else '1'),'MKL_NUM_THREADS='+('4' if gpu else '1'),
                'OPENBLAS_NUM_THREADS='+('4' if gpu else '1')]
            if not gpu:args+=['CUDA_VISIBLE_DEVICES=']
            args+=['python3','-m','moe_am.qwen36_local_prediction',command,'--worker','--lease-path',str(monitor.path)]
            while True:
                try:
                    result=(run_gpu_container if gpu else run_cpu_container)(monitor,args,label='qwen36-'+command)
                    break
                except BusinessBusy:
                    if monitor.qwen_limit_fault:raise RuntimeError(monitor.qwen_limit_fault)
                    monitor.rearm()
            if gpu:
                if monitor.qwen_samples<1 or monitor.qwen_limit_fault:raise RuntimeError('GPU limit was not verified')
                atomic_json(s.ROOT/(command+'_GPU_memory.json'),{'passed':True,'samples':monitor.qwen_samples,
                    'upper_bound_peak_bytes':monitor.qwen_sample_peak,'limit_bytes':s.GPU_LIMIT,
                    'source':'Existing platform snapshot total-free, includes driver reservation','at':now()})
    return result


def prepare_worker(lease):
    import torch
    from .common import check_lease
    from .qwen36_cpu_native import build,load,DEFAULT_BUILD
    torch.set_num_threads(1);check_lease(lease);before=sources()
    if torch.__version__!='2.11.0+cu130' or torch.cuda.is_initialized():raise ValueError('Fixed CPU-only image required')
    if (DEFAULT_BUILD/'build.json').exists():load()
    else:build()
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if not tests.wasSuccessful() or tests.skipped:raise ValueError('Fixed-image contracts failed or skipped')
    from .qwen36_cpu import Gate
    gate=Gate.from_checkpoint(s.MODEL_PATH)
    if len(gate.layers)!=38:raise ValueError('All target Gates required')
    if before!=sources() or torch.cuda.is_initialized():raise ValueError('Sources changed or CUDA initialized')
    atomic_json(s.ROOT/'prepare_complete.json',{'passed':True,'tests':tests.testsRun,'sources':before,
        'CPU_gate_bytes':gate.storage_bytes(),'cuda_initialized':False,'at':now()})
    freeze()


def worker(command,lease):
    import torch
    from .common import check_lease
    check_lease(lease)
    if command=='prepare':return prepare_worker(lease)
    identity=freeze()
    if command in ('smoke','collect'):
        torch.set_num_threads(4);torch.manual_seed(17)
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction((32<<30)/total,device=0)
        from .qwen36_collect import collect
        requests=[json.loads(line) for line in (s.ROOT/'prompts.jsonl').read_text().splitlines()]
        smoke=command=='smoke';out=s.ROOT/'smoke' if smoke else s.ROOT
        result=collect(s.MODEL_PATH,requests[:2] if smoke else requests,out,lease=lease,
            smoke=smoke,maximum=9 if smoke else 65,budget=s.budget)
        if not result.get('passed'):raise ValueError('Native collector did not pass')
        if smoke and (len(result['traces'])!=2 or any(t['n_decode']<1 for t in result['traces'])):
            raise ValueError('Two real decode smoke requests were not covered; do not force EOS or continue collection')
        atomic_json(s.ROOT/(command+'_complete.json'),{'passed':True,'identity':identity,
            'manifest_sha256':sha_file(out/'trace_manifest.json'),'requests':len(result['traces']),'at':now()})
    else:
        torch.set_num_threads(1)
        if torch.cuda.is_initialized():raise ValueError('CPU replay cannot use CUDA')
        if command=='accuracy':
            from .qwen36_evaluate import accuracy
            accuracy(s.ROOT,s.MODEL_PATH,s.ROOT/'trace_manifest.json',identity,lease=lease,budget=s.budget)
        elif command=='benchmark':
            from .qwen36_evaluate import benchmark
            benchmark(s.ROOT,s.MODEL_PATH,s.ROOT/'trace_manifest.json',identity,lease=lease,budget=s.budget)
        elif command=='report':
            from .qwen36_report import report
            report(s.ROOT)
        if torch.cuda.is_initialized():raise ValueError('CPU stage initializedCUDA')


def run(commands=None):
    s.ROOT.mkdir(parents=True,exist_ok=True);s.EXECUTION.mkdir(parents=True,exist_ok=True)
    wait_assets();clock=s.ROOT/'campaign_clock.json'
    times=read_json(clock) if clock.exists() else {'started_at':now(),'stages':{}}
    jobs=(('prepare',False,s.ROOT/'prepare_complete.json'),('smoke',True,s.ROOT/'smoke_complete.json'),
        ('collect',True,s.ROOT/'collect_complete.json'),('accuracy',False,s.ROOT/'accuracy/complete.json'),
        ('benchmark',False,s.ROOT/'benchmark/complete.json'),('report',False,s.ROOT/'report/publication.json'))
    for command,gpu,seal in jobs:
        if commands is not None and command not in commands:continue
        if seal.exists() and read_json(seal).get('passed'):
            if command!='prepare':freeze()
            continue
        status(command);start=time.time();attempt=stage(command,gpu)
        if not seal.exists() or not read_json(seal).get('passed'):raise ValueError('Stage completion missing: '+command)
        times['stages'][command]={'attempt':str(attempt),'wall_seconds':time.time()-start};atomic_json(clock,times)
        atomic_json(s.ROOT/(command+'_release.json'),{'passed':True,'attempt':str(attempt),'seal_sha256':sha_file(seal),'at':now()})
    if commands is None:
        atomic_json(s.ROOT/'campaign_complete.json',{'passed':True,'identity':freeze(),
            'report_sha256':sha_file(s.ROOT/'report/summary.json'),'at':now()})
        status('complete',automatic_resume=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('audit','prepare','smoke','collect','accuracy','benchmark','report','run','status'))
    p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:worker(a.command,a.lease_path)
    elif a.command in ('status','audit'):status()
    else:
        try:run(None if a.command=='run' else {a.command})
        except BaseException as e:status('stopped_error',error=repr(e));raise
