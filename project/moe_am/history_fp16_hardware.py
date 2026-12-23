"""CPU-only INT8 values crossed with FP32/F16C-decoded FP16 history keys."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import time
import unittest

from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_history_fp16_hardware_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_history_fp16_hardware_v1')
OLD_ROOT=Path('/opt/moe/data/results/deepseek_history_bitwidth_v1')
BASE=Path('/opt/moe/data/execution/deepseek_history_bitwidth_v1/base_keys')
COMBINATIONS=((8,32),(8,16))
FILES=('history_fp16_hardware.py','history_fp16_eval.py','history_fp16_native.py',
       'history_fp16_kernel.cpp','history_fp16_report.py')
TESTS=('tests.test_history_fp16_hardware','tests.test_history_fp16_native')


def combo_name(v,k):
    if (v,k) not in COMBINATIONS:raise ValueError('Only INT8 values with FP32/FP16 keys')
    return f'v{v}_k{k}'


def source_path(name):
    return Path('/opt/moe/project')/(name.replace('.','/')+'.py') if name.startswith('tests.') else Path(__file__).with_name(name)


def sources():return {n:sha_file(source_path(n)) for n in (*FILES,*TESTS)}


def space(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional>512<<20:raise RuntimeError('New512MiB artifact limit')
    if shutil.disk_usage('/opt/moe/data').free<(20<<30)+additional:raise RuntimeError('20GiB free reserve')
    v2_budget(additional,limit_bytes=32<<30)


def evidence():
    from . import history_bitwidth as old
    cfg=read_json(OLD_ROOT/'run_config.json');done=read_json(OLD_ROOT/'campaign_complete.json')
    if cfg['sources']!=old.sources() or not done.get('passed'):raise ValueError('Frozen bitwidth reference changed')
    if sha_file(OLD_ROOT/'report/summary.json')!=done['report_summary_sha256']:raise ValueError('Reference report changed')
    base=read_json(BASE/'complete.json')
    if not base.get('passed') or base.get('rows')!=3150:raise ValueError('Original3150-row key base required')
    for name,h in base['outputs'].items():
        if sha_file(BASE/name)!=h:raise ValueError('Original base key bytes changed')
    return {'parent_identity':cfg['identity'],'parent_config_sha256':sha_file(OLD_ROOT/'run_config.json'),
        'parent_accuracy_sha256':sha_file(OLD_ROOT/'accuracy/complete.json'),
        'parent_report_sha256':done['report_summary_sha256'],'base_complete_sha256':sha_file(BASE/'complete.json'),
        'native_reference':old.build_evidence(),'original_source_evidence':old.evidence()}


def build_evidence():
    from .history_fp16_native import DEFAULT_BUILD
    p=DEFAULT_BUILD/'build.json';b=read_json(p)
    if (not b.get('passed') or b.get('cuda_initialized') is not False
            or b.get('torch')!='2.11.0+cu130'
            or b['source_sha256']!=sha_file(Path(__file__).with_name('history_fp16_kernel.cpp'))
            or b['extension_sha256']!=sha_file(b['extension'])):raise ValueError('F16C extension identity changed')
    return {'build_sha256':sha_file(p),'extension_sha256':b['extension_sha256']}


def freeze():
    body={'sources':sources(),'reference':evidence(),'native_build':build_evidence(),
        'combinations':COMBINATIONS,'value_format':'Original per-vector symmetric INT8, FP32 scales',
        'key_formats':{'32':'Original FP32 direct BLAS','16':'Original FP16, hardware AVX/F16C batch8, separate FP32 multiply'},
        'compiler_scope':'AVX/F16C function attribute on conversion only; no global ISA/fast-math/FMA change',
        'requests':50,'decode_steps':64,'target_layers':list(range(2,27)),
        'benchmark_requests':5,'benchmark_rounds':3,'warmup_decode':8,'seed':17,'threads':1,
        'scope':'CPU-only replay, no GPU/model generation/D2H/H2D/cache experiment',
        'historical_times_are_reference_only':True,'full_decoded_history_cache':False}
    identity=digest(body);path=ROOT/'run_config.json'
    if path.exists():
        if read_json(path)['identity']!=identity:raise ValueError('Frozen F16C source changed')
    else:
        space(2<<20);ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
        atomic_json(path,{'identity':identity,**body,'at':now()})
        for n in (*FILES,*TESTS):
            dest=EXECUTION/'source'/source_path(n).name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source_path(n),dest)
    return identity


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    old=base.ROOT,base.EXECUTION;base.ROOT,base.EXECUTION=ROOT,EXECUTION
    try:
        with base.guarded() as guard:yield guard
    finally:base.ROOT,base.EXECUTION=old


def cpu_stage(command):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    with guarded() as guard,cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            try:
                return run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=',
                    'OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3','-m',
                    'moe_am.history_fp16_hardware',command,'--lease-path',str(monitor.path)],label='fp16-hardware-'+command)
            except BusinessBusy:monitor.rearm()


def prepare_worker(lease):
    import numpy as np
    import torch
    from .common import check_lease
    from .history_fp16_native import build,load,DEFAULT_BUILD
    from .history_bitwidth_codec import KeyBank,decode_keys
    torch.set_num_threads(1)
    if torch.__version__!='2.11.0+cu130' or torch.cuda.is_initialized():raise ValueError('Fixed CPU-only image required')
    before=sources();parent=evidence();check_lease(lease)
    if not (DEFAULT_BUILD/'build.json').exists():build()
    module=load()
    suite=unittest.defaultTestLoader.loadTestsFromNames((*TESTS,'tests.test_history_bitwidth_codec',
        'tests.test_history_bitwidth_native','tests.test_history_bitwidth'))
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    if not tests.wasSuccessful() or tests.skipped:raise ValueError('Fixed-image F16C contracts failed')
    keys=KeyBank(BASE,16);elements=0;micro=[]
    for layer,part in keys.layers.items():
        check_lease(lease)
        for name in ('a','old'):
            data,factor=part[name];expected=decode_keys(data,factor,16);actual=module.decode_fp16(data,factor)
            if not np.array_equal(expected.view(np.uint32),actual.view(np.uint32)):
                raise ValueError('F16C restored key bits differ')
            elements+=actual.size
            if layer in (2,14,26):
                micro.append({'target_layer':layer,'branch':name,**module.decode_benchmark(data,factor,30,5)})
    if sources()!=before or evidence()!=parent or torch.cuda.is_initialized():raise ValueError('Source changed or CUDA initialized')
    atomic_json(ROOT/'prepare.json',{'passed':True,'tests':tests.testsRun,'sources':before,'reference':parent,
        'native_build':build_evidence(),'hardware':module.hardware_info(),'restored_key_elements':elements,
        'restored_keys_bitwise_equal':True,'decode_microbenchmark':micro,'cuda_initialized':False,'at':now()})


def status(phase=None,**extra):
    if phase is not None:atomic_json(ROOT/'status.json',{'phase':phase,'at':now(),**extra})
    value=read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started'}
    value['accuracy_requests']=len(list((ROOT/'accuracy').glob('*/*/complete.json')))
    value['accuracy_combinations']=len(list((ROOT/'accuracy').glob('*/complete.json')))
    value['benchmark_requests']=len(list((ROOT/'benchmark').glob('*/*/*/complete.json')))
    print(__import__('json').dumps(value),flush=True);return value


def worker(command,lease):
    import torch
    torch.set_num_threads(1)
    if torch.__version__!='2.11.0+cu130' or torch.cuda.is_initialized():raise ValueError('Fixed CPU runtime required')
    freeze()
    if command=='accuracy_worker':
        from .history_fp16_eval import accuracy
        accuracy(lease)
    elif command=='benchmark_worker':
        from .history_fp16_eval import benchmark
        benchmark(lease)
    else:
        from .history_fp16_report import report
        report(ROOT)
    if torch.cuda.is_initialized():raise ValueError('CPU replay initializedCUDA')


def run():
    ROOT.mkdir(parents=True,exist_ok=True);clock=ROOT/'campaign_clock.json'
    state=read_json(clock) if clock.exists() else {'started_at':now(),'started_epoch':time.time(),'stages':{}}
    stages=(('prepare','prepare_worker',ROOT/'prepare.json'),('accuracy','accuracy_worker',ROOT/'accuracy/complete.json'),
        ('benchmark','benchmark_worker',ROOT/'benchmark/complete.json'),('report','report_worker',ROOT/'report/publication.json'))
    for phase,command,seal in stages:
        if seal.exists() and read_json(seal).get('passed'):
            if phase!='prepare':freeze()
            continue
        status(phase);start=time.time();attempt=cpu_stage(command)
        if not seal.exists() or not read_json(seal).get('passed'):raise ValueError('Stage did not seal')
        if phase=='prepare':freeze()
        state['stages'][phase]={'attempt':str(attempt),'wall_seconds':time.time()-start};atomic_json(clock,state)
        atomic_json(ROOT/(phase+'_release.json'),{'passed':True,'attempt':str(attempt),'seal_sha256':sha_file(seal),'at':now()})
    state.update(complete=True,finished_at=now(),elapsed_wall_seconds=time.time()-state['started_epoch']);atomic_json(clock,state)
    atomic_json(ROOT/'campaign_complete.json',{'passed':True,'identity':freeze(),'clock_sha256':sha_file(clock),
        'report_summary_sha256':sha_file(ROOT/'report/summary.json'),'at':now()});status('complete',automatic_resume=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','status','prepare_worker','accuracy_worker','benchmark_worker','report_worker'))
    p.add_argument('--lease-path');args=p.parse_args()
    if args.command=='status':status()
    elif args.command=='run':
        try:run()
        except BaseException as error:status('failed',error=repr(error));raise
    elif args.command=='prepare_worker':prepare_worker(args.lease_path)
    else:worker(args.command,args.lease_path)
