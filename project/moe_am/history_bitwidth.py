"""CPU-only12-combination storage experiment; all old experiments stay frozen."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import time
import unittest
from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_history_bitwidth_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_history_bitwidth_v1')
BASE=EXECUTION/'base_keys'
VALUE_BITS=(16,8,4);KEY_BITS=(32,16,8,4)
COMBINATIONS=tuple((v,k) for v in VALUE_BITS for k in KEY_BITS)
FILES=('history_bitwidth.py','history_bitwidth_codec.py','history_bitwidth_core.py','history_bitwidth_native.py',
       'history_bitwidth_kernel.cpp','history_bitwidth_eval.py','history_bitwidth_report.py')
TESTS=('tests.test_history_bitwidth_codec','tests.test_history_bitwidth_native','tests.test_history_bitwidth')


def combo_name(v,k):
    if (v,k) not in COMBINATIONS:raise ValueError('Only the twelve prespecified combinations')
    return f'v{v}_k{k}'


def source_path(name):
    return Path('/opt/moe/project')/(name.replace('.','/')+'.py') if name.startswith('tests.') else Path(__file__).with_name(name)


def sources():return {n:sha_file(source_path(n)) for n in (*FILES,*TESTS)}


def space(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    from .history_v2_budget import v2_budget
    if tree_bytes(ROOT)+tree_bytes(EXECUTION)+additional>512<<20:raise RuntimeError('New512MiB artifact budget reached')
    if shutil.disk_usage('/opt/moe/data').free<(20<<30)+additional:raise RuntimeError('20GiB free disk reserve reached')
    v2_budget(additional,limit_bytes=32<<30)


def evidence():
    from . import cpu_klook_24g as prior
    from . import cpu_specialized as campaign
    cfg=read_json(prior.ROOT/'run_config.json')
    for n,h in cfg['sources'].items():
        if sha_file(campaign.source_path(n))!=h:raise ValueError('Frozen reference source changed')
    return {**prior.accuracy_evidence(),'parent_config_sha256':sha_file(prior.ROOT/'run_config.json'),
        'one_layer_reference':'l1k6','source_root':str(prior.ROOT)}


def build_evidence():
    from .history_bitwidth_native import DEFAULT_BUILD
    b=read_json(DEFAULT_BUILD/'build.json')
    if (not b.get('passed') or b.get('cuda_initialized') is not False
            or b.get('torch')!='2.11.0+cu130'
            or b['source_sha256']!=sha_file(Path(__file__).with_name('history_bitwidth_kernel.cpp'))
            or sha_file(b['extension'])!=b['extension_sha256']):raise ValueError('Packed CPU extension differs')
    return {'build_sha256':sha_file(DEFAULT_BUILD/'build.json'),'extension_sha256':b['extension_sha256']}


def freeze():
    body={'sources':sources(),'reference':evidence(),'native_build':build_evidence(),
        'base_complete_sha256':sha_file(BASE/'complete.json'),'combinations':list(COMBINATIONS),
        'value_formats':{'16':'BF16','8':'symmetric INT8 per2048 vector','4':'packed symmetric INT4 per2048 vector'},
        'key_formats':{'32':'original FP32','16':'FP16','8':'symmetric INT8','4':'packed symmetric INT4'},
        'key_decode':'Non-FP32 stored vectors restore L2 unit length with one FP32 factor per64-vector; FP32 exact unchanged.',
        'scale_dtype':'FP32','rounding':'ties-to-even','qmax':{'8':127,'4':7},
        'flags':'Four2-bit states per row byte; allowed identity mask1bit; EMPTY/VALID/ZERO/NONFINITE.',
        'scope':'History storage only; one-layer gamma-only Top6, no generation/GPU/expert cache run.',
        'requests':50,'decode_steps':64,'target_layers':list(range(2,27)),'seed':17,
        'benchmark_requests':5,'benchmark_rounds':3,'benchmark_warmup_decode':8,
        'query_precision_unchanged':True,'keys_built_from_original_BF16_truth':True}
    identity=digest(body);p=ROOT/'run_config.json'
    if p.exists():
        if read_json(p)['identity']!=identity:raise ValueError('Bitwidth experiment source identity changed')
    else:
        space(4<<20);ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
        atomic_json(p,{'identity':identity,**body,'at':now()})
        for n in (*FILES,*TESTS):shutil.copyfile(source_path(n),EXECUTION/('source_'+source_path(n).name))
    return identity


def status(phase=None,**extra):
    if phase is not None:atomic_json(ROOT/'status.json',{'phase':phase,'at':now(),**extra})
    s=read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started'}
    s['accuracy_requests']=len(list((ROOT/'accuracy').glob('*/*/complete.json')))
    s['accuracy_combinations']=len(list((ROOT/'accuracy').glob('*/complete.json')))
    s['benchmark_requests']=len(list((ROOT/'benchmark').glob('*/*/*/complete.json')))
    print(__import__('json').dumps(s),flush=True);return s


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    old=base.ROOT,base.EXECUTION
    base.ROOT,base.EXECUTION=ROOT,EXECUTION
    try:
        with base.guarded() as guard:yield guard
    finally:base.ROOT,base.EXECUTION=old


def cpu_stage(command,label):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    # Reuse the existing CPU-only business/resource monitor without mutating it.
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    with guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            while True:
                try:
                    return run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=',
                        'OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                        'python3','-m','moe_am.history_bitwidth',command,'--lease-path',str(monitor.path)],label=label)
                except BusinessBusy:monitor.rearm()


def prepare_worker(lease):
    import torch
    from .common import check_lease
    from .history_bitwidth_native import build,load,DEFAULT_BUILD
    torch.set_num_threads(1)
    if torch.__version__!='2.11.0+cu130' or torch.cuda.is_initialized():raise ValueError('Fixed CPU-only image required')
    before=sources();parent=evidence();check_lease(lease)
    if (DEFAULT_BUILD/'build.json').exists():load()
    else:build()
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if not tests.wasSuccessful() or tests.skipped:raise ValueError('Actual fixed-image bitwidth contracts failed')
    if not (BASE/'complete.json').exists():
        from .gamma_async_accuracy import _prior,_load_records
        from .gamma_async_cpu_index import CpuGammaGate
        from .local_single_cpu_core import CpuGateBank
        from .history_bitwidth_core import create_base
        manifest,_,_,_=_prior();records=_load_records(manifest,lease)
        for r in records.values():r['dataset']='gsm8k'
        gate=CpuGammaGate(CpuGateBank.from_checkpoint(manifest['model_path']))
        create_base(list(records.values()),gate,BASE,lambda:check_lease(lease))
    from .history_bitwidth_core import load_base
    load_base(BASE)
    if sources()!=before or evidence()!=parent or torch.cuda.is_initialized():raise ValueError('Source changed or CUDA initialized')
    atomic_json(ROOT/'prepare.json',{'passed':True,'tests':tests.testsRun,'sources':before,'reference':parent,
        'native_build':build_evidence(),'cuda_initialized':False,'at':now()})


def evaluation_worker(stage,lease):
    import torch
    torch.set_num_threads(1)
    if torch.__version__!='2.11.0+cu130' or torch.cuda.is_initialized():raise ValueError('Fixed CPU runtime required')
    freeze()
    if stage=='accuracy_worker':
        from .history_bitwidth_eval import accuracy
        accuracy(lease)
    elif stage=='benchmark_worker':
        from .history_bitwidth_eval import benchmark
        benchmark(lease)
    else:
        from .history_bitwidth_report import report
        report(ROOT)
    if torch.cuda.is_initialized():raise ValueError('CPU experiment initializedCUDA')


def run():
    ROOT.mkdir(parents=True,exist_ok=True);clock=ROOT/'campaign_clock.json'
    state=read_json(clock) if clock.exists() else {'started_at':now(),'started_epoch':time.time(),'stages':{}}
    jobs=[('prepare','prepare_worker',ROOT/'prepare.json'),('accuracy','accuracy_worker',ROOT/'accuracy/complete.json'),
          ('benchmark','benchmark_worker',ROOT/'benchmark/complete.json'),('report','report_worker',ROOT/'report/publication.json')]
    for phase,command,seal in jobs:
        if seal.exists() and read_json(seal).get('passed'):
            if phase!='prepare':freeze()
            continue
        status(phase);start=time.time();attempt=cpu_stage(command,'history-bitwidth-'+phase)
        if not seal.exists() or not read_json(seal).get('passed'):raise ValueError('Stage not sealed')
        if phase=='prepare':freeze()
        state['stages'][phase]={'attempt':str(attempt),'started_epoch':start,'finished_epoch':time.time(),
            'wall_seconds':time.time()-start};atomic_json(clock,state)
        atomic_json(ROOT/(phase+'_release.json'),{'passed':True,'attempt':str(attempt),'seal_sha256':sha_file(seal),'at':now()})
    state.update(complete=True,finished_at=now(),elapsed_wall_seconds=time.time()-state['started_epoch'])
    atomic_json(clock,state);atomic_json(ROOT/'campaign_complete.json',{'passed':True,'identity':freeze(),
        'report_summary_sha256':sha_file(ROOT/'report/summary.json'),'clock_sha256':sha_file(clock),'at':now()})
    status('complete',automatic_resume=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','status','prepare_worker','accuracy_worker','benchmark_worker','report_worker'))
    parser.add_argument('--lease-path');a=parser.parse_args()
    if a.command=='status':status()
    elif a.command=='run':
        try:run()
        except BaseException as error:status('failed',error=repr(error));raise
    elif a.command=='prepare_worker':prepare_worker(a.lease_path)
    else:evaluation_worker(a.command,a.lease_path)
