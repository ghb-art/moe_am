"""Independent four-arm execution-cost iteration; frozen science is reused."""
import argparse
from contextlib import contextmanager,nullcontext
from pathlib import Path
import shutil
import time
import unittest

from .common import BusinessBusy,atomic_json,now,read_json,sha_file
from . import cpu_specialized as campaign

ROOT=Path('/opt/moe/data/results/deepseek_cpu_overlap_v2')
EXECUTION=Path('/opt/moe/data/execution/deepseek_cpu_overlap_v2')
ARMS=('demand','reference','lean','specialized')
FILES=('cpu_overlap.py','cpu_overlap_report.py','cpu_native_input.py','cpu_native_input.cpp',
       'cpu_lean_observer.py','cpu_native_d2h.py','cpu_specialized.py','cpu_specialized_report.py','cpu_fast_report.py')
TESTS=('tests.test_cpu_overlap','tests.test_cpu_overlap_report','tests.test_cpu_native_input','tests.test_cpu_lean_observer',
       'tests.test_cpu_special_d2h','tests.test_cpu_special_scheduler')
PARENT=Path('/opt/moe/data/results/deepseek_cpu_specialized_v1/run_config.json')
_ORIGINAL_EVIDENCE=campaign.evidence
_ORIGINAL_EXECUTION=campaign.execution
_ORIGINAL_DECORATE=campaign.decorate_trial


def evidence():
    parent=read_json(PARENT)
    for name,value in parent['sources'].items():
        if sha_file(campaign.source_path(name))!=value:raise ValueError('Previous best source changed: '+name)
    from .cpu_native_input import DEFAULT_BUILD
    build=read_json(DEFAULT_BUILD/'build.json')
    if (not build.get('passed') or build.get('torch')!='2.11.0+cu130'
            or build['source_sha256']!=sha_file(Path(__file__).with_name('cpu_native_input.cpp'))
            or build['extension_sha256']!=sha_file(build['extension'])):
        raise ValueError('Native input build changed')
    return {'common':_ORIGINAL_EVIDENCE(),'previous_identity':parent['identity'],
        'previous_config_sha256':sha_file(PARENT),'native_input_build_sha256':sha_file(DEFAULT_BUILD/'build.json'),
        'extension_sha256':build['extension_sha256'],
        'arm_definitions':{'demand':'stream demand LRU','reference':'specialized_v1 Torch D2H',
            'lean':'reference minus unused Gate CUDA timing markers',
            'specialized':'lean plus single-span native D2H'},
        'all_cpu_prediction_math_unchanged':True}


@contextmanager
def input_wall():
    """Identical complete prepare-wall boundary for all background arms."""
    from .cpu_background_actor import InputSlots
    old_prepare,old_stats=InputSlots.prepare,InputSlots.stats
    def counts(pool):
        if getattr(pool,'_outer_input_generation',None)!=pool.generation:
            pool._outer_input_generation=pool.generation;pool._outer_input_ns=0
    def prepare(pool,packet):
        counts(pool)
        if packet.kind=='begin':return old_prepare(pool,packet)
        started=time.perf_counter_ns();old_prepare(pool,packet)
        pool._outer_input_ns+=time.perf_counter_ns()-started
    def stats(pool):
        value=old_stats(pool);counts(pool);value['d2h_outer_prepare_ns']=pool._outer_input_ns
        return value
    InputSlots.prepare,InputSlots.stats=prepare,stats
    try:yield
    finally:InputSlots.prepare,InputSlots.stats=old_prepare,old_stats


@contextmanager
def execution(arm,torch):
    if arm not in ARMS:raise ValueError('Unknown overlap arm')
    from .cpu_lean_observer import installed as lean
    if arm=='demand':
        with _ORIGINAL_EXECUTION('demand',torch):yield
    elif arm in ('reference','lean'):
        with _ORIGINAL_EXECUTION('specialized',torch),\
                (lean() if arm=='lean' else nullcontext()),input_wall():yield
    else:
        from .cpu_native_live import predictor_installed
        from .cpu_special_scheduler import installed as scheduler
        from .cpu_native_input import installed as inputs
        from .cpu_fast_runtime import installed as fast
        with predictor_installed(),scheduler(),inputs(),lean(),input_wall(),fast('cache','background',torch):yield


@contextmanager
def scope():
    from . import gamma_async_guard as guard,c4_guarded_docker_v1 as docker
    names=('ROOT','EXECUTION','ARMS','FILES','TESTS','evidence','execution')
    previous={name:getattr(campaign,name) for name in names}
    gpu,cpu=guard.run_gpu_container,docker.run_cpu_container
    def redirect(argv):
        values=list(argv)
        for i,value in enumerate(values):
            if value=='moe_am.cpu_specialized':values[i]='moe_am.cpu_overlap'
        return values
    def gpu_run(monitor,argv,**kwargs):return gpu(monitor,redirect(argv),**kwargs)
    def cpu_run(monitor,argv,**kwargs):return cpu(monitor,redirect(argv),**kwargs)
    for name,value in {'ROOT':ROOT,'EXECUTION':EXECUTION,'ARMS':ARMS,'FILES':FILES,
                      'TESTS':TESTS,'evidence':evidence,'execution':execution}.items():setattr(campaign,name,value)
    guard.run_gpu_container,docker.run_cpu_container=gpu_run,cpu_run
    try:yield
    finally:
        for name,value in previous.items():setattr(campaign,name,value)
        guard.run_gpu_container,docker.run_cpu_container=gpu,cpu


def prepare_worker():
    import torch
    torch.set_num_threads(1)
    if torch.__version__!='2.11.0+cu130' or torch.cuda.is_initialized():raise ValueError('Pinned CPU build required')
    from .cpu_native_input import build,DEFAULT_BUILD
    before=campaign.sources();started=time.perf_counter_ns()
    if (DEFAULT_BUILD/'build.json').exists():
        from .cpu_native_input import load
        load()
    else:build()
    compiled=time.perf_counter_ns()
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if not tests.wasSuccessful() or tests.skipped or torch.cuda.is_initialized():raise ValueError('Fixed CPU contracts failed')
    if before!=campaign.sources():raise ValueError('Source changed during build/contracts')
    atomic_json(ROOT/'prepare.json',{'passed':True,'sources':before,'tests':tests.testsRun,
        'build_ms':(compiled-started)/1e6,'test_ms':(time.perf_counter_ns()-compiled)/1e6,'at':now()})


def prepare():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before=campaign.sources()
    with campaign.namespace() as base,base.guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            try:
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                    'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MAX_JOBS=1','python3','-m',
                    'moe_am.cpu_overlap','prepare_worker'],label='cpu-overlap-build-contracts');break
            except BusinessBusy:monitor.rearm()
    proof=read_json(ROOT/'prepare.json')
    if not proof.get('passed') or proof['sources']!=before or before!=campaign.sources():raise ValueError('Build/contracts changed')
    atomic_json(ROOT/'tests.json',{'passed':True,'sources':before,'attempt':str(attempt),
                                'log_sha256':sha_file(attempt/'worker.log'),'at':now()})


def report_worker():
    from .cpu_overlap_report import report
    result=report(root=ROOT)
    if not result.get('passed') or not result.get('complete'):raise ValueError('All60 formal trials required')


def run():
    proof=read_json(ROOT/'tests.json') if (ROOT/'tests.json').exists() else {}
    if not proof.get('passed') or proof.get('sources')!=campaign.sources():prepare()
    evidence()
    campaign.smoke();campaign.benchmark();campaign.report()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(
        'prepare','prepare_worker','smoke','benchmark','report','report_worker','worker','run','status'))
    parser.add_argument('--job');args=parser.parse_args()
    with scope():
        if args.command=='worker':campaign.worker(read_json(args.job))
        elif args.command in ('smoke','benchmark','report','status'):getattr(campaign,args.command)()
        else:globals()[args.command]()
