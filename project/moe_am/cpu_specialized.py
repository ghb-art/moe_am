"""One bounded, guarded comparison of specialized CPU-prediction plumbing.

Arms: unchanged demand LRU, the frozen background reference, and merged-input
D2H plus submitted-batch admission/background completion waits. Prediction
mathematics and real model forwarding are shared without modification.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import random
import shutil
import uuid

from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_cpu_specialized_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_cpu_specialized_v1')
ARMS=('demand','reference','specialized')
FILES=('cpu_specialized.py','cpu_special_d2h.py','cpu_special_scheduler.py',
       'cpu_specialized_report.py','cpu_fast_report.py')
TESTS=('tests.test_cpu_specialized','tests.test_cpu_special_d2h',
       'tests.test_cpu_special_scheduler','tests.test_cpu_specialized_report')
STREAM_PARENT=Path('/opt/moe/data/results/deepseek_cpu_stream_v1/run_config.json')


def mode_for(arm):
    if arm not in ARMS:raise ValueError('Unknown specialized comparison arm')
    return 'demand' if arm=='demand' else 'background'


def group_identity(identity,stage,arm,rnd):
    return digest({'identity':identity,'arm':arm,'stage':stage,'mode':mode_for(arm),'round':rnd})


def source_path(name):
    if name.startswith('tests.'):
        return Path('/opt/moe/project')/(name.replace('.','/')+'.py')
    return Path(__file__).with_name(name)


def sources():return {name:sha_file(source_path(name)) for name in (*FILES,*TESTS)}


@contextmanager
def namespace():
    from . import cpu_fast_pipeline as base
    old=base.ROOT,base.EXECUTION
    base.ROOT,base.EXECUTION=ROOT,EXECUTION
    try:yield base
    finally:base.ROOT,base.EXECUTION=old


def space(additional=0):
    with namespace() as base:return base.space(additional)


def evidence():
    from .cpu_native_live import native_evidence
    parent=read_json(STREAM_PARENT)
    for name,wanted in parent['sources'].items():
        if sha_file(source_path(name))!=wanted:raise ValueError('Frozen common implementation changed: '+name)
    return {'native':native_evidence(),'stream_parent_identity':parent['identity'],
            'stream_parent_config_sha256':sha_file(STREAM_PARENT)}


def freeze():
    content={'sources':sources(),'parent_evidence':evidence(),'arms':list(ARMS),
        'mode_by_arm':{a:mode_for(a) for a in ARMS},'requests':5,'rounds':3,'seed':17,
        'threads':1,'slots':256,'sample_limit':13_000_000_000,
        'stop_after_this_campaign':True,'scope':'GSM8K one-layer CPU gamma-only prediction'}
    identity=digest(content);path=ROOT/'run_config.json'
    if path.exists():
        if read_json(path).get('identity')!=identity:raise ValueError('Specialized source identity changed')
    else:
        space(2<<20);ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
        atomic_json(path,{'identity':identity,**content,'at':now()})
        for name in (*FILES,*TESTS):
            destination=EXECUTION/'source'/name.replace('.','_') if name.startswith('tests.') else EXECUTION/'source'/name
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source_path(name),destination)
    return identity


def tests():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before=sources()
    with namespace() as base,base.guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            try:
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                    'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3','-m','unittest','-v',*TESTS],
                    label='cpu-specialized-contracts');break
            except BusinessBusy:monitor.rearm()
    if before!=sources():raise ValueError('Sources changed during CPU contracts')
    atomic_json(ROOT/'tests.json',{'passed':True,'sources':before,'attempt':str(attempt),
                                  'log_sha256':sha_file(attempt/'worker.log'),'at':now()})


@contextmanager
def execution(arm,torch):
    from .cpu_native_live import predictor_installed
    from .cpu_fast_runtime import installed as fast
    if arm=='specialized':
        from .cpu_special_scheduler import installed as runtime
        from .cpu_special_d2h import installed as inputs
    else:
        from .cpu_stream_runtime import installed as runtime
        from contextlib import nullcontext
        inputs=nullcontext
    with predictor_installed(),runtime(),inputs(),fast('cache',mode_for(arm),torch):yield


def decorate_trial(result,arm):
    result['execution_arm']=arm
    if arm=='specialized':
        stats=result['queue']['inputs'];steps=result['decode_steps']
        if (stats.get('d2h_packets')!=26*steps or stats.get('d2h_copy_calls')!=26*steps
                or stats.get('d2h_fallback_packets')!=0 or stats.get('d2h_merged_packets')!=26*steps
                or stats.get('d2h_logical_vectors')!=77*steps):
            raise ValueError('Current-model D2H did not execute the complete merged path')
    return result


def worker(job):
    from .local_single_thread_worker import configure_environment
    configure_environment(job)
    import gc
    import torch
    torch.set_num_threads(1)
    arm=job['arm']
    if mode_for(arm)!=job['mode']:raise ValueError('Arm/native mode mismatch')
    frozen=read_json(ROOT/'run_config.json')
    if frozen['sources']!=sources() or frozen['parent_evidence']!=evidence():
        raise ValueError('Frozen specialized dependencies changed')
    from . import cpu_background_worker as original,cpu_background_live as live
    from .cpu_background_accuracy import ROOT as verification_root
    original.ROOT=ROOT/arm;original.space=space
    for rel in ('accuracy/summary.json','async_replay/complete.json'):
        target=original.ROOT/rel;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(verification_root/rel,target)
        elif sha_file(target)!=sha_file(verification_root/rel):raise ValueError('CPU verification reference changed')
    previous=live.run
    def trial(*args,**kwargs):return decorate_trial(previous(*args,**kwargs),arm)
    live.run=trial
    try:
        with execution(arm,torch):result=original.run(job)
    finally:live.run=previous
    gc.collect();torch.cuda.synchronize()
    if result.get('resources_closed') is not True:raise RuntimeError('Experiment resources remain active')
    atomic_json(job['completion_hint'],{'nonce':job['attempt_nonce'],'identity':job['identity'],
        'stage':job['stage'],'resources_closed':True,'at':now()})


def status(phase=None,**fields):
    import json
    path=ROOT/'status.json'
    if phase is not None:atomic_json(path,{'phase':phase,'at':now(),**fields})
    value=read_json(path) if path.exists() else {'phase':'not_started'}
    value['smoke_requests']=len(list(ROOT.glob('*/smoke/*/*/*/complete.json')))
    value['timing_requests']=len(list(ROOT.glob('*/timing/*/*/*/complete.json')))
    print(json.dumps(value,ensure_ascii=False),flush=True);return value


def launch(stages):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .rolling_exit import installed
    identity=freeze();proof=read_json(ROOT/'tests.json')
    if not proof.get('passed') or proof.get('sources')!=sources():raise ValueError('Current CPU contracts required')
    with namespace() as base,base.guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        for stage,arm,rnd in stages:
            mode=mode_for(arm);group=group_identity(identity,stage,arm,rnd)
            directory=ROOT/arm/stage/mode/str(rnd);seal=directory/'release_complete.json'
            if seal.exists():
                old=read_json(seal)
                if not old.get('passed') or old.get('identity')!=group:raise ValueError('Prior group identity changed')
                continue
            while True:
                nonce=uuid.uuid4().hex;hint=EXECUTION/'tmp'/('done_'+nonce+'.json')
                job={'stage':stage,'arm':arm,'mode':mode,'round':rnd,'identity':group,'threads':1,
                    'lease_path':str(monitor.path),'model_path':str(MODEL),'attempt_nonce':nonce,
                    'completion_hint':str(hint)}
                path=EXECUTION/'tmp'/('job_'+nonce+'.json');atomic_json(path,job)
                status('waiting_gpu',stage=stage,arm=arm,round=rnd)
                try:
                    with installed(guard,EXECUTION/('exit_'+nonce+'.json'),
                        lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                        nonce=nonce,identity=group,stage=stage):
                        attempt=guard.run_gpu_container(monitor,
                            ['python3','-m','moe_am.cpu_specialized','worker','--job',str(path)],
                            label='cpu-specialized-'+stage+'-'+arm)
                    release=read_json(attempt/'release.json');outer=read_json(attempt/'complete.json')
                    complete=read_json(directory/'complete.json')
                    if (not release.get('released') or not release.get('gpu_release',{}).get('verified')
                            or not outer.get('passed') or not complete.get('passed') or complete['identity']!=group):
                        raise RuntimeError('Specialized completion or owned GPU release unverified')
                    atomic_json(seal,{'passed':True,'identity':group,'attempt':str(attempt),
                        'report_sha256':sha_file(directory/'complete.json'),'at':now()});break
                except BusinessBusy:monitor.rearm()
                except BaseException as error:status('failed',stage=stage,arm=arm,error=repr(error));raise


def smoke():launch([('smoke',arm,0) for arm in ARMS])


def benchmark():
    for arm in ARMS:
        if not read_json(ROOT/arm/'smoke'/mode_for(arm)/'0/release_complete.json').get('passed'):
            raise ValueError('All three real smoke arms required')
    order=list(ARMS);random.Random(17).shuffle(order)
    launch([('timing',arm,rnd) for rnd in range(3) for arm in order[rnd:]+order[:rnd]])


def report_worker():
    from .cpu_specialized_report import report
    with namespace():
        result=report(root=ROOT)
        if not result.get('complete') or not result.get('passed'):raise ValueError('Complete45 timing required')


def report():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    with namespace() as base,base.guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            try:
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','python3','-m',
                    'moe_am.cpu_specialized','report_worker'],label='cpu-specialized-report');break
            except BusinessBusy:monitor.rearm()
    atomic_json(ROOT/'report/publication.json',{'passed':True,'attempt':str(attempt),
        'summary_sha256':sha_file(ROOT/'report/summary.json'),'at':now()})
    status('complete',automatic_resume=False)


def run():tests();smoke();benchmark();report()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=(
        'tests','smoke','benchmark','report','run','status','worker','report_worker'))
    parser.add_argument('--job');args=parser.parse_args()
    if args.command=='worker':worker(read_json(args.job))
    else:globals()[args.command]()
