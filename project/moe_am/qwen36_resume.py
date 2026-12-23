"""Resume frozen Qwen science with the isolated normal-exit sampling fix."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import unittest

from .common import atomic_json,now,read_json,sha_file,check_lease
from . import qwen36_spec as s,qwen36_local_prediction as q

FOLDER=s.EXECUTION/'exit_recovery'
TEST='tests.test_qwen36_exit_control'


def sources():
    return {str(p):sha_file(p) for p in (Path(__file__),Path(__file__).with_name('qwen36_exit_control.py'),
        Path('/opt/moe/project/tests/test_qwen36_exit_control.py'))}


def test_worker(lease):
    import torch
    check_lease(lease);torch.set_num_threads(1);before=sources()
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(TEST))
    if not tests.wasSuccessful() or tests.skipped or torch.cuda.is_initialized() or before!=sources():
        raise RuntimeError('Qwen exit control CPU tests failed')
    atomic_json(FOLDER/'control_tests.json',{'passed':True,'tests':tests.testsRun,
        'sources':before,'torch':torch.__version__,'cuda_initialized':False,'at':now()})


def test_control():
    from .qwen36_assets import guarded
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .history_prediction import configure
    from .c4_guarded_docker_v1 import run_cpu_container
    with guarded() as guard:
        cls=cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=s.ROOT,execution=s.EXECUTION,poll=1) as monitor:
            configure(monitor,s.ROOT,s.MODEL_PATH)
            attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=',
                'OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                'python3','-m','moe_am.qwen36_resume','test-worker','--lease-path',str(monitor.path)],
                label='qwen36-exit-tests')
    atomic_json(FOLDER/'control_test_release.json',{'passed':True,'attempt':str(attempt),'at':now()})


@contextmanager
def controlled_attempts():
    from . import gamma_async_guard as guard
    from .qwen36_exit_control import exit_race_control
    original=guard.run_gpu_container
    identity=q.freeze()
    count=0
    def run(*args,**kwargs):
        nonlocal count
        count+=1
        with exit_race_control() as observations:
            try:return original(*args,**kwargs)
            finally:
                atomic_json(FOLDER/('GPU_attempt_'+str(count)+'.json'),
                    {'at':now(),'observations':observations,'science_identity':identity})
    guard.run_gpu_container=run
    try:yield
    finally:guard.run_gpu_container=original


def resume():
    FOLDER.mkdir(exist_ok=True);s.budget(1<<20)
    identity=q.freeze();review=read_json(FOLDER/'smoke_reconciled.json')
    if not review.get('passed') or review['science_identity']!=identity:
        raise ValueError('Verified smoke recovery receipt required')
    before=sources()
    for file in before:
        shutil.copyfile(file,FOLDER/(Path(file).name+'.source'))
    atomic_json(FOLDER/'operational_revision.json',{'at':now(),'science_identity':identity,
        'sources':before,'scope':'Control-only normal-exit recheck; no numerical or sampling change'})
    state=s.ROOT/'status.json';backup=FOLDER/'status_before_resume.json'
    if state.exists() and not backup.exists():shutil.copyfile(state,backup)
    test_receipt=FOLDER/'control_tests.json';released=FOLDER/'control_test_release.json'
    if not (test_receipt.exists() and released.exists() and read_json(test_receipt).get('passed')
            and read_json(test_receipt).get('sources')==before and read_json(released).get('passed')):
        q.status('validating_exit_control');test_control()
    if before!=sources():raise RuntimeError('Operational source changed during validation')
    with controlled_attempts():q.run()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','test-worker'))
    p.add_argument('--lease-path');a=p.parse_args()
    if a.command=='test-worker':test_worker(a.lease_path)
    else:
        try:resume()
        except BaseException as error:q.status('stopped_error',error=repr(error));raise
