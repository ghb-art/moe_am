"""Resource-limited CPU preparation for the optional GIL-free predictor."""
import argparse
from pathlib import Path
import time
import unittest

from .common import BusinessBusy,atomic_json,now,read_json,sha_file


def sources():
    base=Path('/opt/moe/project')
    names=('moe_am/cpu_native_control.py','moe_am/cpu_native_core.py',
           'moe_am/cpu_native_kernel.cpp','tests/test_cpu_native_core.py')
    return {name:sha_file(base/name) for name in names}


def worker():
    import torch
    torch.set_num_threads(1)
    if torch.__version__!='2.11.0+cu130' or torch.cuda.is_initialized():
        raise RuntimeError('Fixed CPU-only runtime required')
    from .cpu_native_core import build
    from .cpu_fast_pipeline import ROOT,space
    space(64<<20);before=sources();start=time.perf_counter()
    receipt=build();built=time.perf_counter()
    suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_cpu_native_core')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():
        raise RuntimeError('Native CPU numerical contracts did not pass')
    if before!=sources():raise ValueError('Native source changed while testing')
    atomic_json(ROOT/'native_prepare/complete.json',{'passed':True,'tests':result.testsRun,
        'sources':before,'build':receipt,'compile_seconds':built-start,
        'test_seconds':time.perf_counter()-built,'cuda_initialized':False,'at':now()})


def run():
    from .cpu_fast_pipeline import ROOT,EXECUTION,guarded,space
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    space(64<<20)
    with guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            try:
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                    'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MAX_JOBS=1','python3','-m',
                    'moe_am.cpu_native_control','worker'],label='cpu-native-compile-contracts')
                break
            except BusinessBusy:monitor.rearm()
    receipt=read_json(ROOT/'native_prepare/complete.json')
    if receipt.get('passed') is not True or receipt.get('sources')!=sources():
        raise ValueError('Native CPU preparation identity differs')
    atomic_json(ROOT/'native_prepare/release_complete.json',{'passed':True,
        'attempt':str(attempt),'report_sha256':sha_file(ROOT/'native_prepare/complete.json'),'at':now()})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','worker'))
    args=parser.parse_args();globals()[args.command]()
