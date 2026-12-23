"""CPU-only build/contracts for the fixed-buffer native D2H adapter."""
from pathlib import Path
import time
import unittest

from .common import BusinessBusy,atomic_json,now,read_json,sha_file


def sources():
    base=Path('/opt/moe/project')
    return {name:sha_file(base/name) for name in ('moe_am/cpu_d2h_prepare.py',
        'moe_am/cpu_native_d2h.py','moe_am/cpu_native_d2h.cpp','tests/test_cpu_native_d2h.py')}


def worker():
    import torch
    torch.set_num_threads(1)
    if torch.__version__!='2.11.0+cu130' or torch.cuda.is_initialized():
        raise RuntimeError('Fixed CPU-only runtime required')
    from .cpu_native_d2h import build
    from .cpu_fast_pipeline import ROOT,space
    space(64<<20);before=sources();start=time.perf_counter();built=build();compiled=time.perf_counter()
    result=unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName('tests.test_cpu_native_d2h'))
    if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():
        raise RuntimeError('Native D2H CPU contracts did not pass')
    if before!=sources():raise ValueError('D2H tested source changed')
    atomic_json(ROOT/'native_d2h_prepare/complete.json',{'passed':True,'sources':before,
        'build':built,'tests':result.testsRun,'compile_seconds':compiled-start,
        'test_seconds':time.perf_counter()-compiled,'cuda_initialized':False,'at':now()})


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
                    'moe_am.cpu_d2h_prepare','worker'],label='cpu-native-d2h-compile-contracts');break
            except BusinessBusy:monitor.rearm()
    value=read_json(ROOT/'native_d2h_prepare/complete.json')
    if value.get('passed') is not True or value.get('sources')!=sources():
        raise ValueError('Native D2H preparation source differs')
    atomic_json(ROOT/'native_d2h_prepare/release_complete.json',{'passed':True,'attempt':str(attempt),
        'report_sha256':sha_file(ROOT/'native_d2h_prepare/complete.json'),'at':now()})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','worker'))
    args=parser.parse_args();globals()[args.command]()
