"""CPU-only smoke-wiring contracts using the previously built ATen module."""
import os
from pathlib import Path
import unittest
from .common import atomic_json,check_lease,now,read_json,sha_file
from .local_single_aten_router_smoke import CPU_EXECUTION,load_aten_backend
from .local_single_pipeline import budget

EXECUTION=Path('/opt/moe/data/execution/local_single_aten_router_smoke_v1')
PROJECT=Path('/opt/moe/project')
NAMES=('moe_am/local_single_aten_router_smoke.py','tests/test_local_single_aten_router_smoke.py',
       'moe_am/local_single_aten_router_smoke_cpu_worker.py','moe_am/local_single_aten_router_smoke_tests.py',
       'moe_am/native/local_single_aten_router.cpp','moe_am/local_single_aten_router.py',
       'moe_am/local_single_aten_router_cpu_worker.py','moe_am/local_single_aten_router_tests.py',
       'tests/test_local_single_aten_router.py','moe_am/local_single_cpu_core.py',
       'moe_am/local_single_cpu_native_ids.py','moe_am/history_evaluation.py')


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--lease',required=True);args=parser.parse_args()
    check_lease(args.lease);budget(32<<20,execution=EXECUTION)
    before={name:sha_file(PROJECT/name) for name in NAMES}
    source=read_json(CPU_EXECUTION/'worker_complete.json');so=Path(source['extension'])
    refs=(CPU_EXECUTION/'worker_complete.json',CPU_EXECUTION/'tests/complete.json',so)
    config={'inputs':{str(p):sha_file(p) for p in refs},'sources':source['source_sha256']}
    backend,proof=load_aten_backend(config)
    os.environ['MOE_ATEN_ROUTER_SO']=str(so)
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromName(name) for name in
                            ('tests.test_local_single_aten_router','tests.test_local_single_aten_router_smoke')])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    import torch
    if not result.wasSuccessful() or result.skipped or result.testsRun!=6 or torch.cuda.is_initialized():
        raise RuntimeError('Smoke wiring CPU contracts failed/skipped or CUDA initialized')
    check_lease(args.lease)
    if before!={name:sha_file(PROJECT/name) for name in NAMES}:
        raise RuntimeError('Smoke-wiring sources changed during test')
    atomic_json(EXECUTION/'cpu_worker_complete.json',{'passed':True,'completed_at':now(),
        'gpu_requested':False,'cuda_initialized':False,'source_sha256':before,
        'tests_run':result.testsRun,'skipped':0,'extension_proof':proof,'torch':torch.__version__,
        'scope':'CPU 2-thread contracts only; no model forward or performance result.'})


if __name__=='__main__':main()
