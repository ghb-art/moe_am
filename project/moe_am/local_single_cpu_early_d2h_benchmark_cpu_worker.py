"""Fixed-image CPU contracts for early-D2H benchmark and evidence binding."""
import os
from pathlib import Path
import unittest
from .common import atomic_json,check_lease,now,read_json,sha_file
from .local_single_pipeline import budget
from .local_single_cpu_early_d2h_benchmark import SMOKE,validate_early_smoke,validate_v1_failure,load_aten_backend,CPU_EXECUTION

EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_early_d2h_benchmark_v1')
PROJECT=Path('/opt/moe/project')
NAMES=('moe_am/local_single_cpu_early_d2h_benchmark.py','tests/test_local_single_cpu_early_d2h_benchmark.py',
       'moe_am/local_single_cpu_early_d2h_benchmark_cpu_worker.py','moe_am/local_single_cpu_early_d2h_benchmark_tests.py',
       'moe_am/local_single_cpu_early_d2h_v2.py','tests/test_local_single_cpu_early_d2h_v2.py',
       'moe_am/local_single_cpu_early_d2h_v2_smoke.py','tests/test_local_single_cpu_early_d2h_v2_smoke.py',
       'moe_am/local_single_cpu_pinned_packet.py','tests/test_local_single_cpu_pinned_packet.py',
       'moe_am/local_single_cpu_pinned_packet_smoke.py','tests/test_local_single_cpu_pinned_packet_smoke.py',
       'moe_am/local_single_aten_router_smoke.py','tests/test_local_single_aten_router_smoke.py',
       'moe_am/native/local_single_aten_router.cpp','moe_am/local_single_aten_router.py',
       'moe_am/local_single_aten_router_cpu_worker.py','moe_am/local_single_aten_router_tests.py',
       'tests/test_local_single_aten_router.py','moe_am/local_single_cpu_core.py',
       'moe_am/local_single_cpu_native_ids.py','moe_am/history_evaluation.py')


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--lease',required=True);args=parser.parse_args()
    check_lease(args.lease);budget(32<<20,execution=EXECUTION)
    before={name:sha_file(PROJECT/name) for name in NAMES}
    prior=read_json(SMOKE/'run_config.json');inputs=dict(prior['inputs'])
    for path in (SMOKE/'receipts/cpu_early_d2h_v2_smoke.json',SMOKE/'cpu_early_d2h_v2_smoke/summary.json',
                 SMOKE/'cpu_early_d2h_v2_smoke/fault_probes.json',SMOKE/'run_config.json'):
        inputs[str(path)]=sha_file(path)
    config={'inputs':inputs,'sources':prior['sources']}
    smoke=validate_early_smoke(config);v1_failure=validate_v1_failure(config)
    backend,proof=load_aten_backend(config)
    so=Path(read_json(CPU_EXECUTION/'worker_complete.json')['extension'])
    os.environ['MOE_ATEN_ROUTER_SO']=str(so)
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromName(name) for name in
        ('tests.test_local_single_aten_router','tests.test_local_single_cpu_early_d2h_v2',
         'tests.test_local_single_cpu_early_d2h_v2_smoke','tests.test_local_single_cpu_early_d2h_benchmark')])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    import torch
    if not result.wasSuccessful() or result.skipped or result.testsRun!=27 or torch.cuda.is_initialized():
        raise RuntimeError('Benchmark CPU contracts failed/skipped or CUDA initialized')
    check_lease(args.lease)
    if before!={name:sha_file(PROJECT/name) for name in NAMES}:raise RuntimeError('Benchmark test source changed')
    atomic_json(EXECUTION/'cpu_worker_complete.json',{'passed':True,'completed_at':now(),
        'gpu_requested':False,'cuda_initialized':False,'source_sha256':before,
        'tests_run':result.testsRun,'skipped':0,'extension_proof':proof,'model_smoke':smoke,'preserved_v1_failure':v1_failure,
        'torch':torch.__version__,'scope':'Fixed-image CPU contracts only, no GPU inference or benchmark.'})


if __name__=='__main__':main()
