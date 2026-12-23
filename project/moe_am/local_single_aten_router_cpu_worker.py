"""Compile and verify CPU ATen router in a guarded, CPU-only container."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import platform
import resource
import time
import unittest
import uuid
from .common import atomic_json,check_lease,now,sha_file
from .local_single_pipeline import budget

EXECUTION=Path('/opt/moe/data/execution/local_single_aten_router_v1')
ROOT=Path('/opt/moe/data/results/local_single_aten_router_v1')
PROJECT=Path('/opt/moe/project')
SOURCES=('moe_am/native/local_single_aten_router.cpp','moe_am/local_single_aten_router.py',
         'moe_am/local_single_aten_router_cpu_worker.py','moe_am/local_single_aten_router_tests.py',
         'tests/test_local_single_aten_router.py','moe_am/local_single_cpu_core.py',
         'moe_am/local_single_cpu_native_ids.py','moe_am/history_evaluation.py')


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--lease',required=True);args=parser.parse_args()
    check_lease(args.lease);budget_before=budget(512 << 20,execution=EXECUTION)
    source_hash={name:sha_file(PROJECT/name) for name in SOURCES}
    root=EXECUTION/'build';root.mkdir(parents=True,exist_ok=True)
    if root.is_symlink():raise ValueError('Unsafe build root')
    build=root/('attempt_'+uuid.uuid4().hex);build.mkdir()
    os.environ['MAX_JOBS']='1'
    started=time.perf_counter_ns()
    import torch
    from torch.utils.cpp_extension import load
    if torch.cuda.is_initialized():raise RuntimeError('CPU-only test unexpectedly initialized CUDA')
    extension=load(name='moe_local_aten_router_v1',
        sources=[str(PROJECT/'moe_am/native/local_single_aten_router.cpp')],
        build_directory=str(build),extra_cflags=['-O1','-g0'],verbose=True)
    build_ms=(time.perf_counter_ns()-started)/1e6
    check_lease(args.lease);budget(32 << 20,execution=EXECUTION)
    so=Path(extension.__file__).resolve()
    if so.parent!=build.resolve() or so.is_symlink():raise ValueError('Extension escaped private build directory')
    os.environ['MOE_ATEN_ROUTER_SO']=str(so)
    suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_local_single_aten_router')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun!=3:
        raise RuntimeError('ATen real/boundary tests failed, skipped or incomplete')
    check_lease(args.lease)
    if torch.cuda.is_initialized():raise RuntimeError('CPU tests unexpectedly initialized CUDA')
    if {name:sha_file(PROJECT/name) for name in SOURCES}!=source_hash:
        raise RuntimeError('Sources changed during build/test')
    files={str(p.relative_to(build)):{'bytes':p.stat().st_size,'sha256':sha_file(p)}
           for p in build.rglob('*') if p.is_file()}
    peak_path=Path('/sys/fs/cgroup/memory.peak')
    cgroup_peak=int(peak_path.read_text().strip()) if peak_path.is_file() else None
    budget_after=budget(0,execution=EXECUTION)
    receipt={'passed':True,'completed_at':now(),'gpu_requested':False,'cuda_initialized':False,
        'source_sha256':source_hash,'torch':torch.__version__,'torch_cuda_build':torch.version.cuda,
        'python':platform.python_version(),'machine':platform.machine(),
        'thread_environment':{k:os.getenv(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
        'torch_intraop':torch.get_num_threads(),'build_directory':str(build),'extension':str(so),
        'build_files':files,'build_bytes':sum(x['bytes'] for x in files.values()),'build_ms':build_ms,
        'compiler_flags':['-O1','-g0'],'MAX_JOBS':'1','child_peak_rss_kib':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        'self_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cgroup_peak_bytes':cgroup_peak,
        'budget_preflight':budget_before,'budget_after_build':budget_after,
        'tests_run':result.testsRun,'skipped':0,
        'scope':'CPU 2-thread guard, synthetic/edge and nine SHA-verified real checkpoint/trace states; no generation, event replay, performance or GPU validation.'}
    atomic_json(EXECUTION/'worker_complete.json',receipt)


if __name__=='__main__':main()
