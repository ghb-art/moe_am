"""Independent instrumentation; never used during formal request timing."""
from collections import Counter
from contextlib import contextmanager
import gzip
import resource
import shutil
import threading
import time

from .common import atomic_json,sha_file


@contextmanager
def profile(path):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten
    from .cpu_prefetch_core import CpuRequest
    owner=threading.get_ident();counts=Counter();calls=[];original=CpuRequest.first
    class CpuOnly(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            kwargs=kwargs or {}
            for tensor in tree_flatten((args,kwargs))[0]:
                if isinstance(tensor,torch.Tensor) and tensor.device.type!='cpu':
                    raise RuntimeError('CPU predictor received a non-CPU arithmetic input')
            result=func(*args,**kwargs)
            for tensor in tree_flatten(result)[0]:
                if isinstance(tensor,torch.Tensor) and tensor.device.type!='cpu':
                    raise RuntimeError('CPU predictor produced a non-CPU arithmetic output')
            counts[str(func)]+=1;return result
    def measured(self,layer,z):
        if threading.get_ident()==owner:raise RuntimeError('Model thread executed the predictor')
        started=time.perf_counter_ns()
        try:
            with CpuOnly(),torch.profiler.record_function('background_cpu_predict'):
                return original(self,layer,z)
        finally:calls.append(time.perf_counter_ns()-started)
    CpuRequest.first=measured;observed={}
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profiler:
            yield observed
        if len(calls)!=200:raise ValueError('Profiler did not cover 200 one-layer predictions')
        path.mkdir(parents=True,exist_ok=True)
        soft,hard=resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE,(min(128<<20,soft) if soft>=0 else 128<<20,hard))
        trace=path/'trace.json.partial';profiler.export_chrome_trace(str(trace))
        with trace.open('rb') as source,gzip.open(path/'trace.json.gz.partial','wb',compresslevel=3) as target:
            shutil.copyfileobj(source,target)
        (path/'trace.json.gz.partial').replace(path/'trace.json.gz');trace.unlink()
        observed.update(passed=True,predictions=len(calls),cpu_math_device_check_passed=True,
            model_thread_never_called_predict=True,instrumented_cpu_prediction_ms_mean=sum(calls)/len(calls)/1e6,
            operation_counts=dict(counts),trace_sha256=sha_file(path/'trace.json.gz'),
            scope='Independent instrumented eight-decode run; excluded from formal latency')
        atomic_json(path/'profile.json',observed)
    finally:CpuRequest.first=original
