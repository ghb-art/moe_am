"""Fail-closed observation of Torch/MKL and NumPy OpenBLAS thread limits."""
from __future__ import annotations

import ctypes
import os
import re
import threading
from pathlib import Path


def mapped_openblas_paths(maps_text):
    paths=set()
    for line in maps_text.splitlines():
        parts=line.split(maxsplit=5)
        if len(parts)==6 and parts[5].startswith('/') and 'openblas' in parts[5].lower():
            paths.add(parts[5])
    return sorted(paths)


def openblas_limits(paths, *, loader=None):
    loader=loader or (lambda path:ctypes.CDLL(path,mode=os.RTLD_NOLOAD|os.RTLD_NOW))
    names=('scipy_openblas_get_num_threads64_','openblas_get_num_threads64_',
           'scipy_openblas_get_num_threads','openblas_get_num_threads')
    values=[]
    for path in paths:
        library=loader(path)
        found=None
        for name in names:
            try:func=getattr(library,name)
            except AttributeError:continue
            func.restype=ctypes.c_int;func.argtypes=[]
            found={'path':path,'symbol':name,'threads':int(func())};break
        if found is None:raise RuntimeError('Cannot inspect loaded OpenBLAS: '+path)
        values.append(found)
    if not values:raise RuntimeError('No loaded NumPy OpenBLAS was found')
    return values


def validate_observed(expected, torch_threads, parallel_info, blas, environment):
    if type(expected) is not int or expected not in (1,2,4):raise ValueError('Unsupported thread count')
    variables=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')
    if any(environment.get(v)!=str(expected) for v in variables):raise ValueError('Thread environment differs')
    match=re.search(r'mkl_get_max_threads\(\)\s*:\s*(\d+)',parallel_info)
    if match is None:raise ValueError('Torch MKL thread limit is not observable')
    mkl=int(match.group(1))
    if torch_threads!=expected or mkl!=expected or not blas or any(x['threads']!=expected for x in blas):
        raise ValueError('Torch/MKL/OpenBLAS actual thread limits differ')
    return {'requested':expected,'torch_intraop':torch_threads,'mkl_max_threads':mkl,
            'openblas':blas,'environment':{v:environment[v] for v in variables},
            'note':'Library limits, not proof of the number of active threads or CPU isolation.'}


def inspect_threads(expected):
    import numpy as np
    import torch
    # Ensure NumPy has loaded the BLAS provider before /proc inspection.
    np.dot(np.ones((2,2),dtype=np.float32),np.ones((2,2),dtype=np.float32))
    maps=Path('/proc/self/maps').read_text(encoding='utf-8')
    return dict(validate_observed(expected,torch.get_num_threads(),torch.__config__.parallel_info(),
                                  openblas_limits(mapped_openblas_paths(maps)),os.environ),
                torch_interop=torch.get_num_interop_threads())


def inspect_new_thread(expected):
    """Probe an equivalent fresh Python worker before timing, then join it."""
    result=[];errors=[]
    def probe():
        try:result.append(inspect_threads(expected))
        except BaseException as error:errors.append(error)
    worker=threading.Thread(target=probe,name='thread-limit-preflight',daemon=True)
    worker.start();worker.join(timeout=30)
    if worker.is_alive():raise RuntimeError('Worker thread audit did not finish')
    if errors:raise RuntimeError('Worker thread limit audit failed') from errors[0]
    if len(result)!=1:raise RuntimeError('Missing worker thread audit')
    return result[0]
