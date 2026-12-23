"""C++ ATen projection with the original NumPy normalization operations.

This candidate is not enabled by default. Its two-row query and five-row
online-key projections stay separate and preserve their original geometry.
"""
from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

from .common import sha_file
from .local_single_cpu_prestage import PrestagedCpuHistory,PrestagedCpuRequest

SOURCE=Path(__file__).parent/'cpp/local_single_projection.cpp'


def build_projection(build_directory):
    """Compile only when explicitly called in an admitted experiment worker."""
    import torch
    from torch.utils.cpp_extension import load
    if torch.__version__!='2.11.0+cu130':raise ValueError('Pinned Torch version is required')
    folder=Path(build_directory).resolve()
    if not folder.is_relative_to(Path('/opt/moe/data/execution').resolve()):
        raise ValueError('Build output must be inside experiment execution directory')
    folder.mkdir(parents=True,exist_ok=True)
    source_sha=sha_file(SOURCE)
    before=os.environ.get('MAX_JOBS');os.environ['MAX_JOBS']='1'
    try:
        extension=load(name='moe_am_cpp_projection_v1',sources=[str(SOURCE)],
            build_directory=str(folder),extra_cflags=['-O2','-g0'],with_cuda=False,verbose=False)
    finally:
        if before is None:os.environ.pop('MAX_JOBS',None)
        else:os.environ['MAX_JOBS']=before
    if sha_file(SOURCE)!=source_sha:raise RuntimeError('Projection source changed during build')
    library=Path(extension.__file__).resolve()
    if not library.is_relative_to(folder) or not library.is_file():
        raise RuntimeError('Unexpected compiled projection artifact')
    return extension,{'source':str(SOURCE),'source_sha256':source_sha,'library':str(library),
        'library_sha256':sha_file(library),'torch':torch.__version__,'cuda':torch.version.cuda,
        'torch_cxx11_abi':bool(torch._C._GLIBCXX_USE_CXX11_ABI),
        'python':sys.version,'platform':platform.platform(),'compiler':os.environ.get('CXX','default'),
        'extra_cflags':['-O2','-g0'],'max_jobs':1,'with_cuda':False}


def normalize_projected(projected,rows,expert_count):
    """Same NumPy sequence as history_evaluation._normalized_projected."""
    import numpy as np
    import torch
    with torch.inference_mode():
        projected = projected.detach().to(device='cpu',dtype=torch.float32).numpy()
    if projected.shape != (rows,expert_count):
        raise ValueError('Gate projection shape differs from expert registry')
    finite = np.isfinite(projected).all(axis=1)
    centered = projected - projected.mean(axis=1,keepdims=True,dtype=np.float32)
    lengths = np.linalg.norm(centered,axis=1)
    finite &= np.isfinite(lengths)
    zero = finite & (lengths == 0)
    valid = finite & ~zero
    out = np.zeros_like(centered,dtype=np.float32)
    out[valid] = centered[valid] / lengths[valid,None]
    return out, valid, zero


class CppProjectionRequest(PrestagedCpuRequest):
    def _project(self,layer,values):
        if len(values) not in (2,5):raise ValueError('Expected two or five original projection rows')
        gamma,weight=self.bank.gate.layers[layer]
        projected=self.bank.projection_extension.project_rows(values,gamma,weight)
        return normalize_projected(projected,len(values),self.bank.expert_count)


class CppProjectionHistory(PrestagedCpuHistory):
    def for_request(self,record,*,capacity=64,audit=False):
        if not hasattr(self,'projection_extension'):raise ValueError('Projection extension not attached')
        return CppProjectionRequest(self,record,capacity=capacity,audit=audit)
