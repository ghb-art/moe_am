"""Opt-in GIL-free CPU local matching and gamma-only routing prototype.

The actor, causal protocol, source records, key arrays, online storage, and
CPU expert-ID consumer stay unchanged. Two native calls cover mathematics;
Python resolves the winning pair through the original historical views.
Nothing is installed automatically or imported into a frozen campaign.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path

from .cpu_prefetch_core import CpuHistory, CpuRequest

NAME='moe_cpu_native_v1'
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_cpu_fast_v1/native_build')


def build(directory=DEFAULT_BUILD):
    """Build only inside the resource-limited CPU worker, not on import."""
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension,CppExtension
    if torch.cuda.is_initialized():raise RuntimeError('Native CPU build must not initialize CUDA')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_name('cpu_native_kernel.cpp')
    # No Ninja dependency, parallel compilation, fast-math or copied model data.
    original_cwd=Path.cwd()
    try:
        # setuptools must not auto-discover this workspace or write any build
        # metadata outside the explicitly budgeted execution directory.
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(source)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),
                         '--build-temp',str(directory/'objects')])
    finally:
        os.chdir(original_cwd)
    from .common import atomic_json,now,sha_file
    files=list(directory.glob(NAME+'*.so'))
    if len(files)!=1:raise RuntimeError('Missing unique native CPU extension')
    receipt={'passed':True,'torch':torch.__version__,'source_sha256':sha_file(source),
             'extension':str(files[0]),'extension_sha256':sha_file(files[0]),
             'cflags':['-O2','-g0','-ffp-contract=off'],'cuda_initialized':False,'at':now()}
    atomic_json(directory/'build.json',receipt);return receipt


def load(directory=DEFAULT_BUILD):
    from .common import read_json,sha_file
    import torch  # Load original ATen dependencies before the extension.
    directory=Path(directory);receipt=read_json(directory/'build.json')
    source=Path(__file__).with_name('cpu_native_kernel.cpp')
    if (not receipt.get('passed') or receipt['source_sha256']!=sha_file(source)
            or receipt['torch']!=torch.__version__ or sha_file(receipt['extension'])!=receipt['extension_sha256']):
        raise RuntimeError('Native CPU extension identity differs')
    spec=importlib.util.spec_from_file_location(NAME,receipt['extension'])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def numpy_blas_provider():
    """Resolve the already-loaded NumPy ILP64 SGEMV, never another BLAS."""
    from .local_single_thread_audit import mapped_openblas_paths
    providers=mapped_openblas_paths(Path('/proc/self/maps').read_text())
    candidates=[]
    for path in providers:
        library=ctypes.CDLL(path,mode=os.RTLD_NOW|os.RTLD_NOLOAD)
        for symbol in ('scipy_cblas_sgemv64_','cblas_sgemv64_'):
            try:getattr(library,symbol)
            except AttributeError:continue
            candidates.append((path,symbol));break
    if len(candidates)!=1:raise RuntimeError('One existing NumPy ILP64 SGEMV provider required')
    return candidates[0]


def _area(part,allowed):
    return (part['a'][0],part['old'][0],part['a'][1],part['old'][1],
            part['value_a'],part['value_m'],allowed)


class NativeCpuHistory(CpuHistory):
    def __init__(self,*args,native_module=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.native_module=native_module or load()
        self.numpy_blas=numpy_blas_provider()

    def for_request(self,record,*,audit=False):
        return NativeCpuRequest(self,record,audit=audit)


class NativeCpuRequest(CpuRequest):
    def __init__(self,history,record,*,audit=False):
        super().__init__(history,record,audit=audit)
        self.native=history.native_module.Matcher(*history.numpy_blas)
        for layer in history.layers:
            gamma,weight=history.gate.layers[layer]
            online=self.online[layer]
            self.native.add_layer(layer,gamma,weight,
                _area(history.keys[layer],self.allowed),
                # Duplicate an existing required mask instead of allocating an
                # all-ones capacity vector. It changes no eligibility result.
                _area(online,online['value_a']))

    def first(self,layer,z):
        import torch
        required=(('a',layer-1),('ffn',layer-2))
        if (self.step is None or layer not in self.bank.layers or layer in self.predicted
                or any(key not in self.current for key in required)):
            raise ValueError('Expected one causal E0 prediction')
        self._cpu_vector(z)
        z=z.detach().reshape(-1).to('cpu',copy=True)
        matched=self.native.match(layer,self.current[required[0]],self.current[required[1]],self.step)
        valid,zero,winners=matched.valid,matched.zero,matched.winners
        reason=None
        for i in range(2):
            if not valid[i]:
                reason='zero_query' if zero[i] else 'nonfinite_query';break
        best=None
        if reason is None:
            for area,winner in zip(('offline','online'),winners):
                if winner.index<0:continue
                coordinate=(self.bank.coordinates[winner.index] if area=='offline'
                            else (self.ref['id'],winner.index))
                row=(float(winner.score),coordinate,area)
                if best is None or row[0]>best[0] or (row[0]==best[0] and row[1]<best[1]):best=row
        raw=self.allowed_count+max(0,self.step-1)
        if reason is None and best is None:reason='no_history' if raw==0 else 'no_valid_candidate'
        candidate=None;m=a=z
        if best is not None:
            rid,u=best[1]
            source=self.bank.records[rid] if best[2]=='offline' else self.completed[u]
            m=source['ffn'][u,layer-1] if best[2]=='offline' else source['ffn',layer-1]
            a=source['a'][u,layer] if best[2]=='offline' else source['a',layer]
            candidate={'request_id':rid,'decode_step':u}
        state,ids,finite=self.native.route(layer,z,m,a,best is not None)
        if not finite:
            reason='nonfinite_composed_state';candidate=None;best=None
        values=ids.tolist()
        if len(values)!=6 or len(set(values))!=6 or any(type(i) is not int or not 0<=i<64 for i in values):
            raise ValueError('Prediction routing returned invalid Top-K')
        self.predicted.add(layer)
        keys=matched.keys.numpy()
        if self.step>=1:
            for name,i in (('a',0),('old',1)):
                dest=self.online[layer][name]
                dest[0][self.step]=keys[i];dest[1][self.step]=valid[i];dest[2][self.step]=zero[i]
        result={'ids':values,'state':state,'candidate':candidate,'fallback_reason':reason,
                'raw_candidates':raw,'valid_candidates':matched.valid_candidates,
                'score':best[0] if best is not None else None,'mode':'local_cpu_gamma','trigger':'E0'}
        if self.return_audit:
            import numpy as np
            result.update(query_keys=keys.copy(),query_valid=np.asarray(valid,dtype=bool),
                          query_zero=np.asarray(zero,dtype=bool))
        return result

    predict=first


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('build','provider'))
    parser.add_argument('--build-dir',type=Path,default=DEFAULT_BUILD);args=parser.parse_args()
    print(json.dumps(build(args.build_dir) if args.command=='build' else numpy_blas_provider()))


if __name__=='__main__':main()
