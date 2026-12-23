"""Opt-in fixed-pool D2H submission/wait without holding Python's GIL.

Only InputSlots.prepare is temporarily replaced. The original GPU arena,
pinned capacity, producer events, worker and request lifetime remain intact.
No CUDA work occurs at import, during compilation, or while loading the .so.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import re

NAME='moe_cpu_native_d2h_v1'
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_cpu_fast_v1/native_d2h_build')


def loaded_cudart_path(maps_text=None):
    text=Path('/proc/self/maps').read_text() if maps_text is None else maps_text
    paths=set()
    for line in text.splitlines():
        fields=line.split(maxsplit=5)
        if len(fields)!=6:continue
        name=fields[5]
        if 'libcudart.so' not in name:continue
        if not name.startswith('/') or name.endswith(' (deleted)'):
            raise RuntimeError('Unsafe mapped CUDA runtime path')
        path=Path(name)
        if path.name.startswith('libcudart.so'):paths.add(str(path.resolve(strict=True)))
    if len(paths)!=1:raise RuntimeError('One already-loaded CUDA runtime is required')
    return paths.pop()


def _abi_headers():
    """Record available installed ABI declarations; headers are not compiled."""
    from .common import sha_file
    directory=Path('/usr/local/lib/python3.12/site-packages/nvidia/cu13/include')
    result={'source':'NVIDIA CUDA runtime API13: stream/memory management',
        'cudaMemcpyDeviceToHost':2,'compiled_cuda_headers':False,'headers':{}}
    for name in ('cuda_runtime_api.h','driver_types.h'):
        path=directory/name
        if path.is_file():
            text=path.read_text(errors='replace')
            record={'path':str(path),'sha256':sha_file(path)}
            if name=='cuda_runtime_api.h':
                declarations={}
                for function in ('cudaSetDevice','cudaStreamGetDevice','cudaStreamWaitEvent',
                                 'cudaMemcpyAsync','cudaStreamSynchronize','cudaGetErrorString'):
                    found=re.search(r'\b'+function+r'\s*\([^;]+;',text)
                    if found:declarations[function]=' '.join(found.group(0).split())
                record['declarations']=declarations
            else:
                found=re.search(r'\bcudaMemcpyDeviceToHost\s*=\s*(\d+)',text)
                if found:
                    value=int(found.group(1))
                    if value!=2:raise RuntimeError('Installed CUDA memcpy enum ABI differs')
                    record['cudaMemcpyDeviceToHost']=value
            result['headers'][name]=record
    return result


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension,CppExtension
    from .common import atomic_json,now,sha_file
    if torch.cuda.is_initialized():raise RuntimeError('Build must remain CPU-only')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_suffix('.cpp');previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(source)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    files=list(directory.glob(NAME+'*.so'))
    if len(files)!=1:raise RuntimeError('Expected unique native D2H extension')
    receipt={'passed':True,'torch':torch.__version__,'source_sha256':sha_file(source),
        'extension':str(files[0]),'extension_sha256':sha_file(files[0]),'cuda_initialized':False,
        'abi':_abi_headers(),'at':now()}
    atomic_json(directory/'build.json',receipt);return receipt


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    receipt=read_json(Path(directory)/'build.json')
    if (not receipt.get('passed') or receipt.get('torch')!=torch.__version__
            or receipt.get('source_sha256')!=sha_file(Path(__file__).with_suffix('.cpp'))
            or receipt.get('extension_sha256')!=sha_file(receipt['extension'])):
        raise RuntimeError('Native D2H build identity differs')
    spec=importlib.util.spec_from_file_location(NAME,receipt['extension'])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def prepare(pool,packet,*,factory=None,path=None):
    if (not pool.active or packet.generation!=pool.generation or type(packet.slot_index) is not int
            or not 0<=packet.slot_index<len(pool.packets) or pool.packets[packet.slot_index] is not packet):
        raise RuntimeError('Stale input packet generation')
    if packet.kind=='begin':return
    if packet.kind not in ('predict','finish'):raise ValueError('Invalid D2H packet kind')
    target=packet.layer if packet.kind=='predict' else 27
    if type(packet.step) is not int or not 0<=packet.step<pool.max_steps or type(target) is not int or not 2<=target<=27:
        raise ValueError('Invalid decode position or target layer')
    expected=packet.step*27+(26 if packet.kind=='finish' else target-1)
    if packet.slot_index!=expected or (packet.kind=='predict' and target==27):
        raise ValueError('D2H packet does not own its physical slot')
    if packet.ready is None:raise ValueError('Missing producer event')
    names=('m','a','z') if packet.kind=='predict' else ('m','a')
    sources=tuple(getattr(packet,name) for name in names)
    copier=getattr(pool,'_native_d2h_copier',None)
    if copier is None:
        native_factory=factory or load().Copier
        copier=native_factory(pool.storage,path or loaded_cudart_path(),int(pool.stream.cuda_stream),
                              int(pool.stream.device.index))
        pool._native_d2h_copier=copier
    submit_ns,wait_ns=copier.copy(pool.generation,packet.step,target,sources,int(packet.ready.cuda_event))
    pool.copy_submit_ns+=submit_ns;pool.wait_ns+=wait_ns
    offset=75 if target==27 else 3*(target-2)
    # The native function has completed the entire copy stream. CPU views are
    # published only now; producer/arena ownership was retained throughout.
    for i,name in enumerate(names):object.__setattr__(packet,name,pool.storage[packet.step,offset+i])


@contextmanager
def installed(*,module=None):
    from .cpu_background_actor import InputSlots
    native=module or load();original=InputSlots.prepare
    def replacement(pool,packet):return prepare(pool,packet,factory=native.Copier)
    InputSlots.prepare=replacement
    try:yield
    finally:InputSlots.prepare=original


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('build','runtime'))
    parser.add_argument('--build-dir',type=Path,default=DEFAULT_BUILD);args=parser.parse_args()
    print(json.dumps(build(args.build_dir) if args.command=='build' else {'path':loaded_cudart_path()}))


if __name__=='__main__':main()
