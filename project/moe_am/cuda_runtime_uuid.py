"""Fail-closed CUDA runtime UUID ↔ NVML device binding for one visible GPU.

This module does not initialize CUDA at import.  It attaches only to a unique
libcudart already mapped into this process; it never loads a second runtime or
assumes that a host device index is a CUDA-visible device index.
"""
import ctypes
import os
from pathlib import Path
import re


class _UUID(ctypes.Structure):
    _fields_ = [('bytes', ctypes.c_ubyte * 16)]


def normalize_uuid(value):
    if isinstance(value, bytes):
        if len(value) != 16: raise ValueError('CUDA UUID must contain 16 bytes')
        value = value.hex()
    if not isinstance(value, str): raise ValueError('Physical GPU UUID is unavailable')
    value = value.strip().lower()
    if value.startswith('gpu-'): value = value[4:]
    value = value.replace('-', '')
    if re.fullmatch('[0-9a-f]{32}', value) is None:
        raise ValueError('A complete physical GPU UUID is required')
    return value


def loaded_cudart_path(maps_text=None):
    if maps_text is None:
        maps_text = Path('/proc/self/maps').read_text()
    paths=set()
    for line in maps_text.splitlines():
        parts=line.split(maxsplit=5)
        if len(parts)!=6: continue
        value=parts[5]
        if 'libcudart.so' not in value: continue
        if value.endswith(' (deleted)') or not value.startswith('/'):
            raise RuntimeError('Loaded CUDA runtime path is unsafe')
        path=Path(value)
        if not path.name.startswith('libcudart.so'):
            continue
        paths.add(str(path.resolve(strict=True)))
    if len(paths)!=1:
        raise RuntimeError('Cannot uniquely identify the already-loaded CUDA runtime')
    return paths.pop()


def attach_loaded_cudart():
    path=loaded_cudart_path()
    if not hasattr(os,'RTLD_NOLOAD'):
        raise RuntimeError('Cannot require attachment to an already-loaded runtime')
    library=ctypes.CDLL(path,mode=os.RTLD_NOLOAD|os.RTLD_LOCAL)
    for name, args in (('cudaRuntimeGetVersion',[ctypes.POINTER(ctypes.c_int)]),
                       ('cudaGetDeviceCount',[ctypes.POINTER(ctypes.c_int)]),
                       ('cudaGetDevice',[ctypes.POINTER(ctypes.c_int)]),
                       ('cudaDeviceGetUuid',[ctypes.POINTER(_UUID),ctypes.c_int])):
        function=getattr(library,name)
        function.argtypes=args;function.restype=ctypes.c_int
    return library,path


def verify_current_cuda_uuid(torch_module,nvml_uuid,*,runtime=None,runtime_path=None):
    """Read actual runtime ordinal/UUID and strictly match observed NVML UUID."""
    if runtime is None:
        runtime,runtime_path=attach_loaded_cudart()
    if not isinstance(runtime_path,str) or not runtime_path.startswith('/'):
        raise ValueError('An identified loaded runtime path is mandatory')
    expected=normalize_uuid(nvml_uuid)
    version=ctypes.c_int(-1);count=ctypes.c_int(-1);current=ctypes.c_int(-1);result=_UUID()
    for label,function,args in (
            ('cudaRuntimeGetVersion',runtime.cudaRuntimeGetVersion,(ctypes.byref(version),)),
            ('cudaGetDeviceCount',runtime.cudaGetDeviceCount,(ctypes.byref(count),)),
            ('cudaGetDevice',runtime.cudaGetDevice,(ctypes.byref(current),))):
        code=int(function(*args))
        if code!=0:raise RuntimeError(f'{label} failed with CUDA status {code}')
    if (version.value!=13000 or count.value!=1 or current.value!=0
            or torch_module.cuda.device_count()!=1 or torch_module.cuda.current_device()!=0):
        raise RuntimeError('CUDA runtime version, visible count or current ordinal differs')
    code=int(runtime.cudaDeviceGetUuid(ctypes.byref(result),current.value))
    if code!=0:raise RuntimeError(f'cudaDeviceGetUuid failed with CUDA status {code}')
    actual=normalize_uuid(bytes(result.bytes))
    if actual!=expected:raise RuntimeError('CUDA runtime UUID and monitored NVML UUID differ')
    return {'cuda_uuid':actual,'nvml_uuid':expected,'matched':True,
            'cuda_runtime_version':version.value,'runtime_path':runtime_path,
            'cuda_visible_device_count':count.value,'cuda_current_ordinal':current.value}
