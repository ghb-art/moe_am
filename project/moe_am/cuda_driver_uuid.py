"""Bind the current CUDA driver context to NVML by an actual 16-byte UUID.

Import is CPU-only.  Attach solely to the unique libcuda already mapped in
this process; do not initialize a new context or guess device index mapping.
"""
import ctypes
import os
from pathlib import Path
import re


class _UUID(ctypes.Structure):
    _fields_ = [('bytes', ctypes.c_ubyte * 16)]


def normalize_uuid(value):
    if isinstance(value,bytes):
        if len(value)!=16 or not any(value):raise ValueError('CUDA UUID must be 16 nonzero bytes')
        value=value.hex()
    if not isinstance(value,str):raise ValueError('GPU UUID unavailable')
    value=value.strip().lower()
    if value.startswith('gpu-'):value=value[4:]
    value=value.replace('-','')
    if re.fullmatch('[0-9a-f]{32}',value) is None or value=='0'*32:
        raise ValueError('Full nonzero physical GPU UUID is required')
    return value


def loaded_cuda_driver_path(maps_text=None):
    if maps_text is None: maps_text=Path('/proc/self/maps').read_text()
    paths=set()
    for line in maps_text.splitlines():
        parts=line.split(maxsplit=5)
        if len(parts)!=6:continue
        value=parts[5]
        if 'libcuda.so' not in value:continue
        if value.endswith(' (deleted)') or not value.startswith('/'):
            raise RuntimeError('Mapped CUDA driver path is unsafe')
        path=Path(value)
        if not path.name.startswith('libcuda.so'):continue
        paths.add(str(path.resolve(strict=True)))
    if len(paths)!=1:raise RuntimeError('Cannot uniquely identify the already-loaded CUDA driver')
    return paths.pop()


def attach_loaded_cuda_driver():
    path=loaded_cuda_driver_path()
    if not hasattr(os,'RTLD_NOLOAD'):raise RuntimeError('Cannot require an already-loaded driver')
    driver=ctypes.CDLL(path,mode=os.RTLD_NOLOAD|os.RTLD_LOCAL)
    for name,args in (('cuCtxGetCurrent',[ctypes.POINTER(ctypes.c_void_p)]),
                      ('cuCtxGetDevice',[ctypes.POINTER(ctypes.c_int)]),
                      ('cuDeviceGetUuid_v2',[ctypes.POINTER(_UUID),ctypes.c_int]),
                      ('cuDriverGetVersion',[ctypes.POINTER(ctypes.c_int)])):
        fn=getattr(driver,name);fn.argtypes=args;fn.restype=ctypes.c_int
    return driver,path


def verify_current_cuda_uuid(torch_module,nvml_uuid,*,driver=None,driver_path=None):
    """Match current context's real CUDA driver UUID to full NVML UUID."""
    if driver is None:driver,driver_path=attach_loaded_cuda_driver()
    if not isinstance(driver_path,str) or not driver_path.startswith('/'):
        raise ValueError('The mapped CUDA driver path is required')
    expected=normalize_uuid(nvml_uuid)
    if torch_module.cuda.device_count()!=1 or torch_module.cuda.current_device()!=0:
        raise RuntimeError('Expected one CUDA-visible device and current visible ordinal 0')
    context=ctypes.c_void_p();device=ctypes.c_int(-1);version=ctypes.c_int(-1);uuid=_UUID()
    for name,func,arg in (('cuCtxGetCurrent',driver.cuCtxGetCurrent,context),
                          ('cuCtxGetDevice',driver.cuCtxGetDevice,device),
                          ('cuDriverGetVersion',driver.cuDriverGetVersion,version)):
        code=int(func(ctypes.byref(arg)))
        if code!=0:raise RuntimeError(f'{name} failed with CUDA driver status {code}')
        if name=='cuCtxGetCurrent' and not context.value:
            raise RuntimeError('Current CUDA context is absent')
    if device.value<0 or version.value<=0:raise RuntimeError('Invalid current CUDA device or driver version')
    code=int(driver.cuDeviceGetUuid_v2(ctypes.byref(uuid),device.value))
    if code!=0:raise RuntimeError(f'cuDeviceGetUuid_v2 failed with CUDA driver status {code}')
    actual=normalize_uuid(bytes(uuid.bytes))
    if actual!=expected:raise RuntimeError('Current CUDA context UUID differs from monitored NVML UUID')
    return {'cuda_uuid':actual,'nvml_uuid':expected,'matched':True,'driver_path':driver_path,
            'driver_version':version.value,'driver_context_device':device.value,
            'torch_visible_device_count':1,'torch_current_ordinal':0}
