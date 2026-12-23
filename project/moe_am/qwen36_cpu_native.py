"""Build/load the isolated CPU-only Qwen3.6 predictor extension."""
from pathlib import Path
import importlib.util
import os
import sys

NAME='moe_qwen36_cpu_v1'
DEFAULT_BUILD=Path('/opt/moe/data/execution/qwen36_local_prediction_v1/native_build')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,now,sha_file
    if torch.cuda.is_initialized():raise ValueError('CPU-only Qwen predictor build required')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_name('qwen36_cpu_kernel.cpp');old=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(source)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(old)
    files=list(directory.glob(NAME+'*.so'))
    if len(files)!=1:raise ValueError('Expected one CPU Qwen extension')
    result={'passed':True,'torch':torch.__version__,'cuda_initialized':False,
        'source_sha256':sha_file(source),'extension':str(files[0]),'extension_sha256':sha_file(files[0]),
        'compiler_flags':['-O2','-g0','-ffp-contract=off'],'at':now()}
    atomic_json(directory/'build.json',result);return result


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    directory=Path(directory).resolve();proof=read_json(directory/'build.json');path=Path(proof['extension'])
    if (not proof.get('passed') or proof.get('torch')!=torch.__version__ or proof.get('cuda_initialized') is not False
            or path.parent!=directory or sha_file(path)!=proof['extension_sha256']
            or sha_file(Path(__file__).with_name('qwen36_cpu_kernel.cpp'))!=proof['source_sha256']):
        raise ValueError('Qwen CPU extension identity differs')
    if torch.cuda.is_initialized():raise ValueError('CPU predictor must not initialize CUDA')
    if NAME in sys.modules:
        current=sys.modules[NAME]
        if Path(current.__file__).resolve()!=path.resolve():raise ValueError('Different Qwen extension already loaded')
        return current
    spec=importlib.util.spec_from_file_location(NAME,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);sys.modules[NAME]=module;return module
