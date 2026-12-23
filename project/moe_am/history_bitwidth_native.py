"""Fixed-image CPU extension for truly packed history lookup."""
from pathlib import Path
import importlib.util
import os

NAME='moe_history_bitwidth_v1'
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_history_bitwidth_v1/native_build')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,now,sha_file
    if torch.cuda.is_initialized(): raise ValueError('CPU-only build required')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_name('history_bitwidth_kernel.cpp');old=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(source)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally: os.chdir(old)
    artifacts=list(directory.glob(NAME+'*.so'))
    if len(artifacts)!=1: raise ValueError('Expected one packed CPU extension')
    receipt={'passed':True,'torch':torch.__version__,'cuda_initialized':False,
        'source_sha256':sha_file(source),'extension':str(artifacts[0]),'extension_sha256':sha_file(artifacts[0]),'at':now()}
    atomic_json(directory/'build.json',receipt);return receipt


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    directory=Path(directory).resolve();receipt=read_json(directory/'build.json');artifact=Path(receipt['extension'])
    if (not receipt.get('passed') or receipt.get('torch')!=torch.__version__
            or receipt.get('cuda_initialized') is not False or artifact.parent!=directory
            or sha_file(Path(__file__).with_name('history_bitwidth_kernel.cpp'))!=receipt['source_sha256']
            or sha_file(artifact)!=receipt['extension_sha256']):raise ValueError('Packed CPU extension identity differs')
    spec=importlib.util.spec_from_file_location(NAME,artifact)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
