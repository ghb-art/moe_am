"""Isolated CPU extension: only FP16 history decoding uses AVX/F16C.

No global architecture switch, CUDA work, FP32 history cache, or changes to
the frozen bitwidth extension are introduced.
"""
from pathlib import Path
import importlib.util
import os
import re
import subprocess
import sys

NAME='moe_history_fp16_hardware_v1'
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_history_fp16_hardware_v1/native_build')
PARENT_CONFIG=Path('/opt/moe/data/results/deepseek_history_bitwidth_v1/run_config.json')
FLAGS=['-O2','-g0','-ffp-contract=off']


def parent_evidence():
    from .common import read_json,sha_file
    original=Path(__file__).with_name('history_bitwidth_kernel.cpp')
    config=read_json(PARENT_CONFIG)
    expected=config['sources']['history_bitwidth_kernel.cpp']
    if sha_file(original)!=expected:
        raise ValueError('The frozen parent FP16 software source changed')
    return {'parent_source_sha256':expected,'parent_config_sha256':sha_file(PARENT_CONFIG)}


def instruction_evidence(artifact):
    """Require the instruction in the actual targeted function, not a string."""
    output=subprocess.run(['objdump','-d','-C',str(artifact)],capture_output=True,
                          text=True,check=True,timeout=30).stdout
    function=None;instructions=[]
    for line in output.splitlines():
        header=re.match(r'^\s*[0-9a-f]+ <(.+)>:$',line)
        if header:function=header.group(1)
        if function and 'decode_half_rows_hardware' in function and re.search(r'\bvcvtph2ps\b',line):
            instructions.append({'function':function,'instruction':line.strip()})
    if not instructions:raise ValueError('The FP16 hardware function lacks vcvtph2ps')
    return {'vcvtph2ps':True,'conversion_sites':len(instructions),'instructions':instructions}


def _module(artifact):
    artifact=Path(artifact)
    if NAME in sys.modules:
        current=sys.modules[NAME]
        if Path(current.__file__).resolve()!=artifact.resolve():
            raise ValueError('Another hardware FP16 extension is already loaded')
        return current
    spec=importlib.util.spec_from_file_location(NAME,artifact)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sys.modules[NAME]=module
    return module


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,now,sha_file
    if torch.cuda.is_initialized():raise ValueError('CPU-only hardware decoder build required')
    parent=parent_evidence();directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_name('history_fp16_kernel.cpp');old=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(source)],
            extra_compile_args=FLAGS,extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(old)
    artifacts=list(directory.glob(NAME+'*.so'))
    if len(artifacts)!=1:raise ValueError('Expected one isolated hardware FP16 extension')
    artifact=artifacts[0];instructions=instruction_evidence(artifact)
    info=dict(_module(artifact).hardware_info())
    if not info.get('available') or not info.get('hardware_only'):
        raise ValueError('AVX/F16C is required; software fallback is forbidden')
    if torch.cuda.is_initialized() or parent_evidence()!=parent:
        raise ValueError('Build changed parent evidence or initialized CUDA')
    receipt={'passed':True,'torch':torch.__version__,'cuda_initialized':False,
        'source_sha256':sha_file(source),'extension':str(artifact),'extension_sha256':sha_file(artifact),
        'compiler_flags':FLAGS,'global_architecture_flags':False,'instruction_evidence':instructions,
        'hardware_info':info,**parent,'at':now()}
    atomic_json(directory/'build.json',receipt);return receipt


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    directory=Path(directory).resolve();receipt=read_json(directory/'build.json');artifact=Path(receipt['extension'])
    parent=parent_evidence()
    if (not receipt.get('passed') or receipt.get('torch')!=torch.__version__
            or receipt.get('cuda_initialized') is not False or artifact.parent!=directory
            or receipt.get('compiler_flags')!=FLAGS or receipt.get('global_architecture_flags') is not False
            or any(receipt.get(k)!=v for k,v in parent.items())
            or sha_file(Path(__file__).with_name('history_fp16_kernel.cpp'))!=receipt['source_sha256']
            or sha_file(artifact)!=receipt['extension_sha256']):
        raise ValueError('Hardware FP16 extension or frozen parent identity differs')
    evidence=instruction_evidence(artifact)
    if evidence!=receipt.get('instruction_evidence'):
        raise ValueError('Hardware FP16 instruction audit differs')
    module=_module(artifact);info=dict(module.hardware_info())
    if not info.get('available') or not info.get('hardware_only'):
        raise ValueError('AVX/F16C is required; no software fallback is permitted')
    if torch.cuda.is_initialized():raise ValueError('CPU decoder initialized CUDA')
    return module
