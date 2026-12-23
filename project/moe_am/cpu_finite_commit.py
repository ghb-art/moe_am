"""Optional finite-mask batching for a future, separately measured campaign.

The current grid never imports or installs this module. Its contiguous CPU
BF16 fast path reads exponent bits; logical/strided views use the original
ATen finite reduction. No input, history, mask capacity or GPU data is copied.
Only complete, true-token publication uses these booleans.
"""
from contextlib import contextmanager
from pathlib import Path
import importlib.util
import os

NAME='moe_cpu_finite_commit_v1'
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_cpu_finite_commit_v1/native')
SOURCE=Path(__file__).with_suffix('.cpp')
UNSUPPORTED='finite_batch_requires_cpu_bf16_2048'
REFERENCE_SHA256={
    'cpu_prefetch_core.py':'ad0d6455c8e1993c353708daff7a600ed35cfabeaf52b7e094c2b4d1c0099abd',
    'first_layer_prefetch_core.py':'4896253c954767b99a1ad3ec8c72b03c45410655e9f433193296fa88e2bf2669',
}


def verify_sources():
    from .common import sha_file
    for name,expected in REFERENCE_SHA256.items():
        if sha_file(Path(__file__).with_name(name))!=expected:
            raise ValueError('Finite-commit reference changed: '+name)


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,now,sha_file
    verify_sources()
    if torch.cuda.is_initialized():raise RuntimeError('Finite helper build must be CPU-only')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(SOURCE)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    artifacts=list(directory.glob(NAME+'*.so'))
    if len(artifacts)!=1 or torch.cuda.is_initialized():raise RuntimeError('Finite helper build output differs')
    value=dict(passed=True,torch=torch.__version__,source_sha256=sha_file(SOURCE),
        reference_sources=REFERENCE_SHA256,extension=str(artifacts[0]),extension_sha256=sha_file(artifacts[0]),
        cuda_initialized=False,cflags=['-O2','-g0','-ffp-contract=off'],at=now())
    atomic_json(directory/'build.json',value);return value


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    verify_sources();directory=Path(directory).resolve();receipt=read_json(directory/'build.json')
    artifact=Path(receipt['extension']).resolve()
    if (not receipt.get('passed') or receipt['torch']!=torch.__version__
            or receipt['source_sha256']!=sha_file(SOURCE) or receipt['reference_sources']!=REFERENCE_SHA256
            or receipt['cuda_initialized'] is not False or artifact.parent!=directory
            or receipt['extension_sha256']!=sha_file(artifact)):
        raise ValueError('Finite helper compiled identity differs')
    spec=importlib.util.spec_from_file_location(NAME,artifact)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def _batch(module,values):
    """None means unsupported metadata: execute the original method exactly.

    The old method can partially write masks before a malformed later value
    raises. Falling back before any mask write preserves that error behavior.
    A native bug or inconsistent output is never treated as a normal fallback.
    """
    try:
        result=module.finite_batch(values)
    except TypeError:
        return None  # Pybind could not convert a non-Tensor list element.
    except ValueError as error:
        if str(error)==UNSUPPORTED:return None
        raise
    if len(result)!=len(values) or any(type(value) is not bool for value in result):
        raise RuntimeError('Finite helper returned invalid mask cardinality or type')
    return result


@contextmanager
def installed(enabled=True,*,module=None,directory=DEFAULT_BUILD,first_layer=True):
    """Install between requests and restore all three aliases on exit.

    Current requests must drain before this scope ends. The existing token,
    ordering, complete-query and lease checks are retained. The source0 table
    has its own two masks; it is not inferred from a normal target-layer name.
    """
    if type(enabled) is not bool or type(first_layer) is not bool:
        raise ValueError('Finite installation flags must be explicit booleans')
    if not enabled:
        yield None;return
    from . import cpu_prefetch_core as core
    from .first_layer_prefetch_core import FirstLayerRequest
    verify_sources();native=module if module is not None else load(directory)
    original_commit,original_finish=core.CpuRequest.commit_token,core.CpuRequest.finish_token
    original_first=FirstLayerRequest.finish_token

    def commit(request):
        core.check_lease(request.bank.lease_path)
        last=max(request.bank.layers)
        required={('a',i) for i in range(1,last+1)}|{('ffn',i) for i in range(last)}
        if (request.step is None or not required.issubset(request.current)
                or request.predicted!=set(request.bank.layers)):
            raise ValueError('Cannot commit an incomplete true token')
        step,completed=request.step,request.current
        if step>=1:
            layers=tuple(request.bank.layers)
            values=[completed[key] for layer in layers
                    for key in (('a',layer),('ffn',layer-1))]
            flags=_batch(native,values)
            if flags is None:return original_commit(request)
            for i,layer in enumerate(layers):
                request.online[layer]['value_a'][step]=flags[2*i]
                request.online[layer]['value_m'][step]=flags[2*i+1]
        request.completed.append(completed)
        request.version+=1
        request.step,request.current=None,{}

    def finish_first(request):
        if not request.predicted or set(request.current)!={'e','a0','m0','a1'}:
            raise ValueError('Incomplete first-layer true token')
        if request.step>=1:
            flags=_batch(native,[request.current['m0'],request.current['a1']])
            if flags is None:return original_first(request)
            request.online['value_m'][request.step]=flags[0]
            request.online['value_a'][request.step]=flags[1]
        request.completed.append(request.current);request.step,request.current=None,{}

    core.CpuRequest.commit_token=commit;core.CpuRequest.finish_token=commit
    if first_layer:FirstLayerRequest.finish_token=finish_first
    try:yield dict(enabled=True,first_layer=first_layer,full_tensor_copies=0,
                   persistent_tensor_bytes_added=0,GPU_tensor_bytes_added=0)
    finally:
        core.CpuRequest.commit_token,core.CpuRequest.finish_token=original_commit,original_finish
        FirstLayerRequest.finish_token=original_first


if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('build','verify'))
    parser.add_argument('--build-dir',type=Path,default=DEFAULT_BUILD);args=parser.parse_args()
    value=build(args.build_dir) if args.command=='build' else verify_sources()
    print(json.dumps(value))
