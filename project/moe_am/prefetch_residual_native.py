"""Opt-in one-call CPU reconstruction of the existing real residual.

Only RealResidual.accept is temporarily replaced. The actor still supplies its
existing dedicated output row and owns all token/layer ordering. No predictor,
model, history, tensor capacity or collection policy is changed on import.
"""
from contextlib import contextmanager
from pathlib import Path
import importlib.util
import os

NAME = 'moe_prefetch_residual_native_v1'
DEFAULT_BUILD = Path('/opt/moe/data/execution/deepseek_prefetch_residual_fused_v1/native')
REFERENCE_SHA256 = 'a9321afb0bfedf1d0edd71c76c00ca662042641d83d0aa80ccfffbb95fb9ac0a'
VECTOR_ERROR = 'Expected one contiguous real CPU BF16[2048] vector'


def verify_source():
    from .common import sha_file
    if sha_file(Path(__file__).with_name('cpu_incremental_actor.py')) != REFERENCE_SHA256:
        raise RuntimeError('Frozen real-residual reference changed')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CppExtension
    from .common import atomic_json, now, sha_file
    verify_source()
    if torch.cuda.is_initialized():
        raise RuntimeError('Residual extension build must be CPU-only')
    directory = Path(directory).resolve()
    directory.mkdir(parents=True,exist_ok=True)
    source,previous = Path(__file__).with_suffix('.cpp'),Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(
            NAME,[str(source)],extra_compile_args=['-O2','-g0','-ffp-contract=off'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),
                         '--build-temp',str(directory/'objects')])
    finally:
        os.chdir(previous)
    artifacts = list(directory.glob(NAME+'*.so'))
    if len(artifacts) != 1 or torch.cuda.is_initialized():
        raise RuntimeError('Invalid CPU-only residual extension build')
    result = dict(passed=True,torch=torch.__version__,source_sha256=sha_file(source),
                  reference_sha256=REFERENCE_SHA256,extension=str(artifacts[0]),
                  extension_sha256=sha_file(artifacts[0]),cuda_initialized=False,at=now())
    atomic_json(directory/'build.json',result)
    return result


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json, sha_file
    verify_source()
    directory = Path(directory).resolve()
    receipt = read_json(directory/'build.json')
    artifact = Path(receipt['extension']).resolve()
    if (not receipt.get('passed') or receipt.get('torch') != torch.__version__
            or receipt.get('cuda_initialized') is not False
            or receipt.get('reference_sha256') != REFERENCE_SHA256
            or receipt.get('source_sha256') != sha_file(Path(__file__).with_suffix('.cpp'))
            or artifact.parent != directory or receipt.get('extension_sha256') != sha_file(artifact)):
        raise RuntimeError('Native residual build identity differs')
    spec = importlib.util.spec_from_file_location(NAME,artifact)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


@contextmanager
def installed(enabled=True, *, module=None, directory=DEFAULT_BUILD):
    """Install before requests; finish the actor before leaving this scope."""
    if type(enabled) is not bool:
        raise ValueError('Expected an explicit native residual flag')
    if not enabled:
        yield None
        return
    from .cpu_incremental_actor import RealResidual
    verify_source()
    native = module if module is not None else load(directory)
    previous = RealResidual.accept
    def accept(self,target,m,a,seed=None,*,out=None):
        if (self.step is None or type(target) is not int
                or target != self.next_target or not 2 <= target <= 26):
            raise ValueError('Incremental residual target is missing, duplicated, or out of order')
        try:
            # Preserve target2's ignored-out/current rule even for objects
            # which the typed native argument converter would otherwise reject.
            value = native.accept(target,m,a,None if target == 2 else self.current,
                                  seed,None if target == 2 else out)
        except TypeError as error:
            # Pybind's non-Tensor conversion error has the same public category
            # as the frozen _vector validation, without Python metadata loops.
            raise ValueError(VECTOR_ERROR) from error
        self.current = value
        self.next_target += 1
        return value
    RealResidual.accept = accept
    try:
        yield native
    finally:
        RealResidual.accept = previous
