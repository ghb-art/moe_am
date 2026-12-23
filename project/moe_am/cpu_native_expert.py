"""Opt-in single-expert GIL-free ATen submission, without fused GPU kernels.

The decode function below is copied from cpu_pooled_runner with only the
supported expert-math body replaced. Prefill and unsupported activations/shapes
use that original function. This module is a future candidate, not an enabled
campaign. Build is explicit and CPU-only; import/installation do not load Torch
or an extension and do not initialize CUDA.
"""
from contextlib import contextmanager
import ast
from functools import lru_cache
import importlib.util
import inspect
import os
from pathlib import Path
import textwrap

from .cpu_pooled_runner import (decode_experts_forward as _REFERENCE_DECODE,
                                cached_experts_forward,completion,record_compute_completion)

NAME='moe_cpu_native_expert_v5'
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_cpu_executor_v5/native_build')
REFERENCE_SHA256='45a729cd00e911c9e151e375a2825ecbef386cee0c5e0892661389b2f2bb19bc'


def verify_sources():
    from .common import sha_file
    if sha_file(Path(__file__).with_name('cpu_pooled_runner.py'))!=REFERENCE_SHA256:
        raise RuntimeError('Native expert reference runner changed')


def build(directory=DEFAULT_BUILD):
    """Explicit fixed-image CPU build; never called by load or installation."""
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension,CppExtension
    from .common import atomic_json,now,sha_file
    if torch.cuda.is_initialized():raise RuntimeError('Native expert build must remain CPU-only')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_suffix('.cpp');previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(source)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    files=list(directory.glob(NAME+'*.so'))
    if len(files)!=1 or torch.cuda.is_initialized():raise RuntimeError('Unique CPU-built native expert artifact required')
    receipt={'passed':True,'torch':torch.__version__,'source_sha256':sha_file(source),
        'extension':str(files[0]),'extension_sha256':sha_file(files[0]),'cuda_initialized':False,
        'compiler':'CppExtension; no nvcc or CUDA source','at':now()}
    atomic_json(directory/'build.json',receipt);return receipt


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    directory=Path(directory).resolve();receipt=read_json(directory/'build.json')
    artifact=Path(receipt['extension']).resolve()
    if (not receipt.get('passed') or receipt.get('torch')!=torch.__version__
            or receipt.get('source_sha256')!=sha_file(Path(__file__).with_suffix('.cpp'))
            or artifact.parent!=directory or sha_file(artifact)!=receipt.get('extension_sha256')):
        raise RuntimeError('Native expert extension identity differs')
    spec=importlib.util.spec_from_file_location(NAME,artifact)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=4)
def _direct_silu_forward(function):
    """Accept only a literal call to the already-loaded original F.silu.

    The fixed Transformers SiLUActivation can be hub-kernel decorated, so its
    class name alone is not enough. An injected/custom/wrapped implementation
    must fall back instead of silently bypassing it.
    """
    try:
        # inspect.getsource follows __wrapped__. Inspecting a hub wrapper's
        # underlying source must not qualify the wrapper itself as native.
        if function is None or hasattr(function,'__wrapped__'):return False
        node=ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        body=[value for value in node.body if not (isinstance(value,ast.Expr)
              and isinstance(value.value,ast.Constant) and isinstance(value.value.value,str))]
        if len(body)!=1 or not isinstance(body[0],ast.Return):return False
        call=body[0].value
        if not isinstance(call,ast.Call) or len(call.args)!=1 or not isinstance(call.args[0],ast.Name):return False
        import torch.nn.functional as functional
        if ast.dump(call.func)==ast.dump(ast.parse('nn.functional.silu',mode='eval').body):
            return not call.keywords and function.__globals__.get('nn').functional is functional
        if ast.dump(call.func)==ast.dump(ast.parse('F.silu',mode='eval').body):
            keywords=call.keywords
            return (function.__globals__.get('F') is functional and len(keywords)==1
                and keywords[0].arg=='inplace' and ast.dump(keywords[0].value)==ast.dump(ast.parse('self.inplace',mode='eval').body))
    except (AttributeError,OSError,TypeError,ValueError,SyntaxError):pass
    return False


def native_silu(activation,torch):
    if ('forward' in getattr(activation,'__dict__',{}) or getattr(activation,'_compiled_call_impl',None) is not None
            or any(getattr(activation,name,None) for name in (
                '_forward_hooks','_forward_pre_hooks','_backward_hooks','_backward_pre_hooks'))):
        return False
    global_hooks=torch.nn.modules.module
    if any(getattr(global_hooks,name,None) for name in (
            '_global_forward_hooks','_global_forward_pre_hooks','_global_backward_hooks','_global_backward_pre_hooks')):
        return False
    cls=type(activation)
    known=(cls is torch.nn.SiLU and not activation.inplace)
    if not known and cls.__module__=='transformers.activations' and cls.__name__=='SiLUActivation':
        from transformers.activations import SiLUActivation
        known=cls is SiLUActivation
    return known and _direct_silu_forward(getattr(activation.forward,'__func__',None))


def supported(experts,hidden,weights):
    import torch
    return (type(hidden) is torch.Tensor and type(weights) is torch.Tensor
        and hidden.ndim==2 and hidden.shape[0]==1 and hidden.shape[1]>0 and hidden.dtype==torch.bfloat16
        and weights.dtype in (torch.bfloat16,torch.float32) and native_silu(experts.act_fn,torch))


def decode_experts_forward(experts, layer, hidden, ids, weights, cache, cpu_ids,
                           *, completion_factory=record_compute_completion,native_module):
    import torch
    import torch.nn.functional as F
    if not supported(experts,hidden,weights):
        return _REFERENCE_DECODE(experts,layer,hidden,ids,weights,cache,cpu_ids,
                                 completion_factory=completion_factory)
    if hidden.ndim != 2 or hidden.shape[0] != 1:
        return cached_experts_forward(experts, layer, hidden, ids, weights, cache,
                                      completion_factory=completion_factory)
    if (ids.ndim != 2 or ids.shape[0] != 1 or weights.shape != ids.shape
            or ids.dtype != torch.int64 or hidden.device != ids.device or weights.device != ids.device
            or len(cpu_ids) != ids.numel() or len(set(cpu_ids)) != len(cpu_ids)
            or any(type(i) is not int or not 0 <= i < experts.num_experts for i in cpu_ids)):
        raise ValueError('Expected unique, actual single-token native Gate IDs')
    # A single index is smaller than the original expert-mask workspace. Keep
    # the same index_add_ and ascending expert accumulation order as native.
    token_index = ids.new_zeros(1)
    output = torch.zeros_like(hidden)
    for position in sorted(range(len(cpu_ids)), key=cpu_ids.__getitem__):
        lease = cache.acquire((layer, cpu_ids[position]))
        computed = False
        try:
            gate_up, down = lease.slot
            if (gate_up.device != hidden.device or down.device != hidden.device
                    or gate_up.dtype != hidden.dtype or down.dtype != hidden.dtype):
                raise ValueError('Expert slot device/dtype differs from native input')
            native_module.expert(hidden,gate_up,down,weights[:,position:position+1],output,token_index)
            computed = True
        finally:
            try:
                cache.release(lease, completion(completion_factory, hidden.device, lease))
            except BaseException:
                cache.poisoned = True
                raise
            if not computed:
                cache.poisoned = True
    return output


@contextmanager
def installed(*,module=None,directory=DEFAULT_BUILD):
    """Enter inside pooled.installed(), outside fast.installed().

    pooled.grouped_forward resolves its global decode function at call time.
    Prefill/unsupported paths never load the extension. First eligible decode
    loads one verified module, normally in the separate warmup/setup phase.
    Existing lease/fence/pooled Event lifetime is unchanged.

    Yields only small Python counters, cumulative over this execution scope.
    Workers snapshot/difference them per request and separately identify
    prefill/decode. For this batch-1 workload one true decode should contribute
    26 successful native calls / 156 experts. Unsupported single-token calls
    are explicit, so an all-fallback candidate cannot masquerade as native.
    """
    from . import cpu_pooled_runner as runner
    verify_sources();previous=runner.decode_experts_forward
    native=module
    stats={'native_decode_calls':0,'native_expert_calls':0,
           'unsupported_decode_calls':0,'prefill_fallback_calls':0,'other_fallback_calls':0}
    def replacement(experts,layer,hidden,ids,weights,cache,cpu_ids,*,completion_factory=record_compute_completion):
        nonlocal native
        if not supported(experts,hidden,weights):
            rows=getattr(hidden,'shape',())
            if getattr(hidden,'ndim',None)==2 and rows and rows[0]==1:stats['unsupported_decode_calls']+=1
            elif getattr(hidden,'ndim',None)==2 and rows and rows[0]>1:stats['prefill_fallback_calls']+=1
            else:stats['other_fallback_calls']+=1
            return _REFERENCE_DECODE(experts,layer,hidden,ids,weights,cache,cpu_ids,
                                     completion_factory=completion_factory)
        if native is None:native=load(directory)
        result=decode_experts_forward(experts,layer,hidden,ids,weights,cache,cpu_ids,
            completion_factory=completion_factory,native_module=native)
        stats['native_decode_calls']+=1;stats['native_expert_calls']+=len(cpu_ids)
        return result
    runner.decode_experts_forward=replacement
    try:yield stats
    finally:runner.decode_experts_forward=previous
