"""Opt-in native submission of the existing two expert H2D copies.

Only Python/Torch wrapping changes. The original transport and token classes,
two timing Events, pinned masters, arena views and source ownership are kept.
No GPU work, compilation or experimental run occurs on import.
"""
from contextlib import contextmanager
from pathlib import Path
import importlib.util
import os
import time

from .expert_cache_runtime import TorchTransferToken, _key
from .local_prefetch_13g_pinned import DirectPinnedTransfer, TimedTransferToken

NAME = 'moe_prefetch_native_h2d_v1'
DEFAULT_BUILD = Path('/opt/moe/data/execution/deepseek_prefetch_native_h2d_v1/native_h2d')
PAYLOAD_BYTES = 17_301_504
REFERENCE_SHA256 = {
    'cpu_shared_completion.py': '98cd6500f11866743f5d3a6f53fefdb57af8cd4483136ca9dad8aa72effb3afe',
    'local_prefetch_13g_pinned.py': '5c0c53e83b73901ff687945a626ba25bccbfe0e7ba0785d24ef5ffa9f71ddeb3',
    'expert_cache_runtime.py': '9e19174a32442561cadbbe1033c573477e298ed296f6a05984e1ff8370f955dc',
}


def verify_sources():
    from .common import sha_file
    for name, expected in REFERENCE_SHA256.items():
        if sha_file(Path(__file__).with_name(name)) != expected:
            raise RuntimeError('Native H2D reference source changed: '+name)


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CppExtension
    from .common import atomic_json, now, sha_file
    from .cpu_native_d2h import _abi_headers
    verify_sources()
    if torch.cuda.is_initialized():
        raise RuntimeError('Native H2D build must be CPU-only')
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source, previous = Path(__file__).with_suffix('.cpp'), Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME, packages=[], py_modules=[], ext_modules=[CppExtension(
            NAME, [str(source)], extra_compile_args=['-O2', '-g0', '-ffp-contract=off'],
            extra_link_args=['-ldl'])],
            cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext', '--build-lib', str(directory),
                         '--build-temp', str(directory/'objects')])
    finally:
        os.chdir(previous)
    paths = list(directory.glob(NAME+'*.so'))
    if len(paths) != 1 or torch.cuda.is_initialized():
        raise RuntimeError('Invalid CPU-only native H2D build')
    abi = _abi_headers()
    abi.update(cudaMemcpyHostToDevice=1,
               note='Uses the same installed CUDA runtime pointer/size/int/stream ABI; no CUDA headers compiled')
    result = dict(passed=True, torch=torch.__version__, source_sha256=sha_file(source),
                  extension=str(paths[0]), extension_sha256=sha_file(paths[0]),
                  reference_sources=REFERENCE_SHA256, abi=abi,
                  cuda_initialized=False, at=now())
    atomic_json(directory/'build.json', result)
    return result


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json, sha_file
    verify_sources()
    receipt = read_json(Path(directory)/'build.json')
    if (not receipt.get('passed') or receipt.get('torch') != torch.__version__
            or receipt.get('reference_sources') != REFERENCE_SHA256
            or receipt.get('source_sha256') != sha_file(Path(__file__).with_suffix('.cpp'))
            or receipt.get('extension_sha256') != sha_file(receipt['extension'])):
        raise RuntimeError('Native H2D build identity differs')
    spec = importlib.util.spec_from_file_location(NAME, receipt['extension'])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _submit(self, slot, key, kind, *, factory, path, stream, metrics):
    """Submit to the exact existing C stream; successful copies remain async."""
    import torch
    if type(self) is not DirectPinnedTransfer or self.stream is not stream:
        raise RuntimeError('Unexpected native expert transport or copy stream')
    if self.closed:
        raise RuntimeError('Transfer is closed')
    key = _key(key)
    record = dict(layer=key[0], expert=key[1], kind=kind,
                  submit_ns=time.perf_counter_ns(), gpu_stream_ms=None,
                  completion_event_count=2)
    extra = self.metadata()
    if not isinstance(extra, dict) or set(extra) & set(record):
        raise ValueError('Invalid transfer metadata')
    record.update(extra)
    # Preserve the old start/lookup/copies/end ordering and exact two Events.
    start = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    sources, targets = tuple(self.lookup(key)), tuple(slot)
    if len(sources) != 2 or len(targets) != 2:
        raise ValueError('Expected exactly two original expert tensors')
    self._failed_resources = (sources, targets)
    try:
        copier = getattr(self, '_native_h2d_copier', None)
        if copier is None:
            copier = factory(path, int(stream.cuda_stream), int(stream.device.index))
            self._native_h2d_copier = copier
            metrics['copier_handles'] += 1
        if copier.copy(sources, targets) != PAYLOAD_BYTES:
            raise RuntimeError('Native expert copy payload differs')
        end = torch.cuda.Event(enable_timing=True)
        end.record(stream)
        inner = TorchTransferToken(end, (sources, targets))
        token = TimedTransferToken(inner, start, end, record)
        self.records.append((record, token))
    except BaseException as error:
        try:
            stream.synchronize()
        except BaseException as drain_error:
            error.add_note('Transfer stream failed to drain: '+repr(drain_error))
        else:
            self._failed_resources = None
        raise
    self._failed_resources = None
    metrics['submissions'] += 1
    return token


@contextmanager
def installed(ctx, enabled=True, *, module=None, directory=DEFAULT_BUILD):
    """Enter after shared-completion installation, before constructing requests.

    The caller must drain/retire requests before leaving. The native handle is
    CPU metadata only and belongs to its unchanged per-request transport.
    """
    if type(enabled) is not bool:
        raise ValueError('Expected an explicit native H2D flag')
    if not enabled:
        yield None
        return
    from . import cpu_shared_completion as shared
    from .cpu_native_d2h import loaded_cudart_path
    verify_sources()
    engine=getattr(ctx,'expert_slot_engine',None)
    stream=getattr(getattr(engine,'_transport_factory',None),'stream',None)
    if (ctx.active or getattr(getattr(ctx, 'background_pool', None), 'active', False)
            or getattr(getattr(stream,'device',None),'type',None) != 'cuda'
            or stream.device.index != 0):
        raise RuntimeError('Install native H2D only between CUDA0 requests')
    previous = DirectPinnedTransfer._submit
    if previous is not shared._submit:
        raise RuntimeError('Native H2D requires the exact shared-completion transport')
    native = module if module is not None else load(directory)
    # The persistent engine owns its expert-copy stream. ctx.copy_stream is
    # the original input-copy stream and may be a different CUDA stream.
    path = loaded_cudart_path()
    metrics = dict(enabled=True, submissions=0, copier_handles=0,
                   new_GPU_or_pinned_storage_bytes=0, completion_event_count=2)
    def submit(value, slot, key, kind):
        return _submit(value, slot, key, kind, factory=native.Copier,
                       path=path, stream=stream, metrics=metrics)
    DirectPinnedTransfer._submit = submit
    try:
        yield metrics
    finally:
        DirectPinnedTransfer._submit = previous
