"""Borrow immutable native outputs, avoiding model-stream snapshot copies.

The old GPU arena can remain allocated as a common resource in a paired test.
This variant allocates no tensor storage: packets own native GPU references
until the native D2H call drains, then hold the existing pinned CPU row views.
Source ownership follows the fixed DeepSeek no-clone contract. Import is lazy.
"""
from contextlib import contextmanager
from pathlib import Path
import importlib.util,os,threading,time

NAME='moe_prefetch_direct_inputs_v1'
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_prefetch_lean_v1/native_inputs')
HIDDEN=2048
VECTOR_BYTES=4096
VECTORS_PER_STEP=53


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,sha_file,now
    from .cpu_native_d2h import _abi_headers
    if torch.cuda.is_initialized():raise RuntimeError('CPU-only input build required')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_suffix('.cpp');previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(source)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    paths=list(directory.glob(NAME+'*.so'))
    if len(paths)!=1 or torch.cuda.is_initialized():raise RuntimeError('Invalid CPU build')
    result=dict(passed=True,torch=torch.__version__,source_sha256=sha_file(source),
        extension=str(paths[0]),extension_sha256=sha_file(paths[0]),abi=_abi_headers(),
        cuda_initialized=False,at=now())
    atomic_json(directory/'build.json',result);return result


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    r=read_json(Path(directory)/'build.json')
    if (not r['passed'] or r['torch']!=torch.__version__ or
        r['source_sha256']!=sha_file(Path(__file__).with_suffix('.cpp')) or
        r['extension_sha256']!=sha_file(r['extension'])):
        raise RuntimeError('Direct-input native identity changed')
    spec=importlib.util.spec_from_file_location(NAME,r['extension'])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class BorrowedArena:
    """Metadata-only accounting; GPU vector ownership stays in causal packets."""
    def __init__(self,stream,*,copy_stream,torch_module=None,max_steps=64):
        if torch_module is None:import torch as torch_module
        if type(max_steps) is not int or not 1<=max_steps<=64:
            raise ValueError('Expected1..64 decode capacity')
        if getattr(stream.device,'type',None)!='cuda' or copy_stream.device!=stream.device:
            raise ValueError('Model and input-copy streams must share a CUDA device')
        self.stream,self.copy_stream,self.torch=stream,copy_stream,torch_module
        self.max_steps,self.owner=max_steps,threading.get_ident()
        self.storage_bytes=0
        self.maximum_retained_bytes=max_steps*VECTORS_PER_STEP*VECTOR_BYTES
        self.request_id=self.counts=None;self.poisoned=False
        self._live={};self.peak_retained_bytes=0

    def _owner(self):
        if (threading.get_ident()!=self.owner or self.torch.cuda.current_stream(device=self.stream.device)!=self.stream
                or self.poisoned):raise RuntimeError('Invalid native-source owner/stream')

    def begin_request(self,request_id):
        self._owner()
        if self.request_id is not None or self._live or not isinstance(request_id,str) or not request_id:
            raise RuntimeError('Prior native references have not drained')
        self.request_id=request_id;self.counts=[0]*self.max_steps;self.peak_retained_bytes=0

    def snapshot(self,step,tensor):
        self._owner()
        if (self.request_id is None or type(step) is not int or not 0<=step<self.max_steps
                or not isinstance(tensor,self.torch.Tensor) or tensor.device!=self.stream.device
                or tensor.dtype!=self.torch.bfloat16 or tuple(tensor.shape)!=(1,1,HIDDEN)
                or not tensor.is_contiguous() or tensor.is_neg() or tensor.is_conj()
                or tensor.storage_offset()!=0 or tensor.untyped_storage().nbytes()!=VECTOR_BYTES):
            self.poisoned=True;raise ValueError('Expected exact independent native CUDA BF16 vector')
        if self.counts[step]>=VECTORS_PER_STEP:
            self.poisoned=True;raise RuntimeError('Native-source capacity exhausted')
        value=tensor.detach()
        # Branch/packet references, then the native call's Tensor owners, keep
        # this storage live until the input stream has synchronously drained.
        # No record_stream is needed: the last source owner cannot disappear
        # while D2H is in flight. Avoid allocator deferred-free Events here.
        self._live[id(value)]=VECTOR_BYTES
        self.counts[step]+=1
        self.peak_retained_bytes=max(self.peak_retained_bytes,len(self._live)*VECTOR_BYTES)
        return value,VECTOR_BYTES

    def release_sources(self,sources):
        # Called with the GIL after native D2H completion; snapshot metadata
        # updates likewise hold the GIL, requiring no model-blocking lock.
        if len({id(x) for x in sources})!=len(sources) or any(id(x) not in self._live for x in sources):
            raise RuntimeError('Unowned or repeated native-source release')
        for value in sources:del self._live[id(value)]

    def end_request(self,steps,*,actor,consumer_streams):
        self._owner()
        if (self.request_id is None or type(steps) is not int or not 0<=steps<=self.max_steps
                or self.counts[:steps]!=[VECTORS_PER_STEP]*steps or any(self.counts[steps:])
                or self._live or not actor.closed or actor.error is not None or actor.worker.is_alive()
                or not consumer_streams or any(s.device!=self.stream.device or not s.query() for s in consumer_streams)):
            self.poisoned=True;raise RuntimeError('Native sources or consumers have not drained')
        self.request_id=self.counts=None


def prepare(pool,packet,*,arena,factory=None,path=None,directory=DEFAULT_BUILD):
    from .cpu_incremental_input import _counts
    if (not pool.active or packet.generation!=pool.generation or type(packet.slot_index) is not int
            or not 0<=packet.slot_index<len(pool.packets) or pool.packets[packet.slot_index] is not packet
            or type(packet.step) is not int or not 0<=packet.step<pool.max_steps):
        raise RuntimeError('Stale direct-input packet')
    counts=_counts(pool)
    if packet.kind=='begin':
        if packet.slot_index!=packet.step*27:raise ValueError('Invalid begin slot')
        return
    if packet.kind not in ('predict','finish'):raise ValueError('Invalid direct-input packet kind')
    target=packet.layer if packet.kind=='predict' else 27
    if (type(target) is not int or not 2<=target<=27 or (packet.kind=='predict' and target==27)
            or packet.slot_index!=packet.step*27+(26 if target==27 else target-1) or packet.ready is None):
        raise ValueError('Invalid direct-input target/event')
    if target!=2 and packet.z is not None:raise ValueError('Later direct input must not resend residual')
    names=('m','a','z') if target==2 else ('m','a')
    sources=tuple(getattr(packet,name) for name in names)
    ready=int(packet.ready.cuda_event)
    if not ready:raise ValueError('Producer event must already be recorded')
    started=time.perf_counter_ns();copier=getattr(pool,'_direct_input_copier',None)
    if copier is None:
        from .cpu_native_d2h import loaded_cudart_path
        copier=(factory or load(directory).Copier)(pool.storage,path or loaded_cudart_path(),
            int(pool.stream.cuda_stream),int(pool.stream.device.index))
        pool._direct_input_copier=copier
    submitted,waited=copier.copy(pool.generation,packet.step,target,sources,ready)
    arena.release_sources(sources)
    offset=75 if target==27 else 3*(target-2)
    for i,name in enumerate(names):object.__setattr__(packet,name,pool.storage[packet.step,offset+i])
    pool._native_input_prepare_wall_ns+=time.perf_counter_ns()-started
    pool.copy_submit_ns+=submitted;pool.wait_ns+=waited
    counts['d2h_packets']+=1;counts['d2h_copy_calls']+=len(sources)
    counts['d2h_logical_vectors']+=len(sources)
    pool._incremental_d2h_bytes+=len(sources)*VECTOR_BYTES


@contextmanager
def installed(ctx,enabled=True,*,module=None,directory=DEFAULT_BUILD):
    if not enabled:yield None;return
    from .cpu_background_actor import InputSlots
    if ctx.active or ctx.arena.request_id is not None:raise RuntimeError('Switch direct input between requests')
    original=ctx.arena
    borrowed=BorrowedArena(ctx.model_stream,copy_stream=ctx.background_pool.stream,torch_module=ctx.torch,max_steps=original.max_steps)
    before=InputSlots.prepare,InputSlots.stats
    def direct(pool,packet):
        if pool is not ctx.background_pool:raise RuntimeError('Foreign input pool')
        return prepare(pool,packet,arena=borrowed,factory=None if module is None else module.Copier,directory=directory)
    def stats(pool):
        result=before[1](pool)
        result.update(d2h_direct_sources=True,gpu_D2D_snapshot_copies=0,
            retained_native_payload_peak_bytes=borrowed.peak_retained_bytes,
            retained_native_payload_bound_bytes=borrowed.maximum_retained_bytes,
            common_unused_gpu_arena_bytes=original.storage_bytes)
        return result
    ctx.arena=borrowed;InputSlots.prepare,InputSlots.stats=direct,stats
    try:yield borrowed
    finally:
        InputSlots.prepare,InputSlots.stats=before;ctx.arena=original
