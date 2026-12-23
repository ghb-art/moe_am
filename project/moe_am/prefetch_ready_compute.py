"""Optional ready/FIFO expert computation with native-order BF16 accumulation.

No automatic compilation or GPU work. Build the tiny ATen-only value operator
in the fixed CPU worker. Enter installed(ctx) AFTER execution binding, BEFORE
direct_inputs swaps ctx.arena, and keep it active through engine.validate().
Six weighted BF16 outputs borrow rows from the existing common snapshot arena.
All actual experts are already acquired/pinned by SharedDuringCopies. Only
their compute order changes; reduction remains ascending native expert ID.
"""
from contextlib import contextmanager
from pathlib import Path
import importlib.util,os,threading
from . import cpu_native_expert as native

NAME='moe_prefetch_ready_value_v1'
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_prefetch_ready_v1/native_value')
REFERENCE_CPP_SHA='43816f6b1c9453c947af3c37a60cad127667ff96af633698ce92b30d0bde2e12'


def verify_sources():
    from .common import sha_file
    if sha_file(Path(__file__).with_name('cpu_native_expert.cpp'))!=REFERENCE_CPP_SHA:
        raise RuntimeError('Native expert operator reference changed')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,sha_file,now
    verify_sources()
    if torch.cuda.is_initialized():raise RuntimeError('CPU-only value-operator build required')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_suffix('.cpp');previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(source)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    paths=list(directory.glob(NAME+'*.so'))
    if len(paths)!=1 or torch.cuda.is_initialized():raise RuntimeError('Expected one CPU-built value module')
    receipt=dict(passed=True,torch=torch.__version__,reference_cpp_sha256=REFERENCE_CPP_SHA,
        source_sha256=sha_file(source),extension=str(paths[0]),extension_sha256=sha_file(paths[0]),
        cuda_initialized=False,at=now())
    atomic_json(directory/'build.json',receipt);return receipt


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    verify_sources();directory=Path(directory).resolve();r=read_json(directory/'build.json')
    artifact=Path(r['extension']).resolve()
    if (not r['passed'] or r['torch']!=torch.__version__ or r['reference_cpp_sha256']!=REFERENCE_CPP_SHA
            or r['source_sha256']!=sha_file(Path(__file__).with_suffix('.cpp'))
            or artifact.parent!=directory or r['extension_sha256']!=sha_file(artifact)):
        raise RuntimeError('Ready-value module identity changed')
    spec=importlib.util.spec_from_file_location(NAME,artifact)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class ReadyLeases:
    """The same six hoisted leases, each actual key consumed exactly once."""
    def __init__(self,view,keys,leases):
        self.view,self.base,self.keys,self.leases=view,view.cache,tuple(keys),tuple(leases)
        self.offset=self.dependency_events=0;self.used=set()
        if len(self.keys)!=len(self.leases) or len(set(self.keys))!=len(self.keys):
            raise RuntimeError('Invalid hoisted lease geometry')
        for key,lease in zip(self.keys,self.leases):
            if lease.key!=key:raise RuntimeError('Hoisted lease does not match actual native key')

    @property
    def poisoned(self):return self.view.poisoned
    @poisoned.setter
    def poisoned(self,value):self.view.poisoned=value

    def peek(self,key):
        if key not in self.keys:raise RuntimeError('Non-native expert requested')
        lease=self.leases[self.keys.index(key)];slot=self.base._slots[lease._index]
        if (lease.key!=key or slot.key!=key or slot.generation!=lease._generation
                or lease._released or slot.pins<1):
            raise RuntimeError('Hoisted native lease was overwritten or released')
        return lease,slot

    def acquire(self,key):
        if key in self.used:raise RuntimeError('Native expert consumed twice')
        lease,slot=self.peek(key)
        if slot.transfer is not None:
            self.dependency_events+=bool(self.base._retain_or_finish_transfer(slot.transfer))
        self.used.add(key);self.offset+=1
        return lease

    def release(self,lease,completion):return self.view.release(lease,completion)


def compute_order(prepared,layer,cpu_ids):
    """Use immutable H2D FIFO timestamps; never poll or infer GPU readiness."""
    if not isinstance(prepared,ReadyLeases):raise RuntimeError('Ready scheduling requires hoisted native leases')
    if len(cpu_ids)!=6 or len(set(cpu_ids))!=6 or set(prepared.keys)!={(layer,e) for e in cpu_ids}:
        raise RuntimeError('Ready scheduling requires the complete actual Top6')
    ranked=[]
    for position,expert in enumerate(cpu_ids):
        _,slot=prepared.peek((layer,expert));token=slot.transfer
        if token is None:rank=(0,0,expert)
        else:
            record=getattr(token,'record',None)
            if not isinstance(record,dict) or type(record.get('submit_ns')) is not int or record['submit_ns']<0:
                raise RuntimeError('Pending copy lacks its actual immutable submit timestamp')
            rank=(1,record['submit_ns'],expert)
        ranked.append((rank,position))
    return tuple(position for _,position in sorted(ranked))


def scratch_rows(ctx,scratch=None):
    torch=ctx.torch;arena=getattr(ctx.arena,'storage',None)
    storage=arena if scratch is None else scratch
    hidden=ctx.spec['hidden_size']
    if (not isinstance(storage,torch.Tensor) or type(hidden) is not int or hidden<1
            or storage.dtype!=torch.bfloat16 or storage.device!=ctx.model_stream.device
            or not storage.is_contiguous() or storage.numel()<6*hidden):
        raise RuntimeError('Need six BF16 rows in the existing common snapshot storage')
    if arena is not None and storage.untyped_storage().data_ptr()!=arena.untyped_storage().data_ptr():
        raise RuntimeError('Scratch must alias the existing common arena')
    rows=storage.view(-1).narrow(0,0,6*hidden).view(6,1,hidden)
    if rows.untyped_storage().data_ptr()!=storage.untyped_storage().data_ptr():
        raise RuntimeError('Scratch unexpectedly allocated storage')
    return tuple(rows.unbind(0))


@contextmanager
def installed(ctx,enabled=True,*,module=None,directory=DEFAULT_BUILD,scratch=None):
    metrics=dict(decode_calls=0,reordered_calls=0,expert_value_calls=0,native_order_calls=0,
        accumulation_native=True,compute_order='resident first, then actual H2D submit FIFO')
    if type(enabled) is not bool:raise ValueError('Expected an explicit ready-compute flag')
    if not enabled:yield metrics;return
    if ctx.active or getattr(ctx.arena,'request_id',None) is not None:
        raise RuntimeError('Install ready computation only between drained requests')
    verify_sources();rows=scratch_rows(ctx,scratch);torch=ctx.torch;owner=threading.get_ident()
    value_module=module if module is not None else load(directory)
    from . import shared_during_copy as shared
    from .cpu_pooled_runner import completion,record_compute_completion
    previous=native.decode_experts_forward,shared.PreparedLeases,shared.SharedDuringCopies.validate
    def decode(experts,layer,hidden,ids,weights,cache,cpu_ids,*,completion_factory=record_compute_completion,native_module):
        if threading.get_ident()!=owner:raise RuntimeError('Ready computation left the model owner')
        order=compute_order(cache,layer,cpu_ids)
        ascending=tuple(sorted(range(6),key=cpu_ids.__getitem__))
        metrics['decode_calls']+=1
        if order==ascending:
            metrics['native_order_calls']+=1
            return previous[0](experts,layer,hidden,ids,weights,cache,cpu_ids,
                completion_factory=completion_factory,native_module=native_module)
        if (hidden.ndim!=2 or tuple(hidden.shape)!=(1,ctx.spec['hidden_size']) or tuple(ids.shape)!=(1,6)
                or weights.shape!=ids.shape or hidden.dtype!=torch.bfloat16
                or hidden.device!=ctx.model_stream.device):
            raise RuntimeError('Unexpected ready-compute native decode geometry')
        metrics['reordered_calls']+=1
        token_index=ids.new_zeros(1);output=torch.zeros_like(hidden)
        for position in order:
            lease=cache.acquire((layer,cpu_ids[position]));computed=False
            try:
                gate_up,down=lease.slot
                value_module.expert_value(hidden,gate_up,down,weights[:,position:position+1],rows[position])
                metrics['expert_value_calls']+=1;computed=True
            finally:
                try:cache.release(lease,completion(completion_factory,hidden.device,lease))
                except BaseException:cache.poisoned=True;raise
                if not computed:cache.poisoned=True
        # All operators use the original model stream. Later row reuse is FIFO
        # after this reduction, with exactly the native BF16 addition order.
        for position in ascending:output.index_add_(0,token_index,rows[position])
        return output
    def validate(engine,steps):
        value=previous[2](engine,steps)
        value.update(original_expert_order=False,expert_compute_order=metrics['compute_order'],
            accumulation_native=True,expert_accumulation_order='native ascending expert ID')
        return value
    native.decode_experts_forward=decode
    shared.PreparedLeases=ReadyLeases;shared.SharedDuringCopies.validate=validate
    try:yield metrics
    finally:
        native.decode_experts_forward,shared.PreparedLeases,shared.SharedDuringCopies.validate=previous
