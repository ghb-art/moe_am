"""Optional inference-output publication metadata prototype; import is inert.

Only exact immutable inference outputs may retain the original Python Tensor
object. Other inputs, duplicate live object identities and unsupported modes
delegate to the original BorrowedArena.snapshot, including its detach/errors.
No Tensor, data buffer, queue, key, CUDA Event or stream is allocated here.
Actual native-source identity and paired timing still require a GPU smoke.
"""
from contextlib import contextmanager
from pathlib import Path
import ast
import importlib.util
import inspect
import os
import textwrap

NAME='moe_prefetch_input_publish_v1'
SOURCE=Path(__file__).with_suffix('.cpp')
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_input_publish_cpu_v1/native')
DIRECT_SHA256='c70790823cb9c9900c0b4086f9d76c933001a02d3fd205280274f44f6524be95'
PREDICATE="""if (self.request_id is None or type(step) is not int or not 0<=step<self.max_steps
            or not isinstance(tensor,self.torch.Tensor) or tensor.device!=self.stream.device
            or tensor.dtype!=self.torch.bfloat16 or tuple(tensor.shape)!=(1,1,HIDDEN)
            or not tensor.is_contiguous() or tensor.is_neg() or tensor.is_conj()
            or tensor.storage_offset()!=0 or tensor.untyped_storage().nbytes()!=VECTOR_BYTES):"""
REQUEST_ONLY="""if (self.request_id is None or type(step) is not int or not 0<=step<self.max_steps):"""
BEFORE_CAPACITY='    if self.counts[step]>=VECTORS_PER_STEP:\n'
FAST_OR_LEGACY="""    # Same existing live-id map, not a new uniqueness restriction: a repeated
    # input delegates to legacy detach, which creates an independent wrapper.
    if classify_source(tensor,True)!=2 or id(tensor) in self._live:
        if audit:proof['actual_legacy_snapshot_calls']+=1
        return legacy_snapshot(self,step,tensor)
    if self.counts[step]>=VECTORS_PER_STEP:
"""


def require(ok,message):
    if not ok:raise RuntimeError(message)


def _original():
    from . import prefetch_direct_inputs as direct
    from .common import sha_file
    require(sha_file(direct.__file__)==DIRECT_SHA256,'Frozen borrowed input source changed')
    return direct


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,sha_file,now
    _original()
    require(not torch.cuda.is_initialized(),'Publication metadata build must remain CPU-only')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True);previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(SOURCE)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    artifacts=list(directory.glob(NAME+'*.so'))
    require(len(artifacts)==1 and not torch.cuda.is_initialized(),'Expected one CPU-built metadata module')
    value=dict(passed=True,torch=torch.__version__,sources={str(p):sha_file(p) for p in (SOURCE,Path(__file__))},
        original_direct_sha256=DIRECT_SHA256,extension=str(artifacts[0]),extension_sha256=sha_file(artifacts[0]),
        cuda_initialized=False,CPU_contract_scope='Tensor metadata only, never CUDA allocation or production pinned/producer lifecycle',at=now())
    atomic_json(directory/'build.json',value);return value


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    _original();directory=Path(directory).resolve();value=read_json(directory/'build.json');artifact=Path(value['extension']).resolve()
    require(value['passed'] and value['cuda_initialized'] is False and value['torch']==torch.__version__
        and value['original_direct_sha256']==DIRECT_SHA256 and artifact.parent==directory
        and all(sha_file(path)==wanted for path,wanted in value['sources'].items())
        and sha_file(artifact)==value['extension_sha256'],'Compiled publication metadata identity changed')
    spec=importlib.util.spec_from_file_location(NAME,artifact)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def make_snapshot(module,arena,proof,*,audit=False):
    """Declared exact snapshot derivation; no instance-bound callback cycle."""
    direct=_original();legacy=direct.BorrowedArena.snapshot
    original=textwrap.dedent(inspect.getsource(legacy))
    edits=((PREDICATE,REQUEST_ONLY),(BEFORE_CAPACITY,FAST_OR_LEGACY),
        ('    value=tensor.detach()\n',"    value=tensor\n    if audit:proof['actual_original_object_calls']+=1\n"))
    changed=original
    for before,after in edits:
        require(changed.count(before)==1,'Publication snapshot rewrite boundary changed')
        changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(edits):
        require(restored.count(after)==1,'Publication snapshot restoration boundary changed')
        restored=restored.replace(after,before,1)
    require(ast.dump(ast.parse(restored),include_attributes=False)==ast.dump(ast.parse(original),include_attributes=False),
            'Publication changed borrowed owner/step/capacity/poison/accounting semantics')
    namespace=dict(legacy.__globals__,legacy_snapshot=legacy,classify_source=module.classify_source,audit=audit,proof=proof)
    exec(compile(changed,__file__+'<metadata-and-original-object-snapshot>','exec'),namespace)
    optimized=namespace['snapshot']
    def snapshot(current,step,tensor):
        # Other BorrowedArena instances retain the original broad API.
        return optimized(current,step,tensor) if current is arena else legacy(current,step,tensor)
    return snapshot


@contextmanager
def installed(ctx,*,module,audit=False):
    """Inside drained borrowed inputs, before a real immutable M-only request.

    Original packets retain the returned object until original Event D2H
    completion and release_sources. Existing source checks remain in Copier.
    No source is mutated, read on CPU, detached or returned through pybind on
    the fast path. This scope does not install itself into any experiment.
    """
    direct=_original();arena=ctx.arena;pool=ctx.background_pool
    require(type(audit) is bool and type(arena) is direct.BorrowedArena
        and getattr(arena.stream.device,'index',None)==0 and arena.stream is ctx.model_stream
        and arena.copy_stream is pool.stream and not ctx.active and not pool.active
        and arena.request_id is None and not arena._live and pool.stream.query(),
        'Publication metadata requires the exact drained CUDA0 M-only borrowed source path')
    proof=dict(enabled=True,mechanism='native_metadata_and_original_inference_Python_object',audit=audit,
        actual_original_object_calls=0 if audit else None,actual_legacy_snapshot_calls=0 if audit else None,
        duplicate_live_object='Original detach fallback; original duplicate snapshot contract retained',
        non_inference_or_subclass='Exact original snapshot fallback',metadata_only=True,no_data_read=True,
        no_CUDA_API=True,new_tensor_payload_bytes=0,new_state_indexes=0,new_data_queues=0,
        original_owner_request_step_capacity_poison_live_count_peak=True,source_AST_reversion_verified=True,
        immutable_M_only_required=True,actual_GPU_source_identity_verified=False,drained=False,binding_restored=False,
        removed_fast_path_calls_per_53_sources='53 Python detach wrappers and per-source Python metadata accessor chain; actual counts only in smoke, no assumed time saving')
    original=direct.BorrowedArena.snapshot;selected=make_snapshot(module,arena,proof,audit=audit)
    direct.BorrowedArena.snapshot=selected
    try:
        yield proof
        actor=getattr(ctx,'last_gpu_actor',None)
        require(direct.BorrowedArena.snapshot is selected and not ctx.active and not pool.active
            and arena.request_id is None and not arena._live and pool.stream.query()
            and actor is not None and actor.closed and actor.error is None and not actor.worker.is_alive(),
            'Publication source/packet/consumer lifecycle did not fully drain')
        proof['drained']=True
    finally:
        direct.BorrowedArena.snapshot=original;proof['binding_restored']=True
