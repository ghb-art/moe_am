"""Fail-closed no-clone observer for the reviewed DeepSeek decoder only.

This is an experimental observational path, not a proof for arbitrary models,
callbacks or kernels. It retains detached read-only references to native CUDA
vectors, records producer completion events, and records allocator lifetime on
the prediction stream. The actor's existing bounded FIFO retains each reference
until consumption and masks future token history exactly as before.

Only the pinned Transformers implementation reviewed below is accepted. Code,
module class/forward, eager/eval/inference, hooks and storage geometry are
checked; unsupported behavior fails rather than silently reverting to clones.
Diagnostic snapshots may clone for a *separate* post-drain immutability audit;
never mix this diagnostic mode with production latency measurements.
"""
from __future__ import annotations

import ast
import functools
import inspect
from pathlib import Path

from .common import sha_file
from .local_single_async import SingleDecodeObserver,SinglePredictionActor
from .history_live_hooks import cuda_actor_prepare

REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
TRANSFORMERS_VERSION='5.14.1'
TORCH_VERSION='2.11.0+cu130'
MODEL_SOURCE_SHA='6d0689ec7fe1953718825f6911ae781b107606eb4da46e72d027f43738e3431f'
LINEAR_SOURCE_SHA='45aa464d373ca22cc2f063e25df64ed78f37bbf3ba4203e8220bd545920c45dd'
MODEL_MODULE='transformers.models.deepseek_v2.modeling_deepseek_v2'
WRAPPER_SHAS=frozenset((
    'cd444f4d8f1baf5e8a54fb48b2cdc4b6bab0ef575571be2e6b119f584d2de916',
    '28921dca36f8892e6f50c8b92ebfff3e9aff945f32a88c275e41b1dc0f1b65c1',
    'e3f540aa235f908f672d84de1c4b513898f2dcf704648a4fe24edea3be5464db'))
_ACTOR_SEAL=object()


def make_no_clone_actor(predictor,prediction_stream,*,lease_path=None,
                        max_pending_bytes=1<<30,max_messages=32768):
    """Use the audited bounded FIFO and explicit CUDA event preparation."""
    if (type(max_pending_bytes) is not int or not 0<max_pending_bytes<=1<<30
            or type(max_messages) is not int or not 0<max_messages<=32768):
        raise ValueError('No-clone actor limits exceed the reviewed queue bounds')
    actor=SinglePredictionActor(predictor,prepare=functools.partial(cuda_actor_prepare,prediction_stream),
        lease_path=lease_path,max_pending_bytes=max_pending_bytes,max_messages=max_messages)
    actor._noclone_seal=_ACTOR_SEAL
    actor._noclone_stream=prediction_stream
    return actor


def review_decoder_source(path,expected_sha):
    """Check pinned source plus decoder's two explicit out-of-place adds."""
    path=Path(path)
    if not path.is_file() or sha_file(path)!=expected_sha:
        raise RuntimeError('Reviewed DeepSeek source SHA differs')
    tree=ast.parse(path.read_text(encoding='utf-8'))
    cls=next((x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='DeepseekV2DecoderLayer'),None)
    fn=None if cls is None else next((x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='forward'),None)
    if fn is None:raise RuntimeError('Reviewed decoder forward missing')
    if any(isinstance(x,ast.AugAssign) for x in ast.walk(fn)):
        raise RuntimeError('Decoder contains an unsupported augmented/in-place assignment')
    adds=0
    for node in ast.walk(fn):
        if isinstance(node,(ast.Assign,ast.AnnAssign)):
            targets=node.targets if isinstance(node,ast.Assign) else [node.target]
            if any(isinstance(t,(ast.Subscript,ast.Attribute)) for t in targets):
                raise RuntimeError('Decoder mutates an indexed or attribute target')
            if (len(targets)==1 and isinstance(targets[0],ast.Name) and targets[0].id=='hidden_states'
                    and isinstance(node.value,ast.BinOp) and isinstance(node.value.op,ast.Add)
                    and isinstance(node.value.left,ast.Name) and node.value.left.id=='residual'
                    and isinstance(node.value.right,ast.Name) and node.value.right.id=='hidden_states'):
                adds+=1
        if isinstance(node,ast.Call):
            name=node.func.attr if isinstance(node.func,ast.Attribute) else ''
            if (name.endswith('_') and not name.startswith('__')) or any(k.arg=='out' for k in node.keywords):
                raise RuntimeError('Decoder forward contains a potentially in-place operation')
    if adds!=2:
        raise RuntimeError('Decoder must contain the two reviewed out-of-place residual adds')
    return {'source':str(path),'sha256':expected_sha,'out_of_place_residual_adds':adds}


def _bound_source(module,expected_name,expected_module,expected_sha):
    """Reject subclasses, instance forward overrides, and changed source."""
    cls=type(module)
    if cls.__name__!=expected_name or cls.__module__!=expected_module:
        raise RuntimeError('Unsupported module class: '+cls.__module__+'.'+cls.__name__)
    method=getattr(module,'forward',None)
    fn=getattr(method,'__func__',None)
    if fn is None or fn is not getattr(cls,'forward',None):
        raise RuntimeError('Instance-level or unbound forward override is unsupported')
    code=getattr(fn,'__code__',None)
    path=Path(code.co_filename) if code else None
    if path is None or not path.is_file() or sha_file(path)!=expected_sha:
        raise RuntimeError('Module forward implementation was replaced or changed')
    if getattr(module,'_compiled_call_impl',None) is not None:
        raise RuntimeError('Compiled module override is not reviewed')
    return str(path)


def _wrapped_bound_source(module,expected_name):
    """Allow only pinned Transformers wrappers around the real root forward."""
    cls=type(module)
    if cls.__name__!=expected_name or cls.__module__!=MODEL_MODULE:
        raise RuntimeError('Unsupported wrapped model module')
    fn=getattr(getattr(module,'forward',None),'__func__',None)
    if fn is None or fn is not getattr(cls,'forward',None) or getattr(module,'_compiled_call_impl',None) is not None:
        raise RuntimeError('Root forward was overridden or compiled')
    seen=set()
    while hasattr(fn,'__wrapped__'):
        if id(fn) in seen:raise RuntimeError('Cyclic forward wrapper chain')
        seen.add(id(fn));code=getattr(fn,'__code__',None)
        path=Path(code.co_filename) if code else None
        if path is None or not path.is_file() or sha_file(path) not in WRAPPER_SHAS:
            raise RuntimeError('Unreviewed root forward wrapper')
        fn=fn.__wrapped__
    code=getattr(fn,'__code__',None);path=Path(code.co_filename) if code else None
    if (path is None or not path.is_file() or sha_file(path)!=MODEL_SOURCE_SHA
            or getattr(fn,'__qualname__',None)!=expected_name+'.forward'):
        raise RuntimeError('Wrapped root implementation differs from reviewed forward')
    return str(path)


def _global_hooks(torch):
    module=torch.nn.modules.module
    return any(bool(getattr(module,name,{})) for name in
        ('_global_forward_pre_hooks','_global_forward_hooks','_global_backward_hooks','_global_backward_pre_hooks'))


def _hook_snapshot(model):
    """Object identities, not callable equality, make replacement detectable."""
    result={}
    for module in model.modules():
        for kind in ('_forward_pre_hooks','_forward_hooks','_backward_hooks','_backward_pre_hooks'):
            for key,fn in getattr(module,kind,{}).items():
                result[(id(module),kind,key)]=id(fn)
    return result


def audit_model(model,spec,modules,*,revision,torch):
    """Narrow offline source/structure check, before installing any hooks."""
    if revision!=REVISION or getattr(torch,'__version__',None)!=TORCH_VERSION:
        raise RuntimeError('Unsupported model revision or Torch build')
    import transformers
    if transformers.__version__!=TRANSFORMERS_VERSION:
        raise RuntimeError('Unsupported Transformers version')
    config=getattr(model,'config',None)
    if (getattr(model,'training',True) or config is None
            or getattr(config,'_attn_implementation',None)!='eager'
            or getattr(config,'first_k_dense_replace',None)!=1
            or getattr(config,'num_hidden_layers',None)!=27
            or getattr(config,'hidden_size',None)!=spec.get('hidden_size')):
        raise RuntimeError('Requires pinned eval-mode eager decoder with dense layer zero')
    if set(modules)!=set(range(27)):
        raise RuntimeError('Expected exactly 27 physical text decoder layers')
    if _global_hooks(torch) or _hook_snapshot(model):
        raise RuntimeError('Unreviewed pre-existing module/global hooks are unsupported')
    paths={_wrapped_bound_source(model,'DeepseekV2ForCausalLM'),
           _wrapped_bound_source(model.model,'DeepseekV2Model')}
    for layer in range(27):
        block,attention,mlp,norm=modules[layer]
        expected=((block,'DeepseekV2DecoderLayer'),(attention,'DeepseekV2Attention'),
                  (mlp,'DeepseekV2MLP' if layer==0 else 'DeepseekV2Moe'),(norm,'DeepseekV2RMSNorm'))
        for obj,name in expected:
            if getattr(obj,'training',True):raise RuntimeError('Every decoder branch must be in eval mode')
            paths.add(_bound_source(obj,name,MODEL_MODULE,MODEL_SOURCE_SHA))
        if type(attention.o_proj) is not torch.nn.Linear:
            raise RuntimeError('Attention output projection is not the reviewed Torch Linear')
        _bound_source(attention.o_proj,'Linear','torch.nn.modules.linear',LINEAR_SOURCE_SHA)
        if layer>0:
            paths.add(_bound_source(mlp.experts,'DeepseekV2Experts',MODEL_MODULE,MODEL_SOURCE_SHA))
            paths.add(_bound_source(mlp.shared_experts,'DeepseekV2MLP',MODEL_MODULE,MODEL_SOURCE_SHA))
            paths.add(_bound_source(mlp.gate,'DeepseekV2TopkRouter',MODEL_MODULE,MODEL_SOURCE_SHA))
    if len(paths)!=1:raise RuntimeError('Reviewed decoder sources differ across physical layers')
    path=next(iter(paths));spec_sources=spec.get('source_sha256',{})
    if spec_sources.get(path)!=MODEL_SOURCE_SHA:
        raise RuntimeError('Decoder spec source manifest does not bind the reviewed implementation')
    return review_decoder_source(path,MODEL_SOURCE_SHA)


class NoCloneObserver(SingleDecodeObserver):
    """Keep native branch storage with one producer event and stream lifetime."""
    def __init__(self,model,spec,modules,actor,*,target_layers,prediction_stream,
                 revision,lease_path=None,diagnostic_source_sha256=None,audit_snapshots=False):
        super().__init__(model,spec,modules,actor,target_layers=target_layers,lease_path=lease_path)
        self.prediction_stream=prediction_stream
        self.revision=revision
        self.diagnostic_source_sha256=diagnostic_source_sha256
        self.audit_snapshots=bool(audit_snapshots)
        self.audit_pairs=[]
        self.source_receipt=None
        self._expected_hooks=None

    def __enter__(self):
        self.source_receipt=audit_model(self.model,self.spec,self.modules,revision=self.revision,torch=self.torch)
        device=getattr(self.prediction_stream,'device',None)
        if device is None or device.type!='cuda' or device.index not in (None,0):
            raise RuntimeError('Prediction stream must target the reviewed CUDA device')
        if (type(self.actor) is not SinglePredictionActor or getattr(self.actor,'_noclone_seal',None) is not _ACTOR_SEAL
                or getattr(self.actor,'_noclone_stream',None) is not self.prediction_stream
                or type(getattr(self.actor,'limit',None)) is not int or not 0<self.actor.limit<=1<<30
                or type(getattr(self.actor,'max_messages',None)) is not int or not 0<self.actor.max_messages<=32768):
            raise RuntimeError('No-clone reference queue requires explicit positive bounds')
        try:
            super().__enter__()
            self._expected_hooks=_hook_snapshot(self.model)
            return self
        except BaseException:
            super().__exit__(None,None,None)
            raise

    def authorize_readonly_diagnostic(self,observer):
        """Allow only an explicitly SHA-bound pure native smoke observer.

        Call immediately after its hooks are installed and before any forward.
        Every newly added hook must be its bound method or closure. This opt-in
        is diagnostic only and does not make arbitrary callbacks safe.
        """
        if self.calls or self._expected_hooks is None:
            raise RuntimeError('Diagnostics must be authorized before the first forward')
        cls=type(observer)
        source=inspect.getsourcefile(cls)
        if (cls.__module__!='moe_am.five_core_live' or cls.__name__!='SerialMethodObserver'
                or source is None or not self.diagnostic_source_sha256
                or sha_file(source)!=self.diagnostic_source_sha256
                or observer.model is not self.model or observer.modules is not self.modules
                or observer.predictor is not None or observer.method!='pure'
                or observer.expected_trace is None):
            raise RuntimeError('Unreviewed diagnostic observer')
        original=self._expected_hooks
        actual=_hook_snapshot(self.model)
        if any(actual.get(k)!=v for k,v in original.items()):
            raise RuntimeError('Observer hook was removed or replaced')
        new_keys=set(actual)-set(original)
        if not new_keys:raise RuntimeError('No diagnostic hooks were installed')
        for module in self.model.modules():
            for kind in ('_forward_pre_hooks','_forward_hooks','_backward_hooks','_backward_pre_hooks'):
                for key,fn in getattr(module,kind,{}).items():
                    if (id(module),kind,key) not in new_keys:continue
                    if getattr(fn,'__self__',None) is observer:continue
                    closure=getattr(fn,'__closure__',None) or ()
                    if (getattr(fn,'__module__',None)!='moe_am.five_core_live'
                            or not getattr(fn,'__qualname__','').startswith('SerialMethodObserver.')
                            or not any(c.cell_contents is observer for c in closure)):
                        raise RuntimeError('Unexpected hook is not owned by the diagnostic observer')
        self._expected_hooks=actual

    def _pre(self,module,args,kwargs):
        if (self._expected_hooks is None or _global_hooks(self.torch)
                or _hook_snapshot(self.model)!=self._expected_hooks):
            raise RuntimeError('Model hooks changed after no-clone admission')
        if (not self.torch.is_inference_mode_enabled() or self.torch.is_grad_enabled()
                or getattr(self.model,'training',True)
                or getattr(self.model.config,'_attn_implementation',None)!='eager'):
            raise RuntimeError('No-clone observation requires eager eval and inference mode')
        if any(bool(kwargs.get(k,False)) or bool(getattr(self.model.config,k,False)) for k in
               ('output_attentions','output_hidden_states','output_router_logits')):
            raise RuntimeError('Dynamic model output-capture hooks are not reviewed')
        return super()._pre(module,args,kwargs)

    def _copy(self,tensor):
        """Interface-compatible with the old observer; does not clone normally."""
        if (not isinstance(tensor,self.torch.Tensor) or tensor.device.type!='cuda'
                or tensor.device.index not in (None,0) or tensor.dtype!=self.torch.bfloat16
                or tuple(tensor.shape)!=(1,1,self.spec['hidden_size']) or not tensor.is_contiguous()):
            raise RuntimeError('Expected one contiguous native BF16 CUDA branch vector')
        nbytes=tensor.numel()*tensor.element_size()
        if tensor.storage_offset()!=0 or tensor.untyped_storage().nbytes()!=nbytes:
            raise RuntimeError('Views of larger or offset storage are not reviewed for no-clone use')
        value=tensor.detach()
        value.record_stream(self.prediction_stream)
        if self.audit_snapshots:
            # Captured on producer stream before later model operations. This
            # optional copy is for correctness smoke ONLY, never main timing.
            clone=value.clone()
            self.audit_pairs.append((self.step,value,clone))
        ready=self._marker()
        return value,ready,nbytes

    def verify_snapshots_after_drain(self):
        """Synchronize both streams and compare diagnostic clones bitwise."""
        if not self.audit_snapshots:raise RuntimeError('Diagnostic snapshots were not enabled')
        self.torch.cuda.current_stream().synchronize()
        self.prediction_stream.synchronize()
        mismatches=[]
        for index,(step,value,clone) in enumerate(self.audit_pairs):
            if not self.torch.equal(value.view(self.torch.int16),clone.view(self.torch.int16)):
                mismatches.append({'index':index,'decode_step':step})
        return {'passed':not mismatches,'snapshots':len(self.audit_pairs),'mismatches':mismatches,
                'diagnostic_only':True,'timing_not_valid':True}
