"""Pinned DeepSeek no-clone observer with audited official experts wrapper.

Only the exact previously-reviewed eager DeepSeek implementation is accepted.
This is not a generic proof of immutability and has no silent fallback. Both
attention and expert dispatch must remain the built-in eager path, including
checks against mutable interface registries and arbitrary runtime hooks.
"""
from __future__ import annotations

from collections.abc import Mapping
import functools
from pathlib import Path

from .common import sha_file
from .local_single_async import SingleDecodeObserver,SinglePredictionActor
from . import local_single_no_clone as old

MOE_SOURCE_SHA='e99275daeefeb07a826c144347c6ce3dd12dd066d36d9be059f1cf413d6ec216'
MODELING_UTILS_SHA='d8bf1879d6f582888b6cf47b4d63070260285a3bd1dc94ce7e1373304f74168a'
GENERIC_SHA='cd444f4d8f1baf5e8a54fb48b2cdc4b6bab0ef575571be2e6b119f584d2de916'
EXPERT_WRAPPER_QUALNAME='use_experts_implementation.<locals>.wrapper.<locals>.forward'


def _function_source(fn,*,sha,qualname):
    code=getattr(fn,'__code__',None);path=Path(code.co_filename) if code else None
    if (path is None or not path.is_file() or sha_file(path)!=sha
            or code.co_qualname!=qualname):
        raise RuntimeError('Unreviewed dispatch function: '+qualname)
    return str(path)


def _no_eager_overrides(interface):
    """Eager is a default callable only when neither registry overrides it."""
    local=getattr(interface,'_local_mapping',None)
    shared=getattr(interface,'_global_mapping',None)
    if (type(local) is not dict or type(shared) is not dict
            or shared is not getattr(type(interface),'_global_mapping',None)
            or 'eager' in local or 'eager' in shared):
        raise RuntimeError('Eager dispatch mapping was changed or cannot be verified')


def _audit_interface(interface,expected_type,*,sha,qualname):
    if type(interface) is not expected_type:
        raise RuntimeError('Unexpected mutable dispatch interface class')
    if getattr(getattr(interface,'get_interface',None),'__func__',None) is not expected_type.get_interface:
        raise RuntimeError('Dispatch method is overridden on the interface instance')
    _function_source(expected_type.get_interface,sha=sha,qualname=qualname)
    base=expected_type.__mro__[1]
    _function_source(base.__getitem__,sha=GENERIC_SHA,qualname='GeneralInterface.__getitem__')
    if base.get is not Mapping.get:
        raise RuntimeError('Dispatch mapping get method was overridden')
    _no_eager_overrides(interface)


def _expert_forward(experts,moe_module,expected_config):
    cls=type(experts)
    if (cls.__name__!='DeepseekV2Experts' or cls.__module__!=old.MODEL_MODULE
            or getattr(experts,'training',True) or getattr(experts,'config',None) is not expected_config
            or getattr(expected_config,'_experts_implementation',None)!='eager'
            or getattr(experts,'_compiled_call_impl',None) is not None):
        raise RuntimeError('Experts module is not the reviewed eager configuration')
    fn=getattr(getattr(experts,'forward',None),'__func__',None)
    if fn is None or fn is not getattr(cls,'forward',None):
        raise RuntimeError('Experts forward override is unsupported')
    _function_source(fn,sha=MOE_SOURCE_SHA,qualname=EXPERT_WRAPPER_QUALNAME)
    wrapped=getattr(fn,'__wrapped__',None)
    _function_source(wrapped,sha=old.MODEL_SOURCE_SHA,qualname='DeepseekV2Experts.forward')
    names=fn.__code__.co_freevars;cells=fn.__closure__ or ()
    if len(names)!=len(cells) or set(names)!={'experts_interface','original_forward'}:
        raise RuntimeError('Experts wrapper closure differs from reviewed implementation')
    values={name:cell.cell_contents for name,cell in zip(names,cells)}
    if (values['original_forward'] is not wrapped
            or values['experts_interface'] is not moe_module.ALL_EXPERTS_FUNCTIONS):
        raise RuntimeError('Experts wrapper does not dispatch the reviewed original forward')
    _audit_interface(values['experts_interface'],moe_module.ExpertsInterface,
                     sha=MOE_SOURCE_SHA,qualname='ExpertsInterface.get_interface')
    return fn,wrapped,values['experts_interface']


def _wrapper_chain(fn):
    result=[];seen=set()
    while fn is not None:
        if id(fn) in seen:raise RuntimeError('Cyclic runtime forward wrapper chain')
        seen.add(id(fn));nxt=getattr(fn,'__wrapped__',None)
        result.append((fn,getattr(fn,'__code__',None),nxt));fn=nxt
    return tuple(result)


def _wrapper_chain_unchanged(obj,expected):
    fn=getattr(getattr(obj,'forward',None),'__func__',None)
    if not expected or fn is not expected[0][0] or getattr(type(obj),'forward',None) is not fn:return False
    for fn,code,nxt in expected:
        if getattr(fn,'__code__',None) is not code or getattr(fn,'__wrapped__',None) is not nxt:return False
    return True


def audit_model_v2(model,spec,modules,*,revision,torch):
    if revision!=old.REVISION or getattr(torch,'__version__',None)!=old.TORCH_VERSION:
        raise RuntimeError('Unsupported model revision or Torch build')
    import transformers
    import transformers.integrations.moe as moe_module
    import transformers.modeling_utils as modeling_utils
    import transformers.models.deepseek_v2.modeling_deepseek_v2 as model_module
    if transformers.__version__!=old.TRANSFORMERS_VERSION:
        raise RuntimeError('Unsupported Transformers version')
    config=getattr(model,'config',None)
    if (getattr(model,'training',True) or config is None
            or getattr(config,'_attn_implementation',None)!='eager'
            or getattr(config,'_experts_implementation',None)!='eager'
            or getattr(config,'first_k_dense_replace',None)!=1
            or getattr(config,'num_hidden_layers',None)!=27
            or getattr(config,'hidden_size',None)!=spec.get('hidden_size')):
        raise RuntimeError('Requires pinned eager attention/experts eval decoder with dense layer zero')
    if set(modules)!=set(range(27)):
        raise RuntimeError('Expected exactly 27 physical text decoder layers')
    if old._global_hooks(torch) or old._hook_snapshot(model):
        raise RuntimeError('Unreviewed pre-existing module/global hooks are unsupported')
    paths={old._wrapped_bound_source(model,'DeepseekV2ForCausalLM'),
           old._wrapped_bound_source(model.model,'DeepseekV2Model')}
    attention_interface=model_module.ALL_ATTENTION_FUNCTIONS
    if attention_interface is not modeling_utils.ALL_ATTENTION_FUNCTIONS:
        raise RuntimeError('Attention dispatch interface identity changed')
    _audit_interface(attention_interface,modeling_utils.AttentionInterface,
                     sha=MODELING_UTILS_SHA,qualname='AttentionInterface.get_interface')
    _function_source(model_module.eager_attention_forward,sha=old.MODEL_SOURCE_SHA,
                     qualname='eager_attention_forward')
    expert_functions=[];tracked=[]
    for layer in range(27):
        block,attention,mlp,norm=modules[layer]
        expected=((block,'DeepseekV2DecoderLayer'),(attention,'DeepseekV2Attention'),
                  (mlp,'DeepseekV2MLP' if layer==0 else 'DeepseekV2Moe'),(norm,'DeepseekV2RMSNorm'))
        for obj,name in expected:
            if getattr(obj,'training',True):raise RuntimeError('Every decoder branch must be in eval mode')
            paths.add(old._bound_source(obj,name,old.MODEL_MODULE,old.MODEL_SOURCE_SHA))
            fn=getattr(type(obj),'forward',None)
            tracked.append((obj,fn,getattr(fn,'__code__',None)))
        if (model.model.layers[layer] is not block or block.self_attn is not attention
                or block.mlp is not mlp or block.post_attention_layernorm is not norm
                or getattr(attention,'config',None) is not config):
            raise RuntimeError('Physical decoder wiring differs from reviewed model')
        if type(attention.o_proj) is not torch.nn.Linear:
            raise RuntimeError('Attention output projection is not the reviewed Torch Linear')
        old._bound_source(attention.o_proj,'Linear','torch.nn.modules.linear',old.LINEAR_SOURCE_SHA)
        fn=getattr(type(attention.o_proj),'forward',None)
        tracked.append((attention.o_proj,fn,getattr(fn,'__code__',None)))
        if layer>0:
            expert_fn,original,interface=_expert_forward(mlp.experts,moe_module,config)
            expert_functions.append((mlp.experts,expert_fn,original,interface,
                                     getattr(expert_fn,'__code__',None),getattr(original,'__code__',None)))
            for obj,name in ((mlp.shared_experts,'DeepseekV2MLP'),(mlp.gate,'DeepseekV2TopkRouter')):
                paths.add(old._bound_source(obj,name,old.MODEL_MODULE,old.MODEL_SOURCE_SHA))
                fn=getattr(type(obj),'forward',None)
                tracked.append((obj,fn,getattr(fn,'__code__',None)))
    if len(paths)!=1:raise RuntimeError('Reviewed decoder sources differ across physical layers')
    path=next(iter(paths));spec_sources=spec.get('source_sha256',{})
    if spec_sources.get(path)!=old.MODEL_SOURCE_SHA:
        raise RuntimeError('Decoder spec source manifest does not bind reviewed implementation')
    receipt=old.review_decoder_source(path,old.MODEL_SOURCE_SHA)
    receipt.update({'experts_wrapper_sha256':MOE_SOURCE_SHA,'attention_interface_sha256':MODELING_UTILS_SHA,
        'generic_interface_sha256':GENERIC_SHA,'attention_and_experts_implementation':'eager',
        'expert_wrapper':'fixed official wrapper, checked closure and no eager override',
        'supported_scope':'fixed DeepSeek V2 Lite model, pinned source and Torch/Transformers versions only'})
    return receipt,{'config':config,'model_module':model_module,'moe_module':moe_module,
        'modeling_utils':modeling_utils,'attention_interface':attention_interface,
        'attention_get_interface':type(attention_interface).get_interface,
        'attention_get_code':type(attention_interface).get_interface.__code__,
        'attention_getitem':type(attention_interface).__mro__[1].__getitem__,
        'attention_getitem_code':type(attention_interface).__mro__[1].__getitem__.__code__,
        'attention_default':model_module.eager_attention_forward,
        'attention_default_code':model_module.eager_attention_forward.__code__,
        'expert_interface':moe_module.ALL_EXPERTS_FUNCTIONS,
        'expert_get_interface':moe_module.ExpertsInterface.get_interface,
        'expert_get_code':moe_module.ExpertsInterface.get_interface.__code__,
        'expert_getitem':moe_module.ExpertsInterface.__mro__[1].__getitem__,
        'expert_getitem_code':moe_module.ExpertsInterface.__mro__[1].__getitem__.__code__,
        'expert_functions':expert_functions,'tracked':tracked,
        'model_forward':type(model).forward,'backbone_forward':type(model.model).forward,
        'model_wrapper_chain':_wrapper_chain(type(model).forward),
        'backbone_wrapper_chain':_wrapper_chain(type(model.model).forward),
        'decoder_wiring':[(modules[i][0],modules[i][1],modules[i][2],modules[i][3],
                           modules[i][1].o_proj,
                           None if i==0 else (modules[i][2].experts,modules[i][2].shared_experts,modules[i][2].gate))
                          for i in range(27)]}


def check_dispatch_unchanged(model,proof):
    config=proof['config'];moe=proof['moe_module'];modelmod=proof['model_module']
    modeling=proof['modeling_utils'];attn=proof['attention_interface'];expert=proof['expert_interface']
    if (model.config is not config or getattr(config,'_attn_implementation',None)!='eager'
            or getattr(config,'_experts_implementation',None)!='eager'
            or modelmod.ALL_ATTENTION_FUNCTIONS is not attn or modeling.ALL_ATTENTION_FUNCTIONS is not attn
            or type(attn).get_interface is not proof['attention_get_interface']
            or getattr(getattr(attn,'get_interface',None),'__func__',None) is not proof['attention_get_interface']
            or getattr(type(attn).get_interface,'__code__',None) is not proof['attention_get_code']
            or type(attn).__mro__[1].__getitem__ is not proof['attention_getitem']
            or getattr(type(attn).__mro__[1].__getitem__,'__code__',None) is not proof['attention_getitem_code']
            or type(attn).__mro__[1].get is not Mapping.get
            or modelmod.eager_attention_forward is not proof['attention_default']
            or getattr(modelmod.eager_attention_forward,'__code__',None) is not proof['attention_default_code']
            or moe.ALL_EXPERTS_FUNCTIONS is not expert or type(expert).get_interface is not proof['expert_get_interface']
            or getattr(getattr(expert,'get_interface',None),'__func__',None) is not proof['expert_get_interface']
            or getattr(type(expert).get_interface,'__code__',None) is not proof['expert_get_code']
            or type(expert).__mro__[1].__getitem__ is not proof['expert_getitem']
            or getattr(type(expert).__mro__[1].__getitem__,'__code__',None) is not proof['expert_getitem_code']
            or type(expert).__mro__[1].get is not Mapping.get
            or type(model).forward is not proof['model_forward']
            or type(model.model).forward is not proof['backbone_forward']
            or not _wrapper_chain_unchanged(model,proof['model_wrapper_chain'])
            or not _wrapper_chain_unchanged(model.model,proof['backbone_wrapper_chain'])):
        raise RuntimeError('Reviewed eager dispatch changed after admission')
    _no_eager_overrides(attn);_no_eager_overrides(expert)
    for obj,fn,code in proof['tracked']:
        if (getattr(getattr(obj,'forward',None),'__func__',None) is not fn
                or getattr(type(obj),'forward',None) is not fn or getattr(fn,'__code__',None) is not code):
            raise RuntimeError('Reviewed branch forward changed after admission')
    for index,(block,attention,mlp,norm,linear,extra) in enumerate(proof['decoder_wiring']):
        if (model.model.layers[index] is not block or block.self_attn is not attention
                or block.mlp is not mlp or block.post_attention_layernorm is not norm
                or attention.o_proj is not linear or getattr(attention,'config',None) is not config):
            raise RuntimeError('Reviewed decoder wiring changed after admission')
        if extra is not None and (mlp.experts is not extra[0] or mlp.shared_experts is not extra[1] or mlp.gate is not extra[2]):
            raise RuntimeError('Reviewed MoE wiring changed after admission')
    for obj,fn,original,interface,code,original_code in proof['expert_functions']:
        cells=fn.__closure__ or ()
        values={name:cell.cell_contents for name,cell in zip(fn.__code__.co_freevars,cells)}
        if (getattr(getattr(obj,'forward',None),'__func__',None) is not fn
                or getattr(type(obj),'forward',None) is not fn or getattr(fn,'__wrapped__',None) is not original
                or getattr(fn,'__code__',None) is not code or getattr(original,'__code__',None) is not original_code
                or values.get('original_forward') is not original or values.get('experts_interface') is not expert
                or getattr(obj,'config',None) is not config or interface is not expert):
            raise RuntimeError('Reviewed expert wrapper changed after admission')


def _actor_contract(actor,stream):
    prepare=getattr(actor,'prepare',None)
    if (type(actor) is not SinglePredictionActor or getattr(actor,'_noclone_seal',None) is not old._ACTOR_SEAL
            or getattr(actor,'_noclone_stream',None) is not stream
            or type(getattr(actor,'limit',None)) is not int or not 0<actor.limit<=1<<30
            or type(getattr(actor,'max_messages',None)) is not int or not 0<actor.max_messages<=32768
            or getattr(getattr(actor,'submit',None),'__func__',None) is not SinglePredictionActor.submit
            or not isinstance(prepare,functools.partial) or prepare.func is not old.cuda_actor_prepare
            or prepare.args!=(stream,) or prepare.keywords not in (None,{})
            or getattr(actor,'closed',True) or getattr(actor,'error',None) is not None
            or not actor.worker.is_alive()):
        raise RuntimeError('No-clone reference queue requires the sealed bounded CUDA-event actor')


class NoCloneObserverV2(old.NoCloneObserver):
    def __enter__(self):
        self.source_receipt,self._dispatch_proof=audit_model_v2(
            self.model,self.spec,self.modules,revision=self.revision,torch=self.torch)
        device=getattr(self.prediction_stream,'device',None)
        if device is None or device.type!='cuda' or device.index not in (None,0):
            raise RuntimeError('Prediction stream must target the reviewed CUDA device')
        _actor_contract(self.actor,self.prediction_stream)
        try:
            SingleDecodeObserver.__enter__(self)
            self._expected_hooks=old._hook_snapshot(self.model)
            return self
        except BaseException:
            SingleDecodeObserver.__exit__(self,None,None,None)
            raise

    def _pre(self,module,args,kwargs):
        _actor_contract(self.actor,self.prediction_stream)
        check_dispatch_unchanged(self.model,self._dispatch_proof)
        return super()._pre(module,args,kwargs)
