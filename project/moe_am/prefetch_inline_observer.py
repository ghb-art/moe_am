"""Optional fixed-native decoder callbacks instead of 77 observer hooks.

Only 27 request-owned DecoderLayer.forward bindings change. The pinned native
operators, their order, arguments and results remain bytecode-derived from
the exported installed source. No MoE/Gate/expert forward is patched here.
The original full dispatch checker runs with owned decoder bindings briefly
exposed as native, just like its existing expert-wrapper admission sequence.
"""
from contextlib import contextmanager
from pathlib import Path
from types import CodeType,FunctionType,MethodType
import ast
import copy
import inspect
import threading
import time
import weakref

SOURCE_SHA256='6d0689ec7fe1953718825f6911ae781b107606eb4da46e72d027f43738e3431f'
DEFAULT_SOURCE=Path('/opt/moe/data/results/deepseek_inline_source_cpu_v1/installed_source/modeling_deepseek_v2.py')
CODE_FILENAME=__file__+'<native-operators-inline-callbacks>'


def require(ok,message):
    if not ok:raise RuntimeError(message)


def _dump(node):return ast.dump(node,include_attributes=False)


def derive_forward(original):
    """Insert only aliases/direct callbacks and prove exact reverse AST."""
    require(isinstance(original,ast.FunctionDef) and original.name=='forward'
        and not original.decorator_list,'Expected the exact ordinary native decoder forward')
    require('_moe_inline_' not in ast.unparse(original),'Reserved callback identifiers already present')
    changed=copy.deepcopy(original)
    layer=ast.parse('_moe_inline_layer = self.self_attn.layer_idx').body[0]
    ast.copy_location(layer,changed.body[0]);body=[layer];insertions=[(0,_dump(layer))]
    attention_seen=first_add_seen=mlp_seen=0
    for node in changed.body:
        body.append(node)
        if (isinstance(node,ast.Assign) and isinstance(node.value,ast.Call)
                and isinstance(node.value.func,ast.Attribute) and isinstance(node.value.func.value,ast.Name)
                and node.value.func.value.id=='self' and node.value.func.attr=='self_attn'):
            attention_seen+=1
            added=ast.parse('if _moe_inline_layer >= 1:\n    _moe_inline_a = hidden_states').body[0]
        elif (not first_add_seen and isinstance(node,ast.Assign) and _dump(node)==_dump(ast.parse('hidden_states = residual + hidden_states').body[0])):
            first_add_seen+=1
            added=ast.parse('if _moe_inline_layer >= 1:\n    _moe_inline_attention(self, _moe_inline_a, hidden_states)\n    del _moe_inline_a').body[0]
        elif (isinstance(node,ast.Assign) and isinstance(node.value,ast.Call)
                and isinstance(node.value.func,ast.Attribute) and isinstance(node.value.func.value,ast.Name)
                and node.value.func.value.id=='self' and node.value.func.attr=='mlp'):
            mlp_seen+=1
            added=ast.parse('if _moe_inline_layer < 26:\n    _moe_inline_ffn(self, hidden_states)').body[0]
        else:continue
        ast.copy_location(added,node);body.append(added);insertions.append((len(body)-1,_dump(added)))
    require(attention_seen==first_add_seen==mlp_seen==1,'Native attention/add/MLP insertion points changed')
    changed.body=body;ast.fix_missing_locations(changed)
    restored=copy.deepcopy(changed)
    for index,wanted in reversed(insertions):
        require(_dump(restored.body[index])==wanted,'Inserted callback AST changed during restoration')
        del restored.body[index]
    require(_dump(restored)==_dump(original),'Inline changed original operators/signature/cache/return beyond callbacks')
    return changed


def prepare(source=DEFAULT_SOURCE):
    """Worker-once source/AST compilation, never import or execute model code."""
    from .common import sha_file
    source=Path(source).resolve()
    require(sha_file(source)==SOURCE_SHA256,'Use the exported actual pinned installed DeepSeek source')
    tree=ast.parse(source.read_text());classes=[x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='DeepseekV2DecoderLayer']
    require(len(classes)==1,'Unique actual native decoder class required')
    functions=[x for x in classes[0].body if isinstance(x,ast.FunctionDef) and x.name=='forward']
    require(len(functions)==1,'Unique actual native forward required')
    changed=derive_forward(functions[0]);module=ast.Module(body=[changed],type_ignores=[])
    compiled=compile(module,CODE_FILENAME,'exec',dont_inherit=True)
    codes=[x for x in compiled.co_consts if isinstance(x,CodeType) and x.co_name=='forward']
    require(len(codes)==1 and not codes[0].co_freevars,'Native forward must have no hidden closure')
    return dict(source_path=str(source),source_sha256=SOURCE_SHA256,source_AST_reversion_verified=True,
        forward_code=codes[0],original_forward_AST_sha256=__import__('hashlib').sha256(_dump(functions[0]).encode()).hexdigest(),
        code_only_metadata=True,new_GPU_tensor_storage_bytes=0)


def _prepared(value):
    require(isinstance(value,dict) and value.get('source_sha256')==SOURCE_SHA256
        and value.get('source_AST_reversion_verified') is True and isinstance(value.get('forward_code'),CodeType)
        and value['forward_code'].co_filename==CODE_FILENAME,'Use inline prepare() once before requests')
    return value


def bind_forward(original,prepared,attention_callback,ffn_callback):
    """Create a native-signature function; callbacks hold only weak observers."""
    value=_prepared(prepared)
    environment=dict(original.__globals__,_moe_inline_attention=attention_callback,_moe_inline_ffn=ffn_callback)
    selected=FunctionType(value['forward_code'],environment,'forward',original.__defaults__)
    selected.__kwdefaults__=dict(original.__kwdefaults__ or {})
    selected.__annotations__=dict(original.__annotations__)
    return selected


def register_root_hooks(observer):
    """Keep original model pre/post, omitting only the 77 observer hooks."""
    require(observer.targets==tuple(range(2,27)) and set(observer.modules)==set(range(27)),
        'Inline covers the original 25 one-layer prediction targets only')
    observer.handles=[]
    try:
        observer.handles.append(observer.model.register_forward_pre_hook(observer._pre,with_kwargs=True))
        observer.handles.append(observer.model.register_forward_hook(observer._post,with_kwargs=True))
    except BaseException:
        for handle in observer.handles:handle.remove()
        observer.handles.clear();raise
    return observer


def full_native_check(observer,check,model,proof):
    """Keep every original tracked object; temporarily expose owned natives."""
    require(model is observer.model and threading.get_ident()==observer._inline_owner,
        'Inline native audit has foreign owner/model')
    owned=observer._inline_patched
    require(len(owned)==27 and all(vars(obj).get('forward') is bound for obj,bound in owned),
        'Owned inline decoder binding changed before the original full audit')
    removed=[];error=None
    try:
        for obj,bound in owned:delattr(obj,'forward');removed.append((obj,bound))
        return check(model,proof)
    except BaseException as exc:error=exc;raise
    finally:
        failure=None
        for obj,bound in reversed(removed):
            try:
                require('forward' not in vars(obj),'Foreign decoder override appeared during native audit')
                obj.forward=bound
            except BaseException as exc:
                if failure is None:failure=exc
        if failure is not None:
            model._expert_cache_poisoned=True
            if error is not None:error.add_note('Inline decoder audit restoration failed: '+repr(failure))
            else:raise RuntimeError('Inline decoder audit could not restore owned bindings') from failure


@contextmanager
def installed(ctx,*,prepared,audit=False,enabled=True):
    """Before boundary_scope and inner FusedObserver; between drained requests."""
    if type(enabled) is not bool or type(audit) is not bool:raise ValueError('Explicit inline flags required')
    if not enabled:yield None;return
    from . import cpu_background_actor as background,gamma_13g_dispatch_v2 as dispatch
    from .local_single_async import SingleDecodeObserver
    value=_prepared(prepared);expected_model=ctx.model
    require(not ctx.active and not ctx.background_pool.active,'Install inline observation between requests')
    before_observer,before_init=background.PublishObserver,dispatch.LruDispatchHooks.__init__
    state=dict(source_sha256=SOURCE_SHA256,source_AST_reversion_verified=True,observer_hook_count=None,
        patched_blocks=0,restored=False,drained=False,audit_enabled=audit,
        actual_branch_callbacks=0 if audit else None,actual_trigger_callbacks=0 if audit else None,
        observer_instances=0,full_native_dispatch_check_retained=True,dispatch_wrapper_installed=False,
        native_Gate_cutoff_and_I64_unchanged=True,original_53_inputs_and_27_packets=True,
        original_queue_Event_math_and_history=True,new_GPU_tensor_storage_bytes=0,
        request_shared_forward_functions=1,request_shared_callback_functions=2,request_shared_namespaces=1,
        code_prepared_once=True,callback_owner='weak reference; no model-to-observer callback ownership')
    owner_ref=[None]

    class InlineObserver(before_observer):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self._inline_patched=[];self._inline_dispatch=[];self._inline_owner=threading.get_ident()
            state['observer_instances']+=1;owner_ref[0]=weakref.ref(self)

        def _inline_attention(self,layer,block,attention_output,real_z):
            if self.phase!='decode':return
            key=('a',layer)
            if key in self._branches:raise RuntimeError('Duplicate unpublished branch')
            self._branches[key]=self._hold(self._tensor_output(attention_output))
            if len(self._branches)>2:raise RuntimeError('More than one causal branch pair is pending')
            if audit:state['actual_branch_callbacks']+=1
            if layer==26:return
            target=layer+1
            if target in self._seen_first:raise RuntimeError('Duplicate incremental one-layer trigger')
            self._seen_first.add(target)
            self.boundaries[self.step,target]={'first_trigger_cpu_ns':time.perf_counter_ns()}
            z,zb=self._hold(real_z) if target==2 else (None,0)
            m,a,nb=self._take(target)
            self._submit('predict',layer=target,m=m,a=a,z=z,snapshot_bytes=nb+zb,branch_bytes=nb)
            if audit:state['actual_trigger_callbacks']+=1

        def _inline_ffn(self,layer,block,output):
            if self.phase!='decode':return
            key=('ffn',layer)
            if key in self._branches:raise RuntimeError('Duplicate unpublished branch')
            self._branches[key]=self._hold(self._tensor_output(output))
            if len(self._branches)>2:raise RuntimeError('More than one causal branch pair is pending')
            if audit:state['actual_branch_callbacks']+=1

        def __enter__(self):
            from .common import sha_file
            require(self.model is expected_model and not self.model.training and self.torch.is_inference_mode_enabled(),
                'Inline is limited to the actual eval/inference model')
            old_enter=SingleDecodeObserver.__enter__
            SingleDecodeObserver.__enter__=register_root_hooks
            try:result=super().__enter__()
            finally:SingleDecodeObserver.__enter__=old_enter
            try:
                require(len(self.handles)==2,'Inline unexpectedly retained old observer branch/Gate hooks')
                state['observer_hook_count']=len(self.handles);reference=weakref.ref(self)
                native_forward=type(self.modules[0][0]).forward
                require(sha_file(native_forward.__code__.co_filename)==SOURCE_SHA256,
                    'Actual installed native decoder source changed before inline binding')
                def attention(current,a,z,*,ref=reference):
                    observer=ref();require(observer is not None,'Inline callback observer expired')
                    return observer._inline_attention(current.self_attn.layer_idx,current,a,z)
                def ffn(current,output,*,ref=reference):
                    observer=ref();require(observer is not None,'Inline callback observer expired')
                    return observer._inline_ffn(current.self_attn.layer_idx,current,output)
                selected=bind_forward(native_forward,value,attention,ffn)
                for layer in range(27):
                    block=self.modules[layer][0];original=getattr(type(block),'forward',None)
                    require('forward' not in vars(block) and getattr(block.forward,'__func__',None) is original
                        and original is native_forward
                        and block.self_attn.layer_idx==layer and not block.training
                        and getattr(block,'_compiled_call_impl',None) is None,
                        'Actual native physical decoder/source/forward changed before inline binding')
                    bound=MethodType(selected,block)
                    block.forward=bound;self._inline_patched.append((block,bound))
                state['patched_blocks']=len(self._inline_patched)
                return result
            except BaseException:
                self.__exit__(None,None,None);raise

        def __exit__(self,*args):
            try:return super().__exit__(*args)
            finally:
                failure=None
                for block,bound in reversed(self._inline_patched):
                    if vars(block).get('forward') is bound:delattr(block,'forward')
                    elif failure is None:failure=RuntimeError('Owned inline decoder binding changed during cleanup')
                self._inline_patched.clear()
                for hook_ref,owned,original in self._inline_dispatch:
                    hook=hook_ref()
                    if hook is not None and hook.check is owned:hook.check=original
                self._inline_dispatch.clear()
                state['restored']=failure is None and state['patched_blocks']==27
                if failure is not None:raise failure

    def dispatch_init(current,model,proof,observer,method,**kwargs):
        before_init(current,model,proof,observer,method,**kwargs)
        if model is not expected_model or not isinstance(observer,InlineObserver):return
        original=current.check;reference=weakref.ref(observer)
        def checked(native_model,native_proof):
            owner=reference();require(owner is not None,'Inline dispatch owner expired')
            return full_native_check(owner,original,native_model,native_proof)
        current.check=checked;observer._inline_dispatch.append((weakref.ref(current),checked,original))
        state['dispatch_wrapper_installed']=True

    background.PublishObserver=InlineObserver;dispatch.LruDispatchHooks.__init__=dispatch_init
    try:
        yield state
        observer=None if owner_ref[0] is None else owner_ref[0]()
        actor=ctx.last_gpu_actor
        require(state['observer_instances']==1 and state['restored'] and state['dispatch_wrapper_installed']
            and (observer is None or not observer._inline_patched) and actor is not None
            and actor.closed and not actor.worker.is_alive() and actor.error is None
            and not ctx.active and not ctx.background_pool.active and ctx.arena.request_id is None and not ctx.arena._live,
            'Inline observer/actor/input restoration did not drain')
        if audit:
            steps=actor.residual.last_step+1
            require(state['actual_branch_callbacks']==52*steps and state['actual_trigger_callbacks']==25*steps,
                'Actual inline attention/FFN/one-layer trigger smoke coverage differs')
        state['drained']=True
    finally:
        background.PublishObserver=before_observer;dispatch.LruDispatchHooks.__init__=before_init
