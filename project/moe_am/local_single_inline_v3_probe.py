"""Diagnostic-only native hook ordering and whole-KV comparison for inline v2."""
import math

from .five_core_live import SerialMethodObserver
from .five_core_evaluation import _tensor_sha
from .local_single_inline_v3 import InlinePacketObserver

class State:
    def reset(self):
        self.observer=None; self.cache=[]; self.events={}
    def finish(self, *, enabled, steps):
        if len(self.cache)!=steps+1:
            raise RuntimeError('Incomplete prefill/decode cache audits')
        if not enabled:
            return self.cache, {'passed':None,'reason':'native markers not used for baseline'}
        observer=self.observer
        if observer is None or observer.cache_checks!=steps+1:
            raise RuntimeError('Inline cache checks incomplete')
        import torch
        torch.cuda.synchronize()
        rows=[]
        for step in range(steps):
            for target in range(2,27):
                key=(step,target)
                reference=self.events.get(key,{})
                actual=observer.boundaries[key]
                if set(reference)!={'norm_pre','gate_pre','gate_post'}:
                    raise RuntimeError('Native event marker coverage incomplete')
                spans={
                  'inline_e0_to_native_norm_pre_ms':float(actual['first_trigger'].elapsed_time(reference['norm_pre'])),
                  'inline_gate_to_native_gate_pre_ms':float(actual['target_gate_entry'].elapsed_time(reference['gate_pre'])),
                  'native_gate_post_to_inline_gate_ready_ms':float(reference['gate_post'].elapsed_time(actual['target_gate_ready']))}
                if any(not math.isfinite(v) or v < 0 for v in spans.values()):
                    raise RuntimeError('Inline/native CUDA marker order changed')
                rows.append({'step':step,'target_layer':target,**spans})
        return self.cache, {'passed':True,'events':rows,
          'scope':'same CUDA producer stream; event locations bracket PyTorch module hooks, not identical timestamps'}

state=State()

class ProbedInlineObserver(InlinePacketObserver):
    def __enter__(self):
        if state.observer is not None:raise RuntimeError('Nested inline observers unsupported')
        result=super().__enter__()
        state.observer=self
        return result

class NativeAuditProbe(SerialMethodObserver):
    def _register(self,module,kind,callback,role,layer=None,*,with_kwargs=False):
        if kind=='pre':
            handle=module.register_forward_pre_hook(callback,with_kwargs=with_kwargs)
        else:
            handle=module.register_forward_hook(callback,with_kwargs=with_kwargs)
        self.handles.append(handle)
        self._bindings.append((module,kind,handle,callback,role,layer))

    def validate_hook_bindings(self):
        expected={('root_pre',None),('root_post',None),('cache',None)}
        expected |= {(role,layer) for layer in range(27) for role in ('attention','moe')}
        expected |= {(role,layer) for layer in range(1,27) for role in ('norm_pre','norm_post','gate')}
        if state.observer is not None:
            expected |= {(role,layer) for layer in range(2,27) for role in ('mark_norm','mark_gate_pre','mark_gate_post')}
        if len(self._bindings)!=len(expected) or {(r,l) for _,_,_,_,r,l in self._bindings}!=expected:
            raise RuntimeError('Diagnostic role/layer coverage differs')
        for module,kind,handle,callback,role,layer in self._bindings:
            if role in ('root_pre','root_post','cache'):
                expected_module=self.model
            elif role=='attention':expected_module=self.modules[layer][1]
            elif role=='moe':expected_module=self.modules[layer][2]
            elif role in ('norm_pre','norm_post'):expected_module=self.modules[layer][3]
            elif role=='gate':expected_module=self.modules[layer][2].gate
            elif role=='mark_norm':expected_module=self.modules[layer-1][3]
            else:expected_module=self.modules[layer][2].gate
            expected_kind='pre' if role in ('root_pre','norm_pre','mark_norm','mark_gate_pre') else 'post'
            hooks=module._forward_pre_hooks if kind=='pre' else module._forward_hooks
            if module is not expected_module or kind!=expected_kind or hooks.get(handle.id) is not callback:
                raise RuntimeError('Diagnostic callback attached at wrong module or hook type')
            if layer is not None:
                fn=getattr(callback,'__func__',callback)
                free=dict(zip(fn.__code__.co_freevars,fn.__closure__ or ()))
                name='target' if role.startswith('mark_') else 'layer'
                if name not in free or free[name].cell_contents!=layer:
                    raise RuntimeError('Diagnostic callback layer differs')

    def __enter__(self):
        # Install one-by-one, so a partial registration is always reversible.
        self.handles=[];self._bindings=[]
        try:
            self._register(self.model,'pre',self.pre,'root_pre',with_kwargs=True)
            self._register(self.model,'post',self.post,'root_post',with_kwargs=True)
            if self.expected_trace is None or self.method != 'pure' or self.probability_capture is not None:
                raise RuntimeError('Only the explicit fixed native trace auditor is supported')
            for layer,(_,attn,mlp,norm) in self.modules.items():
                self._register(attn,'post',self.attention(layer),'attention',layer)
                self._register(mlp,'post',self.moe(layer),'moe',layer)
                if layer >= 1:
                    self._register(norm,'pre',self.norm_pre(layer),'norm_pre',layer,with_kwargs=True)
                    self._register(norm,'post',self.norm_post(layer),'norm_post',layer)
                    self._register(mlp.gate,'post',self.gate(layer),'gate',layer)
            self._register(self.model,'post',self._cache_hook,'cache',with_kwargs=True)
            if state.observer is not None:
                for target in range(2,27):
                    self._register(self.modules[target-1][3],'pre',self._norm_marker(target),'mark_norm',target)
                    self._register(self.modules[target][2].gate,'pre',self._gate_pre_marker(target),'mark_gate_pre',target)
                    self._register(self.modules[target][2].gate,'post',self._gate_post_marker(target),'mark_gate_post',target)
                state.observer.authorize_hooks(state.observer.handles+self.handles, diagnostic_owner=self)
            else:self.validate_hook_bindings()
            return self
        except BaseException as exc:
            errors=[]
            for handle in reversed(self.handles):
                try:handle.remove()
                except BaseException as err:errors.append(err)
            self.handles=[];self._bindings=[]
            if errors:
                self.model._inline_observer_poisoned=True
                if hasattr(exc,'add_note'):exc.add_note('Diagnostic cleanup failed; discard model')
            raise

    def __exit__(self, exc_type, exc, traceback):
        errors=[]
        for handle in reversed(self.handles):
            try:handle.remove()
            except BaseException as err:errors.append(err)
        self.handles=[];self._bindings=[]
        if exc is not None or errors:
            self.model._inline_observer_poisoned=True
        if exc is not None:
            if errors and hasattr(exc,'add_note'):
                exc.add_note('Diagnostic hook cleanup failed; discard model: '
                             + '; '.join(type(e).__name__+': '+str(e) for e in errors))
            return False
        if errors:
            raise RuntimeError('Diagnostic hook cleanup failed; model must not be reused') from errors[0]
        return False

    def _cache_hook(self,module,args,kwargs,output):
        cache=getattr(output,'past_key_values',None)
        layers=getattr(cache,'layers',None)
        if cache is None or layers is None or len(layers)!=27:
            raise RuntimeError('Unsupported native KV cache layout')
        vectors=[]
        for layer in layers:
            keys,values=getattr(layer,'keys',None),getattr(layer,'values',None)
            if keys is None or values is None:raise RuntimeError('Incomplete KV cache')
            vectors.append({'key_shape':list(keys.shape),'key_dtype':str(keys.dtype),'key_sha256':_tensor_sha(keys),
                            'value_shape':list(values.shape),'value_dtype':str(values.dtype),'value_sha256':_tensor_sha(values)})
        state.cache.append({'length':int(cache.get_seq_length()),'layers':vectors})

    def _mark(self,target,name):
        observer=state.observer
        if observer.phase=='decode':
            key=(observer.step,target)
            values=state.events.setdefault(key,{})
            if name in values:raise RuntimeError('Duplicate native marker')
            values[name]=observer._marker()
    def _norm_marker(self,target):
        def hook(module,args): self._mark(target,'norm_pre')
        return hook
    def _gate_pre_marker(self,target):
        def hook(module,args): self._mark(target,'gate_pre')
        return hook
    def _gate_post_marker(self,target):
        def hook(module,args,output): self._mark(target,'gate_post')
        return hook
