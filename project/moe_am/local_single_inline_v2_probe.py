"""Diagnostic-only native hook ordering and whole-KV comparison for inline v2."""
import math

from .five_core_live import SerialMethodObserver
from .five_core_evaluation import _tensor_sha
from .local_single_inline_v2 import InlinePacketObserver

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
    def __enter__(self):
        result=super().__enter__()
        try:
            self.handles.append(self.model.register_forward_hook(self._cache_hook,with_kwargs=True))
            if state.observer is not None:
                for target in range(2,27):
                    self.handles.append(self.modules[target-1][3].register_forward_pre_hook(self._norm_marker(target)))
                    self.handles.append(self.modules[target][2].gate.register_forward_pre_hook(self._gate_pre_marker(target)))
                    self.handles.append(self.modules[target][2].gate.register_forward_hook(self._gate_post_marker(target)))
                state.observer.authorize_hooks(state.observer.handles+self.handles)
            return result
        except BaseException:
            super().__exit__(None,None,None)
            raise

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
