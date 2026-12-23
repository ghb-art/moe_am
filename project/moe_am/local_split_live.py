"""Read-only native observer extension: dense0 E0 and all 26 routing targets."""
from __future__ import annotations
from .five_core_live import SerialMethodObserver

class SplitObserver(SerialMethodObserver):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.dense_residual_checks=0;self.cache_checks=[];self.prompt_length=None
    def pre(self,module,args,kwargs):
        ids=kwargs.get('input_ids',args[0] if args else None)
        cache=kwargs.get('past_key_values')
        if self.calls==0:
            self.prompt_length=int(ids.shape[1]);expected=0
        else:expected=self.prompt_length+self.calls-1
        if cache is not None:
            n=int(cache.get_seq_length())
            if n!=expected:raise RuntimeError('Native cache did not reset or advance correctly')
            self.cache_checks.append({'forward':self.calls,'length_before':n})
        return super().pre(module,args,kwargs)
    def verify(self,kind,layer,value):
        if kind=='residual' and layer==0:
            if self.expected_trace is not None:
                expected=self.expected_trace['embeddings'][self.step]+self.expected_trace['a'][self.step,0]
                actual=value.detach().reshape(-1).cpu()
                if actual.dtype!=expected.dtype or not self.torch.equal(actual,expected):raise RuntimeError('Real dense0 norm input differs from BF16 e+a0')
                self.dense_residual_checks+=1
            return
        return super().verify(kind,layer,value)
    def embedding(self,module,args,output):
        super().embedding(module,args,output)
        if self._active() and self.predictor is not None:
            self.predictor.reveal('e',0,self.tensor_output(output).detach())
    def attention(self,layer):
        def hook(module,args,output):
            if not self._active():return
            value=self.tensor_output(output).detach();self.verify('a',layer,value)
            if self.predictor is not None:self.predictor.reveal('a',layer,value)
        return hook
    def norm_pre(self,layer):
        if layer!=0:return super().norm_pre(layer)
        def hook(module,args,kwargs):
            if not self._active():return
            z=self.hidden_input(args,kwargs).detach();self.verify('residual',0,z)
            if self.predictor is None:return
            if 1 in self.z or 0 in self.norm_done:raise RuntimeError('Repeated dense0 E0')
            self.z[1]=z;self.boundary_counts['E0']+=1;self._first(1,z)
        return hook
    def moe(self,layer):
        original=super().moe(layer)
        def hook(module,args,output):
            result=original(module,args,output)
            if self._active() and self.predictor is not None and layer==0:
                if self.ready.get(1)!=1:raise RuntimeError('Dense completed before first layer CPU-ready result')
                self.z.pop(1);self.boundary_counts['E3']+=1
            return result
        return hook
    def gate(self,layer):
        original=super().gate(layer)
        def hook(module,args,output):
            if self._active() and self.predictor is not None and layer==1:
                if self.ready.pop(1,None)!=1:raise RuntimeError('Real gate1 preceded predicted CPU-ready IDs')
                self.target_count+=1;self.boundary_counts['E4']+=1
            return original(module,args,output)
        return hook
    def __enter__(self):
        super().__enter__()
        norm=self.modules[0][3]
        self.handles.append(norm.register_forward_pre_hook(self.norm_pre(0),with_kwargs=True))
        if self.expected_trace is not None:self.handles.append(norm.register_forward_hook(self.norm_post(0)))
        # The existing observer deliberately omitted gate1 outside diagnostic.
        if self.expected_trace is None and self.predictor is not None:
            self.handles.append(self.modules[1][2].gate.register_forward_hook(self.gate(1)))
        if self.expected_embeddings is None and self.predictor is not None:
            self.handles.append(self.model.model.embed_tokens.register_forward_hook(self.embedding))
        return self
