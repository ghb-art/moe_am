"""Single-prediction adapter using the experimental final Triton kernel."""
from __future__ import annotations

from .local_single_fused_adapter import FusedHistory, FusedRequest
from .local_single_final_kernel import project_match_compose


class FinalHistory(FusedHistory):
    def for_request(self,record,*,audit=False):
        return FinalRequest(self,record,audit=audit)

    def memory_manifest(self):
        result=super().memory_manifest()
        result['final_kernel_fuses']='global reduction, BF16 value gather, residual and finite fallback'
        return result


class FinalRequest(FusedRequest):
    def first_device(self,layer,z):
        """Submit one causal prediction without waiting for CPU-readable ID."""
        import torch
        inner,history=self.inner,self.bank
        required=(('a',layer-1),('ffn',layer-2))
        if (self.step is None or layer not in history.layers or any(k not in self.current for k in required)
                or inner._active_step!=self.step or layer in inner._predicted_layers):
            raise ValueError('Expected one causal prediction after required real branches')
        z=z.detach().reshape(-1)
        if z.shape!=(history.index.hidden,) or z.dtype!=torch.bfloat16 or z.device!=history.index.device:
            raise ValueError('Prediction residual must be the original device BF16 vector')
        norm,gate=history.gate.layers[layer]
        projection,result=project_match_compose(history.index.layers[layer],inner.online[layer],
            inner.allowed,inner.offline_rank,inner.online_rank,inner.completed,inner.allowed_count,
            self.current[required[0]],self.current[required[1]],norm.weight,gate.weight,z,backend=history.backend)
        if history.backend=='triton' and (projection.backend!='triton' or result.backend!='triton'):
            raise RuntimeError('Explicit Triton request unexpectedly fell back')
        inner._predicted_layers.add(layer)
        inner._query_cache[layer]=(result.query_keys,result.query_valid,result.query_zero)
        ids=history.gate.native_details(layer,result.state)[2].detach().reshape(-1)
        return {'ids_device':ids,'state':result.state,'area':result.area,'index':result.index,
            'reason':result.reason,'match':result,'projection':projection,
            'raw_candidates':inner.allowed_count+max(0,inner.completed-1)}
