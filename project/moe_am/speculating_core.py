"""Speculating Experts (arXiv2603.19289), native DeepSeek adaptation.

Equations3.1/3.2 and AppendixA; independent of any cache or real forward.
Upstream Apache2.0 b1970f7881129d92448e2f83b0702fea48644b92.
"""


def weighted_default(defaults,ids,weights,dtype):
    # Upstream external/model.py:1230: FP32 sum then cast to residual dtype.
    return (weights.unsqueeze(-1)*defaults[ids]).sum(dim=1).to(dtype)


def quasi(residual,defaults,ids,weights,next_norm):
    return next_norm(residual.reshape(-1,residual.shape[-1])+weighted_default(defaults,ids,weights,residual.dtype))


def estimator_class():
    import torch
    from torch import nn
    class Estimator(nn.Module):
        def __init__(self,hidden=2048,latent=1024,expansion=7,experts=64,layers=27):
            super().__init__()
            self.project=nn.Linear(hidden,latent)
            self.layer=nn.Embedding(layers,latent)
            self.up=nn.Linear(latent,latent*expansion)
            self.down=nn.Linear(latent*expansion,latent)
            self.norm=nn.LayerNorm(latent)
            self.head=nn.Linear(latent,experts)
        def forward(self,x,layer):
            y=self.project(x)+self.layer(layer)
            y=self.norm(y+self.down(torch.nn.functional.silu(self.up(y))))
            return self.head(y)
    return Estimator


def predict_logits(logits,k=6,scale=1.):
    import torch
    probability=logits.float().softmax(-1)
    weights,ids=torch.topk(probability,k=k,dim=-1,sorted=False)
    # Preserve native DeepSeek (no top-k renormalization), unlike Qwen's True.
    return weights*scale,ids


def hybrid_layer(target):return target in (2,3)


def curve_feasible(length,*,fixed_bytes=8_000_000_000,budget=13_000_000_000):
    # Conservative eager-attention FP32 scores + BF16 probabilities and MLA
    # expanded KV, batch1,16heads,27physical layers. No optimistic Flash swap.
    attention=16*length*length*6
    kv=27*length*16*(192+128)*2
    total=fixed_bytes+attention+kv+500_000_000
    return dict(length=length,estimated_peak=total,admitted=total<=budget,
        reason='conservative eager attention and expanded KV footprint')
