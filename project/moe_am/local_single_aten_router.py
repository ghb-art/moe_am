"""Optional CPU ATen consolidation candidate, explicitly loaded by caller.

No router algebra, dtype, Top-K or residual operation is simplified. Building
and extension placement are the caller's responsibility. This module never
changes the global predictor and never initializes CUDA.
"""
from __future__ import annotations


def native_ids_aten(gate,layer,state,mode,top_k,expert_count,*,backend):
    import torch
    if mode != 'native':
        raise ValueError('Only native-order CPU routing is supported')
    gamma,weight=gate.layers[layer]
    value=torch.as_tensor(state)
    if value.device.type!='cpu' or value.dtype!=torch.bfloat16 or value.numel()!=gamma.numel():
        raise ValueError('Native-order CPU RMSNorm requires one BF16 CPU vector')
    ids=backend.route_ids(gamma,weight,value,gate.epsilon,gate.top_k,gate.routed_scaling_factor)
    ids=ids.reshape(-1).cpu().to(torch.int64)
    if ids.numel()!=top_k:
        raise ValueError('Prediction routing returned invalid Top-K')
    values=[int(x) for x in ids.tolist()]
    if len(set(values))!=top_k or any(x<0 or x>=expert_count for x in values):
        raise ValueError('Prediction routing returned invalid Top-K')
    return values
