"""CPU ID validation candidate preserving the native routing calculation.

This function does not implement RMSNorm, Gate, softmax or top-k. It preserves
the original flatten/CPU/int64 conversions, validates the six resulting Python
integers and returns them in their original order. It is not wired globally.
"""
from __future__ import annotations


def native_ids_python(gate,layer,state,mode,top_k,expert_count):
    import torch
    ids=gate.route(layer,state,mode).reshape(-1).cpu().to(torch.int64)
    if ids.numel()!=top_k:
        raise ValueError('Prediction routing returned invalid Top-K')
    values=[int(x) for x in ids.tolist()]
    if len(set(values))!=top_k or any(x<0 or x>=expert_count for x in values):
        raise ValueError('Prediction routing returned invalid Top-K')
    return values
