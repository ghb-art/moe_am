"""GPU query projection helpers; equivalence against frozen M1 is mandatory."""
from __future__ import annotations

_NORMALIZE=None


def _kernel():
    global _NORMALIZE
    if _NORMALIZE is not None:return _NORMALIZE
    import triton
    import triton.language as tl

    @triton.jit
    def normalize(QUERY,OUT,VALID,ZERO,E:tl.constexpr,BE:tl.constexpr):
        col=tl.arange(0,BE)
        a=tl.load(QUERY+col,mask=col<E,other=0).to(tl.float32)
        m=tl.load(QUERY+E+col,mask=col<E,other=0).to(tl.float32)
        fa=tl.sum(tl.where(col<E,((a==a)&(tl.abs(a)!=float('inf'))).to(tl.int32),0),0)==E
        fm=tl.sum(tl.where(col<E,((m==m)&(tl.abs(m)!=float('inf'))).to(tl.int32),0),0)==E
        ca=tl.where(col<E,a-tl.sum(a,0)/E,0.)
        cm=tl.where(col<E,m-tl.sum(m,0)/E,0.)
        na=tl.sqrt(tl.sum(ca*ca,0));nm=tl.sqrt(tl.sum(cm*cm,0))
        fa=fa&(na==na)&(tl.abs(na)!=float('inf'));fm=fm&(nm==nm)&(tl.abs(nm)!=float('inf'))
        za=fa&(na==0.);zm=fm&(nm==0.);va=fa&~za;vm=fm&~zm
        qa=tl.where(va,ca/tl.where(va,na,1.),0.)
        qm=tl.where(vm,cm/tl.where(vm,nm,1.),0.)
        tl.store(OUT+col,qa,mask=col<E);tl.store(OUT+E+col,qm,mask=col<E)
        tl.store(VALID,va);tl.store(VALID+1,vm);tl.store(ZERO,za);tl.store(ZERO+1,zm)

    _NORMALIZE=normalize
    return _NORMALIZE


def project_query(attention,previous_m,gamma,gate_weight):
    """Return projected centered keys and masks, without copying to CPU.

    The operation mirrors M1's Triton reduction but no equivalence is assumed:
    callers must compare its actual outputs with the captured M1 Graph.
    """
    import torch
    import triton
    from .local_single_fused import project_two
    # Native hook snapshots have shape [1,1,H]; this is a view, not a copy.
    if not attention.is_contiguous() or not previous_m.is_contiguous():
        raise ValueError('Native query snapshots must be contiguous')
    attention=attention.reshape(-1);previous_m=previous_m.reshape(-1)
    projection=project_two(attention,previous_m,gamma,gate_weight,backend='triton')
    values=projection.scores
    if values.dtype!=torch.float32 or values.ndim!=2 or values.shape[0]!=2:
        raise ValueError('Unexpected projection geometry')
    keys=torch.empty_like(values);valid=torch.empty(2,dtype=torch.bool,device=values.device)
    zero=torch.empty_like(valid)
    _kernel()[(1,)](values,keys,valid,zero,E=values.shape[1],BE=triton.next_power_of_2(values.shape[1]),num_warps=4)
    return keys,valid,zero
