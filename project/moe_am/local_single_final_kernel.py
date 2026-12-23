"""Optional fused final reduction + BF16 residual for local prediction.

Uses the previously validated full-candidate Triton partial scorer; a separate
new final kernel chooses the global stable Top-1, gathers historical values,
performs native-order BF16 residual additions and nonfinite fallback. Native
RMSNorm and Gate remain external. No model hook or service is modified.

No performance or bitwise-equivalence claim follows from source inspection.
The GPU implementation requires a guarded, real-trajectory audit. `backend`
selection and all compiler/workspace costs must be recorded by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util

from . import local_single_fused as fused


@dataclass(frozen=True)
class FinalResult:
    state: object
    area: object
    index: object
    reason: object
    score: object
    valid_candidates: object
    query_keys: object
    query_valid: object
    query_zero: object
    backend: str
    fallback_reason: str | None
    temporary_bytes: int | None


_KERNEL = None


def _final_kernel():
    global _KERNEL, triton, tl
    if _KERNEL is not None:return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def finite(x):
        return (x == x) & (tl.abs(x) != float('inf'))

    @triton.jit(do_not_specialize=['RAW'])
    def kernel(PS,PR,PI,PC,QVALID,QZERO, Z,AO,MO,AN,MN,
               STATE,AREA,INDEX,SCORE,COUNT,REASON,
               BLOCKS:tl.constexpr, RED:tl.constexpr, NO:tl.constexpr,
               H:tl.constexpr, BH:tl.constexpr, RAW):
        i=tl.arange(0,RED); mask=i<BLOCKS
        scores=tl.load(PS+i,mask=mask,other=float('-inf'))
        ranks=tl.load(PR+i,mask=mask,other=9223372036854775807)
        indices=tl.load(PI+i,mask=mask,other=2147483647)
        counts=tl.load(PC+i,mask=mask,other=0)
        best=tl.max(scores,0)
        rank=tl.min(tl.where(scores==best,ranks,9223372036854775807),0)
        combined=tl.min(tl.where((scores==best)&(ranks==rank),indices,2147483647),0)
        v0=tl.load(QVALID);v1=tl.load(QVALID+1)
        z0=tl.load(QZERO);z1=tl.load(QZERO+1)
        reason=tl.where(~v0,tl.where(z0,1,2),tl.where(~v1,tl.where(z1,1,2),
               tl.where(~finite(best),tl.where(RAW==0,3,4),0)))
        off=(combined<NO)&(reason==0); on=(combined>=NO)&(reason==0)
        off_i=tl.where(off,combined,0); on_i=tl.where(on,combined-NO,0)
        h=tl.arange(0,BH); hm=h<H
        z=tl.load(Z+h,mask=hm,other=0.).to(tl.float32)
        ao=tl.load(AO+off_i*H+h,mask=hm&off,other=0.).to(tl.float32)
        mo=tl.load(MO+off_i*H+h,mask=hm&off,other=0.).to(tl.float32)
        an=tl.load(AN+on_i*H+h,mask=hm&on,other=0.).to(tl.float32)
        mn=tl.load(MN+on_i*H+h,mask=hm&on,other=0.).to(tl.float32)
        a=tl.where(off,ao,an);m=tl.where(off,mo,mn)
        # Eager PyTorch BF16 has TWO round-to-BF16 operations: z+m, then +a.
        # Explicit casts prevent a fused arithmetic shortcut across them.
        zm=(z+m).to(tl.bfloat16).to(tl.float32)
        proposal=(zm+a).to(tl.bfloat16).to(tl.float32)
        good=tl.sum(tl.where(hm,finite(proposal).to(tl.int32),0),0)==H
        reason=tl.where((reason==0)&~good,5,reason)
        output=tl.where(reason==0,proposal,z).to(tl.bfloat16)
        tl.store(STATE+h,output,mask=hm)
        tl.store(AREA,tl.where(reason==0,tl.where(off,0,1),-1))
        tl.store(INDEX,tl.where(reason==0,tl.where(off,combined,combined-NO),-1))
        tl.store(SCORE,best);tl.store(COUNT,tl.sum(counts,0));tl.store(REASON,reason)

    _KERNEL=kernel
    return kernel


def _compose_torch(match,offline,online,z):
    import torch
    on_idx=torch.where(match.area==1,match.index,0).reshape(1)
    a_on=online.attention_value.index_select(0,on_idx).squeeze(0)
    m_on=online.moe_value.index_select(0,on_idx).squeeze(0)
    if offline.attention_key.shape[0]:
        off_idx=torch.where(match.area==0,match.index,0).reshape(1)
        a_off=offline.attention_value.index_select(0,off_idx).squeeze(0)
        m_off=offline.moe_value.index_select(0,off_idx).squeeze(0)
        a=torch.where(match.area==0,a_off,a_on);m=torch.where(match.area==0,m_off,m_on)
    else:a,m=a_on,m_on
    proposal=(z+m)+a
    reason=torch.where((match.reason==0)&~torch.isfinite(proposal).all(),5,match.reason)
    state=torch.where(reason==0,proposal,z)
    area=torch.where(reason==0,match.area,-1);index=torch.where(reason==0,match.index,-1)
    return FinalResult(state,area,index,reason,match.score,match.valid_candidates,
                       match.query_keys,match.query_valid,match.query_zero,
                       match.backend,match.fallback_reason,None)


def project_match_compose(offline,online,allowed,offline_rank,online_rank,completed,
                          offline_allowed_count,attention,old_moe,gamma,weight,z,*,backend='auto'):
    """Return projection and final state; indices remain device tensors.

    CPU/absent-Triton auto fallback is explicit in the returned backend fields;
    explicit Triton requests never silently downgrade. Matching inputs retain
    the full offline and online areas and their original validity masks.
    """
    import torch
    if backend not in ('auto','torch','triton'):
        raise ValueError('Backend must be auto, torch or triton')
    projection=fused.project_two(attention,old_moe,gamma,weight,backend=backend)
    n,capacity,e,device=fused._inputs(offline,online,allowed,offline_rank,online_rank,
                                     completed,offline_allowed_count,projection.scores)
    h=offline.attention_value.shape[1]
    if z.shape!=(h,) or z.dtype!=torch.bfloat16 or z.device!=device or not z.is_contiguous():
        raise ValueError('z must be a contiguous native BF16 device vector')
    if projection.backend!='triton':
        matched=fused.match(offline,online,allowed,offline_rank,online_rank,completed,
                            offline_allowed_count,projection.scores,backend='torch')
        result=_compose_torch(matched,offline,online,z)
        # Preserve why auto selected CPU Torch rather than suggesting a
        # successful Triton invocation.
        return projection,FinalResult(result.state,result.area,result.index,result.reason,result.score,
            result.valid_candidates,result.query_keys,result.query_valid,result.query_zero,
            result.backend,projection.fallback_reason,result.temporary_bytes)
    partial,_,_=fused._triton_kernels();kernel=_final_kernel()
    be=triton.next_power_of_2(e);bn=triton.next_power_of_2(max(1,min(32,16384//be)))
    blocks=triton.cdiv(n+capacity,bn)
    ps=torch.empty((blocks,),dtype=torch.float32,device=device)
    pr=torch.empty((blocks,),dtype=torch.int64,device=device)
    pi=torch.empty((blocks,),dtype=torch.int32,device=device)
    pc=torch.empty((blocks,),dtype=torch.int32,device=device)
    q=torch.empty_like(projection.scores)
    qv=torch.empty((2,),dtype=torch.bool,device=device);qz=torch.empty((2,),dtype=torch.bool,device=device)
    state=torch.empty_like(z)
    area=torch.empty((),dtype=torch.int64,device=device);index=torch.empty((),dtype=torch.int64,device=device)
    score=torch.empty((),dtype=torch.float32,device=device);count=torch.empty((),dtype=torch.int64,device=device)
    reason=torch.empty((),dtype=torch.int64,device=device)
    partial[(blocks,)](offline.attention_key,offline.old_moe_key,offline.attention_valid,
        offline.old_moe_valid,offline.attention_value_valid,offline.moe_value_valid,allowed,offline_rank,
        online.attention_key,online.old_moe_key,online.attention_valid,online.old_moe_valid,
        online.attention_value_valid,online.moe_value_valid,online_rank,projection.scores,
        ps,pr,pi,pc,q,qv,qz,NO=n,NN=capacity,COMPLETED=completed,E=e,BN=bn,BE=be,num_warps=4)
    kernel[(1,)](ps,pr,pi,pc,qv,qz,z,offline.attention_value,offline.moe_value,
        online.attention_value,online.moe_value,state,area,index,score,count,reason,
        BLOCKS=blocks,RED=triton.next_power_of_2(blocks),NO=n,H=h,BH=triton.next_power_of_2(h),
        RAW=offline_allowed_count+max(0,completed-1),num_warps=4)
    tensors=(ps,pr,pi,pc,q,qv,qz,state,area,index,score,count,reason)
    temporary=sum(x.numel()*x.element_size() for x in tensors)
    return projection,FinalResult(state,area,index,reason,score,count,q,qv,qz,'triton',None,temporary)
