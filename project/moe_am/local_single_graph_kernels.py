"""Graph-replay variants of reviewed Triton scorer and final-state kernels.

Only the dynamic COMPLETED/RAW host scalars are replaced by pointers to
single-element CUDA int32 tensors, loaded on-device at every kernel launch.
The caller owns and validates tensor dtype, shape, lifetime, ordering and the
causal cutoff; a reused fixed address alone does not establish synchronization.
No GPU work is performed on import. The project_two kernel remains in
local_single_fused and is deliberately not copied here.

Numerical equivalence and graph replay remain subject to independent real GPU
audit; importing this module does not constitute an equivalence claim.
"""
from __future__ import annotations

_KERNELS = None


def kernels():
    """Return (partial, final); caller must pass COMPLETED_PTR and RAW_PTR.

    Their position matches the former COMPLETED and RAW kernel parameters.
    Both pointers must refer to initialized, live, single-element int32 CUDA
    buffers on the same device; update them with correct stream dependencies.
    """
    global _KERNELS, triton, tl
    if _KERNELS is not None:
        return _KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def finite(x):
        return (x == x) & (tl.abs(x) != float('inf'))

    @triton.jit
    def partial(AO, MO, VAO, VMO, VAVO, VMVO, ALLOWED, RO,
                AN, MN, VAN, VMN, VAVN, VMVN, RN, QUERY,
                PS, PR, PI, PC, QOUT, QVALID, QZERO,
                NO: tl.constexpr, NN: tl.constexpr, COMPLETED_PTR,
                E: tl.constexpr, BN: tl.constexpr, BE: tl.constexpr):
        COMPLETED = tl.load(COMPLETED_PTR).to(tl.int32)
        block = tl.program_id(0)
        r = block * BN + tl.arange(0, BN)
        col = tl.arange(0, BE)
        is_off, on = r < NO, r - NO
        off_mask = (r < NO) & (r >= 0)
        on_mask = (on >= 0) & (on < NN)
        q0 = tl.load(QUERY + col, mask=col < E, other=0).to(tl.float32)
        q1 = tl.load(QUERY + E + col, mask=col < E, other=0).to(tl.float32)
        f0 = tl.sum(tl.where(col < E, finite(q0).to(tl.int32), 0),0) == E
        f1 = tl.sum(tl.where(col < E, finite(q1).to(tl.int32), 0),0) == E
        c0 = tl.where(col < E, q0 - tl.sum(q0,0)/E, 0.)
        c1 = tl.where(col < E, q1 - tl.sum(q1,0)/E, 0.)
        n0 = tl.sqrt(tl.sum(c0*c0,0)); n1 = tl.sqrt(tl.sum(c1*c1,0))
        f0 = f0 & finite(n0); f1 = f1 & finite(n1)
        zero0 = f0 & (n0 == 0.); zero1 = f1 & (n1 == 0.)
        v0 = f0 & ~zero0; v1 = f1 & ~zero1
        q0n = tl.where(v0, c0/tl.where(v0,n0,1.), 0.)
        q1n = tl.where(v1, c1/tl.where(v1,n1,1.), 0.)
        if block == 0:
            tl.store(QOUT+col,q0n,mask=col<E)
            tl.store(QOUT+E+col,q1n,mask=col<E)
            tl.store(QVALID+0,v0); tl.store(QVALID+1,v1)
            tl.store(QZERO+0,zero0); tl.store(QZERO+1,zero1)
        va_o = tl.load(VAO+r,mask=off_mask,other=0).to(tl.int1)
        vm_o = tl.load(VMO+r,mask=off_mask,other=0).to(tl.int1)
        vav_o = tl.load(VAVO+r,mask=off_mask,other=0).to(tl.int1)
        vmv_o = tl.load(VMVO+r,mask=off_mask,other=0).to(tl.int1)
        allow_o = tl.load(ALLOWED+r,mask=off_mask,other=0).to(tl.int1)
        va_n = tl.load(VAN+on,mask=on_mask,other=0).to(tl.int1)
        vm_n = tl.load(VMN+on,mask=on_mask,other=0).to(tl.int1)
        vav_n = tl.load(VAVN+on,mask=on_mask,other=0).to(tl.int1)
        vmv_n = tl.load(VMVN+on,mask=on_mask,other=0).to(tl.int1)
        valid_o = off_mask & va_o & vm_o & vav_o & vmv_o & allow_o
        valid_n = on_mask & va_n & vm_n & vav_n & vmv_n & (on >= 1) & (on < COMPLETED)
        valid = tl.where(is_off,valid_o,valid_n)
        em = col[None,:] < E
        ao = tl.load(AO+r[:,None]*E+col[None,:],mask=off_mask[:,None]&em,other=0.)
        mo = tl.load(MO+r[:,None]*E+col[None,:],mask=off_mask[:,None]&em,other=0.)
        an = tl.load(AN+on[:,None]*E+col[None,:],mask=on_mask[:,None]&em,other=0.)
        mn = tl.load(MN+on[:,None]*E+col[None,:],mask=on_mask[:,None]&em,other=0.)
        ak = tl.where(is_off[:,None],ao,an); mk = tl.where(is_off[:,None],mo,mn)
        score = .5*(tl.sum(ak*q0n[None,:],1)+tl.sum(mk*q1n[None,:],1))
        score = tl.where(valid & v0 & v1 & finite(score),score,float('-inf'))
        rank_o = tl.load(RO+r,mask=off_mask,other=9223372036854775807)
        rank_n = tl.load(RN+on,mask=on_mask,other=9223372036854775807)
        rank = tl.where(is_off,rank_o,rank_n)
        best = tl.max(score,0)
        best_rank = tl.min(tl.where(score == best,rank,9223372036854775807),0)
        best_index = tl.min(tl.where((score == best)&(rank == best_rank),r,2147483647),0)
        tl.store(PS+block,best); tl.store(PR+block,best_rank)
        tl.store(PI+block,best_index); tl.store(PC+block,tl.sum(valid.to(tl.int32),0))

    @triton.jit
    def kernel(PS,PR,PI,PC,QVALID,QZERO, Z,AO,MO,AN,MN,
               STATE,AREA,INDEX,SCORE,COUNT,REASON,
               BLOCKS:tl.constexpr, RED:tl.constexpr, NO:tl.constexpr,
               H:tl.constexpr, BH:tl.constexpr, RAW_PTR):
        RAW = tl.load(RAW_PTR).to(tl.int32)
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

    _KERNELS = (partial, kernel)
    return _KERNELS
