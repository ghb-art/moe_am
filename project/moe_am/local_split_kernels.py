"""One-branch exact exhaustive cosine search; no cross-branch score averaging."""
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class BranchMatch:
    area: object
    index: object
    score: object
    count: object
    reason: object
    key: object
    valid: object
    zero: object

_KERNELS=None

def kernels():
    global _KERNELS,triton,tl
    if _KERNELS is not None:return _KERNELS
    import triton
    import triton.language as tl
    @triton.jit
    def finite(x):return (x==x)&(tl.abs(x)!=float('inf'))
    @triton.jit(do_not_specialize=['COMPLETED'])
    def partial(KO,KV,VO,ALLOW,RO, KN,KNV,VN,RN,QUERY,PS,PR,PI,PC,QOUT,QVALID,QZERO,
                NO:tl.constexpr,NN:tl.constexpr,COMPLETED,E:tl.constexpr,BE:tl.constexpr,BN:tl.constexpr):
        block=tl.program_id(0); r=block*BN+tl.arange(0,BN); col=tl.arange(0,BE)
        off=(r>=0)&(r<NO); u=r-NO; on=(u>=0)&(u<NN)
        q=tl.load(QUERY+col,mask=col<E,other=0).to(tl.float32)
        good=tl.sum(tl.where(col<E,finite(q).to(tl.int32),0),0)==E
        c=tl.where(col<E,q-tl.sum(q,0)/E,0.)
        length=tl.sqrt(tl.sum(c*c,0)); good=good&finite(length)
        zero=good&(length==0.); validq=good&~zero
        unit=tl.where(validq,c/tl.where(validq,length,1.),0.)
        if block==0:
            tl.store(QOUT+col,unit,mask=col<E);tl.store(QVALID,validq);tl.store(QZERO,zero)
        valid_off=off&tl.load(KV+r,mask=off,other=0).to(tl.int1)&tl.load(VO+r,mask=off,other=0).to(tl.int1)&tl.load(ALLOW+r,mask=off,other=0).to(tl.int1)
        valid_on=on&tl.load(KNV+u,mask=on,other=0).to(tl.int1)&tl.load(VN+u,mask=on,other=0).to(tl.int1)&(u>=1)&(u<COMPLETED)
        valid=tl.where(off,valid_off,valid_on)
        ko=tl.load(KO+r[:,None]*E+col[None,:],mask=off[:,None]&(col[None,:]<E),other=0.)
        kn=tl.load(KN+u[:,None]*E+col[None,:],mask=on[:,None]&(col[None,:]<E),other=0.)
        key=tl.where(off[:,None],ko,kn)
        score=tl.sum(key*unit[None,:],1)
        score=tl.where(valid&validq&finite(score),score,float('-inf'))
        rank=tl.where(off,tl.load(RO+r,mask=off,other=9223372036854775807),tl.load(RN+u,mask=on,other=9223372036854775807))
        best=tl.max(score,0);br=tl.min(tl.where(score==best,rank,9223372036854775807),0)
        ix=tl.min(tl.where((score==best)&(rank==br),r,2147483647),0)
        tl.store(PS+block,best);tl.store(PR+block,br);tl.store(PI+block,ix);tl.store(PC+block,tl.sum(valid.to(tl.int32),0))
    @triton.jit(do_not_specialize=['RAW'])
    def final(PS,PR,PI,PC,QV,QZ,AREA,INDEX,SCORE,COUNT,REASON,
              BLOCKS:tl.constexpr,RED:tl.constexpr,NO:tl.constexpr,RAW):
        i=tl.arange(0,RED);mask=i<BLOCKS
        scores=tl.load(PS+i,mask=mask,other=float('-inf'));ranks=tl.load(PR+i,mask=mask,other=9223372036854775807)
        ix=tl.load(PI+i,mask=mask,other=2147483647); counts=tl.load(PC+i,mask=mask,other=0)
        best=tl.max(scores,0);rank=tl.min(tl.where(scores==best,ranks,9223372036854775807),0)
        selected=tl.min(tl.where((scores==best)&(ranks==rank),ix,2147483647),0)
        v=tl.load(QV);z=tl.load(QZ)
        reason=tl.where(~v,tl.where(z,1,2),tl.where(~finite(best),tl.where(RAW==0,3,4),0))
        tl.store(AREA,tl.where(reason==0,tl.where(selected<NO,0,1),-1))
        tl.store(INDEX,tl.where(reason==0,tl.where(selected<NO,selected,selected-NO),-1))
        tl.store(SCORE,best);tl.store(COUNT,tl.sum(counts,0));tl.store(REASON,reason)
    _KERNELS=(partial,final);return _KERNELS

def match_branch(offline,online,allowed,offline_rank,online_rank,completed,allowed_count,query,branch,*,backend='triton'):
    import torch
    from .local_single_device import normalize_projected
    if branch not in ('a','m') or backend not in ('triton','torch'):raise ValueError('Invalid search mode')
    if query.ndim!=1 or query.dtype!=torch.float32:raise ValueError('Expected one raw FP32 expert score vector')
    key='attention_key' if branch=='a' else 'old_moe_key'
    kv='attention_valid' if branch=='a' else 'old_moe_valid'
    vv='attention_value_valid' if branch=='a' else 'moe_value_valid'
    ko,kn=getattr(offline,key),getattr(online,key);n,e=ko.shape;cap=kn.shape[0];device=query.device
    if not 0<=completed<=cap or not 0<=allowed_count<=n:raise ValueError('Invalid causal cutoff')
    raw=allowed_count+max(0,completed-1)
    if backend=='torch':
        q,v,z=normalize_projected(query.reshape(1,-1));q,v,z=q[0],v[0],z[0]
        pos=torch.arange(cap,device=device)
        def scan(rows,eligible,ranks):
            valid=eligible&getattr(rows,kv)&getattr(rows,vv)
            score=torch.sum(getattr(rows,key)*q[None,:],dim=1)
            score=torch.where(valid&v&torch.isfinite(score),score,float('-inf'))
            if not len(score):return torch.tensor(float('-inf'),device=device),torch.tensor(0,device=device),torch.tensor(2**63-1,device=device),valid.sum()
            best=score.max(); candidates=torch.where(score==best,ranks,torch.iinfo(torch.int64).max)
            rank=candidates.min();ix=torch.where((score==best)&(ranks==rank),torch.arange(len(score),device=device),len(score)).min()
            return best,ix,rank,valid.sum()
        on,oni,onr,nc=scan(online,(pos>=1)&(pos<completed),online_rank)
        off,ofi,ofr,oc=scan(offline,allowed,offline_rank)
        take=(off>on)|((off==on)&(ofr<onr));score=torch.where(take,off,on)
        reason=torch.where(~v,torch.where(z,1,2),torch.where(~torch.isfinite(score),3 if raw==0 else 4,0))
        area=torch.where(reason==0,torch.where(take,0,1),-1);ix=torch.where(reason==0,torch.where(take,ofi,oni),-1)
        return BranchMatch(area,ix,score,oc+nc,reason,q,v,z)
    if device.type!='cuda':raise ValueError('Explicit CUDA/Triton backend required')
    import triton
    p,f=kernels();bn=triton.next_power_of_2(max(1,min(32,16384//e)));blocks=triton.cdiv(n+cap,bn)
    ps=torch.empty(blocks,dtype=torch.float32,device=device);pr=torch.empty(blocks,dtype=torch.int64,device=device)
    pi=torch.empty(blocks,dtype=torch.int32,device=device);pc=torch.empty_like(pi)
    q=torch.empty(e,dtype=torch.float32,device=device);v=torch.empty((),dtype=torch.bool,device=device);z=torch.empty_like(v)
    area=torch.empty((),dtype=torch.int64,device=device);index=torch.empty_like(area);count=torch.empty_like(area);reason=torch.empty_like(area)
    score=torch.empty((),dtype=torch.float32,device=device)
    p[(blocks,)](ko,getattr(offline,kv),getattr(offline,vv),allowed,offline_rank,
        kn,getattr(online,kv),getattr(online,vv),online_rank,query,
        ps,pr,pi,pc,q,v,z,NO=n,NN=cap,COMPLETED=completed,E=e,BE=triton.next_power_of_2(e),BN=bn,num_warps=4)
    f[(1,)](ps,pr,pi,pc,v,z,area,index,score,count,reason,BLOCKS=blocks,RED=triton.next_power_of_2(blocks),NO=n,RAW=raw,num_warps=4)
    return BranchMatch(area,index,score,count,reason,q,v,z)

def gather_value(offline,online,result,branch):
    import torch
    name='attention_value' if branch=='a' else 'moe_value'
    off,on=getattr(offline,name),getattr(online,name)
    oi=torch.where(result.area==0,result.index,0).reshape(1);ni=torch.where(result.area==1,result.index,0).reshape(1)
    ov=off.index_select(0,oi)[0] if len(off) else torch.zeros_like(on[0])
    nv=on.index_select(0,ni)[0]
    value=torch.where(result.area==0,ov,nv)
    return torch.where(result.reason==0,value,torch.zeros_like(value))

def compose(z,m,a,*,both_failed=False):
    import torch
    proposal=(z+m)+a
    finite=torch.isfinite(proposal).all()
    return torch.where(finite & ~torch.as_tensor(both_failed,device=z.device),proposal,z),~finite
