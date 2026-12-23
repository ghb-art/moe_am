"""Graph matcher exposing each BF16 historical branch for rolling prediction.

The scoring kernel, eligibility mask and stable candidate ordering are reused
from the frozen one-layer implementation. This module is not installed in a
model until a separate real-trajectory equivalence audit has passed.
"""
from __future__ import annotations

from .local_single_graph import SingleLayerGraph

_FINAL = None
_NORMALIZE = None


def final_kernel():
    global _FINAL, triton, tl
    if _FINAL is not None: return _FINAL
    import triton
    import triton.language as tl

    @triton.jit
    def finite(x):
        return (x == x) & (tl.abs(x) != float('inf'))

    @triton.jit
    def final(PS,PR,PI,PC,QVALID,QZERO,Z,AO,MO,AN,MN,TRUE_A,TRUE_M,HAS_A,HAS_M,
              STATE,OUT_A,OUT_M,AREA,INDEX,SCORE,COUNT,REASON,
              BLOCKS:tl.constexpr,RED:tl.constexpr,NO:tl.constexpr,
              H:tl.constexpr,BH:tl.constexpr,RAW_PTR):
        raw=tl.load(RAW_PTR).to(tl.int32)
        i=tl.arange(0,RED);mask=i<BLOCKS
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
               tl.where(~finite(best),tl.where(raw==0,3,4),0)))
        off=(combined<NO)&(reason==0);on=(combined>=NO)&(reason==0)
        oi=tl.where(off,combined,0);ni=tl.where(on,combined-NO,0)
        h=tl.arange(0,BH);hm=h<H
        z=tl.load(Z+h,mask=hm,other=0.).to(tl.float32)
        ao=tl.load(AO+oi*H+h,mask=hm&off,other=0.).to(tl.float32)
        mo=tl.load(MO+oi*H+h,mask=hm&off,other=0.).to(tl.float32)
        an=tl.load(AN+ni*H+h,mask=hm&on,other=0.).to(tl.float32)
        mn=tl.load(MN+ni*H+h,mask=hm&on,other=0.).to(tl.float32)
        pred_a=tl.where(off,ao,an);pred_m=tl.where(off,mo,mn)
        use_a=tl.load(HAS_A);use_m=tl.load(HAS_M)
        true_a=tl.load(TRUE_A+h,mask=hm,other=0.).to(tl.float32)
        true_m=tl.load(TRUE_M+h,mask=hm,other=0.).to(tl.float32)
        a=tl.where(use_a,true_a,pred_a);m=tl.where(use_m,true_m,pred_m)
        proposal=((z+m).to(tl.bfloat16).to(tl.float32)+a).to(tl.bfloat16).to(tl.float32)
        good=tl.sum(tl.where(hm,finite(proposal).to(tl.int32),0),0)==H
        reason=tl.where((reason==0)&~good,5,reason)
        # An invalid match uses zero estimates, but valid true branches still
        # contribute. With no true overrides this is exactly the old fallback.
        keep=(reason==0)|((use_a|use_m)&good)
        output=tl.where(keep,proposal,z).to(tl.bfloat16)
        tl.store(STATE+h,output,mask=hm)
        tl.store(OUT_A+h,tl.where(reason==0,pred_a,0.).to(tl.bfloat16),mask=hm)
        tl.store(OUT_M+h,tl.where(reason==0,pred_m,0.).to(tl.bfloat16),mask=hm)
        tl.store(AREA,tl.where(reason==0,tl.where(off,0,1),-1))
        tl.store(INDEX,tl.where(reason==0,tl.where(off,combined,combined-NO),-1))
        tl.store(SCORE,best);tl.store(COUNT,tl.sum(counts,0));tl.store(REASON,reason)

    _FINAL=final
    return final


def normalize_kernel():
    global _NORMALIZE, triton, tl
    if _NORMALIZE is not None: return _NORMALIZE
    import triton
    import triton.language as tl

    @triton.jit
    def normalize(Q, OUT, VALID, E:tl.constexpr, B:tl.constexpr):
        row=tl.program_id(0);col=tl.arange(0,B);mask=col<E
        q=tl.load(Q+row*E+col,mask=mask,other=0.).to(tl.float32)
        finite=(q==q)&(tl.abs(q)!=float('inf'))
        good=tl.sum(tl.where(mask,finite.to(tl.int32),0),0)==E
        centered=tl.where(mask,q-tl.sum(q,0)/E,0.)
        norm=tl.sqrt(tl.sum(centered*centered,0))
        good=good & (norm==norm) & (tl.abs(norm)!=float('inf')) & (norm!=0.)
        value=tl.where(good,centered/tl.where(good,norm,1.),0.)
        tl.store(OUT+row*E+col,value,mask=mask);tl.store(VALID+row,good)

    _NORMALIZE=normalize
    return normalize


class RollingGraph(SingleLayerGraph):
    """Same target matcher with bounded, explicit real-branch overrides."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        with self.torch.cuda.stream(self.stream):
            self.true_a=self.torch.zeros_like(self.a);self.true_m=self.torch.zeros_like(self.m)
            self.has_a=self.torch.zeros(1,dtype=self.torch.bool,device=self.index.device)
            self.has_m=self.torch.zeros_like(self.has_a)

    def _compute(self):
        import triton
        from . import local_single_fused as fused
        from .local_single_graph_kernels import kernels
        torch=self.torch; layer=self.layer; n=self.n; cap=self.schedule.capacity
        e=self.index.expert_count; off=self.index.layers[layer]; on=self.online
        norm,gate=self.gate.layers[layer]; partial,_=kernels()
        be=triton.next_power_of_2(e);bn=triton.next_power_of_2(max(1,min(32,16384//be)))
        blocks=triton.cdiv(n+cap,bn)
        projection=fused.project_two(self.a,self.m,norm.weight,gate.weight,backend='triton')
        ps=torch.empty(blocks,dtype=torch.float32,device=self.index.device)
        pr=torch.empty(blocks,dtype=torch.int64,device=self.index.device)
        pi=torch.empty(blocks,dtype=torch.int32,device=self.index.device)
        pc=torch.empty_like(pi);q=torch.empty_like(projection.scores)
        qv=torch.empty(2,dtype=torch.bool,device=self.index.device);qz=torch.empty_like(qv)
        state=torch.empty_like(self.z);out_a=torch.empty_like(self.z);out_m=torch.empty_like(self.z)
        area=torch.empty((),dtype=torch.int64,device=self.index.device);index=torch.empty_like(area)
        score=torch.empty((),dtype=torch.float32,device=self.index.device)
        count=torch.empty_like(area);reason=torch.empty_like(area)
        partial[(blocks,)](off.attention_key,off.old_moe_key,off.attention_valid,off.old_moe_valid,
            off.attention_value_valid,off.moe_value_valid,self.allowed,self.offline_rank,
            on.attention_key,on.old_moe_key,on.attention_valid,on.old_moe_valid,
            on.attention_value_valid,on.moe_value_valid,self.online_rank,projection.scores,
            ps,pr,pi,pc,q,qv,qz,NO=n,NN=cap,COMPLETED_PTR=self.completed_d,E=e,BN=bn,BE=be,num_warps=4)
        final_kernel()[(1,)](ps,pr,pi,pc,qv,qz,self.z,off.attention_value,off.moe_value,
            on.attention_value,on.moe_value,self.true_a,self.true_m,self.has_a,self.has_m,
            state,out_a,out_m,area,index,score,count,reason,BLOCKS=blocks,
            RED=triton.next_power_of_2(blocks),NO=n,H=2048,BH=2048,RAW_PTR=self.raw_d,num_warps=4)
        ids=self.gate.native_details(layer,state)[2].detach().reshape(-1)
        return {'ids':ids,'state':state,'ahat':out_a,'mhat':out_m,'area':area,'index':index,
                'reason':reason,'score':score,'valid_candidates':count,'query_keys':q,
                'query_valid':qv,'query_zero':qz}

    def match_pair(self, *, z, query_a, query_m, cutoff, true_a=None, true_m=None):
        """Enqueue a match on the owning stream; returned tensors are graph views."""
        if self.graph is None or self.owner_request is None or type(cutoff) is not int:
            raise ValueError('A captured request graph and integer cutoff are required')
        if not 0<=cutoff<=self.schedule.capacity:
            raise ValueError('History cutoff exceeds online capacity')
        vectors=[z,query_a,query_m]+[x for x in (true_a,true_m) if x is not None]
        for value in vectors:
            if (value.device!=self.index.device or value.dtype!=self.torch.bfloat16
                    or value.numel()!=self.index.hidden or not value.is_contiguous()):
                raise ValueError('Expected contiguous device BF16 branch vectors')
            value.record_stream(self.stream)
        with self.torch.cuda.stream(self.stream):
            self.completed_d.fill_(cutoff);self.raw_d.fill_(self.allowed_count+max(0,cutoff-1))
            self.z.copy_(z.reshape(-1));self.a.copy_(query_a.reshape(-1));self.m.copy_(query_m.reshape(-1))
            self.has_a.fill_(true_a is not None);self.has_m.fill_(true_m is not None)
            if true_a is not None:self.true_a.copy_(true_a.reshape(-1))
            if true_m is not None:self.true_m.copy_(true_m.reshape(-1))
            self.graph.replay()
        return self.out

    def stage_real(self, step, *, query_a, query_m, value_a, value_m):
        """Build online keys from true inputs only after complete-token proof."""
        import triton
        from .local_single_fused import project_two
        from .local_single_fused_stage import stage_into_existing_slot
        if type(step) is not int or not 0<=step<self.schedule.capacity:
            raise ValueError('Invalid true-token history row')
        values=(query_a,query_m,value_a,value_m)
        if any(x.device!=self.index.device or x.dtype!=self.torch.bfloat16 or
               x.numel()!=self.index.hidden or not x.is_contiguous() for x in values):
            raise ValueError('Real history staging requires native device BF16 vectors')
        with self.torch.cuda.stream(self.stream):
            norm,gate=self.gate.layers[self.layer]
            raw=project_two(query_a.reshape(-1),query_m.reshape(-1),norm.weight,gate.weight,backend='triton').scores
            q=self.torch.empty_like(raw);valid=self.torch.empty(2,dtype=self.torch.bool,device=raw.device)
            normalize_kernel()[(2,)](raw,q,valid,E=self.index.expert_count,
                                     B=triton.next_power_of_2(self.index.expert_count),num_warps=4)
            stage_into_existing_slot(self.online,step,q,valid,value_a.reshape(-1),value_m.reshape(-1))
