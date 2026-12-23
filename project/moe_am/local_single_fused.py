"""Optional fused full-candidate matching for single local-layer prediction.

The Triton backend fuses query centering/normalization, full two-key cosine
scoring, masks, and block-local argmax; a second kernel performs the global
argmax with coordinate-rank tie breaking. It never prunes candidates. An
explicit Torch implementation is available on CPU or when Triton is absent.

No model hooks, Gate, CPU ID delivery, platform service, or native forward are
owned here. The caller must construct truthful masks and establish stream
dependencies. GPU/NumPy reduction order may differ, so candidate, residual,
Top-K and score differences require a separate real-trajectory audit.

Triton compiles and caches kernels on first use. Cold compilation latency,
compiler caches, temporary workspace, GPU allocation/reservation and actual
peak must be measured; this module makes no speed or memory-free claim.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math

from .local_single_device import LayerRows, normalize_projected, _check_layer


@dataclass(frozen=True)
class Match:
    area: object                 # device scalar: -1 fallback, 0 offline, 1 online
    index: object                # device scalar within the selected area
    score: object                # device FP32 scalar
    valid_candidates: object     # device int64, independent of query validity
    reason: object               # 0 success, 1 zero q, 2 nonfinite q, 3/4 no candidate
    query_keys: object           # [2,E], retained only until current token commits
    query_valid: object          # [2] device bool
    query_zero: object           # [2] device bool
    backend: str
    fallback_reason: str | None  # backend fallback, not prediction fallback
    temporary_bytes: int | None  # explicit output/scratch only; excludes allocator/JIT


@dataclass(frozen=True)
class Projection:
    scores: object              # [2,E] FP32 device tensor
    backend: str
    fallback_reason: str | None
    temporary_bytes: int | None  # excludes allocator/JIT and input weights


def _inputs(offline, online, allowed, offline_rank, online_rank, completed,
            offline_allowed_count, query):
    import torch
    if not isinstance(offline, LayerRows) or not isinstance(online, LayerRows):
        raise ValueError('Both candidate areas must be LayerRows')
    if query.ndim != 2 or query.shape[0] != 2 or query.dtype != torch.float32 or not query.is_contiguous():
        raise ValueError('Query must be a contiguous two-row FP32 device tensor')
    n, e = offline.attention_key.shape
    capacity = online.attention_key.shape[0]
    device, hidden = query.device, offline.attention_value.shape[1]
    _check_layer(offline, n, device, e, hidden)
    _check_layer(online, capacity, device, e, hidden)
    if query.shape[1] != e or capacity < 1 or type(completed) is not int or not 0 <= completed <= capacity:
        raise ValueError('Invalid expert dimension, online capacity or causal cutoff')
    if type(offline_allowed_count) is not int or not 0 <= offline_allowed_count <= n:
        raise ValueError('Offline count must be provided from host-side request metadata')
    for x, size, dtype in ((allowed,n,torch.bool), (offline_rank,n,torch.int64),
                           (online_rank,capacity,torch.int64)):
        if x.shape != (size,) or x.dtype != dtype or x.device != device or not x.is_contiguous():
            raise ValueError('Incorrect eligibility mask or coordinate-rank tensor')
    for rows in (offline, online):
        for name in ('attention_key','old_moe_key','attention_valid','old_moe_valid',
                     'attention_value_valid','moe_value_valid'):
            if not getattr(rows,name).is_contiguous():
                raise ValueError('Fused input keys and validity masks must be contiguous')
    return n, capacity, e, device


def _torch_match(offline, online, allowed, offline_rank, online_rank,
                 completed, offline_allowed_count, query, fallback):
    import torch
    q, q_valid, q_zero = normalize_projected(query)
    device = query.device
    neg = torch.tensor(float('-inf'), dtype=torch.float32, device=device)

    def scan(rows, eligible, rank):
        valid = (eligible & rows.attention_valid & rows.old_moe_valid &
                 rows.attention_value_valid & rows.moe_value_valid)
        scores = .5 * ((rows.attention_key @ q[0]) + (rows.old_moe_key @ q[1]))
        scores = torch.where(valid & torch.isfinite(scores) & q_valid.all(), scores, neg)
        best, index = torch.max(scores, dim=0)
        best_rank = rank.index_select(0, index.reshape(1)).reshape(())
        return best, index, best_rank, valid.sum()

    online_eligible = ((torch.arange(online.attention_key.shape[0], device=device) >= 1) &
                       (torch.arange(online.attention_key.shape[0], device=device) < completed))
    son, ion, ron, count = scan(online, online_eligible, online_rank)
    if offline.attention_key.shape[0]:
        soff, ioff, roff, count_off = scan(offline, allowed, offline_rank)
        take_off = (soff > son) | ((soff == son) & (roff < ron))
        score = torch.where(take_off, soff, son)
        index = torch.where(take_off, ioff, ion)
        count = count + count_off
    else:
        take_off = torch.zeros((),dtype=torch.bool,device=device)
        score, index = son, ion
    raw = offline_allowed_count + max(0, completed-1)
    reason = torch.where(~q_valid[0], torch.where(q_zero[0], 1, 2),
             torch.where(~q_valid[1], torch.where(q_zero[1], 1, 2),
             torch.where(~torch.isfinite(score), 3 if raw == 0 else 4, 0)))
    area = torch.where(reason == 0, torch.where(take_off, 0, 1), -1)
    index = torch.where(reason == 0, index, -1)
    # Torch operator temporaries are allocator-managed and cannot be inferred
    # from these outputs; report None instead of understating them as zero.
    return Match(area,index,score,count,reason,q,q_valid,q_zero,'torch',fallback,None)


_KERNELS = None


def _triton_kernels():
    global _KERNELS, triton, tl
    if _KERNELS is not None:
        return _KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def finite(x):
        return (x == x) & (tl.abs(x) != float('inf'))

    # The online cutoff changes every token. Do not compile a new kernel for
    # each value or specialize by its divisibility/alignment.
    @triton.jit(do_not_specialize=['COMPLETED'])
    def partial(AO, MO, VAO, VMO, VAVO, VMVO, ALLOWED, RO,
                AN, MN, VAN, VMN, VAVN, VMVN, RN, QUERY,
                PS, PR, PI, PC, QOUT, QVALID, QZERO,
                NO: tl.constexpr, NN: tl.constexpr, COMPLETED,
                E: tl.constexpr, BN: tl.constexpr, BE: tl.constexpr):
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

    # RAW depends on request exclusion and token position, not kernel shape.
    @triton.jit(do_not_specialize=['RAW'])
    def reduce(PS, PR, PI, PC, QVALID, QZERO, AREA, INDEX, SCORE, COUNT, REASON,
               BLOCKS: tl.constexpr, RED: tl.constexpr, NO: tl.constexpr, RAW):
        i = tl.arange(0,RED); mask = i < BLOCKS
        scores = tl.load(PS+i,mask=mask,other=float('-inf'))
        ranks = tl.load(PR+i,mask=mask,other=9223372036854775807)
        indices = tl.load(PI+i,mask=mask,other=2147483647)
        counts = tl.load(PC+i,mask=mask,other=0)
        best = tl.max(scores,0)
        best_rank = tl.min(tl.where(scores==best,ranks,9223372036854775807),0)
        best_idx = tl.min(tl.where((scores==best)&(ranks==best_rank),indices,2147483647),0)
        v0 = tl.load(QVALID); v1 = tl.load(QVALID+1)
        z0 = tl.load(QZERO); z1 = tl.load(QZERO+1)
        reason = tl.where(~v0,tl.where(z0,1,2),tl.where(~v1,tl.where(z1,1,2),
                 tl.where(~finite(best),tl.where(RAW==0,3,4),0)))
        area = tl.where(reason==0,tl.where(best_idx<NO,0,1),-1)
        ix = tl.where(reason==0,tl.where(best_idx<NO,best_idx,best_idx-NO),-1)
        tl.store(AREA,area); tl.store(INDEX,ix); tl.store(SCORE,best)
        tl.store(COUNT,tl.sum(counts,0)); tl.store(REASON,reason)

    @triton.jit
    def project_two(A, M, GAMMA, WEIGHT, OUT,
                    H: tl.constexpr, E: tl.constexpr, BH: tl.constexpr):
        # The target gate has E independent rows. Weight, gamma and branch
        # are converted per loaded value; no E*H FP32 weight tensor is made.
        expert = tl.program_id(0)
        col = tl.arange(0,BH)
        gamma = tl.load(GAMMA+col,mask=col<H,other=0.).to(tl.float32)
        w = tl.load(WEIGHT+expert*H+col,mask=col<H,other=0.).to(tl.float32)
        a = tl.load(A+col,mask=col<H,other=0.).to(tl.float32)
        m = tl.load(M+col,mask=col<H,other=0.).to(tl.float32)
        # Numeric reduction/FMA order can differ from FP32 F.linear. Audit
        # candidate, BF16 state and Top-K on actual trajectories.
        tl.store(OUT+expert,tl.sum((a*gamma)*w,0))
        tl.store(OUT+E+expert,tl.sum((m*gamma)*w,0))

    _KERNELS = (partial,reduce,project_two)
    return _KERNELS


def match(offline, online, allowed, offline_rank, online_rank, completed,
          offline_allowed_count, query, *, backend='auto'):
    """Return asynchronous GPU/CPU match; no candidate ID leaves the device.

    ``offline_rank``/``online_rank`` must encode (request ID, decode step)
    lexicographic order. ``allowed`` is the request's leave-self/group-out
    mask; online rows only become visible for 1 <= u < completed. Input keys
    must already be centered/normalized; query contains *raw* projections.
    No hidden copy, ANN, pruning, quantization or candidate-size change.
    """
    import torch
    n, capacity, e, device = _inputs(offline,online,allowed,offline_rank,online_rank,
                                    completed,offline_allowed_count,query)
    if backend not in ('auto','torch','triton'):
        raise ValueError('Backend must be auto, torch or triton')
    available = importlib.util.find_spec('triton') is not None
    if backend == 'triton' and (device.type != 'cuda' or not available):
        raise RuntimeError('Triton CUDA backend unavailable; explicit triton request is not silently downgraded')
    if backend == 'torch' or device.type != 'cuda' or not available:
        why = None if backend == 'torch' else ('non-CUDA device' if device.type != 'cuda' else 'Triton not installed')
        return _torch_match(offline,online,allowed,offline_rank,online_rank,completed,offline_allowed_count,query,why)
    partial, reduce, _ = _triton_kernels()
    be = triton.next_power_of_2(e)
    # Bound intermediate block size as E varies; powers of two are required.
    bn = triton.next_power_of_2(max(1, min(32, 16384 // be)))
    blocks = triton.cdiv(n+capacity,bn)
    ps = torch.empty((blocks,),dtype=torch.float32,device=device)
    pr = torch.empty((blocks,),dtype=torch.int64,device=device)
    pi = torch.empty((blocks,),dtype=torch.int32,device=device)
    pc = torch.empty((blocks,),dtype=torch.int32,device=device)
    q = torch.empty_like(query)
    qv = torch.empty((2,),dtype=torch.bool,device=device)
    qz = torch.empty((2,),dtype=torch.bool,device=device)
    area = torch.empty((),dtype=torch.int64,device=device)
    index = torch.empty((),dtype=torch.int64,device=device)
    score = torch.empty((),dtype=torch.float32,device=device)
    count = torch.empty((),dtype=torch.int64,device=device)
    reason = torch.empty((),dtype=torch.int64,device=device)
    partial[(blocks,)](offline.attention_key,offline.old_moe_key,offline.attention_valid,
        offline.old_moe_valid,offline.attention_value_valid,offline.moe_value_valid,allowed,offline_rank,
        online.attention_key,online.old_moe_key,online.attention_valid,online.old_moe_valid,
        online.attention_value_valid,online.moe_value_valid,online_rank,query,
        ps,pr,pi,pc,q,qv,qz,NO=n,NN=capacity,COMPLETED=completed,E=e,BN=bn,BE=be,num_warps=4)
    reduce[(1,)](ps,pr,pi,pc,qv,qz,area,index,score,count,reason,
        BLOCKS=blocks,RED=triton.next_power_of_2(blocks),NO=n,
        RAW=offline_allowed_count+max(0,completed-1),num_warps=4)
    tensors = (ps,pr,pi,pc,q,qv,qz,area,index,score,count,reason)
    used = sum(x.numel()*x.element_size() for x in tensors)
    return Match(area,index,score,count,reason,q,qv,qz,'triton',None,used)


def project_two(attention, old_moe, gamma, weight, *, backend='auto'):
    """Project two already-revealed vectors using native target Gate weights.

    Query is W_l (gamma_l * vector) in FP32. Triton converts BF16 inputs and
    weights *inside* the kernel, without a persistent or per-call full FP32 W
    copy. This is a projection for matching, not the native RMSNorm/Gate used
    to select predicted experts. CPU/Torch is a clearly reported fallback.
    """
    import torch
    import torch.nn.functional as F
    if backend not in ('auto','torch','triton'):
        raise ValueError('Backend must be auto, torch or triton')
    if (attention.ndim != 1 or old_moe.shape != attention.shape or gamma.shape != attention.shape
            or weight.ndim != 2 or weight.shape[1] != attention.numel() or not weight.shape[0]
            or attention.device != old_moe.device or gamma.device != attention.device
            or weight.device != attention.device or not all(x.is_contiguous() for x in (attention,old_moe,gamma,weight))
            or any(x.dtype not in (torch.bfloat16,torch.float16,torch.float32) for x in (attention,old_moe,gamma,weight))):
        raise ValueError('Projection inputs must be contiguous compatible FP16/BF16/FP32 tensors on one device')
    available = importlib.util.find_spec('triton') is not None
    if backend == 'triton' and (attention.device.type != 'cuda' or not available):
        raise RuntimeError('Triton CUDA backend unavailable; explicit triton request is not silently downgraded')
    if backend == 'torch' or attention.device.type != 'cuda' or not available:
        why = None if backend == 'torch' else ('non-CUDA device' if attention.device.type != 'cuda' else 'Triton not installed')
        x = torch.stack((attention,old_moe)).to(torch.float32)
        scores = F.linear(x*gamma.to(torch.float32),weight.to(torch.float32))
        return Projection(scores,'torch',why,None)
    _, _, kernel = _triton_kernels()
    experts, hidden = weight.shape
    out = torch.empty((2,experts),dtype=torch.float32,device=attention.device)
    kernel[(experts,)](attention,old_moe,gamma,weight,out,H=hidden,E=experts,
                       BH=triton.next_power_of_2(hidden),num_warps=4)
    return Projection(out,'triton',None,out.numel()*out.element_size())


def match_raw(offline, online, allowed, offline_rank, online_rank, completed,
              offline_allowed_count, attention, old_moe, gamma, weight, *, backend='auto'):
    """Project real earlier branches then match; no target future is read."""
    projection = project_two(attention,old_moe,gamma,weight,backend=backend)
    found = match(offline,online,allowed,offline_rank,online_rank,completed,
                  offline_allowed_count,projection.scores,backend=backend)
    return projection, found


def compare_audit(reference, candidate):
    """Compare pre-materialized CPU audit records, never called in hot path.

    Entries can include candidate, fallback_reason, score, state_sha256,
    expert_ids and normalized_key. Exact score/keys equality is *not* assumed.
    State SHA is meaningful only when both sides hash the same native BF16
    representation; expert IDs are compared as unordered Top-K sets.
    """
    def maxdiff(left,right):
        if left is None or right is None or len(left) != len(right):
            return None
        differences = [abs(float(a)-float(b)) for a,b in zip(left,right)]
        return max(differences,default=0.) if all(math.isfinite(x) for x in differences) else None
    a, b = reference.get('score'), candidate.get('score')
    score_diff = abs(float(a)-float(b)) if a is not None and b is not None else None
    if score_diff is not None and not math.isfinite(score_diff): score_diff = None
    ids0,ids1=reference.get('expert_ids'),candidate.get('expert_ids')
    return {'candidate_equal':reference.get('candidate')==candidate.get('candidate'),
            'fallback_equal':reference.get('fallback_reason')==candidate.get('fallback_reason'),
            'score_abs_difference':score_diff,
            'normalized_key_max_abs_difference':maxdiff(reference.get('normalized_key'),candidate.get('normalized_key')),
            'bf16_state_sha_equal':None if reference.get('state_sha256') is None or candidate.get('state_sha256') is None
                                    else reference['state_sha256']==candidate['state_sha256'],
            'topk_set_equal':None if ids0 is None or ids1 is None else set(ids0)==set(ids1)}
