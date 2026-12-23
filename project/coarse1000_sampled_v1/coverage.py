"""Whole-pool same-class coverage with tiled GPU FP32 similarities.

Every query and representative is retained, no NxN matrix is allocated.
FP32 similarity / FP64 layer mean is a declared numerical difference from
the original CPU FP64 coverage diagnostic.
"""
from __future__ import annotations

from collections import Counter
import numpy as np

from moe_am.coarse1000_layer1_select import valid_rows
from .sampling import CATEGORIES


def coverage(keys, rows, valid_mask, selected_indices, *, device='cuda', guard=None,
             query_block=256, candidate_block=64, reference=.15):
    import torch
    guard = guard or (lambda:None)
    if not np.isfinite(reference) or not -1 <= reference <= 1: raise ValueError('Invalid reference')
    a,m = np.asarray(keys['a']),np.asarray(keys['m']); layers,n,width=a.shape
    if m.shape != a.shape or a.dtype != np.float32 or m.dtype != np.float32 or len(rows)!=n:
        raise ValueError('Invalid source key geometry')
    original=np.flatnonzero(valid_rows(keys,valid_mask,guard=guard))
    local={int(src):i for i,src in enumerate(original)}
    try: selected=sorted(local[int(src)] for src in selected_indices)
    except KeyError as exc: raise ValueError('Invalid selected source row') from exc
    if not selected or len(set(selected)) != len(selected): raise ValueError('Invalid selected coordinates')
    selected=np.asarray(selected,np.int64);filtered=[rows[i] for i in original];size=len(filtered)
    coords=[(r['request_id'],r['decode_step']) for r in filtered]
    if coords != sorted(set(coords)): raise ValueError('Noncanonical source coordinates')
    category=np.asarray([r['category'] for r in filtered],object)
    groups=[r['document_group'] for r in filtered]; requests=[r['request_id'] for r in filtered]
    if set(category)!=set(CATEGORIES): raise ValueError('Missing class')
    request_categories={}
    for r in filtered:
        rid=r['request_id'];cat=r['category']
        if rid in request_categories and request_categories[rid]!=cat: raise ValueError('Request class changed')
        request_categories[rid]=cat
    requests_per_category=Counter(request_categories.values()); token_counts=Counter(requests)
    request_weights=np.asarray([1/(8*requests_per_category[r['category']]*token_counts[r['request_id']])
                                for r in filtered],np.float64)
    device=torch.device(device)
    if device.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    guard()
    with torch.inference_mode():
        # tensor() copies CPU input, including in CPU-only contract tests.
        ta=torch.tensor(a if size==n else a[:,original,:],dtype=torch.float32,device=device)
        tm=torch.tensor(m if size==n else m[:,original,:],dtype=torch.float32,device=device)
        for x in (ta,tm):
            norm=torch.linalg.vector_norm(x,dim=2,keepdim=True)
            if not bool(torch.isfinite(norm).all().item()) or bool((norm<=0).any().item()):
                raise ValueError('Invalid normalized key')
            x.div_(norm)
        def codes(values):
            mapping={v:i for i,v in enumerate(sorted(set(values)))}
            return torch.tensor([mapping[v] for v in values],dtype=torch.int64,device=device)
        rc,gc,cc=codes(requests),codes(groups),codes(category.tolist())
        joint_best=np.full(size,-np.inf,np.float64);joint_owner=np.full(size,-1,np.int32)
        layer_best=np.full((layers,size),-np.inf,np.float32);layer_owner=np.full((layers,size),-1,np.int32)
        for qs in range(0,size,query_block):
            guard();qe=min(qs+query_block,size);q=qe-qs
            qb=torch.full((q,),-torch.inf,dtype=torch.float64,device=device)
            qo=torch.full((q,),-1,dtype=torch.int64,device=device)
            lb=torch.full((layers,q),-torch.inf,dtype=torch.float32,device=device)
            lo=torch.full((layers,q),-1,dtype=torch.int64,device=device)
            for cs in range(0,len(selected),candidate_block):
                guard();chunk=selected[cs:cs+candidate_block]
                c=torch.as_tensor(chunk,dtype=torch.int64,device=device)
                score=(torch.bmm(ta[:,qs:qe,:],ta.index_select(1,c).transpose(1,2))+
                       torch.bmm(tm[:,qs:qe,:],tm.index_select(1,c).transpose(1,2)))*.5
                legal=((rc[qs:qe,None]!=rc[c][None,:]) & (gc[qs:qe,None]!=gc[c][None,:]) &
                       (cc[qs:qe,None]==cc[c][None,:]))
                joint=score.to(torch.float64).mean(dim=0).masked_fill(~legal,-torch.inf)
                score=score.masked_fill(~legal.unsqueeze(0),-torch.inf)
                v,p=joint.max(dim=1); candidate=c[p]; update=v>qb
                qb=torch.where(update,v,qb);qo=torch.where(update,candidate,qo)
                v,p=score.max(dim=2); candidate=c[p]; update=v>lb
                lb=torch.where(update,v,lb);lo=torch.where(update,candidate,lo)
            joint_best[qs:qe]=qb.cpu().numpy();joint_owner[qs:qe]=qo.cpu().numpy()
            layer_best[:,qs:qe]=lb.cpu().numpy();layer_owner[:,qs:qe]=lo.cpu().numpy()

    def summarize(values,weights,mask):
        idx=np.flatnonzero(mask);valid=idx[np.isfinite(values[idx])];hit=valid[values[valid]>=reference]
        weight=float(weights[idx].sum(dtype=np.float64));vw=float(weights[valid].sum(dtype=np.float64))
        q=np.quantile(values[valid],[.05,.25,.5,.75,.95]) if len(valid) else [None]*5
        return {'total':int(len(idx)),'valid':int(len(valid)),'missing':int(len(idx)-len(valid)),
          'at_or_above_reference':int(len(hit)),'fraction_at_or_above':float(len(hit)/len(idx)) if len(idx) else None,
          'weighted_fraction_at_or_above':float(weights[hit].sum()/weight) if weight else None,
          'mean':float(values[valid].mean(dtype=np.float64)) if len(valid) else None,
          'weighted_mean':float(np.sum(values[valid]*weights[valid],dtype=np.float64)/vw) if vw else None,
          **{k:(None if not len(valid) else float(v)) for k,v in zip(('p05','p25','median','p75','p95'),q)}}

    def usage(owners):
        valid=np.flatnonzero(owners>=0)
        counts=np.bincount(owners[valid],minlength=size)
        masses=np.bincount(owners[valid],weights=request_weights[valid],minlength=size)
        owner_requests={};owner_groups={}
        for i in valid:
            owner=int(owners[i])
            owner_requests.setdefault(owner,set()).add(requests[i])
            owner_groups.setdefault(owner,set()).add(groups[i])
        out=[]
        for owner in selected:
            owner=int(owner)
            out.append({'source_row':int(original[owner]),'assigned_queries':int(counts[owner]),
                        'unique_requests':len(owner_requests.get(owner,())),
                        'unique_groups':len(owner_groups.get(owner,())),
                        'weighted_coverage_mass':float(masses[owner])})
        return out

    low=[{'source_row':int(original[i]),'request_id':coords[i][0],'decode_step':int(coords[i][1]),
          'category':str(category[i]),'document_group':str(groups[i]),
          'similarity':float(joint_best[i]) if np.isfinite(joint_best[i]) else None,
          'representative_source_row':int(original[joint_owner[i]]) if joint_owner[i]>=0 else None}
         for i in range(size) if not np.isfinite(joint_best[i]) or joint_best[i]<reference]
    whole=np.ones(size,bool)
    return {'reference':float(reference),'scope':'same-category, excluding same request and document group',
        'source_count':n,'valid_count':size,'invalid_count':n-size,
        'global_representative':'same representative across all layers',
        'layer_representative':'independent best representative for each layer',
        'numerical_policy':'GPU FP32 normalized cosine, FP64 layer mean; TF32 disabled',
        'overall':summarize(joint_best,request_weights,whole),
        'by_category':{c:summarize(joint_best,request_weights,category==c) for c in sorted(CATEGORIES)},
        'by_layer':[{'layer':i+1,**summarize(layer_best[i],request_weights/layers,whole)} for i in range(layers)],
        'low_coverage':low,'representative_usage':usage(joint_owner),
        'representative_layer_usage':[{'layer':i+1,**r} for i in range(layers) for r in usage(layer_owner[i])]}
