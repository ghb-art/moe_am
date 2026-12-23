"""Causal local retrieval, including explicit embedding boundary at layer 1.

No model, native labels or future current-request arrays are held by a request.
Offline identities are shared; only completed online prefixes are searchable.
"""
from __future__ import annotations
from .common import check_lease
from .local_single_device import LayerRows
from .local_split_kernels import match_branch,gather_value,compose

LAYERS=tuple(range(1,27))
REASONS={0:None,1:'zero_query',2:'nonfinite_query',3:'no_history',4:'no_valid_candidate',5:'nonfinite_composed_state'}

def empty_online(torch,capacity,e,h,device):
    key=lambda:torch.zeros((capacity,e),dtype=torch.float32,device=device)
    value=lambda:torch.zeros((capacity,h),dtype=torch.bfloat16,device=device)
    mask=lambda:torch.zeros(capacity,dtype=torch.bool,device=device)
    return LayerRows(key(),key(),value(),value(),mask(),mask(),mask(),mask())

class SplitBank:
    def __init__(self,ctx,records):
        import torch
        from safetensors.torch import load_file
        from .history_evaluation import _normalized_projected
        self.ctx=ctx;self.device=ctx.gpu_history.index.device;self.gate=ctx.graphs_b[2].gate
        self.coordinates=ctx.gpu_history.index.coordinates;self.groups=ctx.gpu_history.index.groups
        self.lease=ctx.lease_path;self.e=64;self.h=2048;self.capacity=64;self.targets=LAYERS
        ordered=sorted(records,key=lambda r:r['id']);chunks_a=[];chunks_e=[];offsets=[];offset=0
        for r in ordered:
            check_lease(self.lease)
            e=load_file(r['sidecar_file'],device='cpu')['embeddings']
            if tuple(e.shape)!=(len(r['a']),2048) or e.dtype!=torch.bfloat16:raise ValueError('Embedding sidecar geometry')
            chunks_e.append(e);chunks_a.append(r['a'][:,0]);offsets.extend(range(offset+1,offset+len(e)));offset+=len(e)
        def keys(chunks):
            # Same batch and NumPy FP32 normalisation geometry as old offline
            # keys; only the explicit layer-1 sources are new.
            values,valid,_=_normalized_projected(self.gate,1,torch.cat(chunks,0),64)
            return torch.as_tensor(values[offsets],device=self.device).contiguous(),torch.as_tensor(valid[offsets],device=self.device).contiguous()
        ak,av=keys(chunks_a);mk,mv=keys(chunks_e)
        va=torch.cat([r['a'][1:,1] for r in ordered],0).to(self.device)
        vm=torch.cat([r['ffn'][1:,0] for r in ordered],0).to(self.device)
        first=LayerRows(ak,mk,va,vm,av,mv,torch.isfinite(va).all(-1),torch.isfinite(vm).all(-1))
        self.layers={1:first,**ctx.gpu_history.index.layers}
        self.online={1:empty_online(torch,64,64,2048,self.device),**{l:ctx.graphs_b[l].online for l in range(2,27)}}
        self.origin=None
        def unique(rows):
            return {(str(x.device),x.untyped_storage().data_ptr(),x.untyped_storage().nbytes()) for x in vars(rows).values()}
        self.memory={'new_layer1_offline_bytes':sum(x[2] for x in unique(first)),
            'new_layer1_online_bytes':sum(x[2] for x in unique(self.online[1])),
            'old_2_26_index_shared':all(self.layers[l] is ctx.gpu_history.index.layers[l] for l in range(2,27)),
            'old_online_storage_reused':all(self.online[l] is ctx.graphs_b[l].online for l in range(2,27)),
            'offline_coordinates':len(self.coordinates),'history_copies':1}
    def for_request(self,record,mode,origin):
        return SplitRequest(self,record,mode,origin)

class SplitRequest:
    def __init__(self,bank,record,mode,origin=None):
        import torch
        from .local_single_graph import request_mapping
        self.bank=bank;self.mode=mode;self.origin=origin;self.request_id=str(record['id']);self.group=record['document_group']
        if mode not in ('joint','split'):raise ValueError('Unknown retrieval mode')
        allowed,offrank,onrank=request_mapping(bank.coordinates,bank.groups,self.request_id,self.group,bank.capacity)
        self.allowed=torch.tensor(allowed,dtype=torch.bool,device=bank.device);self.allowed_count=sum(allowed)
        self.offrank=torch.tensor(offrank,dtype=torch.int64,device=bank.device);self.onrank=torch.tensor(onrank,dtype=torch.int64,device=bank.device)
        self.step=None;self.completed=0;self.current={};self.predicted=set();self.staged=set();self.keys={};self.legacy=None
        if mode=='joint' and hasattr(bank,'ctx'):
            from .gamma_async_lifecycle import rebind_graphs
            from .local_single_graph_serial import SerialGraphRequest
            ctx=bank.ctx
            rebind_graphs([*ctx.graphs_a.values(),*ctx.graphs_b.values()],ctx.delivery,ctx.model_stream,
                request_id=self.request_id,mode='serial',previous_actor=None)
            ctx.sink.reset(self.request_id)
            self.legacy=SerialGraphRequest(ctx.graphs_b,bank.coordinates,record,torch,ctx.model_stream,origin)
            for x in vars(bank.online[1]).values():x.zero_()
        else:
            for row in bank.online.values():
                for x in vars(row).values():x.zero_()
    def begin_token(self,step):
        check_lease(self.bank.lease)
        if self.step is not None or step!=self.completed or not 0<=step<self.bank.capacity:raise ValueError('Invalid token start')
        self.step=step;self.current={};self.predicted=set();self.staged=set();self.keys={}
        if self.legacy:self.legacy.begin_token(step)
    def reveal(self,branch,layer,value):
        import torch
        kind='ffn' if branch=='m' else branch;key=(kind,layer)
        if self.step is None or kind not in ('e','a','ffn') or key in self.current:raise ValueError('Duplicate or invalid real reveal')
        if kind=='e' and layer!=0:raise ValueError('Only current input embedding is legal')
        value=value.detach().reshape(-1)
        if value.device!=self.bank.device or value.dtype!=torch.bfloat16 or value.numel()!=self.bank.h:raise ValueError('Native branch dtype/shape/device')
        self.current[key]=value
        if self.legacy and ((kind=='a' and layer>=1) or kind=='ffn'):
            self.legacy.reveal(kind,layer,value)
        if kind in ('a','ffn'):
            target=layer if kind=='a' else layer+1
            if target in self.bank.targets and (self.mode=='split' or target==1):self._stage(target)
    def _stage(self,layer):
        if layer in self.staged:return
        a,m=('a',layer),('ffn',layer-1)
        if layer not in self.keys or a not in self.current or m not in self.current:return
        if layer not in self.predicted:raise ValueError('Future history staged before prediction')
        from .local_single_fused_stage import stage_into_existing_slot
        q,valid=self.keys[layer]
        stage_into_existing_slot(self.bank.online[layer],self.step,q,valid,self.current[a],self.current[m])
        self.staged.add(layer)
    def _point(self,area,index):
        if area==-1:return None
        if area==0:
            if not 0<=index<len(self.bank.coordinates):raise ValueError('Invalid offline coordinate')
            rid,u=self.bank.coordinates[index]
            if rid==self.request_id or self.bank.groups[index]==self.group:raise ValueError('Excluded history returned')
        elif area==1:
            if not 1<=index<self.completed:raise ValueError('Future or first decode online row returned')
            rid,u=self.request_id,index
        else:raise ValueError('Invalid candidate area')
        return {'request_id':rid,'decode_step':u}
    def _describe(self,result):
        import math
        area,index,reason,count=(int(x.item()) for x in (result.area,result.index,result.reason,result.count))
        score=float(result.score.item())
        return {'candidate':self._point(area,index),'score':score if math.isfinite(score) else None,
                'valid_candidates':count,'fallback_reason':REASONS[reason]}
    def _joint_description(self,area,index,reason,count,score,keys,offline,online):
        import torch
        import math
        point=self._point(area,index);desc=[]
        if area>=0:row=offline if area==0 else online
        for j,branch in enumerate(('a','m')):
            kv='attention_valid' if j==0 else 'old_moe_valid';vv='attention_value_valid' if j==0 else 'moe_value_valid'
            pos=torch.arange(self.bank.capacity,device=self.bank.device)
            n=(self.allowed&getattr(offline,kv)&getattr(offline,vv)).sum()+((pos>=1)&(pos<self.completed)&getattr(online,kv)&getattr(online,vv)).sum()
            sim=None
            if point is not None:
                matrix=row.attention_key if j==0 else row.old_moe_key
                sim=float(torch.sum(matrix[index]*keys[j]).item())
            desc.append({'candidate':point,'score':sim,'valid_candidates':int(n.item()),'fallback_reason':REASONS[reason]})
        return desc
    def first(self,layer,z):
        import torch
        from .local_single_fused import project_two,match_raw
        from .local_split_kernels import BranchMatch
        if self.step is None or layer not in self.bank.targets or layer in self.predicted:raise ValueError('Duplicate or illegal target')
        akey=('a',layer-1);mkey=('e',0) if layer==1 else ('ffn',layer-2)
        if akey not in self.current or mkey not in self.current:raise ValueError('Query reads unavailable current branch')
        if ('a',layer) in self.current or ('ffn',layer-1) in self.current:raise ValueError('E0 crossed unknown target branches')
        a,m=self.current[akey],self.current[mkey];z=z.detach().reshape(-1)
        if z.dtype!=torch.bfloat16 or z.device!=self.bank.device or z.numel()!=self.bank.h:raise ValueError('Original residual required')
        off,on=self.bank.layers[layer],self.bank.online[layer];norm,gate=self.bank.gate.layers[layer]
        if self.legacy is not None and layer>=2:
            value=self.legacy.first(layer,z)
            record=self.bank.ctx.delivery.records[self.step,layer];out=self.bank.ctx.graphs_b[layer].out
            area,index,reason,count=(record[n] for n in ('area','index','reason','valid_candidates'))
            state=out['state'];ids=value['ids'];score=float(out['score'].item())
            details=self._joint_description(area,index,reason,count,score,out['query_keys'],off,on)
            global_reason=REASONS[reason]
        elif self.mode=='joint':
            projection,found=match_raw(off,on,self.allowed,self.offrank,self.onrank,self.completed,self.allowed_count,
                a,m,norm.weight,gate.weight,backend='triton')
            av=gather_value(off,on,found,'a');mv=gather_value(off,on,found,'m')
            state,bad=compose(z,mv,av,both_failed=found.reason!=0)
            area,index,reason,count=(int(x.item()) for x in (found.area,found.index,found.reason,found.valid_candidates))
            if bool(bad.item()):area=index=-1;reason=5
            details=self._joint_description(area,index,reason,count,float(found.score.item()),found.query_keys,off,on)
            self.keys[layer]=(found.query_keys,found.query_valid)
            ids=self.bank.gate.native_details(layer,state)[2].reshape(-1).cpu().tolist();global_reason=REASONS[reason]
        else:
            projection=project_two(a,m,norm.weight,gate.weight,backend='triton')
            ma=match_branch(off,on,self.allowed,self.offrank,self.onrank,self.completed,self.allowed_count,projection.scores[0],'a')
            mm=match_branch(off,on,self.allowed,self.offrank,self.onrank,self.completed,self.allowed_count,projection.scores[1],'m')
            av=gather_value(off,on,ma,'a');mv=gather_value(off,on,mm,'m')
            state,bad=compose(z,mv,av,both_failed=(ma.reason!=0)&(mm.reason!=0))
            details=[self._describe(ma),self._describe(mm)]
            self.keys[layer]=(torch.stack([ma.key,mm.key]),torch.stack([ma.valid,mm.valid]))
            ids=self.bank.gate.native_details(layer,state)[2].reshape(-1).cpu().tolist()
            global_reason='nonfinite_composed_state' if bool(bad.item()) else None
        if len(ids)!=6 or len(set(ids))!=6:raise ValueError('Expected six CPU-ready expert IDs')
        self.predicted.add(layer)
        return {'ids':ids,'state':state,'attention':details[0],'ffn':details[1],
            'global_fallback_reason':global_reason,'raw_candidates':self.allowed_count+max(0,self.completed-1),
            'query_a_source':['a',layer-1],'query_m_source':['embedding',0] if layer==1 else ['ffn',layer-2]}
    def finish_token(self):
        check_lease(self.bank.lease)
        if self.step is None or self.predicted!=set(self.bank.targets):raise ValueError('Incomplete target set at commit')
        required={( 'a',l) for l in range(27)}|{('ffn',l) for l in range(26)}|{('e',0)}
        if not required<=set(self.current):raise ValueError('Cannot commit missing true fields')
        if self.legacy:self.legacy.finish_token()
        needed=set(self.bank.targets) if self.mode=='split' else {1}
        if self.staged!=needed:raise ValueError('Current token keys/values were not fully staged')
        self.completed+=1;self.step=None;self.current={};self.keys={}
