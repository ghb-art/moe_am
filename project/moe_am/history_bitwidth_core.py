"""One-stage local retrieval with packed historical keys and values only."""
from pathlib import Path
import json
import numpy as np

from .history_bitwidth_codec import (VALID,ZERO,NONFINITE,encode_keys,row_states,set_field,
    symmetric_encode,VALUE_BITS,KEY_BITS)


def create_base(records,gate,folder,guard=lambda:None):
    from .local_single_reference import SingleSharedLocalIndex
    from .common import atomic_json,sha_file
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    index=SingleSharedLocalIndex(records,gate)
    outputs={}
    for layer,part in index.keys.items():
        guard()
        for name in ('a','old'):
            p=folder/f'{layer}_{name}.npy';np.save(p,part[name][0]);outputs[p.name]=sha_file(p)
        flags=row_states(part['a'][1],part['a'][2],part['old'][1],part['old'][2],part['value_a'],part['value_m'])
        p=folder/f'{layer}_state.npy';np.save(p,flags);outputs[p.name]=sha_file(p)
    metadata={'coordinates':index.coordinates,'groups':index.groups.tolist(),
              'record_groups':{str(r['id']):r['document_group'] for r in records}}
    atomic_json(folder/'metadata.json',metadata);outputs['metadata.json']=sha_file(folder/'metadata.json')
    atomic_json(folder/'complete.json',{'passed':True,'outputs':outputs,'rows':len(index.coordinates)})
    return metadata


def load_base(folder):
    from .common import read_json,sha_file
    folder=Path(folder);seal=read_json(folder/'complete.json')
    if not seal.get('passed') or seal.get('rows')!=3150:raise ValueError('Expected3150 fixed history rows')
    for name,expected in seal['outputs'].items():
        if sha_file(folder/name)!=expected:raise ValueError('Base key array changed')
    return read_json(folder/'metadata.json')


class History:
    def __init__(self,values,keys,gate,module,metadata,provider):
        self.values,self.keys,self.gate,self.module=values,keys,gate,module
        self.metadata,self.provider=metadata,provider
        self.coordinates=[tuple(x) for x in metadata['coordinates']]
        self.groups=metadata['groups'];self.layers=tuple(range(2,27))

    def for_request(self,record):return Request(self,record)

    def storage(self):
        return {**self.values.stats,**self.keys.stats,
            'offline_history_bytes':self.values.payload_bytes+self.values.scale_bytes+sum(
                a.nbytes+s.nbytes for p in self.keys.layers.values() for a,s in (p['a'],p['old']))
                +sum(p['state'].nbytes for p in self.keys.layers.values()),
            'CPU_gate_bytes':self.gate.bank.storage_bytes(),
            'flags_state_bits':2,'eligibility_bits':1,
            'scope':'Logical packed predictor payload, excludes evaluator truth, mapped audit files and temporary FP32 search workspace.'}


class Request:
    def __init__(self,history,record):
        self.bank=history;self.rid=str(record['id']);self.group=record['document_group']
        self.step=None;self.current={};self.completed=[];self.predicted=set();self.closed=False
        self.allowed=np.packbits(np.asarray([rid!=self.rid and group!=self.group for (rid,_),group
            in zip(history.coordinates,history.groups)],dtype=np.uint8),bitorder='little')
        self.allowed_count=sum(rid!=self.rid and group!=self.group for (rid,_),group in zip(history.coordinates,history.groups))
        self.online={};self.matcher=history.module.Matcher(*history.provider,history.keys.bits)
        kb=history.keys.bits
        for layer in history.layers:
            dtype=np.float32 if kb==32 else np.float16 if kb==16 else np.int8 if kb==8 else np.uint8
            width=32 if kb==4 else 64
            part={name:(np.zeros((64,width),dtype),np.empty(0,np.float32) if kb==32 else np.zeros(64,np.float32))
                  for name in ('a','old')}
            part['state']=np.zeros(64,np.uint8);part['allowed']=np.full(8,255,np.uint8)
            self.online[layer]=part
            gamma,weight=history.gate.layers[layer]
            off=history.keys.layers[layer]
            self.matcher.add_layer(layer,gamma,weight,
                (off['a'][0],off['old'][0],off['a'][1],off['old'][1],off['state'],self.allowed),
                (part['a'][0],part['old'][0],part['a'][1],part['old'][1],part['state'],part['allowed']))
        vb=history.values.bits
        self.online_values=None;self.online_scales=None
        if vb!=16:
            self.online_values=np.zeros((64,52,2048 if vb==8 else 1024),np.int8 if vb==8 else np.uint8)
            self.online_scales=np.ones((64,52),np.float32)

    def begin_token(self,step):
        if self.closed or self.step is not None or step!=len(self.completed) or not 0<=step<64:
            raise ValueError('Expected next complete-token boundary')
        self.step=step;self.current={};self.predicted=set()

    def reveal(self,branch,layer,value):
        import torch
        if branch=='m':branch='ffn'
        key=branch,layer
        if (self.step is None or key in self.current or branch not in ('a','ffn')
                or value.device.type!='cpu' or value.dtype!=torch.bfloat16 or value.numel()!=2048):
            raise ValueError('Only one revealed true CPU BF16 vector is legal')
        self.current[key]=value.detach().reshape(-1)

    def _row(self,rid,u,layer,branch):
        if rid!=self.rid:return self.bank.values.row(rid,u,layer,branch)
        if not 1<=u<self.step:raise ValueError('Online value crossed causal cutoff')
        if self.bank.values.bits==16:
            return self.completed[u][branch,layer].view(__import__('torch').uint16).numpy(),1.
        index=layer-1 if branch=='a' else 26+layer
        return self.online_values[u,index],float(self.online_scales[u,index])

    def first(self,layer,z,profile=False):
        import time
        if self.step is None or layer in self.predicted or layer not in self.bank.layers:
            raise ValueError('One forecast per legal target')
        a,m=self.current['a',layer-1],self.current['ffn',layer-2]
        t=time.perf_counter_ns() if profile else 0
        matched=self.matcher.match(layer,a,m,self.step)
        match_ns=time.perf_counter_ns()-t if profile else None
        reason=None
        for i in range(2):
            if not matched.valid[i]:reason='zero_query' if matched.zero[i] else 'nonfinite_query';break
        best=None
        if reason is None:
            for area,winner in zip(('offline','online'),matched.winners):
                if winner.index<0:continue
                coord=self.bank.coordinates[winner.index] if area=='offline' else (self.rid,winner.index)
                row=float(winner.score),coord,area
                if best is None or row[0]>best[0] or (row[0]==best[0] and row[1]<best[1]):best=row
        raw=self.allowed_count+max(0,self.step-1)
        if reason is None and best is None:reason='no_history' if raw==0 else 'no_valid_candidate'
        candidate=None;t=time.perf_counter_ns() if profile else 0
        if best is None:
            state,ids,finite=self.matcher.route(layer,z,z,z,False)
        else:
            rid,u=best[1];mr,ms=self._row(rid,u,layer-1,'ffn');ar,asc=self._row(rid,u,layer,'a')
            state,ids,finite=self.matcher.route_packed(layer,z,mr,ar,ms,asc,self.bank.values.bits,True)
            candidate={'request_id':rid,'decode_step':u}
        values=ids.tolist()
        route_ns=time.perf_counter_ns()-t if profile else None
        if not finite:reason='nonfinite_composed_state';candidate=None
        if len(values)!=6 or len(set(values))!=6:raise ValueError('Prediction cardinality changed')
        t=time.perf_counter_ns() if profile else 0
        if self.step>=1:
            q=matched.keys.numpy()
            for i,name in enumerate(('a','old')):
                data,factor=encode_keys(q[i:i+1],self.bank.keys.bits)
                target=self.online[layer][name];target[0][self.step]=data[0]
                if self.bank.keys.bits!=32:target[1][self.step]=factor[0]
                status=VALID if matched.valid[i] else ZERO if matched.zero[i] else NONFINITE
                set_field(self.online[layer]['state'],self.step,i,status)
        self.predicted.add(layer)
        stage_ns=time.perf_counter_ns()-t if profile else None
        return {'ids':values,'state':state,'candidate':candidate,'fallback_reason':reason,
            'raw_candidates':raw,'valid_candidates':matched.valid_candidates,'score':None if best is None else best[0],
            'profile_ns':None if not profile else {'query_search':match_ns,'value_decode_route_ID':route_ns,'online_key_encode':stage_ns}}

    def commit_token(self):
        import torch
        required={('a',i) for i in range(1,27)}|{('ffn',i) for i in range(26)}
        if self.step is None or not required.issubset(self.current) or self.predicted!=set(self.bank.layers):
            raise ValueError('Cannot publish incomplete truth')
        step=self.step
        if step>=1:
            if self.bank.values.bits!=16:
                values=torch.stack([self.current['a',i] for i in range(1,27)]+
                    [self.current['ffn',i] for i in range(26)]).float().numpy()
                data,scale,_=symmetric_encode(values,self.bank.values.bits)
                self.online_values[step]=data;self.online_scales[step]=scale
            for layer in self.bank.layers:
                for field,key in ((2,('a',layer)),(3,('ffn',layer-1))):
                    valid=bool(torch.isfinite(self.current[key]).all())
                    set_field(self.online[layer]['state'],step,field,VALID if valid else NONFINITE)
        self.completed.append(self.current if self.bank.values.bits==16 else None)
        self.step=None;self.current={}

    def end_request(self):
        if self.step is not None:raise ValueError('Incomplete request')
        self.current.clear();self.completed.clear();self.closed=True

    def storage(self):
        return {'allowed_mask_bytes':self.allowed.nbytes,
            'online_keys_and_flags_bytes':sum(a.nbytes+s.nbytes for p in self.online.values() for a,s in (p['a'],p['old']))+len(self.bank.layers)*64,
            'online_values_owned_bytes':0 if self.online_values is None else self.online_values.nbytes+self.online_scales.nbytes,
            'online_value_logical_BF16_bytes_if_borrowed':64*52*2048*2 if self.online_values is None else 0,
            'native_workspace_bytes':self.matcher.workspace_bytes()}
