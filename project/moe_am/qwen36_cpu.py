"""Qwen3.6 INT8 history values / FP32 keys, one-layer CPU local prediction.

Truth input/output is CPU BF16. Prediction mathematics never writes to truth.
Only this model's text decoder is supported:40 layers, H2048, E256, Top8.
"""
from pathlib import Path
from types import SimpleNamespace
from collections.abc import Mapping
import json

LAYERS=40
HIDDEN=2048
EXPERTS=256
TOP_K=8
TARGETS=tuple(range(2,40))
EMPTY,VALID,ZERO,NONFINITE=0,1,2,3


def _guard(lease):
    from .common import check_lease
    check_lease(lease)


def _vector(value):
    import torch
    if (not isinstance(value,torch.Tensor) or value.device.type!='cpu' or value.dtype!=torch.bfloat16
            or value.numel()!=HIDDEN or not value.is_contiguous() or value.is_neg() or value.is_conj()):
        raise ValueError('Expected contiguous true CPU BF16[2048]')
    return value.detach().reshape(-1)


def normalized_projected(scores):
    """NumPy's256-column pairwise mean/squared norm, also implemented in C++."""
    import numpy as np
    x=np.asarray(scores,np.float32)
    if x.ndim!=2 or x.shape[1]!=EXPERTS:raise ValueError('Expected FP32[N,256] expert projection')
    with np.errstate(invalid='ignore',over='ignore'):
        finite=np.isfinite(x).all(axis=1)
        centered=x-np.mean(x,axis=1,dtype=np.float32)[:,None]
        norm=np.sqrt(np.sum(centered*centered,axis=1,dtype=np.float32))
        finite &= np.isfinite(norm)
        zero=finite & (norm==0)
        valid=finite & ~zero
        out=np.zeros(x.shape,np.float32)
        out[valid]=centered[valid]/norm[valid,None]
    return np.ascontiguousarray(out),valid,zero


def _states(valid,zero):
    import numpy as np
    return np.where(valid,VALID,np.where(zero,ZERO,NONFINITE)).astype(np.uint8)


class Gate:
    def __init__(self,layers,*,epsilon=1e-6):
        import torch
        self.layers={};self.epsilon=float(epsilon)
        for layer,(gamma,weight) in sorted(layers.items()):
            if (type(layer) is not int or layer not in TARGETS or gamma.device.type!='cpu'
                    or gamma.dtype!=torch.float32 or tuple(gamma.shape)!=(HIDDEN,)
                    or weight.device.type!='cpu' or weight.dtype!=torch.float32
                    or tuple(weight.shape)!=(EXPERTS,HIDDEN) or not gamma.is_contiguous() or not weight.is_contiguous()):
                raise ValueError('Expected target2..39 gamma_eff FP32[2048] and W FP32[256,2048]')
            if not bool(torch.isfinite(gamma).all()) or not bool(torch.isfinite(weight).all()):
                raise ValueError('Nonfinite predictor parameters')
            self.layers[layer]=(gamma.detach(),weight.detach())
        if not self.layers:raise ValueError('At least one target Gate is required')
        self.top_k=TOP_K;self.expert_count=EXPERTS;self.hidden_size=HIDDEN;self.num_layers=LAYERS

    @classmethod
    def from_checkpoint(cls,path,*,layers=TARGETS):
        import torch
        from safetensors import safe_open
        path=Path(path);config=json.loads((path/'config.json').read_text());text=config.get('text_config',config)
        if (text.get('num_hidden_layers'),text.get('hidden_size'),text.get('num_experts'),text.get('num_experts_per_tok'))!=(LAYERS,HIDDEN,EXPERTS,TOP_K):
            raise ValueError('Qwen3.6 official40/2048/256/8 configuration required')
        index=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        requested=tuple(layers)
        if not requested or len(set(requested))!=len(requested) or any(l not in TARGETS for l in requested):
            raise ValueError('Invalid prediction targets')
        # Discover the single text-decoder prefix from the actual checkpoint.
        suffix=f'.layers.{requested[0]}.post_attention_layernorm.weight'
        prefixes=[k[:-len(suffix)] for k in index if k.endswith(suffix) and '.language_model' in k
                  and '.mtp.' not in k and '.visual.' not in k]
        if len(prefixes)!=1:raise ValueError('One main text-decoder norm prefix is required')
        prefix=prefixes[0]+'.layers.'
        names={l:(f'{prefix}{l}.post_attention_layernorm.weight',f'{prefix}{l}.mlp.gate.weight') for l in requested}
        by_file={}
        for pair in names.values():
            for name in pair:
                if name not in index:raise ValueError('Missing native text norm/router tensor: '+name)
                shard=Path(index[name])
                if shard.name!=str(shard):raise ValueError('Checkpoint shard must be a filename')
                by_file.setdefault(str(shard),[]).append(name)
        tensors={}
        for shard,keys in by_file.items():
            with safe_open(str(path/shard),framework='pt',device='cpu') as stream:
                for name in keys:
                    value=stream.get_tensor(name)
                    expected=(HIDDEN,) if name.endswith('layernorm.weight') else (EXPERTS,HIDDEN)
                    if value.dtype!=torch.bfloat16 or tuple(value.shape)!=expected:
                        raise ValueError('Original BF16 Qwen norm/router tensor differs')
                    tensors[name]=(1.+value.float()) if value.ndim==1 else value.to(torch.float32,copy=True)
        result=cls({l:(tensors[n],tensors[w]) for l,(n,w) in names.items()},epsilon=text.get('rms_norm_eps',1e-6))
        result.checkpoint_tensors=names;result.checkpoint_path=str(path.resolve());return result

    def project(self,layer,rows):
        import torch
        import torch.nn.functional as F
        if rows.device.type!='cpu' or rows.ndim!=2 or rows.shape[1]!=HIDDEN:raise ValueError('Expected CPU[N,2048]')
        gamma,weight=self.layers[layer]
        with torch.inference_mode():return F.linear(rows.float()*gamma,weight)

    def gamma_details(self,layer,state):
        import torch
        import torch.nn.functional as F
        state=_vector(state);gamma,weight=self.layers[layer]
        with torch.inference_mode():
            scaled=(state.reshape(1,1,HIDDEN).float()*gamma).bfloat16()
            logits=F.linear(scaled.float(),weight)
            if not bool(torch.isfinite(logits).all()):raise ValueError('Nonfinite CPU gamma-only logits')
            probability=logits.softmax(-1,dtype=torch.float32)
            values,ids=probability.topk(TOP_K,dim=-1,sorted=False)
        return logits,values.reshape(-1),ids.reshape(-1)

    def native_input(self,layer,state):
        """Native Qwen RMS operation order; CPU/GPU Gate parity is audited separately."""
        import torch
        state=_vector(state);gamma,_=self.layers[layer]
        with torch.inference_mode():
            x=state.reshape(1,1,HIDDEN).float()
            return (x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.epsilon)*gamma).bfloat16()

    def storage_bytes(self):
        seen=set();total=0
        for pair in self.layers.values():
            for tensor in pair:
                storage=tensor.untyped_storage();key=(storage.data_ptr(),storage.nbytes())
                if key not in seen:seen.add(key);total+=storage.nbytes()
        return total

    def description(self):
        return {'layers':list(self.layers),'hidden_size':HIDDEN,'expert_count':EXPERTS,'top_k':TOP_K,
            'device':'cpu','Gate_dtype':'FP32','gamma_eff_dtype':'FP32','gamma_eff':'1+native_norm_weight.float()',
            'CPU_gate_bytes':self.storage_bytes(),'gamma_order':'BF16(state.float()*gamma_eff) -> FP32 Gate'}


class ReferenceMatcher:
    """Independent Torch projection/route plus NumPy reduction and exact full search."""
    def __init__(self,gate):self.gate=gate;self.layers={};self.peak=0
    def add_layer(self,l,g,w,offline,online):self.layers[l]=(offline,online)
    def match(self,l,a,m,step):
        import numpy as np
        import torch
        projected=self.gate.project(l,torch.stack((_vector(a),_vector(m))))
        keys,valid,zero=normalized_projected(projected.numpy())
        winners=[];count=0
        for online,area in enumerate(self.layers[l]):
            aa,mm,state,allowed=area;n=step if online else len(aa)
            if not 0<=n<=len(aa):raise ValueError('Invalid causal cutoff')
            win=SimpleNamespace(index=-1,score=-float('inf'),a_score=0.,m_score=0.)
            if n:
                allowed=np.unpackbits(allowed,bitorder='little')[:n].astype(bool)
                s=state[:n];av=(s>>4)&3;mv=(s>>6)&3
                mask=allowed & ((s&3)==VALID) & (((s>>2)&3)==VALID) & ((av==VALID)|(av==ZERO)) & ((mv==VALID)|(mv==ZERO))
                if online:mask[0]=False
                count+=int(mask.sum())
                if bool(valid.all()):
                    sa=aa[:n]@keys[0];sm=mm[:n]@keys[1]
                    score=np.float32(.5)*(sa+sm);mask &= np.isfinite(score)
                    if mask.any():
                        best=int(np.argmax(np.where(mask,score,-np.inf)))
                        win=SimpleNamespace(index=best,score=float(score[best]),a_score=float(sa[best]),m_score=float(sm[best]))
                    self.peak=max(self.peak,n*8)
            winners.append(win)
        return SimpleNamespace(keys=torch.from_numpy(keys),valid=valid.tolist(),zero=zero.tolist(),winners=winners,valid_candidates=count)
    def route(self,l,z,m,a,compose):
        import torch
        z=_vector(z);state=z;finite=True
        if compose:
            state=(z+_vector(m))+_vector(a);finite=bool(torch.isfinite(state).all())
            if not finite:state=z
        return state,self.gate.gamma_details(l,state)[2],finite
    def route_packed(self,l,z,m,a,ms,asc,compose):
        import numpy as np
        import torch
        if not compose:return self.route(l,z,z,z,False)
        mm=torch.from_numpy(np.asarray(m,np.float32)*np.float32(ms)).bfloat16()
        aa=torch.from_numpy(np.asarray(a,np.float32)*np.float32(asc)).bfloat16()
        return self.route(l,z,mm,aa,True)
    def workspace_bytes(self):return self.peak


class History:
    def __init__(self,records,gate,lease=None,*,native_module=None):
        import numpy as np
        import torch
        from .history_bitwidth_codec import symmetric_encode
        self.gate,self.layers,self.lease=gate,tuple(gate.layers),lease
        source=sorted(records.values() if isinstance(records,Mapping) else records,key=lambda r:str(r['id']));ids=[str(r['id']) for r in source]
        if len(ids)!=len(set(ids)):raise ValueError('History request IDs must be unique')
        self.values={};self.record_groups={};self.lengths={};self.coordinates=[];self.groups=[]
        finite={};keep=[];offset=0
        for record in source:
            _guard(lease);rid=str(record['id']);group=record['document_group']
            if not isinstance(group,str) or not group:raise ValueError('Document group must be nonempty')
            a,m=record['a'],record['ffn'];d=len(a)
            if d>64 or tuple(a.shape)!=(d,LAYERS,HIDDEN) or tuple(m.shape)!=(d,LAYERS,HIDDEN):raise ValueError('Expected variable D<=64,40,2048 truth')
            if a.device.type!='cpu' or m.device.type!='cpu' or a.dtype!=torch.bfloat16 or m.dtype!=torch.bfloat16:
                raise ValueError('History truth must be CPU BF16')
            entry={};partfinite={}
            for name,value in (('a',a),('ffn',m)):
                raw=value.float().reshape(-1,HIDDEN).numpy()
                codes,scales,good=symmetric_encode(raw,8)
                entry[name]=(codes.reshape(d,LAYERS,HIDDEN),scales.reshape(d,LAYERS))
                partfinite[name]=good.reshape(d,LAYERS)
            self.values[rid]=entry;finite[rid]=partfinite;self.record_groups[rid]=group;self.lengths[rid]=d
            for u in range(1,d):self.coordinates.append((rid,u));self.groups.append(group);keep.append(offset+u)
            offset+=d
        self.max_decode=max(self.lengths.values(),default=64);self.keys={};keep=np.asarray(keep,np.int64)
        for layer in self.layers:
            _guard(lease);columns={}
            for name,branch,l in (('a','a',layer-1),('old','ffn',layer-2)):
                matrix=torch.cat([r[branch][:,l,:] for r in source],0) if source else torch.empty((0,HIDDEN),dtype=torch.bfloat16)
                q,valid,zero=normalized_projected(gate.project(layer,matrix).numpy())
                columns[name]=np.ascontiguousarray(q[keep]);columns[name+'_state']=_states(valid[keep],zero[keep])
            av=np.asarray([finite[r]['a'][u,layer] for r,u in self.coordinates],bool)
            mv=np.asarray([finite[r]['ffn'][u,layer-1] for r,u in self.coordinates],bool)
            # Zero original values are legal; finite value status VALID suffices.
            columns['state']=columns.pop('a_state')|(columns.pop('old_state')<<2)|(np.where(av,VALID,NONFINITE).astype(np.uint8)<<4)|(np.where(mv,VALID,NONFINITE).astype(np.uint8)<<6)
            self.keys[layer]=columns
        if native_module is None:
            from .qwen36_cpu_native import load
            native_module=load()
        self.module=native_module
        if native_module is not False:
            from .cpu_native_core import numpy_blas_provider
            self.provider=numpy_blas_provider()
        else:self.provider=None
        # source/finite/matrix are local only: do not retain BF16 trace payload.

    def for_request(self,record,*,reference=False):return Request(self,record,reference=reference)

    def storage(self):
        values=sum(a.nbytes for p in self.values.values() for pair in p.values() for a in pair)
        payload=sum(pair[0].nbytes for p in self.values.values() for pair in p.values())
        keybytes=sum(p['a'].nbytes+p['old'].nbytes for p in self.keys.values())
        status=sum(p['state'].nbytes for p in self.keys.values())
        return {'value_payload_bytes':payload,'value_scale_bytes':values-payload,'key_payload_bytes':keybytes,
            'packed_status_bytes':status,'offline_history_bytes':values+keybytes+status,
            'CPU_gate_bytes':self.gate.storage_bytes(),'records':len(self.values),'token_states':sum(self.lengths.values()),
            'candidate_rows_per_target':len(self.coordinates),'key_bits':32,'value_bits':8,'status_bits':2,
            'key_zero_policy':'exact zero invalid; no epsilon bias in L2 unit keys',
            'scope':'Packed offline arrays; metadata, evaluator truth and request workspace separate.'}


class Request:
    def __init__(self,bank,record,*,reference=False):
        import numpy as np
        self.bank=bank;self.rid=str(record['id']);self.group=record['document_group']
        if not isinstance(self.group,str) or not self.group:raise ValueError('Document group required')
        self.capacity=int(len(record['a']) if 'a' in record else record.get('max_decode',record.get('n_decode',bank.max_decode)))
        if not 0<=self.capacity<=64:raise ValueError('Decode capacity must be0..64')
        allowed=np.asarray([rid!=self.rid and group!=self.group for (rid,_),group in zip(bank.coordinates,bank.groups)],np.uint8)
        self.allowed=np.packbits(allowed,bitorder='little');self.allowed_count=int(allowed.sum())
        if reference:self.matcher=ReferenceMatcher(bank.gate)
        elif bank.module is False:raise ValueError('Native extension unavailable; reference mode must be explicit')
        else:self.matcher=bank.module.Matcher(*bank.provider)
        self.online={}
        for layer in bank.layers:
            p={'a':np.zeros((self.capacity,EXPERTS),np.float32),'old':np.zeros((self.capacity,EXPERTS),np.float32),
               'state':np.zeros(self.capacity,np.uint8),'allowed':np.packbits(np.ones(self.capacity,np.uint8),bitorder='little')}
            self.online[layer]=p;o=bank.keys[layer];g,w=bank.gate.layers[layer]
            self.matcher.add_layer(layer,g,w,(o['a'],o['old'],o['state'],self.allowed),(p['a'],p['old'],p['state'],p['allowed']))
        self.online_values=np.zeros((self.capacity,78,HIDDEN),np.int8)
        self.online_scales=np.ones((self.capacity,78),np.float32)
        self.step=None;self.current={};self.predicted=set();self.completed=0;self.closed=False

    def begin_token(self,step):
        if self.closed or self.step is not None or type(step) is not int or step!=self.completed or not 0<=step<self.capacity:
            raise ValueError('Token must begin once in consecutive committed order')
        self.step=step;self.current={};self.predicted=set()

    def reveal(self,branch,layer,value):
        if branch=='m':branch='ffn'
        if self.step is None or branch not in ('a','ffn') or type(layer) is not int or not 0<=layer<LAYERS or (branch,layer) in self.current:
            raise ValueError('Duplicate or out-of-sequence true branch')
        self.current[branch,layer]=_vector(value)

    def _value(self,rid,u,l,branch):
        if rid!=self.rid:
            q,s=self.bank.values[rid][branch];return q[u,l],float(s[u,l])
        if not 1<=u<self.step or u>=self.completed:raise ValueError('Online value crossed complete-token cutoff')
        col=l-1 if branch=='a' else 39+l
        return self.online_values[u,col],float(self.online_scales[u,col])

    def first(self,target,z):
        from .history_bitwidth_codec import set_field
        if self.step is None or target not in self.bank.layers or target in self.predicted:
            raise ValueError('Expected one prediction per target')
        needed=(('a',target-1),('ffn',target-2))
        if any(k not in self.current for k in needed):raise ValueError('Query branches have not been revealed')
        z=_vector(z);match=self.matcher.match(target,self.current[needed[0]],self.current[needed[1]],self.step)
        reason=None
        for valid,zero in zip(match.valid,match.zero):
            if not valid:reason='zero_query' if zero else 'nonfinite_query';break
        best=None
        if reason is None:
            for online,win in enumerate(match.winners):
                if win.index<0:continue
                coord=(self.rid,int(win.index)) if online else self.bank.coordinates[win.index]
                row=(float(win.score),coord)
                if best is None or row[0]>best[0] or (row[0]==best[0] and row[1]<best[1]):best=row
        raw=self.allowed_count+max(0,self.step-1)
        if reason is None and best is None:reason='no_history' if raw==0 else 'no_valid_candidate'
        candidate=None
        if best is None:state,ids,finite=self.matcher.route(target,z,z,z,False)
        else:
            rid,u=best[1];m,ms=self._value(rid,u,target-1,'ffn');a,asc=self._value(rid,u,target,'a')
            state,ids,finite=self.matcher.route_packed(target,z,m,a,ms,asc,True)
            candidate={'request_id':rid,'decode_step':int(u)}
        result=ids.tolist()
        if len(result)!=TOP_K or len(set(result))!=TOP_K:raise ValueError('Prediction must return8 unique CPU IDs')
        if not finite:reason='nonfinite_composed_state';candidate=None
        if self.step>=1:
            keys=match.keys.numpy();p=self.online[target]
            for i,name in enumerate(('a','old')):
                p[name][self.step]=keys[i]
                set_field(p['state'],self.step,i,VALID if match.valid[i] else ZERO if match.zero[i] else NONFINITE)
        self.predicted.add(target)
        return {'ids':result,'candidate':candidate,'state':state,'fallback_reason':reason,
            'raw_candidates':raw,'valid_candidates':int(match.valid_candidates),'score':None if best is None else best[0]}

    def commit_token(self):
        import torch
        from .history_bitwidth_codec import symmetric_encode,set_field
        required={('a',l) for l in range(1,40)}|{('ffn',l) for l in range(39)}
        if self.step is None or self.predicted!=set(self.bank.layers) or not required.issubset(self.current):
            raise ValueError('Only complete true Token outputs may be published once')
        if self.step>=1:
            fields=[('a',l) for l in range(1,40)]+[('ffn',l) for l in range(39)]
            raw=torch.stack([self.current[k] for k in fields]).float().numpy()
            q,s,finite=symmetric_encode(raw,8);self.online_values[self.step]=q;self.online_scales[self.step]=s
            for layer in self.bank.layers:
                for field,col in ((2,layer-1),(3,39+layer-1)):
                    set_field(self.online[layer]['state'],self.step,field,VALID if finite[col] else NONFINITE)
        self.completed+=1;self.step=None;self.current.clear();self.predicted.clear()

    def end_request(self):
        if self.step is not None:raise ValueError('Cannot close an incomplete Token')
        self.current.clear();self.predicted.clear();self.closed=True

    def storage(self):
        workspace=self.matcher.workspace_bytes()
        return {'allowed_mask_bytes':self.allowed.nbytes,
            'online_keys_flags_bytes':sum(p['a'].nbytes+p['old'].nbytes+p['state'].nbytes+p['allowed'].nbytes for p in self.online.values()),
            'online_values_bytes':self.online_values.nbytes+self.online_scales.nbytes,
            'native_score_workspace_peak_bytes':workspace,'native_workspace_bytes':workspace,'capacity_decode':self.capacity}
