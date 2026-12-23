"""CPU-only L1 formula replay over revealed embedding and attention output.

This module never receives evaluation labels or future current-request arrays.
History values stay paired on their original row, with INT8 vector storage and
FP32 scales. Native query projection and gamma-only routing are borrowed from
the frozen packed CPU matcher; no model forward is called here.
"""
from __future__ import annotations

import numpy as np

BASELINE = 'gate_e_b050'
FORMULAS = (BASELINE,'a_only','gate_e_b025','gate_e_b075','gate_e_b100',
            'raw_e_b025','raw_e_b050','raw_e_b075','raw_e_b100',
            'state_z0','exact_token_then_a')
FORMULA_SPECS = {
    name:{'kind':'weighted','embedding_space':'raw' if name.startswith('raw_') else 'target_gate_centered',
          'beta_embedding':beta,'score':'(1-beta)*cos_A + beta*cos_E; one paired historical row'}
    for name,beta in ((BASELINE,.5),('a_only',0.),('gate_e_b025',.25),('gate_e_b075',.75),
                      ('gate_e_b100',1.),('raw_e_b025',.25),('raw_e_b050',.5),
                      ('raw_e_b075',.75),('raw_e_b100',1.))}
FORMULA_SPECS.update({
    'state_z0':{'kind':'state','score':'cos(centered_target_gate(z0),centered_target_gate(history_z0))'},
    'exact_token_then_a':{'kind':'exact_token','score':'If a legal equal-Token-ID row exists, maximize cos_A inside it; otherwise use gate_e_b050'}})
HIDDEN,EXPERTS,CAPACITY = 2048,64,64
FORBIDDEN = frozenset(('truth','z1','expert_ids','router_residual','truth_ids','labels'))


def _vector(value,label):
    import torch
    if (not isinstance(value,torch.Tensor) or value.device.type!='cpu'
            or value.dtype!=torch.bfloat16 or value.numel()!=HIDDEN):
        raise ValueError(label+' must be a true CPU BF16[2048] vector')
    return value.detach().reshape(HIDDEN).contiguous()


def _raw_unit(values):
    """Plain embedding cosine: no expert projection and no mean centering."""
    matrix = np.asarray(values,np.float32)
    if matrix.ndim!=2 or matrix.shape[1]!=HIDDEN:raise ValueError('Raw embedding geometry differs')
    with np.errstate(over='ignore',invalid='ignore'):
        length = np.linalg.norm(matrix,axis=1)
    finite = np.isfinite(matrix).all(axis=1)&np.isfinite(length)
    zero = finite&(length==0);valid = finite&~zero
    result = np.zeros_like(matrix,np.float32)
    result[valid] = matrix[valid]/length[valid,None]
    return np.ascontiguousarray(result),valid,zero


def _project(gate,matrix):
    from .history_evaluation import _normalized_projected
    return _normalized_projected(gate,1,matrix,EXPERTS)


def _common(states):
    av = states&3;ev = (states>>2)&3
    va = (states>>4)&3;vm = (states>>6)&3
    return (av==1)&(ev==1)&((va==1)|(va==2))&((vm==1)|(vm==2))


def _weighted(a,e,beta):
    # The baseline must retain frozen add-then-half FP32 arithmetic.
    if beta==.5:return np.float32(.5)*(a+e)
    if beta==0:return a
    if beta==1:return e
    return np.float32(1-beta)*a+np.float32(beta)*e


def _same_bf16(a,b):
    import torch
    return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.view(torch.uint16),b.view(torch.uint16))


class History:
    def __init__(self,records,gate,module,provider,guard=None):
        import torch
        from .history_bitwidth_codec import row_states,symmetric_encode
        self.gate,self.module,self.provider = gate,module,provider
        self.guard = guard if guard is not None else lambda:None
        if str(gate.device)!='cpu' or 1 not in gate.layers:raise ValueError('CPU target-layer1 Gate required')
        gamma,weight = gate.layers[1]
        if gamma.shape!=(HIDDEN,) or weight.shape!=(EXPERTS,HIDDEN):raise ValueError('DeepSeek L1 Gate geometry differs')
        ordered = sorted(records,key=lambda r:str(r['id']))
        if len({str(r['id']) for r in ordered})!=len(ordered):raise ValueError('Duplicate history request IDs')
        chunks = {name:[] for name in ('e','a0','m0','a1')}
        coordinates = [];groups = [];tokens = [];keep = [];offset = 0
        for record in ordered:
            self.guard()
            if FORBIDDEN.intersection(record):raise ValueError('History must not receive labels or z1')
            rid,group = str(record['id']),record['document_group']
            if not rid or not isinstance(group,str) or not group:raise ValueError('History identity/group missing')
            count = len(record['e'])
            if not 0<=count<=CAPACITY:raise ValueError('History decode count must be0..64')
            for name in chunks:
                value = record[name]
                if (not isinstance(value,torch.Tensor) or value.device.type!='cpu'
                        or value.dtype!=torch.bfloat16 or value.shape!=(count,HIDDEN)):
                    raise ValueError('History requires CPU BF16[D,2048] '+name)
                chunks[name].append(value.detach())
            ids = record.get('input_ids',record.get('input_token_ids'))
            ids = ids.detach().cpu().tolist() if isinstance(ids,torch.Tensor) else list(ids)
            if len(ids)!=count or any(type(x) is not int or x<0 for x in ids):raise ValueError('Actual consumed Token IDs required')
            for step in range(1,count):
                coordinates.append((rid,step));groups.append(group);tokens.append(ids[step]);keep.append(offset+step)
            offset += count
        self.coordinates = coordinates;self.groups = groups
        keep = np.asarray(keep,np.int64)
        matrices = {name:torch.cat(parts,dim=0) if parts else torch.empty((0,HIDDEN),dtype=torch.bfloat16)
                    for name,parts in chunks.items()}
        ga,gav,gaz = _project(gate,matrices['a0'])
        ge,gev,gez = _project(gate,matrices['e'])
        raw,raw_valid,_ = _raw_unit(matrices['e'].float().numpy())
        zkey,zvalid,_ = _project(gate,matrices['e']+matrices['a0'])
        finite_a = torch.isfinite(matrices['a1']).all(-1).numpy()
        finite_m = torch.isfinite(matrices['m0']).all(-1).numpy()
        flags = row_states(gav,gaz,gev,gez,finite_a,finite_m)
        self.offline = {'a':np.ascontiguousarray(ga[keep]),'e':np.ascontiguousarray(ge[keep]),
            'raw':np.ascontiguousarray(raw[keep]),'raw_valid':np.ascontiguousarray(raw_valid[keep]),
            'z':np.ascontiguousarray(zkey[keep]),'z_valid':np.ascontiguousarray(zvalid[keep]),
            'states':np.ascontiguousarray(flags[keep]),'tokens':np.asarray(tokens,np.int64)}
        for branch,name in (('m','m0'),('a_value','a1')):
            values = matrices[name][keep].float().numpy()
            q,scale,_ = symmetric_encode(values,8)
            self.offline[branch] = q;self.offline[branch+'_scale'] = scale
        self._empty_factors = np.empty(0,np.float32)
        del chunks,matrices

    def for_request(self,record):
        if not isinstance(record,dict) or set(record)!={'id','document_group'}:
            raise ValueError('Current request passes identity/group only; no trace arrays or labels')
        return Request(self,str(record['id']),record['document_group'])


class Request:
    def __init__(self,bank,rid,group):
        if not rid or not isinstance(group,str) or not group:raise ValueError('Current request identity/group missing')
        self.bank,self.rid,self.group = bank,rid,group
        self.completed = 0;self.pending = None;self.closed = False
        self.allowed = np.asarray([other!=rid and g!=group for (other,_),g in zip(bank.coordinates,bank.groups)],bool)
        self.allowed_count = int(self.allowed.sum())
        self._allowed_bits = np.packbits(self.allowed,bitorder='little')
        self._online_allowed = np.full(8,255,np.uint8)
        self.online = {'a':np.zeros((CAPACITY,EXPERTS),np.float32),'e':np.zeros((CAPACITY,EXPERTS),np.float32),
            'raw':np.zeros((CAPACITY,HIDDEN),np.float32),'raw_valid':np.zeros(CAPACITY,bool),
            'z':np.zeros((CAPACITY,EXPERTS),np.float32),'z_valid':np.zeros(CAPACITY,bool),
            'states':np.zeros(CAPACITY,np.uint8),'tokens':np.full(CAPACITY,-1,np.int64),
            'm':np.zeros((CAPACITY,HIDDEN),np.int8),'m_scale':np.ones(CAPACITY,np.float32),
            'a_value':np.zeros((CAPACITY,HIDDEN),np.int8),'a_value_scale':np.ones(CAPACITY,np.float32)}
        self.matcher = bank.module.Matcher(*bank.provider,32)
        off,on = bank.offline,self.online
        gamma,weight = bank.gate.layers[1]
        self.matcher.add_layer(1,gamma,weight,
            (off['a'],off['e'],bank._empty_factors,bank._empty_factors,off['states'],self._allowed_bits),
            (on['a'],on['e'],bank._empty_factors,bank._empty_factors,on['states'],self._online_allowed))

    def _coordinate(self,area,index):
        return self.bank.coordinates[index] if area=='offline' else (self.rid,index)

    def _pick(self,areas,kind,beta=None,token_id=None):
        best = None;count = 0
        for area,part,n,mask,scores in areas:
            eligible = mask.copy()
            if kind=='raw':eligible &= part['raw_valid'][:n]
            if kind=='state':eligible &= part['z_valid'][:n]
            if token_id is not None:eligible &= part['tokens'][:n]==token_id
            count += int(eligible.sum())
            if kind=='state':score = scores['z']
            elif kind=='a_only':score = scores['a']
            else:score = _weighted(scores['a'],scores['raw'] if kind=='raw' else scores['e'],beta)
            finite = eligible&np.isfinite(score)
            if not finite.any():continue
            index = int(np.argmax(np.where(finite,score,-np.inf)))
            candidate = (float(score[index]),self._coordinate(area,index),area,index,
                         float(scores['a'][index]),float(scores['raw'][index] if kind=='raw' else scores['e'][index]))
            if best is None or candidate[0]>best[0] or (candidate[0]==best[0] and candidate[1]<best[1]):best = candidate
        return best,count

    def _native_pick(self,matched):
        best = None
        for area,winner in zip(('offline','online'),matched.winners):
            if winner.index<0:continue
            candidate = (float(winner.score),self._coordinate(area,winner.index),area,int(winner.index),
                         float(winner.a_score),float(winner.m_score))
            if best is None or candidate[0]>best[0] or (candidate[0]==best[0] and candidate[1]<best[1]):best = candidate
        return best

    def _route(self,z0,best,reason,count,raw_count):
        if best is None:
            state,ids,finite = self.matcher.route(1,z0,z0,z0,False)
        else:
            part = self.bank.offline if best[2]=='offline' else self.online
            index = best[3]
            state,ids,finite = self.matcher.route_packed(1,z0,part['m'][index],part['a_value'][index],
                float(part['m_scale'][index]),float(part['a_value_scale'][index]),8,True)
        candidate = None if best is None else {'request_id':best[1][0],'decode_step':best[1][1]}
        if not finite:reason = 'nonfinite_composed_state';candidate = None
        values = ids.tolist()
        if len(values)!=6 or len(set(values))!=6:raise ValueError('Gamma-only CPU Gate must return Top6')
        return {'ids':values,'state':state,'candidate':candidate,
            'score':None if best is None else best[0],
            'attention_score':None if best is None else best[4],
            'embedding_score':None if best is None else best[5],
            'raw_candidates':raw_count,'valid_candidates':count,'fallback_reason':reason,
            'native_baseline_equal':None,'exact_token_pool_used':False}

    def predict(self,step,z0,a0,e,input_id,formulas=None):
        import torch
        self.bank.guard()
        if self.closed or self.pending is not None or type(step) is not int or step!=self.completed or not 0<=step<CAPACITY:
            raise ValueError('Prediction requires the next uncommitted real Token exactly once')
        if type(input_id) is not int or input_id<0:raise ValueError('Actual consumed Token ID must be nonnegative integer')
        requested = FORMULAS if formulas is None else tuple(formulas)
        if len(set(requested))!=len(requested) or any(name not in FORMULAS for name in requested):
            raise ValueError('Unknown or duplicate L1 formula')
        z0,a0,e = _vector(z0,'z0'),_vector(a0,'a0'),_vector(e,'embedding')
        matched = self.matcher.match(1,a0,e,step)
        query = matched.keys.numpy()
        raw_key,raw_valid,raw_zero = _raw_unit(e.float().numpy().reshape(1,HIDDEN))
        z_key,z_valid,z_zero = _project(self.bank.gate,z0.reshape(1,HIDDEN))
        self.pending = {'step':step,'input_id':input_id,'a0':a0.clone(),'e':e.clone(),
            'gate_keys':query.copy(),'gate_valid':list(matched.valid),'gate_zero':list(matched.zero),
            'raw_key':raw_key[0].copy(),'raw_valid':bool(raw_valid[0]),
            'z_key':z_key[0].copy(),'z_valid':bool(z_valid[0])}
        raw_count = self.allowed_count+max(0,step-1)
        query_reason = None
        for valid,zero in zip(matched.valid,matched.zero):
            if not valid:query_reason = 'zero_query' if zero else 'nonfinite_query';break
        areas = []
        for area,part,n in (('offline',self.bank.offline,len(self.bank.coordinates)),('online',self.online,step)):
            mask = _common(part['states'][:n])
            if area=='offline':mask &= self.allowed
            else:mask &= np.arange(n)>=1
            scores = {name:part[name][:n]@key for name,key in
                (('a',query[0]),('e',query[1]),('raw',raw_key[0]),('z',z_key[0]))}
            areas.append((area,part,n,mask,scores))
        baseline_best,baseline_count = self._pick(areas,'gate',.5)
        if query_reason is not None:baseline_best = None
        baseline_reason = query_reason or (None if baseline_best is not None else
            'no_history' if raw_count==0 else 'no_valid_candidate')
        baseline = self._route(z0,baseline_best,baseline_reason,baseline_count,raw_count)
        native_best = self._native_pick(matched)
        native_reason = query_reason or (None if native_best is not None else
            'no_history' if raw_count==0 else 'no_valid_candidate')
        native = self._route(z0,native_best,native_reason,int(matched.valid_candidates),raw_count)
        equal = (baseline['candidate']==native['candidate'] and baseline['fallback_reason']==native['fallback_reason']
            and baseline['valid_candidates']==native['valid_candidates'] and _same_bf16(baseline['state'],native['state'])
            and baseline['ids']==native['ids'])
        if not equal:raise ValueError('CPU NumPy baseline differs from frozen native Matcher candidate/fallback/state/Top6')
        baseline['native_baseline_equal'] = True
        result = {}
        for name in requested:
            if name==BASELINE:result[name] = baseline;continue
            used_exact = False
            if name=='exact_token_then_a':
                best,count = self._pick(areas,'a_only',token_id=input_id)
                used_exact = best is not None and query_reason is None
                if not used_exact:
                    result[name] = dict(baseline,native_baseline_equal=None,exact_token_pool_used=False)
                    continue
            elif name=='state_z0':best,count = self._pick(areas,'state')
            else:
                meta = FORMULA_SPECS[name]
                best,count = self._pick(areas,'raw' if meta['embedding_space']=='raw' else 'gate',meta['beta_embedding'])
            reason = query_reason
            if reason is None and name.startswith('raw_') and not raw_valid[0]:
                reason = 'zero_raw_embedding_query' if raw_zero[0] else 'nonfinite_raw_embedding_query'
            if reason is None and name=='state_z0' and not z_valid[0]:
                reason = 'zero_state_query' if z_zero[0] else 'nonfinite_state_query'
            if reason is not None:best = None
            reason = reason or (None if best is not None else 'no_history' if raw_count==0 else 'no_valid_candidate')
            value = self._route(z0,best,reason,count,raw_count)
            value['exact_token_pool_used'] = used_exact
            result[name] = value
        return result

    def commit(self,step,e,a0,m0,a1,input_id):
        from .history_bitwidth_codec import row_states,symmetric_encode
        import torch
        self.bank.guard()
        if (self.closed or self.pending is None or type(step) is not int
                or step!=self.completed or step!=self.pending['step']):
            raise ValueError('Commit requires exactly one sealed prediction for this Token')
        e,a0,m0,a1 = (_vector(value,name) for value,name in ((e,'embedding'),(a0,'a0'),(m0,'m0'),(a1,'a1')))
        if (type(input_id) is not int or input_id!=self.pending['input_id'] or not _same_bf16(e,self.pending['e'])
                or not _same_bf16(a0,self.pending['a0'])):
            raise ValueError('Commit changed previously revealed Token/query identity')
        if step>=1:
            staged = self.pending
            self.online['a'][step],self.online['e'][step] = staged['gate_keys']
            self.online['raw'][step] = staged['raw_key'];self.online['raw_valid'][step] = staged['raw_valid']
            self.online['z'][step] = staged['z_key'];self.online['z_valid'][step] = staged['z_valid']
            for name,value in (('m',m0),('a_value',a1)):
                q,scale,_ = symmetric_encode(value.float().numpy().reshape(1,HIDDEN),8)
                self.online[name][step] = q[0];self.online[name+'_scale'][step] = scale[0]
            flags = row_states(*[np.array([x],bool) for x in
                (staged['gate_valid'][0],staged['gate_zero'][0],staged['gate_valid'][1],staged['gate_zero'][1],
                 bool(torch.isfinite(a1).all()),bool(torch.isfinite(m0).all()))])
            self.online['states'][step] = flags[0];self.online['tokens'][step] = input_id
        self.completed += 1;self.pending = None

    def end_request(self):
        if self.pending is not None:raise ValueError('Cannot close with an uncommitted real Token')
        self.closed = True;self.matcher = None;self.online.clear()
