"""Paired CPU accuracy replay for attention/MoE retrieval weights.

The frozen predictor executes first and remains the 50:50 reference. Only its
last query keys are borrowed for two exact scans of the same legal row pool.
No model, Gate, history value, online commit or C++ implementation is changed.
This audit path is not a predictor latency benchmark.
"""
from __future__ import annotations

import numpy as np

from .history_bitwidth_core import History as _History,Request as _Request

BASELINE = 'a50_m50'
WEIGHTED = 'a70_m30'
METHODS = (BASELINE,WEIGHTED)


def common_valid(states):
    """The frozen packed matcher's complete joint-key/paired-value mask."""
    states = np.asarray(states,np.uint8)
    a,m = states&3,(states>>2)&3
    va,vm = (states>>4)&3,(states>>6)&3
    return (a==1)&(m==1)&((va==1)|(va==2))&((vm==1)|(vm==2))


def weighted_scores(attention,moe,method):
    attention,moe = np.asarray(attention),np.asarray(moe)
    if attention.dtype!=np.float32 or moe.dtype!=np.float32 or attention.shape!=moe.shape:
        raise ValueError('Both branch scores must have the same FP32 geometry')
    if method==BASELINE:return np.float32(.5)*(attention+moe)
    if method==WEIGHTED:return np.float32(.7)*attention+np.float32(.3)*moe
    raise ValueError('Only frozen50:50 and preset70:30 scores are permitted')


class _CaptureMatcher:
    """One bounded Match reference; all native operations delegate unchanged."""
    def __init__(self,matcher):
        self.inner = matcher;self.last = None;self.match_calls = 0

    def match(self,layer,a,m,step):
        value = self.inner.match(layer,a,m,step)
        self.last = (layer,step,value);self.match_calls += 1
        return value

    def __getattr__(self,name):return getattr(self.inner,name)


class History(_History):
    def __init__(self,values,keys,gate,module,metadata,provider):
        super().__init__(values,keys,gate,module,metadata,provider)
        self._validate_format()

    @classmethod
    def from_history(cls,history):
        """Borrow every existing history array and parameter; make no library copy."""
        if not isinstance(history,_History):raise TypeError('An existing packed History is required')
        result = cls.__new__(cls)
        result.__dict__.update(history.__dict__)
        result._validate_format()
        return result

    def _validate_format(self):
        if self.values.bits!=8 or self.keys.bits!=32:
            raise ValueError('This comparison requires fixed INT8 values and FP32 keys')
        if tuple(self.layers)!=tuple(range(2,27)):
            raise ValueError('All physical target layers2..26 are required')
        if len(self.groups)!=len(self.coordinates) or any(a>=b for a,b in zip(self.coordinates,self.coordinates[1:])):
            raise ValueError('Original canonical history coordinates/groups must be intact')
        for layer in self.layers:
            part = self.keys.layers[layer]
            for name in ('a','old'):
                matrix = part[name][0]
                if (matrix.dtype!=np.float32 or matrix.shape!=(len(self.coordinates),64)
                        or not matrix.flags.c_contiguous):
                    raise ValueError('Borrowed native FP32 key matrices must remain C contiguous')

    def for_request(self,record):
        # The parent constructor only receives identity/group; evaluation truth
        # and the complete current-request arrays never become predictor state.
        return Request(self,{'id':str(record['id']),'document_group':record['document_group']})


class Request(_Request):
    def __init__(self,history,record):
        super().__init__(history,record)
        self.matcher = _CaptureMatcher(self.matcher)

    def _areas(self,layer,query):
        """One SGEMV per branch/area, before either weighting is applied."""
        areas = []
        for area,part,n in (('offline',self.bank.keys.layers[layer],len(self.bank.coordinates)),
                            ('online',self.online[layer],self.step)):
            mask = common_valid(part['state'][:n])
            bits = self.allowed if area=='offline' else part['allowed']
            mask &= np.unpackbits(bits,count=n,bitorder='little').astype(bool)
            if area=='online':mask &= np.arange(n)>=1
            # Complete native matrix geometry, not a gathered eligible submatrix.
            a = part['a'][0][:n]@query[0]
            m = part['old'][0][:n]@query[1]
            areas.append((area,mask,a,m))
        return areas

    def _pick(self,areas,method,query_valid):
        best = None;count = 0
        for area,mask,a,m in areas:
            count += int(mask.sum())
            if not query_valid:continue
            score = weighted_scores(a,m,method)
            finite = mask&np.isfinite(score)
            if not finite.any():continue
            index = int(np.argmax(np.where(finite,score,-np.inf)))
            coordinate = self.bank.coordinates[index] if area=='offline' else (self.rid,index)
            row = (float(score[index]),coordinate,area,index,float(a[index]),float(m[index]))
            if best is None or row[0]>best[0] or (row[0]==best[0] and row[1]<best[1]):best = row
        return best,count

    def _route_choice(self,layer,z,best,count,query_reason,raw):
        reason = query_reason
        if reason is None and best is None:reason = 'no_history' if raw==0 else 'no_valid_candidate'
        candidate = None
        if best is None:
            state,ids,finite = self.matcher.route(layer,z,z,z,False)
        else:
            rid,u = best[1]
            mr,ms = self._row(rid,u,layer-1,'ffn')
            ar,asc = self._row(rid,u,layer,'a')
            state,ids,finite = self.matcher.route_packed(layer,z,mr,ar,ms,asc,8,True)
            candidate = {'request_id':rid,'decode_step':u}
        if not finite:reason = 'nonfinite_composed_state';candidate = None
        values = ids.tolist()
        if len(values)!=6 or len(set(values))!=6:raise ValueError('Prediction cardinality changed')
        return {'ids':values,'state':state,'candidate':candidate,'fallback_reason':reason,
            'raw_candidates':raw,'valid_candidates':count,'score':None if best is None else best[0],
            'attention_score':None if best is None else best[4],
            'moe_score':None if best is None else best[5],'profile_ns':None}

    def predict_pair(self,layer,z):
        """Use one real query event and return both preset paired-row predictions."""
        import torch
        before = self.matcher.match_calls
        original = super().first(layer,z)
        if self.matcher.match_calls!=before+1 or self.matcher.last[:2]!=(layer,self.step):
            raise RuntimeError('Frozen first must produce exactly one captured query Match')
        matched = self.matcher.last[2]
        query = matched.keys.numpy()
        reason = None
        for valid,zero in zip(matched.valid,matched.zero):
            if not valid:reason = 'zero_query' if zero else 'nonfinite_query';break
        areas = self._areas(layer,query)
        raw = original['raw_candidates']
        choices = {}
        for method in METHODS:
            best,count = self._pick(areas,method,reason is None)
            choices[method] = self._route_choice(layer,z,best,count,reason,raw)
        custom = choices[BASELINE]
        equal = (custom['candidate']==original['candidate']
            and custom['fallback_reason']==original['fallback_reason']
            and custom['valid_candidates']==original['valid_candidates']
            and custom['raw_candidates']==original['raw_candidates']
            and custom['state'].shape==original['state'].shape
            and custom['state'].dtype==original['state'].dtype
            and torch.equal(custom['state'].view(torch.uint16),original['state'].view(torch.uint16))
            and custom['ids']==original['ids'])
        if not equal:
            raise ValueError('Custom50:50 differs from frozen native parent at '+str((self.rid,self.step,layer))+': '+str({
                'native_candidate':original['candidate'],'custom_candidate':custom['candidate'],
                'native_fallback':original['fallback_reason'],'custom_fallback':custom['fallback_reason'],
                'native_score':original['score'],'custom_score':custom['score']}))
        # Deliver the actual parent result as the reference, not its recomputed
        # audit substitute. Neither result mutates current truth or online values.
        result = {BASELINE:dict(original,attention_score=custom['attention_score'],moe_score=custom['moe_score'],
            attention_weight=.5,moe_weight=.5,native_baseline_equal=True,
            custom_baseline_score=custom['score']),
            WEIGHTED:dict(choices[WEIGHTED],attention_weight=.7,moe_weight=.3,native_baseline_equal=None)}
        return result
