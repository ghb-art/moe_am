"""Audit-only native MoE search with the original cached attention score.

Any NumPy error policy other than all-ignore delegates to the original NumPy
prediction. This variant and its memory/timing must be independently audited.
"""
from __future__ import annotations
from . import history_evaluation as old
from .local_single_cpu_prestage import PrestagedCpuRequest


class CachedNativeSearchRequest(PrestagedCpuRequest):
    def reveal(self,branch,layer,value):
        # The audit feeds the baseline's already-owned CPU snapshot. Retain a
        # view/reference rather than duplicating current or historical values.
        from .local_cross_layer_index import LocalRequest
        if value.device.type!='cpu':raise ValueError('Audit requires baseline-owned CPU snapshots')
        return LocalRequest.reveal(self,branch,layer,value)

    def _predict(self,layer,z,true_m,q_m,m_valid,m_zero,stage):
        import numpy as np
        from .local_cross_layer_index import LocalRequest
        policy=np.geterr()
        if set(policy)!={'divide','over','under','invalid'} or any(x!='ignore' for x in policy.values()):
            return LocalRequest._predict(self,layer,z,true_m,q_m,m_valid,m_zero,stage)
        return self._cached_native_predict(layer,z,true_m,q_m,m_valid,m_zero,stage)

    def _cached_native_predict(self,layer,z,true_m,q_m,m_valid,m_zero,stage):
        import numpy as np
        import torch
        if stage!='first' or true_m is not None or self.profile:
            raise ValueError('Native candidate supports audit-only single-stage prediction')
        event=self.events[layer]
        reason=None
        if not event['q_a_valid']:
            reason='zero_query' if event['q_a_zero'] else 'nonfinite_query'
        elif not m_valid:
            reason='zero_query' if m_zero else 'nonfinite_query'
        parts={};audit_parts={};valid_total=0
        for area in ('offline','online'):
            part=self.offline[layer] if area=='offline' else self.online[layer]
            n=len(self.offline_coordinates) if area=='offline' else event['n']
            result=self.bank.search_engine.area_cached(part['old'][0][:n],q_m,event['scores_a'].get(area),
                part['a'][1][:n],part['old'][1][:n],
                part['value_a'][:n],part['value_m'][:n],a_valid=event['q_a_valid'],
                m_valid=m_valid,online=area=='online')
            parts[area]=result;valid_total+=result['valid_count']
            if self.audit:
                start=0 if area=='offline' else min(1,n)
                coords=self.offline_coordinates if area=='offline' else [(self.ref['id'],u) for u in range(start,n)]
                audit_parts[area]={'row_coordinates':list(coords),
                    'valid_mask':result['valid_mask'][start:].copy(),
                    'attention_scores':None if result['attention_scores'] is None else result['attention_scores'][start:].copy(),
                    'moe_scores':None if result['moe_scores'] is None else result['moe_scores'][start:].copy(),
                    'masked_scores':None if result['masked_scores'] is None else result['masked_scores'][start:].copy()}
        choice=None if reason else self.bank.search_engine.choose(parts['offline'],parts['online'],
                                                                    self.offline_coordinates,self.ref['id'])
        raw_count=len(self.offline_coordinates)+max(0,event['n']-1)
        if reason is None and choice is None:
            reason='no_history' if raw_count==0 else 'no_valid_candidate'
        z=z.detach().reshape(-1).to(self.bank.gate.device);state=z
        selected_m=selected_a=candidate=None
        best_score=best_a=best_m=None
        if choice is not None:
            area,(rid,u),index=choice;part=parts[area]
            best_score=part['best_score'];best_a=float(part['attention_scores'][index]);best_m=float(part['moe_scores'][index])
            history=self.bank.record_by_id[rid] if area=='offline' else self.completed[u]
            selected_a=history['a'][u,layer] if area=='offline' else history[('a',layer)]
            selected_m=history['ffn'][u,layer-1] if area=='offline' else history[('ffn',layer-1)]
            state=(z+selected_m.to(self.bank.gate.device))+selected_a.to(self.bank.gate.device)
            if state.dtype!=torch.bfloat16 or not old._finite(state):
                reason,choice,selected_m,selected_a='nonfinite_composed_state',None,None,None;state=z
            else:candidate={'request_id':rid,'decode_step':u}
        ids=old._native_ids(self.bank.gate,layer,state,'native',self.bank.top_k,self.bank.expert_count)
        return {'ids':ids,'candidate':candidate,'fallback_reason':reason,
            'valid_candidates':valid_total,'raw_candidates':raw_count,'score':best_score if candidate else None,
            'attention_score':best_a if candidate else None,'moe_score':best_m if candidate else None,
            'state':state,'selected_m':selected_m,'selected_a':selected_a,
            'audit':audit_parts if self.audit else None,'profile':None}


def borrow_cached_request(left,engine):
    """Share read-only offline keys/values, allocate only independent online slots.

    Audit helper only. Current token vectors will be revealed separately by
    the worker. No historical key or value tensor is copied by this function.
    """
    import numpy as np
    from types import SimpleNamespace
    right=object.__new__(CachedNativeSearchRequest)
    # A shallow bank proxy keeps all original immutable historical storage.
    right.bank=SimpleNamespace(**left.bank.__dict__);right.bank.search_engine=engine
    right.ref=dict(left.ref);right.capacity=left.capacity;right.audit=True
    right.offline_coordinates=left.offline_coordinates;right.offline=left.offline
    right.online={}
    for layer in left.bank.layers:
        right.online[layer]={k:(np.empty((left.capacity,left.bank.expert_count),np.float32),
                                np.zeros(left.capacity,bool),np.zeros(left.capacity,bool))
                             for k in ('a','old')}
        right.online[layer].update({k:np.zeros(left.capacity,bool) for k in ('value_a','value_m')})
    right.completed=[];right.current={};right.step=None;right.version=0;right.events={}
    right.predicted=set();right.profile=False
    return right
