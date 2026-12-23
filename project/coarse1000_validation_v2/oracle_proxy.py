"""Strict, causal scalar audit of a small fixed set of smoke predictions.

Only information already passed to ``predict`` and currently legal historical
rows are inspected.  Vectors from history are views, never N-by-H copies.
Native/BLAS and scalar FP32 reductions may differ: every resulting disagreement
is retained and fails the audit; a near tie is diagnostic, not a tolerance.
"""
from __future__ import annotations
import hashlib
import math

from . import scalar_oracle as scalar


class Audit:
    def __init__(self,gate,*,guard=lambda:None,steps=(0,1),targets=(1,12,26)):
        self.gate=gate;self.steps=frozenset(steps);self.targets=frozenset(targets)
        if not callable(guard):raise ValueError('Live guard is required')
        self.guard=guard
        self.events=[];self._parameters={}

    def parameters(self,target):
        if target not in self._parameters:
            import torch
            gamma,weight=self.gate.layers[target]
            if (gamma.device.type!='cpu' or gamma.dtype!=torch.bfloat16 or
                    weight.device.type!='cpu' or weight.dtype!=torch.float32):
                raise ValueError('Expected original CPU BF16 gamma and FP32 gate')
            self._parameters[target]=(gamma.contiguous().view(torch.uint16).tolist(),weight.tolist())
        return self._parameters[target]

    def proxy(self,arm,predictor,state):return PredictorProxy(self,arm,predictor,state)

    def summary(self):
        failed=[x for x in self.events if not x['passed']]
        return {'schema':'coarse1000-validation-scalar-oracle-v1',
                'passed':bool(self.events) and not failed,'events':self.events,
                'checked_events':len(self.events),'failed_events':len(failed),
                'scope':{'decode_steps':sorted(self.steps),'target_layers':sorted(self.targets),
                         'historical_candidates':'legal snapshot at prediction cutoff'},
                'note':'Scalar FP32 accumulation may differ from BLAS; disagreements are not waived.'}


def _words(value):
    import torch
    if not isinstance(value,torch.Tensor) or value.device.type!='cpu' or value.dtype!=torch.bfloat16:
        raise ValueError('Only revealed CPU BF16 inputs are allowed')
    return value.detach().reshape(-1).contiguous().view(torch.uint16).tolist()


def _legal_candidates(state,target,request_id,group,step,cutoff,guard=lambda:None):
    """Independently reproduce identity/causality; borrow per-row array views."""
    li=state.target_layers.index(target)
    ai=state.value_layers.index(target);mi=state.value_layers.index(target-1)
    result=[]
    for source in ('coarse','fine'):
        area=state.coarse if source=='coarse' else state.fine
        coords=state.coarse_coordinates if source=='coarse' else state.coordinates
        for i,c in enumerate(coords):
            if i%128==0:guard()
            if c is None:continue
            rid,grp,u=c['request_id'],c['document_group'],c['decode_step']
            if source=='coarse':legal=rid!=request_id and grp!=group
            else:legal=(bool(state._active[i]) and int(state._published[i])<=cutoff and
                        ((rid==request_id and u<step) or (rid!=request_id and grp!=group)))
            if not legal:continue
            result.append({'source':source,'request_id':rid,'document_group':grp,'decode_step':u,
                'active':True,'publish_seq':0 if source=='coarse' else int(state._published[i]),
                'flag':int(area['flags'][li,i]),'key_a':area['keys_a'][li,i],
                'key_m':area['keys_m'][li,i], 'a_value':area['values_a'][i,ai],
                'm_value':area['values_m'][i,mi]})
    return result


class PredictorProxy:
    def __init__(self,audit,arm,predictor,state):
        self.audit,self.arm,self.inner,self.state=audit,arm,predictor,state

    def predict(self,target,z,query_a,query_m,*,request_id,group,step,cutoff):
        if target not in self.audit.targets or step not in self.audit.steps:
            return self.inner.predict(target,z,query_a,query_m,request_id=request_id,
                                      group=group,step=step,cutoff=cutoff)
        # Snapshot is assembled before the real predictor changes statistics.
        if cutoff!=self.state.sequence:raise ValueError('Smoke cutoff differs from current state')
        candidates=_legal_candidates(self.state,target,request_id,group,step,cutoff,self.audit.guard)
        gamma,weight=self.audit.parameters(target)
        qa=scalar.project_key(_words(query_a),gamma,weight,guard=self.audit.guard)
        qm=scalar.project_key(_words(query_m),gamma,weight,guard=self.audit.guard)
        reference=scalar.event(z=_words(z),gamma=gamma,weight=weight,qa=qa['key'],qm=qm['key'],
            candidates=candidates,request_id=request_id,group=group,step=step,cutoff=cutoff,
            query_status=(qa,qm),guard=self.audit.guard)
        actual=self.inner.predict(target,z,query_a,query_m,request_id=request_id,
                                  group=group,step=step,cutoff=cutoff)
        observed={'candidate':actual['candidate'],'source':actual['source'],
                  'fallback_reason':actual['fallback_reason'],'state':_words(actual['state']),'ids':actual['ids']}
        comparison=scalar.compare(reference,observed)
        diffs=[]
        for calculated,native in zip((qa,qm),actual['query_keys']):
            vals=native.detach().cpu().tolist();finite=[abs(float(a)-float(b)) for a,b in zip(calculated['key'],vals)
                                                         if math.isfinite(float(a)) and math.isfinite(float(b))]
            diffs.append(max(finite,default=None))
        event={'arm':self.arm,'request_id':request_id,'decode_step':step,'target_layer':target,
               'legal_publish_cutoff':cutoff,'legal_snapshot_count':len(candidates),
               'passed':comparison['passed'],'checks':comparison['checks'],
               'scalar_candidate':reference['candidate'],'native_candidate':
                    None if actual['candidate'] is None else [actual['candidate']['request_id'],actual['candidate']['decode_step']],
               'scalar_source':reference['source'],'native_source':actual['source'],
               'scalar_fallback':reference['fallback_reason'],'native_fallback':actual['fallback_reason'],
               'scalar_top6':reference['ids'],'native_top6':list(actual['ids']),
               'scalar_state_sha256':hashlib.sha256(b''.join(int(w).to_bytes(2,'little') for w in reference['state'])).hexdigest(),
               'native_state_sha256':hashlib.sha256(b''.join(int(w).to_bytes(2,'little') for w in observed['state'])).hexdigest(),
               'query_key_max_abs_differences':diffs,'scalar_runner_up_gap':reference['scalar_runner_up_gap'],
               'scalar_gate_logit_gap':reference['scalar_gate_logit_gap'],'boundary_tie':reference['boundary_tie']}
        self.audit.events.append(event)
        return actual
