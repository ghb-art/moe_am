"""Causal online broker for the history-prefix timing experiment.

The broker accepts only branch vectors explicitly revealed to it and immutable
snapshots of completed tokens. Offline records must exclude the active request.
It never accesses the current request's full trace or future token rows.
"""
from __future__ import annotations

import time

from . import history_evaluation as old
from .common import check_lease
from .history_full_accuracy import FullBank, project_components, select_full

METHODS=('baseline','time','space','full')
STAGES=('first','corrected')


class _ProfileGate:
    """GPU events are used only in a separate, explicitly instrumented pass."""
    def __init__(self,inner):
        self.inner=inner;self.device=inner.device;self.events=[]
    def _call(self,kind,fn,*args):
        import torch
        if self.device.type!='cuda':return fn(*args)
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        start.record();result=fn(*args);end.record();self.events.append((kind,start,end))
        return result
    def project(self,*args):return self._call('project',self.inner.project,*args)
    def route(self,*args):return self._call('route',self.inner.route,*args)
    def transfer(self,value):return self._call('transfer',value.to,self.device)
    def report(self):
        totals={'project_gpu_ms':0.,'route_gpu_ms':0.,'transfer_gpu_ms':0.}
        for kind,start,end in self.events:
            end.synchronize();totals[kind+'_gpu_ms']+=start.elapsed_time(end)
        return totals


class CausalPredictor:
    """Offline index plus explicitly revealed current and completed history."""
    def __init__(self,offline_records,gate,method,request_ref,*,layers=tuple(range(2,27)),
                 expert_count=64,top_k=6,lease_path=None):
        if method not in METHODS:raise ValueError('Unknown history method')
        if any(str(r['id'])==str(request_ref['id']) for r in offline_records):
            raise ValueError('Offline index must not contain the current request')
        self.ref=dict(id=str(request_ref['id']),document_group=request_ref['document_group'])
        self.records={str(r['id']):r for r in offline_records};self.gate=gate;self.method=method
        self.layers=tuple(layers);self.expert_count=expert_count;self.top_k=top_k;self.lease_path=lease_path
        self.completed=[];self.step=None;self.current={};self._online_cache={}
        self.profile=False
        self.old_bank=(old.FeatureBank(offline_records,gate,self.layers,expert_count,lease_path)
                       if method in ('time','space') else None)
        self.full_bank=(FullBank(offline_records,gate,self.layers,expert_count,lease_path)
                        if method=='full' else None)

    def reset(self):
        self.completed=[];self.step=None;self.current={};self._online_cache={}

    def begin_token(self,step):
        if self.step is not None or type(step) is not int or step!=len(self.completed):
            raise ValueError('Decode steps must be consecutive and previous token complete')
        self.step=step;self.current={}

    def reveal(self,branch,layer,value):
        if self.step is None or branch not in ('a','ffn') or type(layer) is not int or layer<0:
            raise ValueError('Invalid branch reveal')
        key=(branch,layer)
        if key in self.current:raise ValueError('A branch was revealed twice')
        # Caller owns stream dependency and lifetime; keep a detached reference.
        self.current[key]=value.detach().reshape(-1)

    def snapshot(self,layer,stage,zknown,*,true_m=None,preserved=None):
        if self.step is None or layer not in self.layers or stage not in STAGES:
            raise ValueError('Invalid prediction trigger')
        required=[]
        if self.method in ('space','full'):
            required=([('a',layer-1),('ffn',layer-2)] if self.method=='space' else
                      [('a',j) for j in range(layer)]+[('ffn',j) for j in range(layer-1)])
            if stage=='corrected':
                if self.method=='space':required[-1]=('ffn',layer-1)
                else:required.append(('ffn',layer-1))
        if any(k not in self.current for k in required):raise ValueError('Query branch was not yet revealed')
        if stage=='corrected' and true_m is None:raise ValueError('Correction needs true MoE output')
        return {'ref':dict(self.ref),'step':self.step,'layer':layer,'stage':stage,
                'current':{k:self.current[k] for k in required},'completed':tuple(self.completed),
                'z':zknown.detach().reshape(-1),'true_m':None if true_m is None else true_m.detach().reshape(-1),
                'preserved':preserved}

    def finish_token(self):
        if self.step is None:raise ValueError('No active token')
        if self.method=='full':required={('a',j) for j in range(27)}|{('ffn',j) for j in range(26)}
        elif self.method in ('time','space'):
            required={('a',j) for j in range(1,27)}|{('ffn',j) for j in range(26)}
        else:required=set()
        if self.method!='baseline' and not required.issubset(self.current):
            raise ValueError('Cannot append an incomplete token')
        self.completed.append(dict(self.current));self.step=None;self.current={}

    def _projection(self,layer,vectors):
        import torch
        return project_components(self.gate,layer,torch.stack([v.reshape(-1) for v in vectors]),self.expert_count)

    def _online(self,snapshot,layer,kind):
        """Build keys lazily only for tokens already completed at trigger."""
        import numpy as np
        history=snapshot['completed'];out=[]
        for u in range(1,min(len(history),snapshot['step'])):
            cache_key=(u,layer,kind)
            if cache_key not in self._online_cache:
                h,prev=history[u],history[u-1]
                if kind=='old':
                    vectors=[prev[('ffn',layer-1)],prev[('a',layer)],h[('a',layer-1)],
                             h[('ffn',layer-2)],h[('ffn',layer-1)]]
                else:
                    vectors=[h[('a',j)] for j in range(layer)]+[h[('ffn',j)] for j in range(layer)]
                self._online_cache[cache_key]=self._projection(layer,vectors)
            out.append((dict(id=self.ref['id'],group=self.ref['document_group'],step=u),self._online_cache[cache_key]))
        return out

    def _legacy_view(self,snapshot):
        import numpy as np
        l=snapshot['layer'];stage=snapshot['stage'];ref=snapshot['ref'];step=snapshot['step']
        view=self.old_bank.view(ref,step,l,stage); names=('time_m','time_a','space_a','space_m' if stage=='first' else 'correct_m')
        for candidate,(keys,valid,zero) in self._online(snapshot,l,'old'):
            view['raw_count']+=1
            columns=[0,1,2,3 if stage=='first' else 4]
            for name,i in zip(names,columns):
                view['audit'][name]['zero']+=int(bool(zero[i]))
                view['audit'][name]['nonfinite']+=int(not bool(valid[i]) and not bool(zero[i]))
            if all(bool(valid[i]) for i in columns):
                view['candidates'].append(candidate)
                for name,i in zip(names,columns):view['keys'][name]=np.concatenate((view['keys'][name],keys[i:i+1]),axis=0)
        order=sorted(range(len(view['candidates'])),key=lambda i:(view['candidates'][i]['id'],view['candidates'][i]['step']))
        view['candidates']=[view['candidates'][i] for i in order]
        for name in names:view['keys'][name]=view['keys'][name][order]
        view['valid_count']=len(order)
        return view

    def _full_view(self,snapshot):
        import numpy as np
        l=snapshot['layer'];stage=snapshot['stage'];count=2*l-1 if stage=='first' else 2*l
        view=self.full_bank.view(snapshot['ref'],snapshot['step'],l,stage)
        extra=self._online(snapshot,l,'full')
        if extra:
            view['candidates'].extend(x[0] for x in extra)
            for key,i in [('keys',0),('valid',1),('zero',2)]:
                view[key]=np.concatenate([view[key],np.stack([x[1][i][:count] for x in extra])],axis=0)
            order=sorted(range(len(view['candidates'])),key=lambda i:(view['candidates'][i]['id'],view['candidates'][i]['step']))
            view['candidates']=[view['candidates'][i] for i in order]
            for key in ('keys','valid','zero'):view[key]=view[key][order]
            view['raw_count']=len(order)
        return view

    def _historical_values(self,snapshot,candidate,needs_m):
        rid=candidate['id'];u=int(candidate['step']);l=snapshot['layer']
        if rid==self.ref['id']:
            if not 1<=u<snapshot['step'] or u>=len(snapshot['completed']):
                raise ValueError('Attempt to resolve future online history')
            h=snapshot['completed'][u]
            return h[('ffn',l-1)] if needs_m else None,h[('a',l)]
        r=self.records.get(rid)
        if r is None or r['document_group']==self.ref['document_group']:
            raise ValueError('Forbidden offline candidate')
        return r['ffn'][u,l-1] if needs_m else None,r['a'][u,l]

    def predict(self,snapshot):
        """End-to-end synchronous predictor callable by replay or worker queue."""
        if self.profile:
            native=self.gate;proxy=_ProfileGate(native);self.gate=proxy
            try:
                value=self._predict(snapshot)
                value['gpu_profile']=proxy.report()
                return value
            finally:self.gate=native
        return self._predict(snapshot)

    def _predict(self,snapshot):
        import numpy as np
        import torch
        check_lease(self.lease_path);start=time.perf_counter_ns()
        profile_parts={}
        method=self.method;l=snapshot['layer'];stage=snapshot['stage'];step=snapshot['step']
        part=time.perf_counter_ns()
        z=(self.gate.transfer(snapshot['z']) if self.profile else snapshot['z'].to(self.gate.device));m=snapshot['true_m']
        if m is not None:m=self.gate.transfer(m) if self.profile else m.to(self.gate.device)
        if self.profile:profile_parts['current_state_transfer_wall_ms']=(time.perf_counter_ns()-part)/1e6
        query={}
        if method in ('time','space'):
            current=snapshot['current'];prev=snapshot['completed'][-1] if step and snapshot['completed'] else None
            components=[];names=[]
            if prev is not None and method=='time' and stage=='first':
                names+=['time_m','time_a'];components += [prev[('ffn',l-1)],prev[('a',l)]]
            if method=='space':
                names+=['space_a','space_m' if stage=='first' else 'correct_m']
                components += [current[('a',l-1)],current[('ffn',l-2 if stage=='first' else l-1)]]
            if components:
                part=time.perf_counter_ns()
                values,valid,zero=self._projection(l,components)
                if self.profile:profile_parts['query_projection_wall_ms']=(time.perf_counter_ns()-part)/1e6
                query={name:(values[i],bool(valid[i]),bool(zero[i])) for i,name in enumerate(names)}
            preserved=snapshot['preserved']
            # Temporal correction reuses the first-stage choice; it does not
            # repeat matching or add a filtering charge that cannot affect it.
            part=time.perf_counter_ns()
            if method=='time' and stage=='corrected':
                view={'keys':{},'candidates':[],'raw_count':0,'valid_count':0}
            else:view=self._legacy_view(snapshot)
            if self.profile:profile_parts['candidate_view_wall_ms']=(time.perf_counter_ns()-part)/1e6
            allowed={(x['id'],x['step']) for x in view['candidates']}
            if stage=='corrected' and method=='time' and preserved and preserved.get('candidate_internal'):
                allowed.add((preserved['candidate_internal']['id'],preserved['candidate_internal']['step']))
            def resolve(candidate,*,needs_m):
                if (candidate['id'],candidate['step']) not in allowed:raise ValueError('Candidate outside frozen view')
                hm,ha=self._historical_values(snapshot,candidate,needs_m)
                if self.profile:
                    transfer_start=time.perf_counter_ns()
                    hm=self.gate.transfer(hm) if hm is not None else None;ha=self.gate.transfer(ha)
                    profile_parts['history_transfer_wall_ms']=(time.perf_counter_ns()-transfer_start)/1e6
                return hm,ha
            # _materialize needs no candidate view for preserved temporal correction.
            part=time.perf_counter_ns()
            prediction=old._materialize(method,query,view,resolve,self.ref,step,l,stage,z,self.gate,
                'native',self.top_k,self.expert_count,true_m=m,preserved=preserved,score_cache={})
            if self.profile:profile_parts['select_transfer_route_wall_ms']=(time.perf_counter_ns()-part)/1e6
            candidate=prediction['candidate'];reason=prediction['fallback_reason'];ids=prediction['ids']
            count=(preserved.get('history_view_valid',0) if method=='time' and stage=='corrected' and preserved else view['valid_count'])
            raw_count=(preserved.get('history_view_raw',0) if method=='time' and stage=='corrected' and preserved else view['raw_count'])
            prediction['history_view_valid']=count;prediction['history_view_raw']=raw_count;internal=prediction
            candidate_audit=view.get('audit',{})
        elif method=='full':
            current=snapshot['current'];vectors=[current[('a',j)] for j in range(l)]+[current[('ffn',j)] for j in range(l-1)]
            if stage=='corrected':vectors.append(current[('ffn',l-1)])
            part=time.perf_counter_ns();values,valid,zero=self._projection(l,vectors)
            if self.profile:profile_parts['query_projection_wall_ms']=(time.perf_counter_ns()-part)/1e6
            part=time.perf_counter_ns();view=self._full_view(snapshot)
            if self.profile:profile_parts['candidate_view_wall_ms']=(time.perf_counter_ns()-part)/1e6
            part=time.perf_counter_ns()
            candidate,score,reason,audit=select_full(values,valid,zero,view);count=audit['valid_candidates']
            raw_count=view['raw_count']
            candidate_audit=audit
            state=z if stage=='first' else z+m
            if candidate is not None:
                hm,ha=self._historical_values(snapshot,candidate,stage=='first')
                if not old._finite(ha) or (hm is not None and not old._finite(hm)):
                    candidate=None;reason='nonfinite_selected_value'
                else:
                    part_transfer=time.perf_counter_ns()
                    a=self.gate.transfer(ha) if self.profile else ha.to(self.gate.device)
                    moved_m=(self.gate.transfer(hm) if self.profile else hm.to(self.gate.device)) if stage=='first' else None
                    if self.profile:profile_parts['history_transfer_wall_ms']=(time.perf_counter_ns()-part_transfer)/1e6
                    state=(z+moved_m)+a if stage=='first' else state+a
                    if state.dtype!=torch.bfloat16 or not old._finite(state):
                        candidate=None;reason='nonfinite_composed_state';state=z if stage=='first' else z+m
            ids=old._native_ids(self.gate,l,state,'native',self.top_k,self.expert_count)
            if self.profile:profile_parts['select_transfer_route_wall_ms']=(time.perf_counter_ns()-part)/1e6
            candidate=None if candidate is None else {'request_id':candidate['id'],'decode_step':candidate['step']}
            internal=None
        else:
            part=time.perf_counter_ns()
            state=z if stage=='first' else z+m;ids=old._native_ids(self.gate,l,state,'native',self.top_k,self.expert_count)
            if self.profile:profile_parts['select_transfer_route_wall_ms']=(time.perf_counter_ns()-part)/1e6
            candidate=None;reason=None;count=0;internal=None
            raw_count=0
            candidate_audit={}
        return {'ids':ids,'candidate':candidate,'fallback_reason':reason,'valid_candidates':count,'raw_candidates':raw_count,
                'branch_count':0 if method=='baseline' or (method=='time' and stage=='corrected') else (2*l-1 if method=='full' and stage=='first' else 2*l if method=='full' else 2),
                'predictor_ns':time.perf_counter_ns()-start,'internal':internal,'profile':profile_parts,
                'candidate_audit':candidate_audit}
