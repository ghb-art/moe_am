"""CPU request adapter for a fixed coarse bank and capacity-bounded FIFO.

No model, container, CUDA context or history is created on import.  Live
requests accept only revealed real CPU BF16 branches.  Saved trace keys are
used only by the separate evaluator below, never as live predictor inputs.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import time


def _need(condition,message):
    if not condition: raise ValueError(message)


class _Capture:
    """Capture metadata from the existing one query projection, without rerun."""
    def __init__(self,inner): self.inner,self.last=inner,None
    def match(self,*args,**kwargs):
        self.last=self.inner.match(*args,**kwargs);return self.last
    def __getattr__(self,name):return getattr(self.inner,name)


class _Buffers:
    def __init__(self,state):
        import numpy as np
        import torch
        self.np,self.torch=np,torch
        self.hidden,self.targets,self.values=state.hidden,tuple(state.target_layers),tuple(state.value_layers)
        self.last=max(self.targets)
        _need(self.targets==tuple(range(2,self.last+1)) and self.values==tuple(range(1,self.last+1)),
              'Adapter requires consecutive physical targets2..last and values1..last')
        self.a=torch.empty((len(self.values),self.hidden),dtype=torch.bfloat16,device='cpu')
        self.m=torch.empty_like(self.a);self.m[-1].zero_()
        self.dense0=torch.empty((self.hidden,),dtype=torch.bfloat16,device='cpu')
        shape=(len(self.targets),state.experts)
        self.ka,self.km=np.empty(shape,np.float32),np.empty(shape,np.float32)
        self.valid=np.zeros((len(self.targets),2),bool);self.zero=np.zeros_like(self.valid)
        self.flags=np.zeros(len(self.targets),np.uint8)

    def vector(self,value):
        t=self.torch
        _need(isinstance(value,t.Tensor) and value.device.type=='cpu' and value.dtype==t.bfloat16
              and value.numel()==self.hidden and not value.is_conj() and not value.is_neg(),
              'Only one real CPU BF16 branch/residual is accepted')
        return value.detach().reshape(-1)

    def reveal(self,branch,layer,value):
        value=self.vector(value)
        out=self.dense0 if branch=='m' and layer==0 else (self.a if branch=='a' else self.m)[layer-1]
        out.copy_(value);return out

    def stage(self,li,result,features):
        t=self.torch;q=result['query_keys']
        _need(isinstance(q,t.Tensor) and q.device.type=='cpu' and q.dtype==t.float32
              and tuple(q.shape)==(2,self.ka.shape[1]),'Frozen native query-key shape/dtype differs')
        self.ka[li],self.km[li]=q[0].numpy(),q[1].numpy()
        self.valid[li]=features.valid;self.zero[li]=features.zero

    def record(self):
        from .fine_sim_lru_state import _raw_finite
        from .history_bitwidth_codec import row_states
        raw_a=self.a.view(self.torch.uint16).numpy();raw_m=self.m.view(self.torch.uint16).numpy()
        self.flags[:]=row_states(self.valid[:,0],self.zero[:,0],self.valid[:,1],self.zero[:,1],
            _raw_finite(raw_a[1:]),_raw_finite(raw_m[:-1]))
        return dict(a=raw_a,m=raw_m,keys_a=self.ka,keys_m=self.km,flags=self.flags)

    def keys(self):
        return self.ka,self.km

    def bytes(self):
        return sum(x.numel()*x.element_size() for x in (self.a,self.m,self.dense0))+sum(
            x.nbytes for x in (self.ka,self.km,self.valid,self.zero,self.flags))


class CpuFineRequest:
    """One-stage actor-compatible request borrowing one already prepared state."""
    record_policy='real_a1..last_and_m1..last-1; unused_m_last_is_explicit_zero_padding'
    online_key_policy='frozen_native_single_event_query_keys; no_saved_current_keys'

    def __init__(self,state,predictor,record,*,guard=lambda:None,max_steps=64,audit=False):
        _need(state.mode in ('coarse_only','coarse_recent'),'Only coarse or FIFO is supported')
        _need(type(max_steps) is int and 0<max_steps<=64,'Invalid decode bound')
        self.state,self.predictor,self.guard=state,predictor,guard
        self.ref={'id':str(record['id']),'document_group':str(record['document_group']),
                  'category':str(record.get('category',record.get('domain','unknown')))}
        self.max_steps,self.audit=max_steps,bool(audit)
        self.buffers=_Buffers(state);self.targets=tuple(state.target_layers);self.last=max(self.targets)
        self.capture=_Capture(predictor.native);predictor.native=self.capture
        self.step,self.last_step,self.closed=None,-1,False
        self.current,self.predicted={},set();self.last_update=None

    def begin_token(self,step):
        self.guard()
        _need(not self.closed and self.step is None and type(step) is int
              and step==self.last_step+1 and step<self.max_steps,'Expected a consecutive incomplete decode Token')
        self.step=step;self.current={};self.predicted=set();self.capture.last=None

    def reveal(self,branch,layer,value):
        self.guard();branch='m' if branch=='ffn' else branch
        _need(self.step is not None and branch in ('a','m') and type(layer) is int
              and (branch,layer) not in self.current,'Duplicate or unknown real branch')
        next_target=self.targets[len(self.predicted)] if len(self.predicted)<len(self.targets) else None
        maximum=(next_target-1 if branch=='a' else next_target-2) if next_target is not None else (
            self.last if branch=='a' else self.last-1)
        minimum=1 if branch=='a' else 0
        _need(minimum<=layer<=maximum,'Branch is future, outside text decoder, or unused m_last')
        self.current[branch,layer]=self.buffers.reveal(branch,layer,value)

    def first(self,target,z):
        self.guard()
        _need(self.step is not None and len(self.predicted)<len(self.targets)
              and target==self.targets[len(self.predicted)],'Missing, repeated or reordered prediction')
        required=(('a',target-1),('m',target-2))
        _need(all(k in self.current for k in required),'Prediction query branches are not yet revealed')
        result=self.predictor.predict(target,self.buffers.vector(z),*(self.current[k] for k in required),
            request_id=self.ref['id'],group=self.ref['document_group'],step=self.step,cutoff=self.state.sequence)
        _need(self.capture.last is not None,'Frozen predictor did not expose its native query metadata')
        self.buffers.stage(self.targets.index(target),result,self.capture.last)
        self.capture.last=None;self.predicted.add(target)
        return dict(result,mode='fixed_coarse_fifo_cpu_gamma',trigger='E0',
                    online_key_policy=self.online_key_policy,record_policy=self.record_policy)

    predict=first

    def finish_token(self):
        self.guard();required={('a',l) for l in range(1,self.last+1)}|{('m',l) for l in range(self.last)}
        _need(self.step is not None and self.predicted==set(self.targets) and required.issubset(self.current),
              'Cannot publish an incomplete true Token')
        coordinate={'request_id':self.ref['id'],'decode_step':self.step,
                    'document_group':self.ref['document_group'],'category':self.ref['category']}
        # m_last padding makes this live record different from a full native
        # archive payload. Do not attach a misleading old full-payload ref.
        update=self.state.commit(self.buffers.record(),coordinate,source_ref=None)
        self.last_update=update;self.last_step=self.step;self.step=None
        self.current={};self.predicted=set();self.capture.last=None
        return dict(update,record_policy=self.record_policy,online_key_policy=self.online_key_policy,
                    full_native_m_last_observed=False,live_full_payload_checkpoint_reference_available=False)

    commit_token=finish_token

    def end_request(self):
        _need(self.step is None,'Cannot end before complete Token publication')
        self.closed=True;self.current={};self.capture.last=None
        return dict(completed_tokens=self.last_step+1,record_policy=self.record_policy,
                    online_key_policy=self.online_key_policy,request_buffers_bytes=self.buffers.bytes())


def _bank_arrays(arrays):
    import numpy as np
    if isinstance(arrays['keys_a'],np.ndarray):return arrays
    from .fine_sim_lru_replay import as_numpy_bank
    return as_numpy_bank(arrays)


def _new_state(bank,coordinates,capacity,mode,bindings):
    from .fine_sim_lru_state import FineState
    return FineState(bank,coordinates,mode='coarse_only' if mode=='coarse' else 'coarse_recent',
                     capacity=capacity,bindings=bindings)


def _predictor(state,context):
    from .fine_sim_lru_replay import CausalLocalPredictor
    return CausalLocalPredictor(state,*context)


class FifoHistory:
    """Share coarse tensors/Gate; restore one chosen-capacity FIFO before timing."""
    def __init__(self,arrays,coordinates,gate,module,provider,*,capacity,mode='fifo',
                 bindings=None,guard=lambda:None,max_steps=64):
        _need(mode in ('coarse','fifo') and type(capacity) is int and capacity>0,'Unknown mode/capacity')
        self.arrays,self.coordinates=_bank_arrays(arrays),coordinates
        self.gate,self.context=gate,(gate,module,provider)
        self.capacity,self.mode,self.bindings=capacity,mode,None if bindings is None else deepcopy(bindings)
        self.guard,self.max_steps=guard,max_steps
        self.state,self._ready,self._request=None,None,None

    def prepare_request(self,record,prefix_snapshot=None,*,loader=None):
        self.guard()
        _need(self._request is None or self._request.closed,'Prior request/actor must finish before restoring prefix')
        started=time.perf_counter();rid=str(record['id']);self._request=None
        if self.mode=='coarse':
            _need(prefix_snapshot is None,'Coarse-only uses explicit empty dynamic state')
            self.state=_new_state(self.arrays,self.coordinates,self.capacity,self.mode,self.bindings or {})
            restored=dict(slots_restored=0,stream_position=0,policy='coarse_empty_no_dynamic_history')
        else:
            _need(isinstance(prefix_snapshot,dict),'FIFO requires its sealed real causal prefix')
            snapshot=prefix_snapshot.get('fine_state',prefix_snapshot)
            _need(snapshot.get('mode')=='coarse_recent' and snapshot.get('capacity')==self.capacity,
                  'Prefix method or physical fine capacity differs')
            bindings=snapshot.get('bindings')
            _need(isinstance(bindings,dict) and (self.bindings is None or self.bindings==bindings),
                  'Prefix source binding differs from the configured identity')
            if self.state is None:
                self.bindings=deepcopy(bindings)
                self.state=_new_state(self.arrays,self.coordinates,self.capacity,self.mode,self.bindings)
            if loader is None:
                from .fine_sim_lru_replay import TraceRowResolver
                loader=TraceRowResolver()
            restored=self.state.restore(snapshot,loader)
        self._ready=rid
        return dict(request_id=rid,prepare_s=time.perf_counter()-started,**restored)

    def for_request(self,record,*,audit=False):
        self.guard();rid=str(record['id'])
        _need(self.state is not None and self._ready==rid and self._request is None,
              'Prepare the exact request prefix before entering its timed path')
        self._request=CpuFineRequest(self.state,_predictor(self.state,self.context),record,
                                   guard=self.guard,max_steps=self.max_steps,audit=audit)
        self._ready=None;return self._request


def query_key_difference(request,expected_a,expected_m):
    """Evaluator-only comparison; never replaces live keys or affects selection."""
    import numpy as np
    _need(request.step is not None and request.predicted==set(request.targets),'Compare only after all legal queries were read')
    actual=request.buffers.keys();out=[]
    for name,got,want in zip(('a','m'),actual,(expected_a,expected_m)):
        if hasattr(want,'detach'):want=want.detach().cpu().numpy()
        want=np.asarray(want)
        _need(want.dtype==np.float32 and want.shape==got.shape,'Reference key dtype/shape differs')
        same=got.view(np.uint32)==want.view(np.uint32)
        finite=np.isfinite(got)&np.isfinite(want)
        out.append(dict(branch=name,rows=got.shape[0],different_rows=int((~same.all(axis=1)).sum()),
            different_scalars=int((~same).sum()),max_absolute_difference=float(np.max(np.abs(got[finite]-want[finite])))
                if finite.any() else None,nonfinite_scalars=int((~finite).sum())))
    return dict(bitwise_equal=all(x['different_scalars']==0 for x in out),branches=out,
                actual_key_source=CpuFineRequest.online_key_policy,reference_key_source='saved_full_request_CPU_projection')


def replay_live_request(request,item,trace,*,steps=None,callback=None):
    """Evaluator driver: reveal only the current legal real branch at each E0."""
    from .fine_sim_lru_replay import legal_event
    count=int(item['n_decode']) if steps is None else min(int(item['n_decode']),steps)
    events=[];key_checks=[]
    for step in range(count):
        request.begin_token(step)
        for target in request.targets:
            z,a,m=legal_event(trace,step,target)
            request.reveal('a',target-1,a);request.reveal('ffn',target-2,m)
            value=request.first(target,z)
            event=dict(decode_step=step,target_layer=target,candidate=value['candidate'],
                source=value['source'],ids=list(value['ids']),fallback_reason=value['fallback_reason'],
                state_sha256=hashlib.sha256(value['state'].view(__import__('torch').uint16).numpy().tobytes()).hexdigest())
            events.append(event)
            if callback is not None:callback(step,target,value)
        request.reveal('a',request.last,trace['a'][step,request.last-1])
        request.reveal('ffn',request.last-1,trace['ffn'][step,request.last-2])
        key_checks.append(query_key_difference(request,trace['keys_a'][step],trace['keys_m'][step]))
        request.finish_token()
    request.end_request()
    return dict(events=events,key_checks=key_checks,actual_decode=count,
                record_policy=request.record_policy,online_key_policy=request.online_key_policy)


def audit(context,items,*,arrays,coordinates,capacity,prefix_loader,loader=None,
          max_decode=8,guard=lambda:None,output=None):
    """CPU-only diagnostic: saved-key replay versus live staged-query keys.

    It reports rounding/selection differences instead of silently reading
    saved current keys into the live predictor or approving a GPU experiment.
    Exactly one fine payload exists: reference pass, then restore same prefix.
    """
    import torch
    from .common import atomic_json
    from .fine_sim_lru_replay import load_trace,legal_event,true_record,stable_coordinate
    _need(type(max_decode) is int and 0<max_decode<=64,'Invalid audit decode bound')
    loader=loader or load_trace
    history=FifoHistory(arrays,coordinates,*context,capacity=capacity,mode='fifo',guard=guard)
    totals=dict(events=0,candidate_changes=0,source_changes=0,fallback_changes=0,state_changes=0,Top6_set_changes=0,
                key_rows=0,different_key_rows=0,different_key_scalars=0,max_key_absolute_difference=0.)
    requests=[];began=time.perf_counter()
    with torch.inference_mode():
        for item in items:
            guard();prefix=prefix_loader(str(item['id']));snapshot=prefix.get('fine_state',prefix)
            history.prepare_request(item,snapshot);state=history.state;record=loader(item)
            n=min(int(item['n_decode']),max_decode);reference=[];pred=_predictor(state,context)
            for step in range(n):
                guard();cutoff=state.sequence
                for target in state.target_layers:
                    value=pred.predict(target,*legal_event(record,step,target),request_id=item['id'],
                        group=item['document_group'],step=step,cutoff=cutoff)
                    reference.append(dict(candidate=stable_coordinate(value['candidate']),source=value['source'],ids=set(value['ids']),
                        fallback_reason=value['fallback_reason'],state_sha256=hashlib.sha256(
                            value['state'].view(torch.uint16).numpy().tobytes()).hexdigest()))
                state.commit(true_record(record,step),dict(request_id=item['id'],decode_step=step,
                    document_group=item['document_group'],category=item['category']),source_ref=dict(
                    trace_path=item['trace_path'],trace_sha256=item['trace_sha256'],decode_step=step))
            del pred
            history.prepare_request(item,snapshot)
            actual=replay_live_request(history.for_request(item,audit=True),item,record,steps=n)
            local=dict(events=len(reference),candidate_changes=0,Top6_set_changes=0,
                       reference_hits=0,live_hits=0,recall_improved=0,recall_unchanged=0,recall_decreased=0)
            for expected,got in zip(reference,actual['events']):
                totals['events']+=1
                changes=dict(candidate_changes=expected['candidate']!=stable_coordinate(got['candidate']),
                    source_changes=expected['source']!=got['source'],fallback_changes=expected['fallback_reason']!=got['fallback_reason'],
                    state_changes=expected['state_sha256']!=got['state_sha256'],Top6_set_changes=expected['ids']!=set(got['ids']))
                for name,changed in changes.items():totals[name]+=int(changed)
                local['candidate_changes']+=int(changes['candidate_changes']);local['Top6_set_changes']+=int(changes['Top6_set_changes'])
                truth=set(record['expert_ids'][got['decode_step'],got['target_layer']-1].tolist())
                before=len(expected['ids']&truth);after=len(set(got['ids'])&truth)
                local['reference_hits']+=before;local['live_hits']+=after
                local['recall_improved' if after>before else 'recall_decreased' if after<before else 'recall_unchanged']+=1
            for result in actual['key_checks']:
                for b in result['branches']:
                    totals['key_rows']+=b['rows'];totals['different_key_rows']+=b['different_rows']
                    totals['different_key_scalars']+=b['different_scalars']
                    if b['max_absolute_difference'] is not None:
                        totals['max_key_absolute_difference']=max(totals['max_key_absolute_difference'],b['max_absolute_difference'])
            requests.append(dict(request_id=item['id'],actual_decode=n,**local));del record,reference,actual
    result=dict(passed=True,scope='CPU diagnostic, not an automatic GPU admission or old-bit-identity claim',capacity=capacity,
        requests=requests,totals=totals,online_keys_bitwise_equal_saved_fullbatch=totals['different_key_scalars']==0,
        predictions_equivalent_to_saved_key_replay=all(totals[k]==0 for k in
            ('candidate_changes','source_changes','fallback_changes','state_changes','Top6_set_changes')),
        unused_m_last_policy=CpuFineRequest.record_policy,raw_m_last_bit_equality_claimed=False,
        no_saved_current_keys_supplied_to_live_predictor=True,wall_s=time.perf_counter()-began,
        CUDA_initialized=torch.cuda.is_initialized())
    if output is not None:atomic_json(output,result)
    return result
