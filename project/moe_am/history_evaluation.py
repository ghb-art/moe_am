"""Causal event replay for the fixed DeepSeek history-routing experiment.

Only historical rows and currently revealed query keys enter matching. This
module never loads a model or changes its forward; the supplied GateBank owns
checkpoint-pinned projection and already-calibrated single-event routing.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid

from .common import atomic_json, check_lease, digest, now, sha_file

METHODS = ('baseline', 'time', 'space', 'combined')
STAGES = ('first', 'corrected')
SCOPES = ('main', 'cold_start')
EPS = 1e-8


def eligible_candidate(candidate_id, candidate_group, candidate_step,
                       current_id, current_group, current_step):
    """LOO by group plus strictly previous completed online candidates."""
    if candidate_step < 1:
        return False
    if candidate_id == current_id:
        return candidate_step <= current_step - 1
    return candidate_group != current_group


def stable_best(scores, candidates, valid):
    """Exact score ties choose lexicographic request ID then decode step."""
    chosen = None
    for i, (score, row, ok) in enumerate(zip(scores, candidates, valid)):
        if not ok or not math.isfinite(float(score)):
            continue
        key = (-float(score), str(row['id']), int(row['step']))
        if chosen is None or key < chosen[0]:
            chosen = key, i
    return None if chosen is None else chosen[1]


def _validate_records(records, layers, expert_count, top_k, invalid_by_state=None):
    import torch
    if not records or len({str(r['id']) for r in records}) != len(records):
        raise ValueError('Expected unique independent request IDs')
    if len({str(r['dataset']) for r in records}) != 1:
        raise ValueError('History pools must be isolated by dataset')
    max_layer = max(layers)
    for r in records:
        if not isinstance(r.get('document_group'), str) or not r['document_group']:
            raise ValueError('Missing stable same-document group')
        a, ffn, z, ids = (r[k] for k in ('a','ffn','router_residual','expert_ids'))
        if any(not isinstance(v, torch.Tensor) for v in (a,ffn,z,ids)):
            raise ValueError('Native trace arrays must be torch tensors')
        count = a.shape[0]
        if (a.ndim != 3 or ffn.shape != a.shape or a.shape[1] <= max_layer
                or z.ndim != 3 or z.shape != (count, a.shape[1]-1, a.shape[2])
                or ids.shape != (count, a.shape[1]-1, top_k)
                or any(v.dtype != torch.bfloat16 for v in (a,ffn,z))
                or ids.dtype != torch.int64):
            raise ValueError('Native branch/residual/Top-K shape or BF16 dtype differs')
        invalid_by_state=invalid_by_state or {}
        bad=((ids < 0) | (ids >= expert_count)).any(dim=-1)
        if top_k>1:bad |= (ids.sort(dim=-1).values.diff(dim=-1) == 0).any(dim=-1)
        for step,index in bad.nonzero().tolist():
            if (str(r['id']),step,index+1) not in invalid_by_state:
                raise ValueError('Unrecorded native expert IDs are invalid')
        steps = r['decode_steps'].tolist() if hasattr(r['decode_steps'],'tolist') else list(r['decode_steps'])
        tokens = r['input_token_ids'].tolist() if hasattr(r['input_token_ids'],'tolist') else list(r['input_token_ids'])
        next_tokens = r['next_token_ids'].tolist() if hasattr(r['next_token_ids'],'tolist') else list(r['next_token_ids'])
        if (steps != list(range(count)) or len(tokens) != count or len(next_tokens) != count
                or any(type(v) is not int for v in tokens+next_tokens)
                or next_tokens[:-1] != tokens[1:]):
            raise ValueError('Native decode position/token coordinates differ')
        generated=r.get('generated_token_ids')
        if generated is not None and count and list(generated)!=tokens+[next_tokens[-1]]:
            raise ValueError('Actual generated sequence differs from consumed decode inputs')
        absolute = r.get('absolute_positions')
        if absolute is not None:
            absolute = absolute.tolist() if hasattr(absolute,'tolist') else list(absolute)
            if absolute != [r['prompt_length'] + i for i in steps]:
                raise ValueError('Absolute positions are not P + decode step')
        if not isinstance(r.get('trace_sha256'), str) or len(r['trace_sha256']) != 64:
            raise ValueError('Each trace must have its recorded SHA256')


def _normalized_projected(gate, layer, values, expert_count):
    import numpy as np
    import torch
    if values.shape[0] == 0:
        return np.empty((0,expert_count),np.float32), np.empty((0,),bool), np.empty((0,),bool)
    with torch.inference_mode():
        projected = gate.project(layer,values).detach().to(device='cpu',dtype=torch.float32).numpy()
    if projected.shape != (values.shape[0],expert_count):
        raise ValueError('Gate projection shape differs from expert registry')
    finite = np.isfinite(projected).all(axis=1)
    centered = projected - projected.mean(axis=1,keepdims=True,dtype=np.float32)
    lengths = np.linalg.norm(centered,axis=1)
    finite &= np.isfinite(lengths)
    zero = finite & (lengths == 0)
    valid = finite & ~zero
    out = np.zeros_like(centered,dtype=np.float32)
    out[valid] = centered[valid] / lengths[valid,None]
    return out, valid, zero


class FeatureBank:
    """Own full historical features but expose only time-authorized views."""
    def __init__(self, records, gate, layers, expert_count, lease_path=None):
        import torch
        self.records = sorted(records,key=lambda x:str(x['id']))
        self.by_id = {str(r['id']):r for r in self.records}
        self.features = {}
        self.candidates = []
        for r in self.records:
            for u in range(1,r['a'].shape[0]):
                self.candidates.append(dict(id=str(r['id']),group=r['document_group'],step=u))
        for layer in layers:
            check_lease(lease_path)
            self.features[layer] = {}
            for name,branch,source_layer in [('a_source','a',layer-1),('a_target','a',layer),
                                             ('m_source','ffn',layer-1),('m_previous','ffn',layer-2)]:
                chunks = [r[branch][:,source_layer,:] for r in self.records]
                matrix = torch.cat(chunks,dim=0) if chunks else torch.empty((0,0),dtype=torch.bfloat16)
                normed, valid, zero = _normalized_projected(gate,layer,matrix,expert_count)
                offset = 0
                for r,chunk in zip(self.records,chunks):
                    count = chunk.shape[0]
                    per_request = self.features[layer].setdefault(str(r['id']),{})
                    per_request[name] = (normed[offset:offset+count], valid[offset:offset+count], zero[offset:offset+count])
                    offset += count
        self._candidate_cache = {}

    def keys(self, layer):
        import numpy as np
        if layer in self._candidate_cache:
            return self._candidate_cache[layer]
        q, valid, zero = {}, {}, {}
        for key in ('time_m','time_a','space_a','space_m','correct_m'):
            xs=[]; flags=[]; zeros=[]
            for c in self.candidates:
                f=self.features[layer][c['id']];u=c['step']
                name,index={'time_m':('m_source',u-1),'time_a':('a_target',u-1),
                            'space_a':('a_source',u),'space_m':('m_previous',u),
                            'correct_m':('m_source',u)}[key]
                values,good,is_zero=f[name]
                xs.append(values[index]);flags.append(bool(good[index]));zeros.append(bool(is_zero[index]))
            width = next(iter(self.features[layer].values()))['a_source'][0].shape[1]
            q[key] = np.stack(xs) if xs else np.empty((0,width),np.float32)
            valid[key] = np.asarray(flags,bool)
            zero[key] = np.asarray(zeros,bool)
        self._candidate_cache[layer] = (q,valid,zero)
        return q,valid,zero

    def query(self, request_id, step, layer, stage):
        """Return only keys visible at the selected inference trigger."""
        f=self.features[layer][request_id]
        def get(name,index):
            values,valid,zero=f[name]
            return values[index],bool(valid[index]),bool(zero[index])
        result={'space_a':get('a_source',step)}
        if stage == 'first':
            result['space_m']=get('m_previous',step)
        elif stage == 'corrected':
            result['correct_m']=get('m_source',step)
        else:
            raise ValueError('Unknown reveal stage')
        if step:
            result['time_m']=get('m_source',step-1)
            result['time_a']=get('a_target',step-1)
        return result

    def view(self, request_ref, step, layer, stage):
        """Return only authorized rows and current-stage valid keys."""
        import numpy as np
        q,valid,zero=self.keys(layer)
        raw=np.asarray([eligible_candidate(c['id'],c['group'],c['step'],str(request_ref['id']),
                         request_ref['document_group'],step) for c in self.candidates],bool)
        active=raw.copy()
        names=('time_m','time_a','space_a','space_m' if stage=='first' else 'correct_m')
        audit={}
        for key in names:
            audit[key]={'zero':int((raw & zero[key]).sum()),
                        'nonfinite':int((raw & ~valid[key] & ~zero[key]).sum())}
            active &= valid[key]
        indices=np.flatnonzero(active)
        return {'keys':{name:q[name][indices] for name in names},
                'candidates':[self.candidates[int(i)].copy() for i in indices],
                'raw_count':int(raw.sum()),'valid_count':len(indices),'audit':audit}

    def historical_values(self, candidate, request_ref, step, layer, allowed, *, needs_m=True):
        """Broker resolves only a selected, previously authorized coordinate."""
        key=(str(candidate['id']),int(candidate['step']))
        if key not in allowed or candidate['id'] not in self.by_id:
            raise ValueError('Candidate is outside the event authorized view')
        r=self.by_id[candidate['id']];u=int(candidate['step'])
        if not eligible_candidate(str(r['id']),r['document_group'],u,str(request_ref['id']),
                                  request_ref['document_group'],step):
            raise ValueError('Candidate violates leave-group-out or online history')
        return r['ffn'][u,layer-1] if needs_m else None, r['a'][u,layer]


def _query_status(query, keys):
    for key in keys:
        if key not in query:
            return 'cold_start'
        _,valid,zero=query[key]
        if not valid:
            return 'zero_query' if zero else 'nonfinite_query'
    return None


def _rank(method, query, view, stage, score_cache):
    """Matching sees revealed queries and valid, authorized candidate keys only."""
    import numpy as np
    keys=view['keys']
    time_keys=('time_m','time_a')
    space_keys=('space_a','space_m' if stage=='first' else 'correct_m')
    required=time_keys if method=='time' else space_keys if method=='space' else time_keys+space_keys
    status=_query_status(query,required)
    if status:return None,None,status
    if not view['candidates']:
        return None,None,'no_history' if not view['raw_count'] else 'no_valid_candidate'
    temporal = None
    spatial = None
    if method in ('time','combined'):
        if 'time' not in score_cache:
            score_cache['time']=.5*(keys['time_m'] @ query['time_m'][0] + keys['time_a'] @ query['time_a'][0])
        temporal=score_cache['time']
    if method in ('space','combined'):
        if 'space' not in score_cache:
            score_cache['space']=.5*(keys['space_a'] @ query['space_a'][0] + keys[space_keys[1]] @ query[space_keys[1]][0])
        spatial=score_cache['space']
    scores=temporal if method=='time' else spatial if method=='space' else .5*(temporal+spatial)
    # Authorized candidates are pre-sorted by (id,step); argmax resolves exact ties.
    index=int(np.argmax(scores));score=float(scores[index])
    if not math.isfinite(score):return None,None,'nonfinite_similarity'
    return view['candidates'][index],score,None


def _finite(tensor):
    import torch
    return bool(torch.isfinite(tensor).all())


def _reference(candidate, branch, layer):
    return dict(kind='historical',request_id=candidate['id'],decode_step=int(candidate['step']),
                branch=branch,layer=int(layer))


def _truth_reference(request, step, branch, layer):
    return dict(kind='true',request_id=str(request['id']),decode_step=int(step),branch=branch,layer=int(layer))


def _native_ids(gate, layer, state, mode, top_k, expert_count):
    import torch
    ids=gate.route(layer,state,mode).reshape(-1).cpu().to(torch.int64)
    if ids.numel()!=top_k or ids.unique().numel()!=top_k or bool(((ids<0)|(ids>=expert_count)).any()):
        raise ValueError('Prediction routing returned invalid Top-K')
    return [int(x) for x in ids.tolist()]


def _quality(estimate, truth):
    import torch
    e=estimate.float();t=truth.float()
    if not _finite(e) or not _finite(t):
        return dict(cosine=None,relative_l2=None,zero_truth=False,zero_estimate=False,nonfinite=True)
    ne=float(torch.linalg.vector_norm(e).item());nt=float(torch.linalg.vector_norm(t).item())
    difference=float(torch.linalg.vector_norm(e-t).item())
    dot=float(torch.dot(e.reshape(-1),t.reshape(-1)).item()) if ne and nt else 0.
    if not all(math.isfinite(x) for x in (ne,nt,difference,dot)):
        return dict(cosine=None,relative_l2=None,zero_truth=nt==0,zero_estimate=ne==0,nonfinite=True)
    return dict(cosine=dot/(ne*nt) if ne and nt else None,
                relative_l2=difference/(nt+EPS),
                zero_truth=nt==0,zero_estimate=ne==0,nonfinite=False)


def _materialize(method, query, view, resolve_value, request_ref, step, layer, stage, zknown, gate, mode,
                 top_k, expert_count, true_m=None, preserved=None, score_cache=None):
    """Event broker selects from the limited view, then resolves its value."""
    import torch
    base = zknown if stage=='first' else zknown + true_m
    mref = dict(kind='zero',branch='ffn',layer=layer-1) if stage=='first' else _truth_reference(request_ref,step,'ffn',layer-1)
    aref = dict(kind='zero',branch='a',layer=layer)
    result=dict(candidate=None,similarity=None,success=False,fallback_reason=None,m=mref,a=aref)
    if method=='baseline':
        result['state']=base
        result['ids']=_native_ids(gate,layer,base,mode,top_k,expert_count)
        return result
    if stage=='corrected' and method=='time':
        if preserved is None or not preserved['success']:
            result['fallback_reason']='first_stage_fallback'
            result['state']=base;result['ids']=_native_ids(gate,layer,base,mode,top_k,expert_count)
            return result
        candidate=preserved['candidate_internal'];score=preserved['similarity'];reason=None
    else:
        candidate,score,reason=_rank(method,query,view,stage,score_cache)
    if reason:
        result['fallback_reason']=reason;result['state']=base
        result['ids']=_native_ids(gate,layer,base,mode,top_k,expert_count)
        return result
    old_m, old_a=resolve_value(candidate,needs_m=stage=='first')
    if not _finite(old_a) or (old_m is not None and not _finite(old_m)):
        result['fallback_reason']='nonfinite_selected_value';result['state']=base
        result['ids']=_native_ids(gate,layer,base,mode,top_k,expert_count)
        return result
    a=old_a.to(gate.device)
    if stage=='first':
        m=old_m.to(gate.device)
        state=(zknown+m)+a
    else:
        state=base+a
    if state.dtype != torch.bfloat16 or not _finite(state):
        result['fallback_reason']='nonfinite_composed_state';result['state']=base
        result['ids']=_native_ids(gate,layer,base,mode,top_k,expert_count)
        return result
    result.update(candidate={'request_id':candidate['id'],'decode_step':candidate['step']},
                  candidate_internal=candidate,similarity=score,success=True,state=state,
                  a=_reference(candidate,'a',layer))
    if stage=='first':result['m']=_reference(candidate,'ffn',layer-1)
    result['ids']=_native_ids(gate,layer,state,mode,top_k,expert_count)
    return result


def _candidate_quality(bank, prediction, request, step, layer, stage, true_m, true_a):
    import torch
    if prediction['success']:
        candidate=prediction['candidate_internal']
        trace=bank.by_id[candidate['id']];u=candidate['step']
        ma=trace['ffn'][u,layer-1].to(true_m.device) if stage=='first' else None
        aa=trace['a'][u,layer].to(true_a.device)
    else:
        ma=torch.zeros_like(true_m) if stage=='first' else None
        aa=torch.zeros_like(true_a)
    return {'m':_quality(ma,true_m) if ma is not None else None,'a':_quality(aa,true_a)}


def predict_event(bank, request, step, layer, gate, mode, *, top_k=6, expert_count=64, invalid_by_state=None):
    """Predict in two stages, then reveal target data for post-hoc scoring."""
    import torch
    if mode not in ('native','simplified'):
        raise ValueError('A single globally calibrated routing mode is required')
    rid=str(request['id']);device=gate.device
    request_ref={'id':rid,'dataset':str(request['dataset']),'document_group':request['document_group']}
    invalid_by_state=invalid_by_state or {}
    reasons=[]
    for physical in (layer-1,layer):
        reasons.extend(invalid_by_state.get((rid,step,physical),[]))
    tokens=request['input_token_ids'];positions=request.get('absolute_positions')
    def item(value,index):
        x=value[index];return int(x.item()) if hasattr(x,'item') else int(x)
    def invalid_event(why):
        return {'request_id':rid,'dataset':str(request['dataset']),'decode_step':int(step),
                'input_token_id':item(tokens,step),'absolute_position':item(positions,step) if positions is not None else request['prompt_length']+step,
                'next_token_id':item(request['next_token_ids'],step),
                'target_layer':int(layer),'scope':'cold_start' if step==0 else 'main',
                'evaluable':False,'invalid_reasons':list(dict.fromkeys(why)),'routing_mode':mode,'stages':None}
    if reasons:return invalid_event(reasons)
    zknown=request['router_residual'][step,layer-2].to(device)
    if zknown.dtype!=torch.bfloat16 or not _finite(zknown):
        return invalid_event(['nonfinite_known_residual'])
    first_query=bank.query(rid,step,layer,'first')
    first_view=bank.view(request_ref,step,layer,'first')
    first_allowed={(c['id'],c['step']) for c in first_view['candidates']}
    def resolve_first(candidate,*,needs_m):
        return bank.historical_values(candidate,request_ref,step,layer,first_allowed,needs_m=needs_m)
    first_scores={}
    with torch.inference_mode():
        first={method:_materialize(method,first_query,first_view,resolve_first,request_ref,step,layer,'first',
                    zknown,gate,mode,top_k,expert_count,score_cache=first_scores) for method in METHODS}
        # Truth is revealed only after all first-stage routing predictions exist.
        true_m=request['ffn'][step,layer-1].to(device)
        if not _finite(true_m):return invalid_event(['nonfinite_true_moe'])
        correction_query=bank.query(rid,step,layer,'corrected')
        correction_view=bank.view(request_ref,step,layer,'corrected')
        correction_allowed={(c['id'],c['step']) for c in correction_view['candidates']}
        def resolve_corrected(candidate,*,needs_m):
            return bank.historical_values(candidate,request_ref,step,layer,correction_allowed,needs_m=needs_m)
        # Corrected common filtering may expose a different candidate subset;
        # recompute scores for that view while keeping the same temporal query.
        correction_scores={}
        corrected={method:_materialize(method,correction_query,correction_view,
                    resolve_first if method=='time' else resolve_corrected,request_ref,step,layer,
                    'corrected',zknown,gate,mode,top_k,expert_count,true_m=true_m,
                    preserved=first.get(method),score_cache=correction_scores) for method in METHODS}
        # The target state, branch and native selected IDs are exposed only now.
        true_a=request['a'][step,layer].to(device)
        ztrue=request['router_residual'][step,layer-1].to(device)
        if not _finite(true_a) or not _finite(ztrue):
            return invalid_event(['nonfinite_target_branch_or_residual'])
        truth=[int(x) for x in request['expert_ids'][step,layer-1].tolist()]
        true_set=set(truth)
        states=[ztrue]+[v['state'] for stage in (first,corrected) for v in stage.values()]
        scores=gate.project(layer,torch.stack(states)).detach().to(device='cpu',dtype=torch.float32)
        if tuple(scores.shape)!=(1+len(STAGES)*len(METHODS),expert_count):
            raise ValueError('Same-scale score projections have wrong shape')
        score_index=1;stages={}
        for stage,items in (('first',first),('corrected',corrected)):
            converted={}
            baseline_hit=len(set(items['baseline']['ids']) & true_set)/top_k
            baseline_exact=set(items['baseline']['ids'])==true_set
            for method,prediction in items.items():
                predicted=prediction['ids'];hit=len(set(predicted)&true_set)/top_k
                exact=set(predicted)==true_set
                candidate_quality = _candidate_quality(bank,prediction,request,step,layer,stage,true_m,true_a) if method!='baseline' else None
                sq=_quality(scores[score_index],scores[0]);score_index+=1
                converted[method]={'predicted_experts':predicted,'recall':hit,'exact':exact,
                    'gain_vs_baseline':hit-baseline_hit,'exact_gain_vs_baseline':int(exact)-int(baseline_exact),
                    'retrieval_success':prediction['success'] if method!='baseline' else None,
                    'fallback_reason':prediction['fallback_reason'],'candidate':prediction['candidate'],
                    'similarity':prediction['similarity'],'m':prediction['m'],'a':prediction['a'],
                    'component_quality':candidate_quality,'score_relative_l2':sq['relative_l2'],
                    'score_zero_truth':sq['zero_truth'],'score_nonfinite':sq['nonfinite']}
            stages[stage]=converted
    return {'request_id':rid,'dataset':str(request['dataset']),'decode_step':int(step),
            'input_token_id':item(tokens,step),'absolute_position':item(positions,step) if positions is not None else request['prompt_length']+step,
            'next_token_id':item(request['next_token_ids'],step),
            'target_layer':int(layer),'scope':'cold_start' if step==0 else 'main',
            'evaluable':True,'invalid_reasons':[],
            'native_selected_experts':truth,'candidate_count':first_view['raw_count'],
            'first_valid_candidates':first_view['valid_count'],'corrected_valid_candidates':correction_view['valid_count'],
            'candidate_key_audit':{'first':first_view['audit'],'corrected':correction_view['audit']},
            'routing_mode':mode,'stages':stages}


def _empty_stats():
    return {'n':0,'recall':0.,'exact':0.,'gain':0.,'exact_gain':0.,
        'retrieved':0,'fallback':0,'fallback_reasons':{},'invalid_events':0,'invalid_reasons':{},
        'no_history_events':0,'no_valid_candidate_events':0,'candidate_zero_key_occurrences':0,
        'candidate_nonfinite_key_occurrences':0,'component_nonfinite_m':0,'component_nonfinite_a':0,
        'score_error_sum':0.,'score_error_n':0,
        'm_cosine_sum':0.,'m_cosine_n':0,'m_rel_l2_sum':0.,'m_rel_l2_n':0,
        'a_cosine_sum':0.,'a_cosine_n':0,'a_rel_l2_sum':0.,'a_rel_l2_n':0,
        'zero_truth_m':0,'zero_truth_a':0,'zero_estimate_m':0,'zero_estimate_a':0,
        'score_zero_truth':0,'score_nonfinite':0}


def _accumulate(stats,event):
    if event.get('evaluable') is False:
        for stage in STAGES:
            for method in METHODS:
                r=stats.setdefault((event['scope'],stage,method,event['target_layer']),_empty_stats())
                r['invalid_events']+=1
                for reason in event['invalid_reasons']:
                    r['invalid_reasons'][reason]=r['invalid_reasons'].get(reason,0)+1
        return
    for stage in STAGES:
        baseline=event['stages'][stage]['baseline']
        for method in METHODS:
            value=event['stages'][stage][method]
            key=(event['scope'],stage,method,event['target_layer'])
            r=stats.setdefault(key,_empty_stats())
            r['n']+=1;r['recall']+=value['recall'];r['exact']+=int(value['exact'])
            r['gain']+=value['recall']-baseline['recall'];r['exact_gain']+=int(value['exact'])-int(baseline['exact'])
            if method!='baseline':
                view_key='first_valid_candidates' if stage=='first' else 'corrected_valid_candidates'
                r['no_history_events']+=int(event['candidate_count']==0)
                r['no_valid_candidate_events']+=int(event[view_key]==0)
                r['candidate_zero_key_occurrences']+=sum(v['zero'] for v in event['candidate_key_audit'][stage].values())
                r['candidate_nonfinite_key_occurrences']+=sum(v['nonfinite'] for v in event['candidate_key_audit'][stage].values())
                r['retrieved']+=int(value['retrieval_success'])
                if value['fallback_reason']:
                    r['fallback']+=1;reason=value['fallback_reason'];r['fallback_reasons'][reason]=r['fallback_reasons'].get(reason,0)+1
                for branch in ('m','a'):
                    quality=value['component_quality'][branch]
                    if quality is None:continue
                    r['zero_truth_'+branch]+=int(quality['zero_truth'])
                    r['zero_estimate_'+branch]+=int(quality['zero_estimate'])
                    r['component_nonfinite_'+branch]+=int(quality['nonfinite'])
                    for metric in ('cosine','relative_l2'):
                        metric_key=branch+'_'+('rel_l2' if metric=='relative_l2' else metric)
                        if quality[metric] is not None:
                            r[metric_key+'_sum']+=quality[metric];r[metric_key+'_n']+=1
            if value['score_relative_l2'] is not None:
                r['score_error_sum']+=value['score_relative_l2'];r['score_error_n']+=1
            r['score_zero_truth']+=int(value['score_zero_truth']);r['score_nonfinite']+=int(value['score_nonfinite'])


def _rows_for_request(stats, request, layers):
    rows=[]
    for scope in SCOPES:
        for stage in STAGES:
            for method in METHODS:
                for layer in layers:
                    r=stats.get((scope,stage,method,layer));n=r['n'] if r else 0
                    row=dict(dataset=request['dataset'],request_id=str(request['id']),document_group=request['document_group'],
                        scope=scope,stage=stage,method=method,layer=layer,n_events=n,
                        recall_at_k=r['recall']/n if n else None,exact_match=r['exact']/n if n else None,
                        gain_vs_baseline=r['gain']/n if n else None,exact_gain_vs_baseline=r['exact_gain']/n if n else None,
                        retrieval_success_rate=r['retrieved']/n if n and method!='baseline' else None,
                        fallback_count=r['fallback'] if r else 0,
                        fallback_reasons=json.dumps(r['fallback_reasons'],sort_keys=True) if r else '{}',
                        invalid_events=r['invalid_events'] if r else 0,
                        invalid_reasons=json.dumps(r['invalid_reasons'],sort_keys=True) if r else '{}')
                    for key in ('score_error','m_cosine','m_rel_l2','a_cosine','a_rel_l2'):
                        row[key]=r[key+'_sum']/r[key+'_n'] if r and r[key+'_n'] else None
                        row[key+'_n']=r[key+'_n'] if r else 0
                    for key in ('zero_truth_m','zero_truth_a','zero_estimate_m','zero_estimate_a','score_zero_truth','score_nonfinite',
                                'no_history_events','no_valid_candidate_events','candidate_zero_key_occurrences',
                                'candidate_nonfinite_key_occurrences','component_nonfinite_m','component_nonfinite_a'):
                        row[key]=r[key] if r else 0
                    rows.append(row)
    return rows


def _write_csv(path,rows):
    rows=list(rows);temporary=path.with_name('.'+path.name+'.tmp')
    with temporary.open('w',newline='',encoding='utf-8') as stream:
        if rows:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


def _read_csv(path):
    with path.open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def _budget(additional=0):
    from .history_common import disk_budget
    disk_budget(additional=additional)


def _request_result(output,request,index,identity,bank,gate,mode,layers,top_k,expert_count,lease_path,invalid_by_state):
    folder=f'{index:04d}_{hashlib.sha256(str(request["id"]).encode()).hexdigest()[:12]}'
    final=output/'requests'/folder
    marker=final/'complete.json'
    if marker.is_file():
        value=json.loads(marker.read_text())
        if (value.get('passed') is not True or value.get('identity')!=identity or value.get('request_id')!=str(request['id'])
                or value.get('events_sha256')!=sha_file(final/'events.jsonl')
                or value.get('metrics_sha256')!=sha_file(final/'request_metrics.csv')):
            raise ValueError('Committed evaluation request differs from frozen inputs')
        return _read_csv(final/'request_metrics.csv')
    if final.exists():raise ValueError('Uncommitted final request folder is not reusable')
    parent=output/'requests';parent.mkdir(parents=True,exist_ok=True)
    for stale in parent.glob('.'+folder+'.*.partial'):
        if stale.is_dir() and not stale.is_symlink():shutil.rmtree(stale)
    staging=parent/('.'+folder+'.'+uuid.uuid4().hex+'.partial');staging.mkdir()
    stats={};count=0;last_budget=time.monotonic()
    try:
        with (staging/'events.jsonl').open('w',encoding='utf-8') as stream:
            for step in range(request['a'].shape[0]):
                for layer in layers:
                    if count%16==0:check_lease(lease_path)
                    if time.monotonic()-last_budget>=10:
                        _budget(8<<20);last_budget=time.monotonic()
                    event=predict_event(bank,request,step,layer,gate,mode,top_k=top_k,expert_count=expert_count,
                                        invalid_by_state=invalid_by_state)
                    _accumulate(stats,event)
                    stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
                    count+=1
            stream.flush();os.fsync(stream.fileno())
        rows=_rows_for_request(stats,request,layers)
        _write_csv(staging/'request_metrics.csv',rows)
        check_lease(lease_path);_budget(8<<20)
        atomic_json(staging/'complete.json',{'passed':True,'identity':identity,'request_id':str(request['id']),
            'dataset':request['dataset'],'event_count':count,'decode_count':request['a'].shape[0],
            'events_sha256':sha_file(staging/'events.jsonl'),'metrics_sha256':sha_file(staging/'request_metrics.csv'),
            'completed_at':now()})
        staging.replace(final);_budget()
        print(json.dumps({'phase':'history_evaluated_request','dataset':request['dataset'],
                          'id':str(request['id']),'events':count}),flush=True)
        return rows
    finally:
        if staging.exists():shutil.rmtree(staging)


def _num(value):
    return None if value is None or value == '' else float(value)


def _aggregate(rows, requests, layers, seed, repetitions=2000):
    """Layer-then-request summaries; all bootstrap samples resample requests."""
    import numpy as np
    index={str(r['id']):i for i,r in enumerate(requests)}
    layer_index={l:i for i,l in enumerate(layers)}
    metrics=('recall_at_k','exact_match','gain_vs_baseline','exact_gain_vs_baseline',
             'retrieval_success_rate','score_error','m_cosine','m_rel_l2','a_cosine','a_rel_l2')
    matrices={(scope,stage,method,metric):np.full((len(requests),len(layers)),np.nan,np.float64)
              for scope in SCOPES for stage in STAGES for method in METHODS for metric in metrics}
    counts={(scope,stage,method,layer):{'n_events':0,'fallback_count':0,'request_count':0,'invalid_events':0,'invalid_reasons':{},
            'zero_truth_m':0,'zero_truth_a':0,'zero_estimate_m':0,'zero_estimate_a':0,
            'score_zero_truth':0,'score_nonfinite':0,'fallback_reasons':{},'no_history_events':0,
            'no_valid_candidate_events':0,'candidate_zero_key_occurrences':0,'candidate_nonfinite_key_occurrences':0,
            'component_nonfinite_m':0,'component_nonfinite_a':0}
            for scope in SCOPES for stage in STAGES for method in METHODS for layer in layers}
    for row in rows:
        scope,stage,method,layer=row['scope'],row['stage'],row['method'],int(row['layer'])
        i,j=index[str(row['request_id'])],layer_index[layer]
        for metric in metrics:
            value=_num(row.get(metric))
            if value is not None:matrices[(scope,stage,method,metric)][i,j]=value
        cnt=counts[(scope,stage,method,layer)]
        n=int(row['n_events']);cnt['request_count']+=int(n>0);cnt['n_events']+=n
        for field in ('fallback_count','invalid_events','zero_truth_m','zero_truth_a','zero_estimate_m','zero_estimate_a','score_zero_truth','score_nonfinite',
                      'no_history_events','no_valid_candidate_events','candidate_zero_key_occurrences',
                      'candidate_nonfinite_key_occurrences','component_nonfinite_m','component_nonfinite_a'):
            cnt[field]+=int(row[field])
        reasons=json.loads(row['fallback_reasons'])
        for key,value in reasons.items():cnt['fallback_reasons'][key]=cnt['fallback_reasons'].get(key,0)+int(value)
        for key,value in json.loads(row['invalid_reasons']).items():cnt['invalid_reasons'][key]=cnt['invalid_reasons'].get(key,0)+int(value)
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(requests),size=(repetitions,len(requests)))
    def layer_mean(matrix):
        valid=np.isfinite(matrix);n=valid.sum(0);total=np.where(valid,matrix,0.).sum(0)
        return np.divide(total,n,out=np.full(len(layers),np.nan),where=n>0)
    def overall(matrix):
        values=layer_mean(matrix);good=np.isfinite(values)
        return float(values[good].mean()) if good.any() else None
    def boot_layer(matrix):
        sampled=matrix[draws];valid=np.isfinite(sampled);n=valid.sum(1);total=np.where(valid,sampled,0.).sum(1)
        return np.divide(total,n,out=np.full((repetitions,len(layers)),np.nan),where=n>0)
    def boot_overall(matrix):
        per=boot_layer(matrix);good=np.isfinite(per);n=good.sum(1);total=np.where(good,per,0.).sum(1)
        return np.divide(total,n,out=np.full(repetitions,np.nan),where=n>0)
    def ci(values):
        values=values[np.isfinite(values)]
        return [float(x) for x in np.quantile(values,[.025,.975])] if len(values) else [None,None]
    layer_rows=[]
    for scope in SCOPES:
        for stage in STAGES:
            for method in METHODS:
                summaries={m:layer_mean(matrices[(scope,stage,method,m)]) for m in metrics}
                boots={metric:boot_layer(matrices[(scope,stage,method,metric)])
                       for metric in ('gain_vs_baseline','exact_gain_vs_baseline')} if scope=='main' and method!='baseline' else {}
                for layer in layers:
                    j=layer_index[layer];cnt=counts[(scope,stage,method,layer)]
                    row=dict(dataset=requests[0]['dataset'],scope=scope,stage=stage,method=method,layer=layer,
                             n_requests=cnt['request_count'],n_events=cnt['n_events'],fallback_count=cnt['fallback_count'],
                             invalid_events=cnt['invalid_events'],invalid_reasons=json.dumps(cnt['invalid_reasons'],sort_keys=True))
                    for metric,values in summaries.items():row[metric]=float(values[j]) if np.isfinite(values[j]) else None
                    for field in ('zero_truth_m','zero_truth_a','zero_estimate_m','zero_estimate_a','score_zero_truth','score_nonfinite',
                                  'no_history_events','no_valid_candidate_events','candidate_zero_key_occurrences',
                                  'candidate_nonfinite_key_occurrences','component_nonfinite_m','component_nonfinite_a'):
                        row[field]=cnt[field]
                    row['fallback_reasons']=json.dumps(cnt['fallback_reasons'],sort_keys=True)
                    if scope=='main' and method!='baseline':
                        for metric in ('gain_vs_baseline','exact_gain_vs_baseline'):
                            lo,hi=ci(boots[metric][:,j])
                            row[metric+'_ci_low']=lo;row[metric+'_ci_high']=hi
                    else:
                        for metric in ('gain_vs_baseline','exact_gain_vs_baseline'):
                            row[metric+'_ci_low']=None;row[metric+'_ci_high']=None
                    layer_rows.append(row)
    overall_rows=[];comparisons=[]
    for scope in SCOPES:
        for stage in STAGES:
            for method in METHODS:
                row={'dataset':requests[0]['dataset'],'scope':scope,'stage':stage,'method':method}
                for metric in metrics:row[metric]=overall(matrices[(scope,stage,method,metric)])
                row['n_requests_with_events']=sum(any(x['request_id']==str(r['id']) and x['scope']==scope and
                    x['stage']==stage and x['method']==method and int(x['n_events'])>0 for x in rows) for r in requests)
                if scope=='main' and method!='baseline':
                    for metric in ('gain_vs_baseline','exact_gain_vs_baseline'):
                        lo,hi=ci(boot_overall(matrices[(scope,stage,method,metric)]))
                        row[metric+'_ci_low']=lo;row[metric+'_ci_high']=hi
                else:
                    for metric in ('gain_vs_baseline','exact_gain_vs_baseline'):
                        row[metric+'_ci_low']=None;row[metric+'_ci_high']=None
                overall_rows.append(row)
    for stage in STAGES:
        for metric in ('recall_at_k','exact_match'):
            for left,right in [('combined','time'),('combined','space')]:
                a=matrices[('main',stage,left,metric)];b=matrices[('main',stage,right,metric)]
                delta=a-b;lo,hi=ci(boot_overall(delta))
                comparisons.append(dict(stage=stage,metric=metric,comparison=left+'_minus_'+right,
                    mean=overall(delta),ci_low=lo,ci_high=hi))
            joint=matrices[('main',stage,'combined',metric)]
            a=matrices[('main',stage,'time',metric)];b=matrices[('main',stage,'space',metric)]
            value=overall(joint);av=overall(a);bv=overall(b)
            boot=boot_overall(joint)-np.maximum(boot_overall(a),boot_overall(b));lo,hi=ci(boot)
            comparisons.append(dict(stage=stage,metric=metric,comparison='combined_minus_better_overall_single',
                mean=value-max(av,bv) if all(x is not None for x in (value,av,bv)) else None,ci_low=lo,ci_high=hi))
    for method in METHODS:
        for metric in ('recall_at_k','exact_match'):
            delta=matrices[('main','corrected',method,metric)]-matrices[('main','first',method,metric)]
            lo,hi=ci(boot_overall(delta))
            comparisons.append(dict(stage='corrected_minus_first',metric=metric,comparison=method,
                mean=overall(delta),ci_low=lo,ci_high=hi))
    return layer_rows,overall_rows,comparisons


def evaluate_dataset(records,gate,output_dir,*,mode,seed=17,lease_path=None,calibration_sha256,
                     invalid_router_states=(),layers=tuple(range(2,27)),expert_count=64,top_k=6,repetitions=2000,allow_fixture=False):
    """Evaluate one isolated dataset with resumable, per-request atomic commits."""
    import torch
    from .history_common import RESULTS_ROOT
    records=sorted(records,key=lambda r:str(r['id']));layers=tuple(layers)
    if mode not in ('native','simplified') or not layers or any(l<2 for l in layers):
        raise ValueError('Routing mode and physical target layers must be calibrated and valid')
    if not allow_fixture and (len(records)!=32 or layers!=tuple(range(2,27)) or expert_count!=64 or top_k!=6 or repetitions!=2000):
        raise ValueError('Formal protocol requires32 requests, layers2..26, 64 experts, Top6 and2000 bootstrap')
    if not isinstance(calibration_sha256,str) or len(calibration_sha256)!=64:
        raise ValueError('Global route calibration SHA is required')
    if not records:raise ValueError('Dataset contains no request records')
    by_id={str(r['id']):r for r in records};invalid_by_state={}; invalid_binding=[]
    for state in invalid_router_states:
        if state.get('dataset') != records[0]['dataset']:continue
        rid=str(state['id']);step=state['decode_step'];layer=state['layer'];reason=str(state['reason'])
        if (rid not in by_id or type(step) is not int or not 0<=step<by_id[rid]['a'].shape[0]
                or type(layer) is not int or not 1<=layer<=max(layers) or not reason):
            raise ValueError('Malformed calibration invalid-router-state record')
        invalid_by_state.setdefault((rid,step,layer),[]).append(reason)
        invalid_binding.append({'dataset':state['dataset'],'id':rid,'decode_step':step,'layer':layer,'reason':reason})
    invalid_binding.sort(key=lambda x:(x['id'],x['decode_step'],x['layer'],x['reason']))
    _validate_records(records,layers,expert_count,top_k,invalid_by_state)
    output=Path(output_dir).resolve()
    if not allow_fixture and not output.is_relative_to(RESULTS_ROOT.resolve()):
        raise ValueError('Evaluation output must remain within the global result budget')
    output.mkdir(parents=True,exist_ok=True)
    identity=digest({'protocol':'history-prediction-event-v1','implementation_sha256':sha_file(__file__),
        'calibration_sha256':calibration_sha256,'mode':mode,'seed':seed,'layers':layers,
        'expert_count':expert_count,'top_k':top_k,'bootstrap_repetitions':repetitions,
        'invalid_router_states':invalid_binding,
        'records':[{'id':str(r['id']),'dataset':r['dataset'],'document_group':r['document_group'],
                    'trace_sha256':r['trace_sha256']} for r in records]})
    complete=output/'complete.json'
    if complete.is_file():
        old=json.loads(complete.read_text())
        if old.get('passed') is not True or old.get('identity')!=identity:
            raise ValueError('Completed evaluation identity changed')
        for filename,sha in old['output_sha256'].items():
            if Path(filename).name!=filename or (output/filename).is_symlink() or sha_file(output/filename)!=sha:
                raise ValueError('Completed evaluation output changed')
        commits=old.get('request_commit_sha256',{})
        if len(commits)!=len(records):raise ValueError('Completed request inventory is incomplete')
        for index,request in enumerate(records):
            folder=f'{index:04d}_{hashlib.sha256(str(request["id"]).encode()).hexdigest()[:12]}'
            path=output/'requests'/folder/'complete.json'
            if commits.get(folder)!=sha_file(path):raise ValueError('Committed request receipt changed')
            entry=json.loads(path.read_text())
            if (entry.get('identity')!=identity or entry.get('request_id')!=str(request['id'])
                    or entry.get('events_sha256')!=sha_file(path.parent/'events.jsonl')
                    or entry.get('metrics_sha256')!=sha_file(path.parent/'request_metrics.csv')):
                raise ValueError('Committed request artifacts changed')
        return old
    check_lease(lease_path);_budget(16<<20)
    with torch.inference_mode():
        bank=FeatureBank(records,gate,layers,expert_count,lease_path)
        rows=[]
        for index,request in enumerate(records):
            check_lease(lease_path)
            rows.extend(_request_result(output,request,index,identity,bank,gate,mode,layers,top_k,expert_count,lease_path,invalid_by_state))
    check_lease(lease_path)
    layer_rows,overall,comparisons=_aggregate(rows,records,layers,seed,repetitions)
    _budget(16<<20);_write_csv(output/'request_metrics.csv',rows);_write_csv(output/'layer_metrics.csv',layer_rows)
    _write_csv(output/'overall_metrics.csv',overall);_write_csv(output/'comparisons.csv',comparisons)
    all_events=output/'prediction_events.jsonl';partial=output/'.prediction_events.jsonl.partial'
    request_folders=sorted((output/'requests').glob('[0-9][0-9][0-9][0-9]_*'))
    if len(request_folders)!=len(records):raise ValueError('Request evaluation commit count differs')
    bytes_needed=sum((p/'events.jsonl').stat().st_size for p in request_folders)
    _budget(bytes_needed+(8<<20))
    with partial.open('wb') as writer:
        for folder in request_folders:
            check_lease(lease_path)
            receipt=json.loads((folder/'complete.json').read_text())
            if receipt.get('identity')!=identity or receipt.get('events_sha256')!=sha_file(folder/'events.jsonl'):
                raise ValueError('Committed prediction events changed before aggregation')
            with (folder/'events.jsonl').open('rb') as reader:
                while True:
                    block=reader.read(1<<20)
                    if not block:break
                    check_lease(lease_path);writer.write(block)
        writer.flush();os.fsync(writer.fileno())
    partial.replace(all_events);_budget()
    def pct(x):return 'N/A' if x is None else f'{100*float(x):.2f}%'
    lines=[f'# {records[0]["dataset"]} 历史轨迹预测', '',
      f'请求数 {len(records)}；主比较排除首个decode；原生路由模式：{mode}；目标层等权、请求等权。',
      '检索候选来自同任务、组留一和已完成的当前请求历史；不可用时回退同阶段基线。','',
      '| 阶段 | 方法 | Recall@6 | 集合完全一致率 | Recall相对基线 | 95%区间 |','|---|---|---:|---:|---:|---:|']
    for row in overall:
        if row['scope']!='main':continue
        lines.append(f"| {row['stage']} | {row['method']} | {pct(row['recall_at_k'])} | {pct(row['exact_match'])} | {pct(row['gain_vs_baseline'])} | [{pct(row['gain_vs_baseline_ci_low'])}, {pct(row['gain_vs_baseline_ci_high'])}] |")
    lines += ['',f'配对请求bootstrap {repetitions}次。由于留一历史库相互重叠，区间仅描述本数据条件下的不确定性。',
              '冷启动、失败回退、真实分量误差和每层结果见CSV。没有因果或推理性能结论。','']
    (output/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    outputs=['prediction_events.jsonl','request_metrics.csv','layer_metrics.csv','overall_metrics.csv','comparisons.csv','summary.md']
    def count_events(scope,field):
        return sum(int(row[field]) for row in rows if row['scope']==scope and row['stage']=='first' and row['method']=='baseline')
    result={'passed':True,'dataset':records[0]['dataset'],'request_count':len(records),'identity':identity,
        'mode':mode,'seed':seed,'calibration_sha256':calibration_sha256,'target_layers':list(layers),
        'main_events':count_events('main','n_events'),'main_events_excluded_invalid':count_events('main','invalid_events'),
        'cold_start_events':count_events('cold_start','n_events'),
        'cold_start_events_excluded_invalid':count_events('cold_start','invalid_events'),
        'bootstrap_repetitions':repetitions,'actual_route_prediction_only':True,
        'invalid_router_state_count':len(invalid_binding),
        'request_commit_sha256':{folder.name:sha_file(folder/'complete.json') for folder in request_folders},
        'output_sha256':{name:sha_file(output/name) for name in outputs},'completed_at':now()}
    check_lease(lease_path);_budget();atomic_json(complete,result)
    return result
