"""Full-prefix branch matching and native-route accuracy for GSM8K history.

This module is independent of the previous experiment.  The old broker is
replayed verbatim and audited before the new method is scored.  The matching
API accepts only authorized candidate views; it never chooses from a future
current-request token or evaluates a partial prefix.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid

from . import history_evaluation as old
from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget

METHODS=('baseline','time','space','full')
STAGES=('first','corrected')
LAYERS=tuple(range(2,27))
LIMIT=24<<30


def project_components(gate,layer,vectors,expert_count=64):
    """Project only caller-authorized branch vectors; retain per-branch validity."""
    return old._normalized_projected(gate,layer,vectors,expert_count)


def select_full(query,query_valid,query_zero,view):
    """Select on equally weighted branch cosine from an already authorized view."""
    import numpy as np
    q=np.asarray(query,dtype=np.float32);qv=np.asarray(query_valid,dtype=bool)
    qz=np.asarray(query_zero,dtype=bool);keys=np.asarray(view['keys'],dtype=np.float32)
    valid=np.asarray(view['valid'],dtype=bool);zero=np.asarray(view['zero'],dtype=bool)
    candidates=view['candidates'];n=len(candidates)
    if q.ndim!=2 or qv.shape!=(q.shape[0],) or qz.shape!=qv.shape or keys.shape!=(n,*q.shape) or valid.shape!=(n,q.shape[0]) or zero.shape!=valid.shape:
        raise ValueError('Full-prefix query or candidate key shapes differ')
    if view.get('raw_count')!=n:raise ValueError('Full-prefix candidate count differs')
    candidate_finite=np.isfinite(keys).all(axis=2)
    valid=valid & candidate_finite
    audit={'query_zero_components':int(qz.sum()),'query_nonfinite_components':int((~qv & ~qz).sum()),
           'candidate_zero_components':int(zero.sum()),'candidate_nonfinite_components':int((~valid & ~zero).sum()),
           'raw_candidates':n,'valid_candidates':int(valid.all(axis=1).sum())}
    if not np.isfinite(q).all() or not qv.all():
        reason='zero_query' if qz.any() else 'nonfinite_query'
        return None,None,reason,audit
    if not n:return None,None,'no_history',audit
    indices=np.flatnonzero(valid.all(axis=1))
    if not len(indices):return None,None,'no_valid_candidate',audit
    # All branches are normalized independently and receive identical weight.
    scores=np.einsum('nke,ke->n',keys[indices],q,optimize=True)/np.float32(q.shape[0])
    if not np.isfinite(scores).all():
        return None,None,'nonfinite_similarity',audit
    # stable_best defines exact ties by request ID and decode step regardless
    # of source ordering, as for the frozen previous method.
    rows=[candidates[int(i)] for i in indices]
    selected=old.stable_best(scores,rows,[True]*len(rows))
    return rows[selected],float(scores[selected]),None,audit


class FullBank:
    """Offline prefix features; the API returns only causally authorized rows."""
    def __init__(self,records,gate,layers=LAYERS,expert_count=64,lease_path=None):
        import numpy as np
        import torch
        self.records=sorted(records,key=lambda r:str(r['id']))
        self.by_id={str(r['id']):r for r in self.records}
        self.candidates=[dict(id=str(r['id']),group=r['document_group'],step=u)
                         for r in self.records for u in range(1,r['a'].shape[0])]
        self.features={};self._keys={};self.layers=tuple(layers);self.expert_count=expert_count
        for layer in self.layers:
            check_lease(lease_path)
            self.features[layer]={str(r['id']):[] for r in self.records}
            for branch,j in [('a',j) for j in range(layer)]+[('ffn',j) for j in range(layer)]:
                check_lease(lease_path)
                chunks=[r[branch][:,j,:] for r in self.records]
                matrix=torch.cat(chunks,dim=0)
                projected,valid,zero=project_components(gate,layer,matrix,expert_count)
                offset=0
                for r,chunk in zip(self.records,chunks):
                    end=offset+len(chunk)
                    self.features[layer][str(r['id'])].append((projected[offset:end],valid[offset:end],zero[offset:end]))
                    offset=end
            # Store per-record (step,component,expert) arrays in pinned order.
            for r in self.records:
                values=self.features[layer][str(r['id'])]
                self.features[layer][str(r['id'])]=(np.stack([x[0] for x in values],axis=1),
                    np.stack([x[1] for x in values],axis=1),np.stack([x[2] for x in values],axis=1))

    def keys(self,layer):
        import numpy as np
        if layer not in self._keys:
            selected=[(self.features[layer][c['id']],c['step']) for c in self.candidates]
            if selected:
                self._keys[layer]=tuple(np.stack([v[k][u] for v,u in selected],axis=0) for k in range(3))
            else:
                self._keys[layer]=(np.empty((0,2*layer,self.expert_count),np.float32),
                    np.empty((0,2*layer),bool),np.empty((0,2*layer),bool))
        return self._keys[layer]

    def query(self,request_id,step,layer,stage):
        count=2*layer-1 if stage=='first' else 2*layer if stage=='corrected' else 0
        if not count:raise ValueError('Unknown reveal stage')
        return tuple(x[step,:count] for x in self.features[layer][request_id])

    def view(self,request_ref,step,layer,stage):
        import numpy as np
        count=2*layer-1 if stage=='first' else 2*layer if stage=='corrected' else 0
        if not count:raise ValueError('Unknown reveal stage')
        idx=np.asarray([old.eligible_candidate(c['id'],c['group'],c['step'],str(request_ref['id']),
                            request_ref['document_group'],step) for c in self.candidates],dtype=bool)
        arrays=self.keys(layer)
        return {'keys':arrays[0][idx,:count], 'valid':arrays[1][idx,:count], 'zero':arrays[2][idx,:count],
                'candidates':[c.copy() for c,ok in zip(self.candidates,idx) if ok], 'raw_count':int(idx.sum())}


def full_prediction(bank,request,step,layer,gate,stage,*,top_k=6,expert_count=64):
    """Materialize one prefix-based prediction without exposing target truth."""
    import torch
    rid=str(request['id']);ref={'id':rid,'document_group':request['document_group']}
    z=request['router_residual'][step,layer-2].to(gate.device)
    true_m=request['ffn'][step,layer-1].to(gate.device) if stage=='corrected' else None
    base=z if stage=='first' else z+true_m
    query,valid,zero=bank.query(rid,step,layer,stage)
    view=bank.view(ref,step,layer,stage)
    candidate,score,reason,audit=select_full(query,valid,zero,view)
    value=dict(candidate=None,similarity=None,retrieval_success=False,fallback_reason=reason,
        candidate_audit=audit,branch_count=2*layer-1 if stage=='first' else 2*layer,
        m=dict(kind='zero',branch='ffn',layer=layer-1) if stage=='first' else old._truth_reference(ref,step,'ffn',layer-1),
        a=dict(kind='zero',branch='a',layer=layer))
    state=base
    if candidate is not None:
        historical=bank.by_id[candidate['id']];u=candidate['step']
        a=historical['a'][u,layer].to(gate.device)
        m=historical['ffn'][u,layer-1].to(gate.device) if stage=='first' else None
        if not old._finite(a) or (m is not None and not old._finite(m)):
            value['fallback_reason']='nonfinite_selected_value'
        else:
            state=(z+m)+a if stage=='first' else base+a
            if state.dtype!=torch.bfloat16 or not old._finite(state):
                state=base;value['fallback_reason']='nonfinite_composed_state'
            else:
                value.update(candidate={'request_id':candidate['id'],'decode_step':u},similarity=score,
                    retrieval_success=True,fallback_reason=None,a=old._reference(candidate,'a',layer))
                if stage=='first':value['m']=old._reference(candidate,'ffn',layer-1)
    value['predicted_experts']=old._native_ids(gate,layer,state,'native',top_k,expert_count)
    return value


def _folder(index,rid):
    return f'{index:04d}_{hashlib.sha256(str(rid).encode()).hexdigest()[:12]}'


def _source(job):
    """Load the pinned model and integrity-checked real GSM8K trace set."""
    import torch
    from safetensors.torch import load_file
    from .history_capture_v2 import GateBank,checked_trace,load_rows,runtime_precision,verify_official_assets
    from .history_common import MODEL_REVISION
    from .history_v2_finalize import validate_dataset
    source=Path(job['source_dir']).resolve();lease=job['lease_path'];check_lease(lease)
    if job.get('revision')!=MODEL_REVISION or job.get('model_key')!='deepseek':
        raise ValueError('Original pinned DeepSeek revision required')
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='NVIDIA L20':
        raise RuntimeError('Native route reproduction requires the original CUDA GPU')
    collect=read_json(source/'collect/complete.json');audit_path=source/'route_replay_audit.json'
    audit=read_json(audit_path);sampling=read_json(source/'sampling_audit.json')
    if (collect.get('passed') is not True or collect.get('actual_cuda') is not True
            or collect.get('actual_official_checkpoint') is not True or audit.get('passed') is not True
            or audit.get('route_mode')!='native' or not audit.get('global_mode_applies_to_all_datasets_and_methods')
            or audit.get('collection_complete_sha256')!=sha_file(source/'collect/complete.json')
            or audit.get('requests_sha256')!=sha_file(source/'requests.jsonl')
            or sampling.get('requests_sha256')!=sha_file(source/'requests.jsonl')):
        raise ValueError('Prior input/collection/native replay identity differs')
    validate_dataset(source,'gsm8k',sha_file(audit_path))
    proof=verify_official_assets(job)
    if proof!=audit.get('official_asset_verification') or audit.get('precision')!=runtime_precision():
        raise ValueError('Native checkpoint or precision differs from calibration')
    rows=sorted((r for r in load_rows(source/'requests.jsonl') if r['dataset']=='gsm8k'),key=lambda r:str(r['id']))
    if len(rows)!=50:raise ValueError('Expected the exact original 50 GSM8K requests')
    records=[]
    for row in rows:
        check_lease(lease);meta=checked_trace(source,row,collect['identity'])
        if meta is None:raise ValueError('Missing native request trace')
        values=load_file(str(source/meta['trace_path']),device='cpu')
        records.append(dict(row,**values,prompt_length=meta['prompt_length'],trace_sha256=meta['trace_sha256']))
    invalid={}
    for x in audit.get('invalid_router_states',[]):
        if x['dataset']=='gsm8k':invalid.setdefault((x['id'],x['decode_step'],x['layer']),[]).append(x['reason'])
    old._validate_records(records,LAYERS,64,6,invalid)
    bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    binding={'requests_sha256':sha_file(source/'requests.jsonl'),'collection_complete_sha256':sha_file(source/'collect/complete.json'),
        'calibration_sha256':sha_file(audit_path),'evaluation_complete_sha256':sha_file(source/'evaluation/gsm8k/complete.json'),
        'implementation_sha256':sha_file(__file__),'old_broker_sha256':sha_file(old.__file__),
        'traces':{str(r['id']):r['trace_sha256'] for r in records},'mode':'native'}
    return source,records,bank,invalid,binding


def _legacy_events(source,index,request):
    folder=source/'evaluation/gsm8k/requests'/_folder(index,request['id'])
    entry=read_json(folder/'complete.json');path=folder/'events.jsonl.gz'
    if (entry.get('passed') is not True or entry.get('request_id')!=str(request['id'])
            or sha_file(path)!=entry.get('events_sha256')):
        raise ValueError('Previous event receipt differs: '+str(folder))
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:yield json.loads(line)


def compare_legacy(recomputed,original):
    """Exact coordinate, fallback, ID order, and accuracy audit of frozen controls."""
    differences=[]
    for key in ('request_id','dataset','decode_step','input_token_id','absolute_position','target_layer','scope','evaluable'):
        if recomputed.get(key)!=original.get(key):differences.append(key)
    if recomputed.get('evaluable') and original.get('evaluable'):
        for stage in STAGES:
            for method in ('baseline','time','space'):
                a=recomputed['stages'][stage][method];b=original['stages'][stage][method]
                for key in ('candidate','fallback_reason','predicted_experts','retrieval_success','recall','exact','gain_vs_baseline','exact_gain_vs_baseline'):
                    if a.get(key)!=b.get(key):differences.append(stage+'.'+method+'.'+key)
    elif recomputed.get('invalid_reasons')!=original.get('invalid_reasons'):
        differences.append('invalid_reasons')
    return differences


def reproduce(job):
    import torch
    output=Path(job['output_dir']).resolve();lease=job['lease_path'];limit=job.get('result_limit_bytes',LIMIT)
    source,records,gate,invalid,binding=_source(job)
    identity=digest({'stage':'old-controls-reproduce-v1',**binding})
    base=output/'reproduce';base.mkdir(parents=True,exist_ok=True)
    receipt=base/'complete.json'
    if receipt.is_file():
        prev=read_json(receipt)
        if prev.get('identity')!=identity or prev.get('passed') is not True:raise ValueError('Old reproduction identity differs')
        for folder,expected in prev['request_receipts'].items():
            if sha_file(base/(folder+'.json'))!=expected:raise ValueError('Reproduction request receipt changed')
        return prev
    check_lease(lease);v2_budget(32<<20,limit_bytes=limit)
    with torch.inference_mode():bank=old.FeatureBank(records,gate,LAYERS,64,lease)
    inventory={};total=0
    for index,request in enumerate(records):
        check_lease(lease);name=_folder(index,request['id']);path=base/(name+'.json')
        if path.is_file():
            value=read_json(path)
            if value.get('identity')!=identity or value.get('request_id')!=request['id'] or value.get('passed') is not True:
                raise ValueError('Reproduction request receipt changed')
        else:
            count=0
            prior=_legacy_events(source,index,request)
            with torch.inference_mode():
                for step in range(request['a'].shape[0]):
                    for layer in LAYERS:
                        if count%16==0:check_lease(lease)
                        try:reference=next(prior)
                        except StopIteration:raise ValueError('Prior request events truncated')
                        result=old.predict_event(bank,request,step,layer,gate,'native',invalid_by_state=invalid)
                        difference=compare_legacy(result,reference)
                        if difference:
                            diagnostic={'passed':False,'identity':identity,'request_id':request['id'],
                                'decode_step':step,'target_layer':layer,'differences':difference,
                                'original':reference,'recomputed':result,'recorded_at':now()}
                            atomic_json(base/'reproduce_mismatch.json',diagnostic)
                            raise ValueError('Frozen old method failed event reproduction; see reproduce_mismatch.json')
                        count+=1
            if next(prior,None) is not None:raise ValueError('Prior request contains extra events')
            value={'passed':True,'identity':identity,'request_id':request['id'],'events':count,'completed_at':now()}
            check_lease(lease);v2_budget(1<<20,limit_bytes=limit);atomic_json(path,value)
        inventory[name]=sha_file(path);total+=value['events']
        print(json.dumps({'phase':'full_reproduction_request','request_id':request['id'],'events':value['events']}),flush=True)
    result={'passed':True,'identity':identity,'binding':binding,'requests':len(records),'events':total,
        'compared_methods':['baseline','time','space'],'request_receipts':inventory,'completed_at':now()}
    check_lease(lease);atomic_json(receipt,result);return result


def _empty():
    return {'n':0,'invalid_events':0,'recall':0.,'exact':0.,'fallback_count':0,
            'candidate_raw_sum':0,'candidate_valid_sum':0,'fallback_reasons':{}}


def _request_rows(request,stats,layers=LAYERS):
    rows=[]
    for scope in ('main','cold_start'):
        for stage in STAGES:
            for layer in layers:
                base=stats.get((scope,stage,layer,'baseline'),_empty());bn=base['n']
                for method in METHODS:
                    s=stats.get((scope,stage,layer,method),_empty());n=s['n']
                    rows.append(dict(dataset=request['dataset'],request_id=str(request['id']),
                        document_group=request['document_group'],scope=scope,stage=stage,layer=layer,method=method,
                        n_events=n,invalid_events=s['invalid_events'],recall_at_6=s['recall']/n if n else None,
                        exact_match=s['exact']/n if n else None,
                        recall_delta_baseline=(s['recall']/n-base['recall']/bn) if n and bn else None,
                        exact_delta_baseline=(s['exact']/n-base['exact']/bn) if n and bn else None,
                        fallback_count=s['fallback_count'],fallback_rate=s['fallback_count']/n if n and method!='baseline' else None,
                        fallback_reasons=json.dumps(s['fallback_reasons'],sort_keys=True),
                        mean_raw_candidates=s['candidate_raw_sum']/n if n and method!='baseline' else None,
                        mean_valid_candidates=s['candidate_valid_sum']/n if n and method!='baseline' else None))
    return rows


def _write_csv(path,rows):
    path=Path(path);temp=path.with_name('.'+path.name+'.partial');rows=list(rows)
    with temp.open('w',newline='',encoding='utf-8') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        f.flush();os.fsync(f.fileno())
    temp.replace(path)


def _read_csv(path):
    with Path(path).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))


def _bootstrap_rows(rows,records,layers=LAYERS,seed=17,repetitions=2000):
    import numpy as np
    index={str(r['id']):i for i,r in enumerate(records)};layer_index={l:i for i,l in enumerate(layers)}
    metrics=('recall_at_6','exact_match','recall_delta_baseline','exact_delta_baseline','fallback_rate',
             'mean_raw_candidates','mean_valid_candidates')
    mats={(scope,stage,method,metric):np.full((len(records),len(layers)),np.nan,np.float64)
          for scope in ('main','cold_start') for stage in STAGES for method in METHODS for metric in metrics}
    counts={(scope,stage,method,l):[0,0,0] for scope in ('main','cold_start') for stage in STAGES for method in METHODS for l in layers}
    for row in rows:
        scope=row['scope'];stage=row['stage'];method=row['method'];layer=int(row['layer'])
        i=index[str(row['request_id'])];j=layer_index[layer]
        for metric in metrics:
            x=row.get(metric)
            if x is not None and x!='':mats[(scope,stage,method,metric)][i,j]=float(x)
        c=counts[(scope,stage,method,layer)];c[0]+=int(row['n_events']);c[1]+=int(row['fallback_count']);c[2]+=int(row['invalid_events'])
    draws=np.random.default_rng(seed).integers(0,len(records),size=(repetitions,len(records)))
    def mean(x,axis):
        ok=np.isfinite(x);n=ok.sum(axis=axis);total=np.where(ok,x,0.).sum(axis=axis)
        return np.divide(total,n,out=np.full_like(total,np.nan,dtype=np.float64),where=n>0)
    def interval(x):
        x=x[np.isfinite(x)]
        return tuple(float(v) for v in np.quantile(x,[.025,.975])) if len(x) else (None,None)
    def scalar(x):return float(x) if np.isfinite(x) else None
    layer_rows=[];overall=[];comparisons=[]
    for scope in ('main','cold_start'):
        for stage in STAGES:
            for method in METHODS:
                summary={m:mean(mats[(scope,stage,method,m)],axis=0) for m in metrics}
                per_boot={m:mean(mats[(scope,stage,method,m)][draws],axis=1) for m in ('recall_delta_baseline','exact_delta_baseline')}
                for layer in layers:
                    j=layer_index[layer];n,f,invalid=counts[(scope,stage,method,layer)]
                    row=dict(dataset='gsm8k',scope=scope,stage=stage,layer=layer,method=method,
                        n_events=n,invalid_events=invalid,fallback_count=f)
                    for metric in metrics:row[metric]=scalar(summary[metric][j])
                    for metric in per_boot:
                        lo,hi=interval(per_boot[metric][:,j]);row[metric+'_ci_low']=lo;row[metric+'_ci_high']=hi
                    layer_rows.append(row)
                row=dict(dataset='gsm8k',scope=scope,stage=stage,method=method)
                for metric in metrics:row[metric]=scalar(mean(summary[metric],axis=0))
                for metric in per_boot:
                    lo,hi=interval(mean(per_boot[metric],axis=1));row[metric+'_ci_low']=lo;row[metric+'_ci_high']=hi
                overall.append(row)
            for metric in ('recall_at_6','exact_match'):
                full=mats[(scope,stage,'full',metric)];local=mats[(scope,stage,'space',metric)];delta=full-local
                for layer in layers:
                    j=layer_index[layer];lo,hi=interval(mean(delta[draws][:,:,j],axis=1))
                    comparisons.append(dict(dataset='gsm8k',scope=scope,stage=stage,layer=layer,metric=metric,
                        comparison='full_minus_space',mean=scalar(mean(delta[:,j],axis=0)),ci_low=lo,ci_high=hi))
                boot=mean(mean(delta[draws],axis=1),axis=1);lo,hi=interval(boot)
                comparisons.append(dict(dataset='gsm8k',scope=scope,stage=stage,layer='all',metric=metric,
                    comparison='full_minus_space',mean=scalar(mean(mean(delta,axis=0),axis=0)),ci_low=lo,ci_high=hi))
    return layer_rows,overall,comparisons


def _accumulate_event(stats,event,full):
    scope=event['scope'];layer=event['target_layer']
    for stage in STAGES:
        for method in METHODS:
            s=stats.setdefault((scope,stage,layer,method),_empty())
            if not event['evaluable']:
                s['invalid_events']+=1;continue
            value=full[stage] if method=='full' else event['stages'][stage][method]
            truth=set(event['native_selected_experts']);pred=set(value['predicted_experts'])
            s['n']+=1;s['recall']+=len(pred & truth)/len(truth);s['exact']+=int(pred==truth)
            if method!='baseline':
                reason=value.get('fallback_reason')
                if reason:s['fallback_count']+=1;s['fallback_reasons'][reason]=s['fallback_reasons'].get(reason,0)+1
                if method=='full':
                    s['candidate_raw_sum']+=value['candidate_audit']['raw_candidates']
                    s['candidate_valid_sum']+=value['candidate_audit']['valid_candidates']
                else:
                    s['candidate_raw_sum']+=event['candidate_count']
                    s['candidate_valid_sum']+=event['first_valid_candidates' if stage=='first' else 'corrected_valid_candidates']


def _request_full(output,source,index,request,identity,bank,gate,lease,limit):
    parent=output/'requests';parent.mkdir(parents=True,exist_ok=True);name=_folder(index,request['id']);final=parent/name
    receipt=final/'complete.json'
    if receipt.is_file():
        value=read_json(receipt)
        if (value.get('identity')!=identity or value.get('request_id')!=request['id'] or value.get('passed') is not True
                or sha_file(final/'events.jsonl.gz')!=value.get('events_sha256')
                or sha_file(final/'accuracy_by_request.csv')!=value.get('metrics_sha256')):
            raise ValueError('Full accuracy request receipt differs')
        return _read_csv(final/'accuracy_by_request.csv')
    if final.exists():raise ValueError('Uncommitted final accuracy request exists')
    for stale in parent.glob('.'+name+'.*.partial'):
        if stale.is_dir() and not stale.is_symlink():shutil.rmtree(stale)
    stage=parent/('.'+name+'.'+uuid.uuid4().hex+'.partial');stage.mkdir();stats={};count=0
    try:
        prior=_legacy_events(source,index,request)
        with (stage/'events.jsonl.gz').open('wb') as raw:
            with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,compresslevel=3) as gz:
                with io.TextIOWrapper(gz,encoding='utf-8') as stream:
                    for step in range(request['a'].shape[0]):
                        for layer in LAYERS:
                            if count%16==0:check_lease(lease)
                            try:event=next(prior)
                            except StopIteration:raise ValueError('Prior events truncated')
                            if event['decode_step']!=step or event['target_layer']!=layer:raise ValueError('Prior event order differs')
                            full={}
                            if event['evaluable']:
                                full={s:full_prediction(bank,request,step,layer,gate,s) for s in STAGES}
                                for s in STAGES:
                                    truth=set(event['native_selected_experts']);pred=set(full[s]['predicted_experts'])
                                    full[s]['recall']=len(truth&pred)/6;full[s]['exact']=truth==pred
                            _accumulate_event(stats,event,full)
                            stream.write(json.dumps({'request_id':request['id'],'decode_step':step,'target_layer':layer,
                                'scope':event['scope'],'evaluable':event['evaluable'],'full':full},allow_nan=False,separators=(',',':'))+'\n')
                            count+=1
            raw.flush();os.fsync(raw.fileno())
        if next(prior,None) is not None:raise ValueError('Prior request contains extra events')
        rows=_request_rows(request,stats);_write_csv(stage/'accuracy_by_request.csv',rows)
        check_lease(lease);v2_budget(8<<20,limit_bytes=limit)
        atomic_json(stage/'complete.json',{'passed':True,'identity':identity,'request_id':request['id'],'events':count,
            'events_sha256':sha_file(stage/'events.jsonl.gz'),'metrics_sha256':sha_file(stage/'accuracy_by_request.csv'),
            'completed_at':now()})
        stage.replace(final);print(json.dumps({'phase':'full_accuracy_request','request_id':request['id'],'events':count}),flush=True)
        return rows
    finally:
        if stage.exists():shutil.rmtree(stage)


def full(job):
    import torch
    output=Path(job['output_dir']).resolve();lease=job['lease_path'];limit=job.get('result_limit_bytes',LIMIT)
    source,records,gate,invalid,binding=_source(job)
    reproduction=read_json(output/'reproduce/complete.json')
    expected=digest({'stage':'old-controls-reproduce-v1',**binding})
    if (reproduction.get('passed') is not True or reproduction.get('identity')!=expected or reproduction.get('requests')!=len(records)):
        raise ValueError('Old control reproduction must pass before full comparison')
    for name,sha in reproduction['request_receipts'].items():
        if sha_file(output/'reproduce'/(name+'.json'))!=sha:raise ValueError('Reproduction receipt changed')
    identity=digest({'stage':'full-prefix-accuracy-v1',**binding,'reproduction_sha256':sha_file(output/'reproduce/complete.json'),
                     'layers':LAYERS,'bootstrap':2000})
    base=output/'accuracy';base.mkdir(parents=True,exist_ok=True);marker=base/'complete.json'
    if marker.is_file():
        result=read_json(marker)
        if result.get('passed') is not True or result.get('identity')!=identity:raise ValueError('Full accuracy identity changed')
        for name,sha in result['output_sha256'].items():
            if Path(name).name!=name or sha_file(base/name)!=sha:raise ValueError('Full accuracy output changed')
        for name,sha in result['request_receipts'].items():
            path=base/'requests'/name/'complete.json'
            if sha_file(path)!=sha:raise ValueError('Full accuracy request receipt changed')
            rec=read_json(path)
            if sha_file(path.parent/'events.jsonl.gz')!=rec['events_sha256'] or sha_file(path.parent/'accuracy_by_request.csv')!=rec['metrics_sha256']:
                raise ValueError('Full accuracy request artifact changed')
        return result
    check_lease(lease);v2_budget(64<<20,limit_bytes=limit)
    with torch.inference_mode():bank=FullBank(records,gate,LAYERS,64,lease)
    rows=[]
    for index,request in enumerate(records):
        check_lease(lease)
        with torch.inference_mode():rows.extend(_request_full(base,source,index,request,identity,bank,gate,lease,limit))
    check_lease(lease)
    layer,overall,comparisons=_bootstrap_rows(rows,records,seed=17,repetitions=2000)
    for name,data in [('accuracy_by_request.csv',rows),('accuracy_by_layer.csv',layer),('accuracy_overall.csv',overall),('paired_comparisons.csv',comparisons)]:
        v2_budget(8<<20,limit_bytes=limit);_write_csv(base/name,data)
    names=['accuracy_by_request.csv','accuracy_by_layer.csv','accuracy_overall.csv','paired_comparisons.csv']
    inventory={_folder(i,r['id']):sha_file(base/'requests'/_folder(i,r['id'])/'complete.json') for i,r in enumerate(records)}
    result={'passed':True,'identity':identity,'binding':binding,'requests':len(records),'target_layers':list(LAYERS),
        'reproduction_sha256':sha_file(output/'reproduce/complete.json'),'bootstrap_repetitions':2000,
        'request_receipts':inventory,'output_sha256':{name:sha_file(base/name) for name in names},'completed_at':now()}
    check_lease(lease);v2_budget(limit_bytes=limit);atomic_json(marker,result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);args=p.parse_args()
    job=read_json(args.job)
    try:
        mode=job.get('mode')
        result=reproduce(job) if mode=='reproduce' else full(job) if mode=='full' else None
        if result is None:raise ValueError('Accuracy mode must be reproduce or full')
        print(json.dumps({'phase':'full_accuracy_complete','mode':mode,'requests':result['requests']}),flush=True)
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
