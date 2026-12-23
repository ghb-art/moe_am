"""CPU-only validation of one-search, same-row direct lookahead.

The caller owns the two-CPU/four-GiB lease and admission. Importing this module
does not compile, launch workers, load history, or initialize CUDA. This is a
new prediction mechanism at D2/D3, not an equivalence claim for rolling hops.
"""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import csv
import gzip
import hashlib
import io
import json
import math
import random
import resource
import statistics
import time
import unittest

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_direct_lookahead_cpu_v1')
EX=Path('/opt/moe/data/execution/deepseek_direct_lookahead_cpu_v1')
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
TARGETS=tuple(range(2,27));LEADS=(1,2,3);SCOPES=('main','cold_start','all')
QUALITY=('recall_at_6','exact_match','fallback_rate','selected_top4_precision',
         'selected_top4_recall_at_6','selected_top4_all_correct')
ERRORS=tuple(f'{branch}_{metric}' for branch in ('a','m','state') for metric in ('relative_l2','cosine'))
METRICS=QUALITY+ERRORS
FILES=('moe_am/cpu_direct_lookahead.py','moe_am/cpu_direct_lookahead.cpp','moe_am/cpu_direct_lookahead_stage.py',
       'tests/test_cpu_direct_lookahead.py','tests/test_cpu_direct_lookahead_torch.py','tests/test_cpu_direct_lookahead_stage.py')


def require(value,message):
    if not value:raise ValueError(message)


def encode(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def event_key(step,target):
    require(type(step) is int and 0<=step<64 and type(target) is int and target in TARGETS,
            'Expected a real decode coordinate and physical target2..26')
    return step,target


def decorate(value,rid,step,truth,state_sha):
    """Compatibility fields describe one FINAL-target search, never fake hops."""
    layer=value['target_layer']
    hop=dict(layer=layer,candidate=value['candidate'],fallback_reason=value['fallback_reason'],
        raw_candidates=value['raw_candidates'],valid_candidates=value['valid_candidates'],
        score=value['score'],matched=True)
    return dict(request_id=rid,decode_step=step,target_layer=layer,source_layer=value['source_layer'],
        distance=value['distance'],max_lead=value['max_lead'],scope='cold_start' if step==0 else 'main',
        predicted_experts=list(value['ids']),truth_ids=list(truth),candidate=value['candidate'],
        fallback_reason=value['fallback_reason'],predicted_state_sha256=state_sha,
        raw_candidates=value['raw_candidates'],valid_candidates=value['valid_candidates'],score=value['score'],
        hops=[hop],hop_records=[hop],hop_state_sha256=[state_sha],
        intermediate_candidate=None,intermediate_fallback_reason=None,failed_hop=None,
        mechanism='direct_same_row_one_search',history_version=step,matching_calls=1)


def validate_event(row,records):
    from .cpu_direct_lookahead import source_for
    step,layer=event_key(row['decode_step'],row['target_layer']);lead=row['max_lead']
    source=source_for(layer,lead)
    require(row['source_layer']==source and row['distance']==layer-source and row['matching_calls']==1,
            'Direct event changed its legal source or search count')
    for name in ('predicted_experts','truth_ids'):
        values=row[name]
        require(len(values)==len(set(values))==6 and all(type(v) is int and 0<=v<64 for v in values),
                'Expected six distinct native expert IDs')
    require(row['scope']==('cold_start' if step==0 else 'main') and len(row['predicted_state_sha256'])==64,
            'Invalid direct event scope/state SHA')
    require(len(row['hops'])==len(row['hop_records'])==len(row['hop_state_sha256'])==1
        and row['hops']==row['hop_records'] and row['hops'][0]['layer']==layer
        and row['hops'][0]['candidate']==row['candidate'] and row['hops'][0]['matched'] is True
        and row['intermediate_candidate'] is None and row['intermediate_fallback_reason'] is None
        and row['failed_hop'] is None,'A direct search was mislabeled as rolling retrieval')
    candidate=row['candidate'];rid=row['request_id']
    if candidate is None:require(row['fallback_reason'] is not None,'Missing direct fallback reason')
    else:
        other,u=candidate['request_id'],candidate['decode_step']
        require(other in records and type(u) is int and 1<=u<records[other]['n_decode'],
                'Invalid/first-token historical endpoint')
        if other==rid:require(u<step,'Direct search read current/future online output')
        else:require(records[other]['document_group']!=records[rid]['document_group'],
                     'Direct search violated request/group isolation')


def compare_frozen(row,want):
    require(row['candidate']==want['candidate'] and row['fallback_reason']==want['fallback_reason']
        and row['predicted_state_sha256']==want['predicted_state_sha256']
        and set(row['predicted_experts'])==set(want['predicted_experts']),
        'D1 direct search differs from sealed oneahead candidate/fallback/BF16 state/Top6')


def _write_csv(path,rows):
    rows=list(rows);require(bool(rows),'Cannot publish empty CSV')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def _gzip_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=6) as file:
        file.write(encode(value))


def _json_writer(path):
    path.parent.mkdir(parents=True,exist_ok=True);raw=path.open('wb')
    return raw,io.TextIOWrapper(gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=6),encoding='utf-8')


def _ledger_reference(rid):
    from .cpu_klook_accuracy import reference
    return reference('l1k6',rid)


def replay_token(request,current,step):
    """Only real source branches and the real source residual are revealed."""
    lead=request.bank.lead;request.begin_token(step)
    if lead>1:
        request.reveal('e',0,current['embeddings'][step]);request.reveal('a',0,current['a'][step,0])
        yield from request.advance(0,current['embeddings'][step]+current['a'][step,0])
    for source in range(1,26):
        request.reveal('m',source-1,current['ffn'][step,source-1])
        request.reveal('a',source,current['a'][step,source])
        yield from request.advance(source,current['router_residual'][step,source-1])
    request.reveal('m',25,current['ffn'][step,25]);request.reveal('a',26,current['a'][step,26])
    request.finish_token()


def _mask_sha(request,target):
    """Exact independent eligibility snapshot before publication of this Token."""
    import numpy as np
    chain=hashlib.sha256()
    for area in ('offline','online'):
        part=request.bank.keys[target] if area=='offline' else request.online[target]
        n=len(request.bank.coordinates) if area=='offline' else request.step
        mask=part['a'][1][:n]&part['old'][1][:n]&part['value_a'][:n]&part['value_m'][:n]
        if area=='offline':mask&=request.allowed
        elif n:mask[0]=False
        chain.update(encode(dict(area=area,count=n,valid=int(mask.sum()))))
        chain.update(np.packbits(mask,bitorder='little').tobytes())
    return chain.hexdigest()


def _publication_sha(request,step):
    chain=hashlib.sha256()
    for layer in TARGETS:
        part=request.online[layer]
        for name in ('a','old'):
            # Decode0 is deliberately unpublished. Its np.empty key row is
            # neither valid history nor meaningful evidence to hash.
            for index in range(3):
                if step==0 and index==0:chain.update(b'unpublished_decode0_key')
                else:chain.update(part[name][index][step:step+1].tobytes())
        for name in ('value_a','value_m'):chain.update(part[name][step:step+1].tobytes())
    chain.update(encode(dict(version=request.version,completed=len(request.completed),step=request.step)))
    return chain.hexdigest()


def _value_shas(request,target,candidate):
    from .cpu_direct_lookahead import path_for
    from .five_core_evaluation import _tensor_sha
    if candidate is None:return []
    rid,u=candidate['request_id'],candidate['decode_step']
    if rid==request.ref['id']:
        row=request.completed[u];values=[row[k] for k in path_for(target,1)]
    else:
        row=request.bank.records[rid];values=[row[branch][u,layer] for branch,layer in path_for(target,1)]
    return [_tensor_sha(value) for value in values]


def _fingerprint(request,target,value):
    from .five_core_evaluation import _tensor_sha
    return dict(candidate=value['candidate'],fallback=value['fallback_reason'],state=_tensor_sha(value['state']),
        ids=list(value['ids']),raw=value['raw_candidates'],valid=value['valid_candidates'],
        query_key_sha256=hashlib.sha256(value['query_keys'].tobytes()).hexdigest(),
        query_valid=value['query_valid'].tolist(),query_zero=value['query_zero'].tolist(),
        mask_sha256=_mask_sha(request,target),values=_value_shas(request,target,value['candidate']))


def _old_request_audit(base,current,lease,reference):
    """Sequential old replay; retain only hashes, not another online key bank."""
    from .cpu_klook_core import KLookOneAheadRequest
    from .five_core_evaluation import _tensor_sha
    request=KLookOneAheadRequest(base,current,audit=True);events={};commits=[]
    try:
        for step in range(64):
            check_lease(lease);request.begin_token(step)
            for target in TARGETS:
                request.reveal('m',target-2,current['ffn'][step,target-2])
                request.reveal('a',target-1,current['a'][step,target-1])
                value=request.first(target,current['router_residual'][step,target-2])
                require(value['candidate']==reference[step,target]['candidate']
                    and value['fallback_reason']==reference[step,target]['fallback_reason']
                    and _tensor_sha(value['state'])==reference[step,target]['predicted_state_sha256']
                    and set(value['ids'])==set(reference[step,target]['predicted_experts']),
                    'Original D1 no longer reproduces the frozen event ledger')
                events[step,target]=_fingerprint(request,target,value)
            request.reveal('m',25,current['ffn'][step,25]);request.reveal('a',26,current['a'][step,26])
            request.finish_token();commits.append(_publication_sha(request,step))
        request.end_request()
    finally:
        request.current.clear();request.completed.clear()
    return events,commits


class NativeCallAudit:
    def __init__(self,native):self.native=native;self.matches=self.routes=0
    def match(self,*args):self.matches+=1;return self.native.match(*args)
    def route(self,*args):self.routes+=1;return self.native.route(*args)


class ComposeAudit:
    def __init__(self,native):self.native=native;self.calls=0;self.path_lengths=Counter();self.chain=hashlib.sha256()
    def compose(self,z,values):
        import torch
        from .cpu_direct_lookahead import compose_reference
        from .five_core_evaluation import _tensor_sha
        actual,finite=self.native.compose(z,values);wanted,wfinite=compose_reference(z,values)
        require(finite==wfinite and torch.equal(actual.view(torch.int16),wanted.view(torch.int16)),
                'Native direct BF16 path differs from independent per-add ATen reference')
        self.calls+=1;self.path_lengths[len(values)]+=1;self.chain.update(_tensor_sha(actual).encode())
        return actual,finite


def _truth_audit(current):
    import torch
    z0=current['embeddings']+current['a'][:,0]
    counts=dict(source0_nonfinite=int((~torch.isfinite(z0).all(-1)).sum()),
                routed_sources_nonfinite=int((~torch.isfinite(current['router_residual']).all(-1)).sum()))
    require(not any(counts.values()),'A native true source residual is nonfinite: '+str(counts))
    require(torch.equal(((z0+current['ffn'][:,0])+current['a'][:,1]).view(torch.int16),
        current['router_residual'][:,0].view(torch.int16)),'Dense0 source chronology differs')
    return counts


def _storage(base):
    """Unique key ndarray storage identities plus unchanged Tensor storages."""
    arrays={};tensors={}
    for layer in TARGETS:
        for name,part in base.keys[layer].items():
            for i,value in enumerate(part if isinstance(part,tuple) else (part,)):
                require(value.flags.c_contiguous,'Direct key arrays must retain contiguous storage')
                arrays[f'{layer}:{name}:{i}']=(int(value.__array_interface__['data'][0]),value.nbytes,
                                               tuple(value.shape),str(value.dtype))
    for rid,record in base.records.items():
        for name in ('a','ffn','embeddings'):
            tensor=record[name];storage=tensor.untyped_storage()
            tensors[f'{rid}:{name}']=(storage.data_ptr(),storage.nbytes(),str(tensor.dtype),tuple(tensor.shape))
    return dict(arrays=arrays,tensors=tensors)


def _bank_sha(base):
    chain=hashlib.sha256()
    for layer in TARGETS:
        for name in ('a','old','value_a','value_m'):
            part=base.keys[layer][name]
            for value in (part if isinstance(part,tuple) else (part,)):chain.update(value.tobytes())
    return chain.hexdigest()


def _offline_mask_audit(base,lead):
    import numpy as np
    import torch
    from .cpu_direct_lookahead import source_for
    chain=hashlib.sha256()
    for target in TARGETS:
        source=source_for(target,lead);expected_a=[];expected_m=[]
        for rid,u in base.coordinates:
            row=base.records[rid]
            expected_a.append(all(bool(torch.isfinite(row['a'][u,layer]).all()) for layer in range(source+1,target+1)))
            expected_m.append(all(bool(torch.isfinite(row['ffn'][u,layer]).all()) for layer in range(source,target)))
        for name,values in (('value_a',expected_a),('value_m',expected_m)):
            require(np.array_equal(base.keys[target][name],np.asarray(values,bool)),
                    'A direct candidate mask omits an intermediate branch')
            chain.update(base.keys[target][name].tobytes())
    return chain.hexdigest()


def _metric(predicted,truth):
    """FP64 diagnostic reduction; zero estimates remain defined L2 errors."""
    import torch
    p,t=predicted.double(),truth.double();pn=float(torch.linalg.vector_norm(p));tn=float(torch.linalg.vector_norm(t))
    if not (bool(torch.isfinite(p).all()) and bool(torch.isfinite(t).all())):return None,None
    l2=float(torch.linalg.vector_norm(p-t))/(tn+1e-8)
    cosine=float(torch.dot(p,t)/(pn*tn)) if pn>0 and tn>0 else None
    return l2,cosine


def branch_errors(value,request,current,step):
    import torch
    from .cpu_direct_lookahead import path_for
    target=value['target_layer'];candidate=value['candidate'];zero=torch.zeros(2048,dtype=torch.bfloat16)
    if candidate is None:values=[zero]*len(path_for(target,request.bank.lead))
    else:
        rid,u=candidate['request_id'],candidate['decode_step']
        row=request.completed[u] if rid==request.ref['id'] else request.bank.records[rid]
        values=[row[branch,layer] if rid==request.ref['id'] else row[branch][u,layer]
                for branch,layer in path_for(target,request.bank.lead)]
    parts={'a':[],'m':[]}
    for (branch,layer),predicted in zip(path_for(target,request.bank.lead),values):
        parts['a' if branch=='a' else 'm'].append(_metric(predicted,current[branch][step,layer]))
    result={}
    for branch,pairs in parts.items():
        for i,name in enumerate(('relative_l2','cosine')):
            finite=[pair[i] for pair in pairs if pair[i] is not None]
            result[f'{branch}_{name}']=statistics.mean(finite) if finite else None
    result['state_relative_l2'],result['state_cosine']=_metric(value['state'],current['router_residual'][step,target-1])
    return result


def metrics(row,errors):
    truth=set(row['truth_ids']);ids=row['predicted_experts'];hits=len(truth&set(ids));four=len(truth&set(ids[:4]))
    return dict(recall_at_6=hits/6,exact_match=float(hits==6),fallback_rate=float(row['fallback_reason'] is not None),
        selected_top4_precision=four/4,selected_top4_recall_at_6=four/6,selected_top4_all_correct=float(four==4),**errors)


def _add(buckets,step,layer,values):
    for scope in (('cold_start','all') if step==0 else ('main','all')):
        bucket=buckets.setdefault((scope,layer),dict(events=0,sums=Counter(),valid=Counter(),invalid=Counter()))
        bucket['events']+=1
        for name,value in values.items():
            if value is None:bucket['invalid'][name]+=1
            else:
                require(math.isfinite(value),'A nonfinite error was silently aggregated')
                bucket['sums'][name]+=value;bucket['valid'][name]+=1


def _rows(buckets,rid,lead):
    rows=[]
    for (scope,layer),bucket in sorted(buckets.items()):
        count=1 if scope=='cold_start' else 63 if scope=='main' else 64
        require(bucket['events']==count,'Incomplete direct request layer')
        row=dict(request_id=rid,lead=lead,scope=scope,target_layer=layer,events=count)
        for name in METRICS:
            n=bucket['valid'][name];row[name]=bucket['sums'][name]/n if n else None
            if name in ERRORS:row[name+'_undefined']=bucket['invalid'][name]
        rows.append(row)
    require(len(rows)==75,'Missing direct request layers or scopes');return rows


def _bootstrap(values,*,seed=17,repeats=2000):
    ids=sorted(values);rng=random.Random(seed);draws=[[rng.randrange(len(ids)) for _ in ids] for _ in range(repeats)]
    result={}
    for name in METRICS:
        numbers=[values[rid][name] for rid in ids];valid=[x for x in numbers if x is not None]
        if not valid:result[name]=dict(mean=None,low=None,high=None,requests=0);continue
        boot=[]
        for draw in draws:
            selected=[numbers[i] for i in draw if numbers[i] is not None]
            if selected:boot.append(statistics.mean(selected))
        boot.sort();result[name]=dict(mean=statistics.mean(valid),low=boot[int(.025*len(boot))-1],
            high=boot[int(.975*len(boot))-1],requests=len(valid))
    return result


def summaries(rows):
    panels={};layers=[];requests=[];lookup={}
    for lead in LEADS:
        own={}
        for scope in SCOPES:
            values={}
            for rid in sorted({r['request_id'] for r in rows}):
                part=[r for r in rows if r['lead']==lead and r['scope']==scope and r['request_id']==rid]
                require(len(part)==25,'Missing per-request equal target scope')
                value={name:(statistics.mean(v) if (v:=[r[name] for r in part if r[name] is not None]) else None) for name in METRICS}
                values[rid]=value;requests.append(dict(request_id=rid,lead=lead,scope=scope,**value))
            require(len(values)==50,'Expected50 request-equal quality rows')
            own[scope]=dict(requests=50,events=1250 if scope=='cold_start' else 78750 if scope=='main' else 80000,
                target_layers=list(TARGETS),metrics=_bootstrap(values),weighting='target equal within request, then request equal')
            lookup[lead,scope]=values
            for layer in TARGETS:
                part=[r for r in rows if r['lead']==lead and r['scope']==scope and r['target_layer']==layer]
                require(len(part)==50,'Missing per-layer requests')
                layers.append(dict(lead=lead,scope=scope,target_layer=layer,requests=50,
                    **{name:(statistics.mean(v) if (v:=[r[name] for r in part if r[name] is not None]) else None) for name in METRICS}))
        panels[str(lead)]=own
    paired=[]
    for scope in SCOPES:
        for candidate,reference in ((2,1),(3,1),(3,2)):
            a,b=lookup[candidate,scope],lookup[reference,scope]
            differences={rid:{name:a[rid][name]-b[rid][name] if a[rid][name] is not None and b[rid][name] is not None else None
                              for name in METRICS} for rid in a}
            paired.append(dict(scope=scope,candidate_lead=candidate,reference_lead=reference,metrics=_bootstrap(differences)))
    return panels,paired,requests,layers


def _default_finite():
    from .cpu_finite_commit import load
    directory=Path('/opt/moe/data/execution/deepseek_prefetch_stable_v1/cpu_finite/native')
    receipt=Path('/opt/moe/data/results/deepseek_prefetch_stable_v1/cpu/finite_complete.json')
    proof=read_json(receipt)
    require(proof['passed'] and proof['all_lead_equivalence']['total_events']==240000
        and proof['build_sha256']==sha_file(directory/'build.json'),'Validated finite helper identity differs')
    return load(directory),dict(receipt=str(receipt),sha256=sha_file(receipt),build_sha256=sha_file(directory/'build.json'))


def _reference_evidence(records):
    from .cpu_klook_24g import ROOT as previous
    from .gamma_async_accuracy import request_key
    path=previous/'accuracy/summary.json';summary=read_json(path);arm=summary['arms']['l1k6']
    require(summary['passed'] and arm['requests']==50 and arm['events']==80000,'Frozen oneahead summary is incomplete')
    inputs={str(path):sha_file(path)}
    for record in records:
        folder=previous/'accuracy/l1k6/requests'/request_key(record['id'])
        marker=folder/'complete.json';events=folder/'events.jsonl.gz';proof=read_json(marker)
        require(sha_file(marker)==arm['request_receipts'][record['id']] and proof['events_sha256']==sha_file(events),
                'Frozen oneahead raw event source changed')
        inputs[str(marker)]=sha_file(marker);inputs[str(events)]=sha_file(events)
    return dict(inputs=inputs,results=arm['results'])


def _inputs(records):
    from safetensors import safe_open
    result={}
    for record in records:
        path=Path(record['sidecar_file']);result[str(path)]=sha_file(path)
        if 'embeddings' not in record:
            with safe_open(str(path),framework='pt',device='cpu') as file:record['embeddings']=file.get_tensor('embeddings')
    return result


def _quality(history,records,lease,out,identity,budget,reference,*,d1=False):
    import torch
    from .five_core_evaluation import load_request_record,_tensor_sha
    summaries_out=[];receipts={};totals=Counter();calls=Counter();composition=Counter();chains=[]
    meta={r['id']:dict(document_group=r['document_group'],n_decode=r['n_decode']) for r in records}
    for descriptor in sorted(records,key=lambda r:r['id']):
        check_lease(lease);budget(512<<10);rid=descriptor['id'];stem=rid.replace(':','_')
        folder=out/f'd{history.lead}';marker=folder/'requests'/(stem+'.json')
        events=folder/'events'/(stem+'.jsonl.gz');stats=folder/'statistics'/(stem+'.json.gz')
        if marker.exists():
            proof=read_json(marker)
            require(proof['passed'] and proof['identity']==identity and proof['events']==1600
                and proof['request_id']==rid and proof['events_sha256']==sha_file(events)
                and proof['statistics_sha256']==sha_file(stats),'Resumed direct quality receipt differs')
            with gzip.open(stats,'rt') as file:summaries_out.extend(json.load(file))
            for name,value in proof['native_calls'].items():calls[name]+=value
            for name,value in proof['composition_paths'].items():composition[name]+=value
            chains.append(proof['composition_sha256']);receipts[rid]=sha_file(marker);totals['events']+=1600
            totals['frozen_d1_checks']+=proof['frozen_d1_checks'];continue
        current=load_request_record(descriptor);truth_audit=_truth_audit(current)
        reference_rows=reference(rid) if d1 else None
        old_events,old_commits=_old_request_audit(history.base,current,lease,reference_rows) if d1 else (None,None)
        composer=ComposeAudit(history.composer);original_composer=history.composer;history.composer=composer
        request=history.for_request(descriptor,audit=d1);native=NativeCallAudit(request.native);request.native=native
        request_chain=hashlib.sha256();bucket={};seen=set();partial=events.with_suffix('.gz.partial')
        raw,text=_json_writer(partial);checked=0
        try:
            for step in range(64):
                check_lease(lease);target=2
                for value in replay_token(request,current,step):
                    require(value['target_layer']==target,'Direct targets were omitted/reordered')
                    key=event_key(step,target);require(key not in seen,'Duplicate direct target');seen.add(key)
                    truth=current['expert_ids'][step,target-1].tolist()
                    row=decorate(value,rid,step,truth,_tensor_sha(value['state']));validate_event(row,meta)
                    if d1:
                        require(_fingerprint(request,target,value)==old_events[key],
                            f'D1 first candidate/mask/value/query/state/ranked6 changed at {rid}/{step}/{target}')
                        compare_frozen(row,reference_rows[key]);checked+=1
                    _add(bucket,step,target,metrics(row,branch_errors(value,request,current,step)))
                    request_chain.update(encode(row));text.write(encode(row).decode()+'\n');target+=1
                require(target==27,'Incomplete direct token')
                if d1:require(_publication_sha(request,step)==old_commits[step],f'D1 online commit changed: {rid}/{step}')
            require(len(seen)==1600 and native.matches==native.routes==1600,'Direct search did not call native Matcher/Gate exactly25 times per Token')
            request.end_request()
        finally:
            text.close();raw.close();history.composer=original_composer
        partial.replace(events);own=_rows(bucket,rid,history.lead);_gzip_json(stats,own)
        native_calls=dict(match=native.matches,route=native.routes,compose=composer.calls)
        proof=dict(passed=True,identity=identity,request_id=rid,lead=history.lead,events=1600,
            events_sha256=sha_file(events),statistics_sha256=sha_file(stats),event_sha256=request_chain.hexdigest(),
            frozen_d1_checks=checked,first_commit_candidate_mask_value_state_ranked6_exact=d1,
            true_source_residual_audit=truth_audit,native_calls=native_calls,
            composition_paths={str(k):v for k,v in composer.path_lengths.items()},composition_sha256=composer.chain.hexdigest())
        atomic_json(marker,proof);summaries_out.extend(own);receipts[rid]=sha_file(marker);totals['events']+=1600
        totals['frozen_d1_checks']+=checked;calls.update(native_calls);composition.update(proof['composition_paths']);chains.append(composer.chain.hexdigest())
        del request,current,old_events,old_commits
        print(json.dumps(dict(stage='direct_quality',lead=history.lead,request_id=rid,complete=len(receipts),total=50)),flush=True)
    require(totals['events']==80000 and calls['match']==calls['route']==80000,'Incomplete native direct event grid')
    if d1:require(totals['frozen_d1_checks']==80000,'D1 frozen ledger coverage incomplete')
    return summaries_out,dict(passed=True,lead=history.lead,events=80000,main_events=78750,cold_events=1250,
        request_receipts=receipts,native_calls=dict(calls),composition_paths=dict(composition),
        composition_sha256=digest(chains),frozen_d1_checks=totals['frozen_d1_checks'])


def _recovery(history,records,lease,reference):
    from .five_core_evaluation import load_request_record,_tensor_sha
    chain=hashlib.sha256();events=0
    for descriptor in sorted(records,key=lambda r:r['id'])[:2]:
        current=load_request_record(descriptor);want=reference(descriptor['id'])
        request=history.for_request(descriptor)
        for step in range(4):
            check_lease(lease)
            for value in replay_token(request,current,step):
                target=value['target_layer'];row=decorate(value,descriptor['id'],step,
                    current['expert_ids'][step,target-1].tolist(),_tensor_sha(value['state']))
                compare_frozen(row,want[step,target]);chain.update(encode(row));events+=1
        request.end_request();del request,current
    require(events==200,'D1 recovered causal smoke is incomplete')
    return dict(passed=True,events=events,requests=2,decode_tokens_each=4,event_sha256=chain.hexdigest(),
                scope='D1 key bits fully restored; these200 real trajectory events recheck causal use after all rekeying')


def _quantile(values,p):
    values=sorted(values);x=(len(values)-1)*p;low=int(x);high=min(low+1,len(values)-1)
    return values[low]+(x-low)*(values[high]-values[low])


def _quiet_request(history,current,lease,*,limit=64):
    """Only prediction/maintenance and light clocks; no hashes or validation."""
    from .cpu_direct_lookahead import targets_at_source
    request=history.for_request(current);events=[];tokens=[];start=time.perf_counter_ns()
    for step in range(limit):
        check_lease(lease);token_start=time.perf_counter_ns();request.begin_token(step)
        sources=range(26) if history.lead>1 else range(1,26)
        for source in sources:
            if source==0:
                request.reveal('e',0,current['embeddings'][step]);request.reveal('a',0,current['a'][step,0])
                z=current['embeddings'][step]+current['a'][step,0]
            else:
                request.reveal('m',source-1,current['ffn'][step,source-1])
                request.reveal('a',source,current['a'][step,source]);z=current['router_residual'][step,source-1]
            # Source0 can release two targets together. Its second target's
            # CPU-ready latency includes waiting for the first serial search.
            ready=time.perf_counter_ns();generator=request.advance(source,z)
            for value in generator:
                end=time.perf_counter_ns()
                events.append((step,value['target_layer'],end-ready))
        request.reveal('m',25,current['ffn'][step,25]);request.reveal('a',26,current['a'][step,26])
        request.finish_token();tokens.append((step,time.perf_counter_ns()-token_start))
    request.end_request();wall=time.perf_counter_ns()-start
    require(len(events)==limit*25,'Quiet predictor omitted targets')
    return events,tokens,wall


def quiet_benchmark(base,records,composer,finite,lease,budget,root,request_ids):
    """Causal CPU predictor replay; NOT real model decode/request latency."""
    import torch
    from .cpu_direct_lookahead import make_history
    from .five_core_evaluation import load_request_record
    request_ids=tuple(request_ids);by_id={r['id']:r for r in records}
    require(len(request_ids)==len(set(request_ids))==5 and set(request_ids)<=set(by_id),'Freeze exactly five known timing requests')
    path=Path(root)/'benchmark';path.mkdir(parents=True,exist_ok=True)
    events_path=path/'events.jsonl.gz';raw,text=_json_writer(events_path.with_suffix('.gz.partial'))
    totals={lead:dict(events=[],tokens=[],requests=[]) for lead in LEADS};setup=[];request_rows=[]
    try:
        with torch.inference_mode():
            for repeat in range(3):
                order=LEADS[repeat:]+LEADS[:repeat]
                for lead in order:
                    check_lease(lease);budget(512<<10);before=time.perf_counter_ns()
                    history=make_history(base,lead,composer=composer,finite=finite)
                    key_ns=time.perf_counter_ns()-before
                    warm=load_request_record(by_id[request_ids[0]])
                    _quiet_request(history,warm,lease,limit=8);del warm
                    setup.append(dict(round=repeat,lead=lead,key_setup_ms=key_ns/1e6,warmup_tokens=8))
                    for rid in request_ids:
                        before=time.perf_counter_ns();current=load_request_record(by_id[rid]);load_ns=time.perf_counter_ns()-before
                        events,tokens,wall=_quiet_request(history,current,lease)
                        # Formatting/export happens after the independent
                        # whole-request wall has stopped and refs have drained.
                        for step,target,elapsed in events:
                            text.write(encode(dict(request_id=rid,round=repeat,lead=lead,decode_step=step,
                                target_layer=target,cpu_ready_us=elapsed/1000)).decode()+'\n')
                        row=dict(request_id=rid,round=repeat,lead=lead,events=len(events),tokens=len(tokens),
                            trajectory_load_ms=load_ns/1e6,predictor_request_wall_ms=wall/1e6,
                            token_wall_mean_ms=statistics.mean(v for _,v in tokens)/1e6,
                            cpu_ready_mean_us=statistics.mean(v for _,_,v in events)/1000)
                        request_rows.append(row);totals[lead]['events'].extend(v/1000 for _,_,v in events)
                        totals[lead]['tokens'].extend(v/1e6 for _,v in tokens);totals[lead]['requests'].append(row)
                        del current,events,tokens
    finally:text.close();raw.close()
    events_path.with_suffix('.gz.partial').replace(events_path)
    _write_csv(path/'requests.csv',request_rows);_write_csv(path/'setup.csv',setup)
    summary=[]
    for lead,data in totals.items():
        values=data['events'];token=data['tokens'];requests=data['requests']
        require(len(values)==5*3*1600 and len(token)==5*3*64,'Incomplete quiet timing grid')
        # All requests have64 steps; preserve the explicit request-equal rule.
        per_request={rid:[r for r in requests if r['request_id']==rid] for rid in request_ids}
        summary.append(dict(lead=lead,requests=5,rounds=3,events=len(values),
            cpu_ready_mean_us=statistics.mean(statistics.mean(r['cpu_ready_mean_us'] for r in part) for part in per_request.values()),
            cpu_ready_p50_us=_quantile(values,.5),cpu_ready_p95_us=_quantile(values,.95),
            token_wall_mean_ms=statistics.mean(statistics.mean(r['token_wall_mean_ms'] for r in part) for part in per_request.values()),
            predictor_request_wall_ms=statistics.mean(statistics.mean(r['predictor_request_wall_ms'] for r in part) for part in per_request.values())))
    _write_csv(path/'summary.csv',summary)
    return dict(passed=True,scope='Serial causal CPU predictor replay only; CPU-ready output IDs, all true history maintenance included in Token/request walls',
        request_ids=list(request_ids),rounds=3,events=72000,warmup_tokens_per_lead_round=8,
        events_sha256=sha_file(events_path),summary=summary,
        timing_probe='Two monotonic reads per source/returned event, list append; no SHA/check/profiling/formatting on measured path',
        source0_policy='Both legal targets share source availability timestamp; later result includes serial queue delay',
        not_model_decode_latency=True,cuda_initialized=torch.cuda.is_initialized())


def run_cpu_direct(lease,*,root=ROOT,execution=EX,budget,reference=None,benchmark_ids=None):
    """Explicit admitted CPU phase; never called automatically on import."""
    import torch
    from . import cpu_direct_lookahead as direct
    from .cpu_background_inputs import load_inputs
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .cpu_klook_core import history_type
    from .prefetch_stable_cpu import compact_evidence
    from .cpu_borrowed_inputs import verify_sources
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1 and not torch.cuda.is_initialized(),
            'Fixed one-thread CPU-only runtime required')
    root,execution=Path(root),Path(execution);check_lease(lease);budget(8<<20);start=time.perf_counter()
    verify_sources()
    root.mkdir(parents=True,exist_ok=True);build=execution/'native'
    if not (build/'build.json').exists():direct.build(build)
    module=direct.load(build)
    with patch.object(direct,'load',return_value=module):
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(
            ('tests.test_cpu_direct_lookahead','tests.test_cpu_direct_lookahead_torch','tests.test_cpu_direct_lookahead_stage')))
    require(tests.wasSuccessful() and not tests.skipped and tests.testsRun==24,'Actual24 direct CPU contracts failed')
    records,_,binding,precision,prior=load_inputs(dict(model_path=str(MODEL),lease_path=lease))
    require(len(records)==50 and all(r['n_decode']==64 for r in records),'Unchanged full50 decode histories required')
    if benchmark_ids is not None:
        benchmark_ids=tuple(benchmark_ids)
        require(len(benchmark_ids)==len(set(benchmark_ids))==5 and set(benchmark_ids)<={r['id'] for r in records},
                'Freeze exactly five known timing IDs before quality')
    reference_evidence=_reference_evidence(records)
    sidecars=_inputs(records);matcher,projection=compact_evidence(True);finite,finite_proof=_default_finite()
    gate=CpuGateBank.from_checkpoint(MODEL)
    before=time.perf_counter();base=history_type(1,6,native_module=matcher)(records,CpuGammaGate(gate),lease_path=lease)
    setup_ms=(time.perf_counter()-before)*1000;initial_storage=_storage(base);initial_keys=_bank_sha(base)
    project=Path(__file__).resolve().parent.parent
    sources={str(project/name):sha_file(project/name) for name in FILES}
    cfg=dict(sources=sources,source_binding=binding,sidecars=sidecars,revision='604d5664dddd88a0433dbae533b7fe9472482de0',
        mechanism='one exact final-target-metric joint search; one historical Token supplies entire future residual path',
        leads=list(LEADS),targets=list(TARGETS),requests=50,decode_tokens=64,precision=precision,prior=prior,
        projection=projection,finite=finite_proof,frozen_oneahead=reference_evidence,composer_build_sha256=sha_file(build/'build.json'),
        bootstrap_seed=17,bootstrap_repeats=2000,benchmark_ids=list(benchmark_ids) if benchmark_ids is not None else None,
        scope='CPU quality and optional causal predictor replay only; no model recollection or live prefetch',
        storage='One original history and two existing key matrices, rekeyed in place between drained requests')
    cfg['identity']=digest(cfg);path=root/'config.json'
    if path.exists():require(read_json(path)==cfg,'Frozen direct CPU configuration changed')
    else:atomic_json(path,cfg)
    all_rows=[];proofs={};keyproofs=[];reference=reference or _ledger_reference
    with torch.inference_mode():
        for lead in LEADS:
            before=time.perf_counter();history=direct.make_history(base,lead,composer=module,finite=finite)
            key_ms=(time.perf_counter()-before)*1000
            require(_storage(base)==initial_storage,'Direct lookahead increased/replaced history or key storage')
            masks=_offline_mask_audit(base,lead)
            keyproofs.append(dict(lead=lead,setup_ms=key_ms,keys_sha256=_bank_sha(base),path_mask_sha256=masks,
                                 storage_unchanged=True))
            rows,proof=_quality(history,records,lease,root/'quality',cfg['identity'],budget,reference,d1=lead==1)
            all_rows.extend(rows);proofs[str(lead)]=proof
        history=direct.make_history(base,1,composer=module,finite=finite)
        require(_storage(base)==initial_storage and _bank_sha(base)==initial_keys,'D1 key bits/storage did not recover after D2/D3')
        recovery=_recovery(history,records,lease,reference)
    panels,paired,request_rows,layer_rows=summaries(all_rows)
    for scope,old_scope in (('main','main_all_2_26'),('cold_start','cold_all_2_26')):
        for metric,old_name in (('recall_at_6','recall_at6'),('exact_match','exact_set_rate'),('fallback_rate','fallback_rate')):
            require(abs(panels['1'][scope]['metrics'][metric]['mean']-
                reference_evidence['results'][old_scope][old_name])<1e-13,'D1 aggregate did not recover sealed oneahead quality')
    _write_csv(root/'quality/by_request_layer.csv',all_rows);_write_csv(root/'quality/by_request.csv',request_rows)
    _write_csv(root/'quality/by_layer.csv',layer_rows);atomic_json(root/'quality/paired.json',paired)
    require(not torch.cuda.is_initialized(),'Direct CPU stage initialized CUDA')
    require(all(sha_file(path)==wanted for path,wanted in sources.items()),'Direct CPU source changed during quality')
    result=dict(passed=True,identity=cfg['identity'],tests=tests.testsRun,config_sha256=sha_file(path),
        quality=proofs,panels=panels,paired=paired,key_storage_audit=keyproofs,d1_recovery=recovery,
        initial_key_sha256=initial_keys,recovered_key_sha256=_bank_sha(base),history_setup_ms=setup_ms,
        cuda_initialized=False,physical_GPU_work=False,full50_frozen_D1_checks=80000,
        direct_lookahead_quality_is_new=True,old_rolling_equivalence_claimed=False,
        benchmark=None,wall_seconds=time.perf_counter()-start,max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,at=now())
    atomic_json(root/'quality_complete.json',result);budget()
    if benchmark_ids is not None:
        result['benchmark']=quiet_benchmark(base,records,module,finite,lease,budget,root,benchmark_ids)
    require(all(sha_file(path)==wanted for path,wanted in sources.items()) and not torch.cuda.is_initialized(),
            'Direct CPU source/CUDA state changed before completion')
    atomic_json(root/'complete.json',result);budget();return result
