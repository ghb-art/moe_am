"""Native, causally ordered source-router replay; no model service or decoding.

All history of the current task is the registered transductive candidate bank.
C4 is opened only after an exploration-bound selection has been validated.
"""
from __future__ import annotations
import argparse
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget

ROOT = Path('/opt/moe/data/results/source_router_prediction_v2')
PROTOCOL_SHA = '9cda01c9e156f324a6d0059f3ccf3d197bc5583db664ec3238e69888238ed94b'
LIMIT = 24 << 30
LAYERS = tuple(range(2, 27))
METHODS = ('source_router_nn1', 'source_router_nn3')


def _folder(rid):
    return hashlib.sha256(rid.encode()).hexdigest()[:24]


def _sha(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha_file(path) != expected:
        raise ValueError('Evidence missing or SHA differs: '+str(path))
    return path


def _protocol(job):
    root = Path(job['output_dir']).resolve()
    if root != ROOT.resolve() or job.get('protocol_sha256') != PROTOCOL_SHA or job.get('result_limit_bytes') != LIMIT:
        raise ValueError('Registered output, protocol and 24 GiB limit required')
    path = _sha(root/'protocol.json', PROTOCOL_SHA); p = read_json(path)
    if (p.get('schema') != 'source-router-prediction-v2' or p.get('seed') != 17
            or p.get('layers') != list(LAYERS) or p.get('revision') != job.get('revision')
            or p.get('model_path') != str(Path(job['model_path']).resolve())
            or p.get('source_dir') != str(Path(job['source_dir']).resolve())
            or p.get('methods') != [{'name':METHODS[0],'neighbors':1},{'name':METHODS[1],'neighbors':3}]):
        raise ValueError('Registered protocol or model differs')
    inventory = job.get('source_sha256')
    if not isinstance(inventory,dict) or not inventory:
        raise ValueError('Frozen implementation inventory required')
    required = {'source_router_experiment.py','source_router_online.py','local_cross_layer_index.py',
                'noextra_equivalence.py','history_capture_v2.py','history_evaluation.py',
                'history_v2_finalize.py','simple_early_experiment.py'}
    if not required.issubset(inventory): raise ValueError('Frozen source inventory incomplete')
    for name,wanted in inventory.items():
        if Path(name).name != name:raise ValueError('Invalid source name')
        _sha(Path(__file__).parent/name,wanted)
    parent = Path('/opt/moe/data/results/simple_early_routing_v1')
    for rel,key in [('protocol.json','round1_protocol_sha256'),('confirm_summary/complete.json','round1_accuracy_sha256'),
                    ('request_timing/run/complete.json','round1_timing_sha256')]:_sha(parent/rel,p[key])
    _sha(p['precision_settings_path'],p['precision_settings_sha256'])
    _sha(p['gsm_source_precheck_path'],p['gsm_source_precheck_sha256'])
    return root,p,inventory


def _phase(root,p,mode,job):
    if mode not in ('gsm_smoke','gsm_explore','gsm_confirm','c4_confirm'):
        raise ValueError('Invalid replay mode')
    dataset='c4' if mode=='c4_confirm' else 'gsm8k'
    if mode == 'gsm_smoke':ids=p['datasets']['gsm8k']['exploration_ids'][:2]
    elif mode == 'gsm_explore':ids=p['datasets']['gsm8k']['exploration_ids']
    elif mode == 'gsm_confirm':ids=p['datasets']['gsm8k']['internal_confirmation_ids']
    else:ids=p['datasets']['c4']['confirmation_ids']
    history=p['datasets'][dataset]['history_request_ids']
    if (len(history)!=(200 if dataset=='c4' else 50) or len(set(history))!=len(history)
            or len(ids)!=(2 if mode=='gsm_smoke' else 50 if dataset=='c4' else 25)
            or len(set(ids))!=len(ids) or not set(ids).issubset(history)):
        raise ValueError('Registered dataset and query IDs differ')
    selection_sha=None; methods=list(METHODS)
    if mode in ('gsm_confirm','c4_confirm'):
        selection_sha=job.get('selection_sha256')
        sel=read_json(_sha(root/'selection.json',selection_sha))
        explore=root/'gsm8k/explore/complete.json'
        _sha(explore,sel.get('exploration_complete_sha256'))
        e=read_json(explore)
        if (sel.get('passed') is not True or sel.get('protocol_sha256')!=PROTOCOL_SHA
                or sel.get('winner') not in METHODS or e.get('passed') is not True
                or e.get('mode')!='gsm_explore' or e.get('protocol_sha256')!=PROTOCOL_SHA
                or e.get('request_ids')!=p['datasets']['gsm8k']['exploration_ids']):
            raise ValueError('A complete registered exploration lock is required')
        methods=[sel['winner']]
    return dataset,list(ids),list(history),methods,selection_sha


def _source(job,p,dataset,history):
    import torch
    from safetensors.torch import load_file
    from .history_capture_v2 import GateBank, checked_trace, load_rows, runtime_precision, verify_official_assets, trace_stem
    from .history_evaluation import _validate_records
    source=Path(job['source_dir']);lease=job['lease_path']
    for rel,key in [('requests.jsonl','requests_sha256'),('collect/complete.json','source_collect_complete_sha256'),
                    ('route_replay_audit.json','source_calibration_sha256'),('sampling_audit.json','source_sampling_sha256')]:
        _sha(source/rel,p[key])
    collect=read_json(source/'collect/complete.json'); audit=read_json(source/'route_replay_audit.json')
    if (not collect.get('passed') or not collect.get('actual_cuda') or not collect.get('actual_official_checkpoint')
            or not audit.get('passed') or audit.get('route_mode')!='native'
            or not audit.get('global_mode_applies_to_all_datasets_and_methods')
            or audit.get('collection_complete_sha256')!=p['source_collect_complete_sha256']
            or audit.get('requests_sha256')!=p['requests_sha256']):
        raise ValueError('Native collection/calibration chain differs')
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='NVIDIA L20':
        raise ValueError('Original native CUDA device required')
    if verify_official_assets(job)!=audit.get('official_asset_verification') or runtime_precision()!=audit.get('precision'):
        raise ValueError('Checkpoint or native precision differs')
    from .noextra_precision import settings
    if read_json(p['precision_settings_path']).get('settings')!=settings():raise ValueError('Precision settings differ')
    wanted=set(history); rows=sorted((r for r in load_rows(source/'requests.jsonl')
        if r['dataset']==dataset and str(r['id']) in wanted),key=lambda r:str(r['id']))
    if len(rows)!=len(history) or {str(r['id']) for r in rows}!=wanted:raise ValueError('Dataset bank differs')
    registered=p['gsm_metadata_manifest' if dataset=='gsm8k' else 'c4_metadata_manifest']; pre=read_json(p['gsm_source_precheck_path'])
    pre_byid={r['id']:r for r in pre['traces']}
    records=[]
    for row in rows:
        check_lease(lease);rid=str(row['id']); bound=registered[rid]
        meta=checked_trace(source,row,collect['identity'])
        if meta is None:raise ValueError('Missing raw trace '+rid)
        mpath=source/'trace_metadata'/(trace_stem(row)+'.json')
        _sha(mpath,bound['metadata_sha256']);_sha(source/meta['trace_path'],bound['trace_sha256'])
        if meta['trace_sha256']!=bound['trace_sha256'] or row['document_group']!=bound.get('document_group',row['document_group']):
            raise ValueError('Trace/group differs from registered manifest')
        if dataset=='gsm8k':
            saved=pre_byid[rid]
            if (saved['metadata_sha256']!=bound['metadata_sha256'] or saved['trace_sha256']!=bound['trace_sha256']
                    or saved['document_group']!=row['document_group']):raise ValueError('GSM independent precheck differs')
        else:
            if mpath.resolve()!=Path(bound['metadata_path']).resolve() or (source/meta['trace_path']).resolve()!=Path(bound['trace_path']).resolve():
                raise ValueError('C4 registered raw paths differ')
        tensors=load_file(str(source/meta['trace_path']),device='cpu')
        if tensors['a'].shape[0]!=bound['n_decode']:raise ValueError('Native trace length differs')
        records.append(dict(row,**tensors,prompt_length=meta['prompt_length'],trace_sha256=bound['trace_sha256']))
    invalid={}
    for item in audit.get('invalid_router_states',[]):
        if item['dataset']==dataset:invalid.setdefault((item['id'],item['decode_step'],item['layer']),[]).append(item['reason'])
    _validate_records(records,LAYERS,64,6,invalid)
    if invalid:
        raise ValueError('Recorded invalid source states require explicit diagnosis: '+repr(invalid))
    return records,GateBank.from_checkpoint(job['model_path'],device='cuda:0')


def _independent(record,records,step,layer,z,stage,neighbors,real_m,gate):
    """Small smoke-only brute-force reference using original unmodified values."""
    import numpy as np
    import torch
    query=gate.native_details(layer-1,z)[0].detach().reshape(-1).cpu().numpy().copy()
    def normalize(x):
        x=np.asarray(x,dtype=np.float32).copy()
        if not np.isfinite(x).all():return None
        x-=np.mean(x,dtype=np.float32)
        norm=np.sqrt(np.einsum('i,i->',x,x,dtype=np.float32,optimize=False))
        if not np.isfinite(norm) or norm==0:return None
        x/=norm
        return x
    query=normalize(query); ranked=[]
    if query is not None:
        for src in records:
            rid=str(src['id']); current=rid==str(record['id'])
            if not current and src['document_group']==record['document_group']:continue
            end=step if current else src['a'].shape[0]
            for u in range(1,end):
                raw=src['router_logits'][u,layer-2,:].numpy()
                key=normalize(raw)
                if key is None or not torch.isfinite(src['a'][u,layer]).all():continue
                if stage=='first' and not torch.isfinite(src['ffn'][u,layer-1]).all():continue
                score=float(np.dot(key,query))
                if np.isfinite(score):ranked.append((-score,rid,u,src))
    ranked.sort(key=lambda x:(x[0],x[1],x[2]));chosen=ranked[:neighbors]
    baseline=z if stage=='first' else z+real_m
    if not chosen:return [],baseline
    def value(branch,source_layer):
        if neighbors==1:return chosen[0][3][branch][chosen[0][2],source_layer].to(gate.device)
        mean=torch.zeros_like(chosen[0][3][branch][chosen[0][2],source_layer],dtype=torch.float32)
        for _,_,u,src in chosen:mean.add_(src[branch][u,source_layer],alpha=1.0/len(chosen))
        return mean.to(torch.bfloat16).to(gate.device)
    state=z+value('ffn',layer-1) if stage=='first' else baseline
    state=state+value('a',layer)
    if not torch.isfinite(state).all():return [],baseline
    return [(rid,u) for _,rid,u,_ in chosen],state


def _causal_events(runtime,record,device,steps):
    """Reveal exactly the requested tokens, commit each only after all layers."""
    for step in range(steps):
        runtime.begin_token(step)
        runtime.reveal('ffn',0,record['ffn'][step,0].to(device))
        for layer in LAYERS:
            runtime.reveal('a',layer-1,record['a'][step,layer-1].to(device))
            z=record['router_residual'][step,layer-2].to(device)
            yield step,layer,'first',runtime.first(layer,z)
            true_m=record['ffn'][step,layer-1].to(device)
            runtime.reveal('ffn',layer-1,true_m)
            yield step,layer,'corrected',runtime.correct(layer,z,true_m)
        runtime.reveal('a',26,record['a'][step,26].to(device))
        runtime.finish_token()


def _prediction_rows(record,records,shared,gate,method,lease,steps,smoke):
    import torch
    from .noextra_equivalence import _tensor_hash
    from .noextra_candidates import candidate_for_request
    from .source_router_online import SourceRouterRequest
    from .simple_early_experiment import reference_events
    view=candidate_for_request(shared,record,version='A',capacity=64,enabled=[])
    runtime=view if method=='A' else SourceRouterRequest(view,neighbors=1 if method==METHODS[0] else 3)
    ref,ref_sha=reference_events(record) if record['dataset']=='gsm8k' and method=='A' else (None,None)
    iterator=_causal_events(runtime,record,gate.device,steps); pending=None
    for step,layer,stage,prediction in iterator:
        check_lease(lease)
        # Prediction is sealed before either target truth or future branch is read.
        sealed={'ids':[int(x) for x in prediction['ids']], 'candidate':prediction.get('candidate'),
                'state_sha256':_tensor_hash(prediction['state']), 'fallback_reason':prediction.get('fallback_reason'),
                'raw_candidates':int(prediction.get('raw_candidates',0)),
                'valid_candidates':int(prediction.get('valid_candidates',0))}
        if len(sealed['ids'])!=6 or len(set(sealed['ids']))!=6 or any(not 0<=x<64 for x in sealed['ids']):
            raise ValueError('Predicted native Top-6 is invalid')
        if smoke and method!='A':
            z=record['router_residual'][step,layer-2].to(gate.device)
            logits=gate.native_details(layer-1,z)[0].reshape(-1).cpu()
            if not torch.equal(logits,record['router_logits'][step,layer-2].reshape(-1)):
                raise ValueError('Native source Gate logits not bitwise identical to trace')
            if step in (0,steps-1) and layer in (2,14,26):
                true_m=None if stage=='first' else record['ffn'][step,layer-1].to(gate.device)
                expected,state=_independent(record,records,step,layer,z,stage,
                    1 if method==METHODS[0] else 3,true_m,gate)
                actual=[(x['request_id'],x['decode_step']) for x in sealed['candidate'] or []]
                if expected!=actual or not torch.equal(state.reshape(-1),prediction['state'].reshape(-1)):
                    raise ValueError('Independent source NN row/BF16 state smoke differs')
        if stage=='first':
            if pending is not None:raise ValueError('Two first events without correction')
            pending=(step,layer,sealed);continue
        if pending is None or pending[:2]!=(step,layer):raise ValueError('Corrected event ordering differs')
        truth=[int(x) for x in record['expert_ids'][step,layer-1].tolist()]
        if len(truth)!=6 or len(set(truth))!=6 or any(not 0<=x<64 for x in truth):
            raise ValueError('Invalid native truth requires explicit source diagnosis')
        smoke_detail=None
        if smoke:
            z=record['router_residual'][step,layer-2].to(gate.device)
            true_m=record['ffn'][step,layer-1].to(gate.device)
            replay=(z+true_m)+record['a'][step,layer].to(gate.device)
            saved=record['router_residual'][step,layer-1].to(gate.device)
            if not torch.equal(replay,saved):raise ValueError('BF16 residual replay mismatch')
            logits,weights,ids=gate.native_details(layer,saved)
            replay_ids=ids.reshape(-1).cpu()
            if set(int(x) for x in replay_ids.tolist())!=set(truth):
                raise ValueError('Native target Gate replay Top-6 set mismatch')
            smoke_detail={'target_logits_bitwise':torch.equal(logits.reshape(-1).cpu(),record['router_logits'][step,layer-1].reshape(-1)),
                'target_weights_bitwise':torch.equal(weights.reshape(-1).cpu(),record['expert_weights'][step,layer-1].reshape(-1)),
                'target_ids_order_bitwise':torch.equal(replay_ids,record['expert_ids'][step,layer-1].reshape(-1))}
        for current_stage,item in (('first',pending[2]),('corrected',sealed)):
            if ref is not None and method=='A':
                expected=ref[step,layer]['stages'][current_stage]['old_local']
                if (set(item['ids'])!=set(expected['predicted_experts'])
                        or item['fallback_reason']!=expected['fallback_reason']):
                    raise ValueError('Fresh A differs from bound old 50-bank reference')
            hit=len(set(item['ids'])&set(truth))/6
            row={'request_id':str(record['id']),'document_group':record['document_group'],
                'decode_step':step,'input_token_id':int(record['input_token_ids'][step]),'layer':layer,
                'stage':current_stage,'method':method,'scope':'cold_start' if step==0 else 'main',
                'recall_at_6':hit,'exact_match':set(item['ids'])==set(truth),
                'fallback':item['fallback_reason'] is not None,'predicted_experts':item.pop('ids'),
                'native_selected_experts':truth,'source_trace_sha256':record['trace_sha256'],
                'A_reference_sha256':ref_sha,'native_target_smoke_detail':smoke_detail,**item}
            yield row
            if method=='A':
                z=record['router_residual'][step,layer-2].to(gate.device)
                if current_stage=='corrected':z=z+record['ffn'][step,layer-1].to(gate.device)
                zero=[int(i) for i in gate.route(layer,z,'native').tolist()]
                if ref is not None:
                    old=ref[step,layer]['stages'][current_stage]['baseline']['predicted_experts']
                    if set(zero)!=set(old):raise ValueError('Native zero differs from bound GSM reference')
                yield {**row,'method':'zero','predicted_experts':zero,'candidate':None,
                       'state_sha256':_tensor_hash(z),'fallback':False,'fallback_reason':None,
                       'recall_at_6':len(set(zero)&set(truth))/6,'exact_match':set(zero)==set(truth)}
        pending=None
    if pending is not None:raise ValueError('Incomplete event pair')
    del runtime,view
    gc.collect()


def _manifest(p,dataset,ids,methods,smoke=False):
    registered=p['gsm_metadata_manifest' if dataset=='gsm8k' else 'c4_metadata_manifest']
    pre={x['id']:x for x in read_json(p['gsm_source_precheck_path'])['traces']} if dataset=='gsm8k' else {}
    rows={}
    coordinates=[]
    for rid in ids:
        item=registered[rid]; n=min(8,item['n_decode']) if smoke else item['n_decode']
        group=pre[rid]['document_group'] if dataset=='gsm8k' else item['document_group']
        rows[rid]={'n_decode':n,'trace_sha256':item['trace_sha256'],'metadata_sha256':item['metadata_sha256'],
                   'document_group':group}
        coordinates.extend((rid,t,l,s,m) for t in range(n) for l in LAYERS
                           for s in ('first','corrected') for m in methods)
    return {'schema':'source-router-event-manifest-v1','protocol_sha256':PROTOCOL_SHA,'dataset':dataset,
            'request_ids':ids,'methods':methods,'layers':list(LAYERS),'stages':['first','corrected'],
            'requests':rows,'coordinates_count':len(coordinates),'coordinates_sha256':digest(coordinates),
            'main_coordinates_count':sum(x[1]>0 for x in coordinates),
            'main_coordinates_sha256':digest([x for x in coordinates if x[1]>0])}


def _validate_phase(out,identity,manifest,sources,selection_sha):
    marker=out/'complete.json'
    done=read_json(marker)
    if (done.get('passed') is not True or done.get('identity')!=identity
            or done.get('protocol_sha256')!=PROTOCOL_SHA or done.get('source_sha256')!=sources
            or done.get('selection_sha256')!=selection_sha or done.get('request_ids')!=manifest['request_ids']
            or done.get('methods')!=manifest['methods'] or done.get('dataset')!=manifest['dataset']
            or done.get('manifest_sha256')!=sha_file(out/'manifest.json')
            or read_json(out/'manifest.json')!=manifest
            or set(done.get('request_receipts',{}))!={_folder(r) for r in manifest['request_ids']}):
        raise ValueError('Completed phase identity or manifest differs')
    total=0
    for rid in manifest['request_ids']:
        folder=out/'requests'/_folder(rid)
        receipt=read_json(_sha(folder/'complete.json',done['request_receipts'][folder.name]))
        expected=manifest['requests'][rid];count=expected['n_decode']*len(LAYERS)*2*len(manifest['methods'])
        if (receipt.get('passed') is not True or receipt.get('identity')!=identity or receipt.get('request_id')!=rid
                or receipt.get('decode_steps')!=expected['n_decode'] or receipt.get('trace_sha256')!=expected['trace_sha256']
                or receipt.get('methods')!=manifest['methods'] or receipt.get('rows')!=count
                or (done.get('mode')=='gsm_smoke' and receipt.get('raw_and_shared_keys_unchanged') is not True)):
            raise ValueError('Completed request identity or coverage differs')
        _sha(folder/'events.jsonl.gz',receipt['events_sha256']);total+=count
    if done.get('rows')!=total or total!=manifest['coordinates_count']:
        raise ValueError('Completed phase total differs')
    return done


def run(job):
    import torch
    from .local_cross_layer_index import SharedLocalIndex
    from .noextra_equivalence import _history_hash,_keys_hash
    lease=job['lease_path'];check_lease(lease)
    root,p,sources=_protocol(job);mode=job['mode']
    dataset,ids,history,nn,selection_sha=_phase(root,p,mode,job)
    methods=['zero','A',*nn]
    manifest=_manifest(p,dataset,ids,methods,mode=='gsm_smoke')
    identity=digest({'protocol_sha256':PROTOCOL_SHA,'source_sha256':sources,'mode':mode,
                     'dataset':dataset,'ids':ids,'methods':methods,'selection_sha256':selection_sha,
                     'manifest':manifest})
    out=root/dataset/('smoke' if mode=='gsm_smoke' else 'explore' if mode=='gsm_explore' else 'confirm')
    if mode!='gsm_smoke':
        smoke_manifest=_manifest(p,'gsm8k',p['datasets']['gsm8k']['exploration_ids'][:2],['zero','A',*METHODS],True)
        smoke_identity=digest({'protocol_sha256':PROTOCOL_SHA,'source_sha256':sources,'mode':'gsm_smoke',
            'dataset':'gsm8k','ids':smoke_manifest['request_ids'],'methods':smoke_manifest['methods'],
            'selection_sha256':None,'manifest':smoke_manifest})
        smoke=_validate_phase(root/'gsm8k/smoke',smoke_identity,smoke_manifest,sources,None)
        if smoke.get('mode')!='gsm_smoke' or smoke.get('native_smoke_checked') is not True:
            raise ValueError('Native smoke receipt required')
    if mode in ('gsm_confirm','c4_confirm'):
        explore_ids=p['datasets']['gsm8k']['exploration_ids']
        explore_manifest=_manifest(p,'gsm8k',explore_ids,['zero','A',*METHODS])
        explore_identity=digest({'protocol_sha256':PROTOCOL_SHA,'source_sha256':sources,'mode':'gsm_explore',
            'dataset':'gsm8k','ids':explore_ids,'methods':explore_manifest['methods'],
            'selection_sha256':None,'manifest':explore_manifest})
        _validate_phase(root/'gsm8k/explore',explore_identity,explore_manifest,sources,None)
    if (out/'complete.json').exists():return _validate_phase(out,identity,manifest,sources,selection_sha)
    check_lease(lease);v2_budget(32 << 20,limit_bytes=LIMIT)
    # Dataset decision and locked selection are validated before any source vectors are opened.
    records,gate=_source(job,p,dataset,history)
    byid={str(row['id']):row for row in records}
    if set(byid)!=set(history):raise ValueError('History bank does not match registered dataset')
    with torch.inference_mode():shared=SharedLocalIndex(records,gate,lease_path=lease)
    history_before=_history_hash(records) if mode=='gsm_smoke' else None
    keys_before=_keys_hash(shared) if mode=='gsm_smoke' else None
    out.mkdir(parents=True,exist_ok=True)
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        if read_json(manifest_path)!=manifest:raise ValueError('Existing phase manifest differs')
    else:atomic_json(manifest_path,manifest)
    receipts={};total=0
    with torch.inference_mode():
        for rid in ids:
            check_lease(lease);v2_budget(16 << 20,limit_bytes=LIMIT)
            folder=out/'requests'/_folder(rid);folder.mkdir(parents=True,exist_ok=True)
            path=folder/'events.jsonl.gz';marker=folder/'complete.json';entry=manifest['requests'][rid]
            expected=entry['n_decode']*len(LAYERS)*2*len(methods)
            if marker.exists():
                done=read_json(marker)
                if (done.get('passed') is not True or done.get('identity')!=identity or done.get('request_id')!=rid
                        or done.get('rows')!=expected or done.get('trace_sha256')!=entry['trace_sha256']
                        or done.get('methods')!=methods
                        or (mode=='gsm_smoke' and done.get('raw_and_shared_keys_unchanged') is not True)):
                    raise ValueError('Committed request differs')
                _sha(path,done['events_sha256'])
            else:
                count=0;coordinates=set();temp=folder/'.events.jsonl.gz.partial'
                try:
                    with gzip.open(temp,'wt',encoding='utf-8') as stream:
                        for method in ('A',*nn):
                            for row in _prediction_rows(byid[rid],records,shared,gate,method,lease,entry['n_decode'],mode=='gsm_smoke'):
                                key=(row['decode_step'],row['layer'],row['stage'],row['method'])
                                if key in coordinates:raise ValueError('Duplicate replay coordinate')
                                coordinates.add(key);stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');count+=1
                        gc.collect()
                    expected_coordinates={(t,l,s,m) for t in range(entry['n_decode']) for l in LAYERS
                                          for s in ('first','corrected') for m in methods}
                    if coordinates!=expected_coordinates or count!=expected:raise ValueError('Incomplete independent event grid')
                    if mode=='gsm_smoke' and (_history_hash(records)!=history_before or _keys_hash(shared)!=keys_before):
                        raise ValueError('Source NN mutated raw history or shared A keys')
                    check_lease(lease);os.replace(temp,path)
                finally:
                    if temp.exists():temp.unlink()
                done={'passed':True,'identity':identity,'request_id':rid,'decode_steps':entry['n_decode'],
                      'methods':methods,'rows':count,'trace_sha256':entry['trace_sha256'],
                      'events_sha256':sha_file(path),'completed_at':now(),
                      'raw_and_shared_keys_unchanged':True if mode=='gsm_smoke' else None}
                atomic_json(marker,done)
            receipts[folder.name]=sha_file(marker);total+=done['rows']
            print(json.dumps({'mode':mode,'completed':len(receipts),'total':len(ids),'request_id':rid}),flush=True)
    if mode=='gsm_smoke' and (_history_hash(records)!=history_before or _keys_hash(shared)!=keys_before):
        raise ValueError('Source NN mutated raw history or shared A keys')
    done={'passed':True,'identity':identity,'mode':mode,'dataset':dataset,'request_ids':ids,'requests':len(ids),
        'methods':methods,'rows':total,'request_receipts':receipts,'protocol_sha256':PROTOCOL_SHA,
        'source_sha256':sources,'manifest_sha256':sha_file(manifest_path),'selection_sha256':selection_sha,
        'native_smoke_checked':mode=='gsm_smoke','history_request_count':len(history),
        'candidate_bank':'full same-task bank; leave request/document-group out; online completed tokens u>=1',
        'scope':'single-event native routing replay; not measured decode latency','completed_at':now()}
    check_lease(lease);_protocol(job);atomic_json(out/'complete.json',done)
    return _validate_phase(out,identity,manifest,sources,selection_sha)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    try:print(json.dumps(run(read_json(parser.parse_args().job)),ensure_ascii=False))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
