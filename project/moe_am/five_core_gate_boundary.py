"""Independent native Gate replay and exact Top-6 boundary-tie audit.

No predictor, model forward, scheduling, cache or service is changed. This
admitted worker loads only the native per-layer norms/Gates and read-only raw
traces. Historical prediction logits were not saved: this audits same-device,
same-implementation REPLAY scores after verifying sealed prediction IDs and
available BF16 residual hashes; it does not prove historical logits equality.
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file

METHODS=('direct','fate_gpu','fate_cpu','local_first','direct_dual','local_dual')
DUAL=frozenset(('direct_dual','local_dual'))
LAYERS=tuple(range(2,27))
SCOPES=('all','main','cold_start','main_route_prefix')


def boundary(values):
    """Exact equality of native FP32 scores, no tolerance/near-tie merging."""
    if len(values)!=64:raise ValueError('Boundary audit requires all 64 expert scores')
    numbers=[float(x) for x in values]
    if not all(math.isfinite(x) for x in numbers):
        return {'finite':False,'score6':None,'score7':None,'margin':None,
                'exact_tie':None,'boundary_group_size':None,'admissible_sets':None}
    ordered=sorted(numbers,reverse=True);six,seventh=ordered[5:7]
    group=sum(x==six for x in numbers);above=sum(x>six for x in numbers)
    return {'finite':True,'score6':six,'score7':seventh,'margin':six-seventh,
            'exact_tie':six==seventh,'boundary_group_size':group,
            'admissible_sets':math.comb(group,6-above)}


def event_key(event):
    method,stage=event.get('method'),event.get('stage')
    t,l=event.get('decode_step'),event.get('target_layer')
    if (method not in METHODS or stage not in ('first','corrected')
            or (stage=='corrected' and method not in DUAL)
            or type(t) is not int or t<0 or l not in LAYERS
            or event.get('trigger')!=('E0' if stage=='first' else 'E3')):
        raise ValueError('Unknown prediction event coordinate/stage')
    ids=event.get('predicted_experts')
    if not isinstance(ids,list) or len(ids)!=6 or len(set(ids))!=6 or any(type(x) is not int or not 0<=x<64 for x in ids):
        raise ValueError('Sealed prediction must contain six unique valid experts')
    return t,l,stage


def validate_candidate(event, current, records):
    """Check identity and causal legality; no new historical row is selected."""
    t,l,stage=event_key(event);candidate=event.get('candidate')
    if event['request_id']!=current['id'] or t>=current['n_decode']:
        raise ValueError('Event belongs to another current request/context')
    if candidate is None:return None
    if not event['method'].startswith('local'):
        raise ValueError('Direct/Fate must not have a historical candidate')
    if event.get('fallback_reason') is not None:
        raise ValueError('Fallback cannot retain a selected local value')
    if not isinstance(candidate,dict):raise ValueError('Malformed historical candidate')
    rid,u=candidate.get('request_id'),candidate.get('decode_step')
    if rid not in records or type(u) is not int or not 1<=u<records[rid]['n_decode']:
        raise ValueError('Missing historical row or forbidden first history token')
    if rid==current['id']:
        if u>=t:raise ValueError('Online historical row has not completed before this token')
    elif records[rid]['document_group']==current['document_group']:
        raise ValueError('Offline historical row belongs to the excluded document group')
    return rid,u


def reconstruct_state(event,current,records,device):
    """Only Direct/Local residuals; exact native sequential BF16 addition."""
    t,l,stage=event_key(event);candidate=validate_candidate(event,current,records)
    if event['method'] in ('fate_gpu','fate_cpu') and event.get('fallback_reason') is None:
        return None
    z=current['router_residual'][t,l-2].to(device)
    state=z if stage=='first' else z+current['ffn'][t,l-1].to(device)
    if candidate is not None:
        rid,u=candidate;source=records[rid]
        a=source['a'][u,l].to(device)
        state=(z+source['ffn'][u,l-1].to(device))+a if stage=='first' else state+a
    return state


def _checked(path,wanted=None):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or (wanted is not None and sha_file(path)!=wanted):
        raise ValueError('Absent, unsafe or changed audit source: '+str(path))
    return path


def _late(root,job):
    marker=_checked(Path(root)/'late_source/gate_boundary/manifest.json',job.get('late_source_manifest_sha256'))
    data=read_json(marker)
    if (data.get('schema')!='five-core-late-source-v1' or data.get('component')!='gate_boundary'
            or data.get('core_config_sha256')!=sha_file(Path(root)/'run_config.json')):
        raise ValueError('Native Gate audit late identity differs')
    for kind,folder in (('source','moe_am'),('test','tests')):
        name=data.get(kind+'_name');wanted=data.get(kind+'_sha256')
        if not isinstance(name,str) or Path(name).name!=name:raise ValueError('Invalid audit source filename')
        _checked(Path('/opt/moe/project')/folder/name,wanted);_checked(marker.parent/name,wanted)
    return data


def _events(root,method,rid,evaluation):
    token=hashlib.sha256(rid.encode()).hexdigest()[:24]
    marker=Path(root)/'evaluation'/method/'requests'/token/'complete.json'
    rel=str(marker.relative_to(Path(root)/'evaluation'))
    wanted=evaluation['request_receipts'].get(rel)
    if not wanted:raise ValueError('Sealed request missing from the complete evaluation')
    receipt=read_json(_checked(marker,wanted))
    if receipt.get('passed') is not True or receipt.get('request_id')!=rid or receipt.get('method')!=method:
        raise ValueError('Sealed prediction request has another identity')
    path=_checked(marker.parent/'events.jsonl.gz',receipt['events_sha256'])
    return path,receipt


def _state_sha(value):
    from .five_core_evaluation import _tensor_sha
    return _tensor_sha(value)


def _main_route(gate,cpu_gate,event,current,records,*,capture=False):
    import torch
    from .five_core_live import FullProbabilityCapture
    t,l,stage=event_key(event)
    state=reconstruct_state(event,current,records,gate.device)
    source_norm=None
    if state is not None:
        expected=event.get('predicted_state_sha256')
        actual=_state_sha(state)
        if not isinstance(expected,str) or actual!=expected:
            raise ValueError('Replayed BF16 residual differs from the sealed state hash')
        call=lambda:gate.native_details(l,state)
        device='cuda:0';hash_checked=True
    else:
        z=current['router_residual'][t,l-2].to(gate.device)
        source_norm=gate.layers[l-1][0](z.detach().reshape(1,1,-1))
        if not bool(torch.isfinite(source_norm).all()):
            raise ValueError('Fate sealed nonfallback source norm is nonfinite on replay')
        if event['method']=='fate_cpu':
            x=source_norm.detach().to(device='cpu',dtype=torch.float32)
            call=lambda:cpu_gate[l](x.reshape(1,1,-1));device='cpu'
        else:
            call=lambda:gate.layers[l][1](source_norm.reshape(1,1,-1));device='cuda:0'
        hash_checked=False
    if capture:
        with FullProbabilityCapture() as probe:
            probe.start(l);logits,weights,ids=call();probabilities=probe.finish(logits,ids)
        probe_info=probe.details[0]
    else:
        logits,weights,ids=call()
        probabilities=torch.softmax(logits,dim=-1,dtype=torch.float32)
        probe_info=None
    if logits.dtype!=torch.float32 or probabilities.dtype!=torch.float32 or tuple(logits.shape)!=(1,64):
        raise ValueError('Replayed native full Gate score dtype or shape differs')
    actual_ids=ids.detach().reshape(-1).cpu().tolist()
    if set(actual_ids)!=set(event['predicted_experts']):
        raise ValueError('Replayed native Top-6 differs from the sealed prediction')
    check=probabilities.topk(6,dim=-1,sorted=False).indices.detach().reshape(-1).cpu().tolist()
    if set(check)!=set(actual_ids):raise ValueError('Full replay softmax does not explain native Gate Top-6')
    return logits,probabilities,source_norm,hash_checked,device,probe_info,actual_ids==event['predicted_experts']


def _fate_pair(gate,source_norm,cpu_logits,cpu_probabilities,event,gpu_reference):
    import torch
    _,l,_=event_key(event)
    if source_norm is None:return None
    logits,weights,ids=gate.layers[l][1](source_norm.reshape(1,1,-1))
    actual=ids.detach().reshape(-1).cpu().tolist()
    if set(actual)!=set(gpu_reference['predicted_experts']):
        raise ValueError('Paired Fate-GPU replay differs from its sealed prediction')
    probabilities=torch.softmax(logits,dim=-1,dtype=torch.float32)
    a=logits.detach().reshape(-1).cpu();b=cpu_logits.detach().reshape(-1).cpu()
    p=probabilities.detach().reshape(-1).cpu();q=cpu_probabilities.detach().reshape(-1).cpu()
    if not all(bool(torch.isfinite(x).all()) for x in (a,b,p,q)):
        return {'finite':False,'logit_abs_max':None,'logit_abs_mean':None,
                'probability_abs_max':None,'probability_abs_mean':None,'top6_sets_equal':set(actual)==set(event['predicted_experts'])}
    dl=(a-b).abs();dp=(p-q).abs()
    return {'finite':True,'logit_abs_max':float(dl.max()),'logit_abs_mean':float(dl.mean()),
            'probability_abs_max':float(dp.max()),'probability_abs_mean':float(dp.mean()),
            'top6_sets_equal':set(actual)==set(event['predicted_experts'])}


class Aggregate:
    def __init__(self):
        self.events=self.state_checks=self.ordered_ids_equal=self.fallbacks=0
        self.finite={'logit':0,'probability':0};self.ties={'logit':0,'probability':0}
        self.margin_sum={'logit':0.,'probability':0.};self.margin_min={'logit':None,'probability':None}
        self.pairs=0;self.pair_equal=0
        self.pair_sum={k:0. for k in ('logit_abs_max','logit_abs_mean','probability_abs_max','probability_abs_mean')}
        self.pair_max={k:None for k in self.pair_sum}
        self.devices=set();self.source_norm_devices=set();self.normalizations=set()

    def add(self,row):
        self.events+=1;self.state_checks+=int(row['state_hash_checked'])
        self.devices.add(row['gate_device'])
        if row.get('source_norm_device'):self.source_norm_devices.add(row['source_norm_device'])
        self.normalizations.add(row['normalization'])
        self.ordered_ids_equal+=int(row['ordered_ids_equal']);self.fallbacks+=int(row['fallback_reason'] is not None)
        for name in self.finite:
            if row[name+'_finite']:
                self.finite[name]+=1;self.ties[name]+=int(row[name+'_exact_tie'])
                margin=row[name+'_margin'];self.margin_sum[name]+=margin
                if self.margin_min[name] is None or margin<self.margin_min[name]:self.margin_min[name]=margin
        if row.get('pair_finite'):
            self.pairs+=1;self.pair_equal+=int(row['pair_top6_sets_equal'])
            for k in self.pair_sum:
                v=row['pair_'+k];self.pair_sum[k]+=v
                if self.pair_max[k] is None or v>self.pair_max[k]:self.pair_max[k]=v

    def result(self):
        out={'events':self.events,'state_hash_checks':self.state_checks,'ordered_ids_equal':self.ordered_ids_equal,
             'top6_set_checks':self.events,'fallback_events':self.fallbacks,'fate_pairs':self.pairs,
             'fate_pair_top6_sets_equal_rate':self.pair_equal/self.pairs if self.pairs else None}
        out.update(gate_device='|'.join(sorted(self.devices)),
                   source_norm_device='|'.join(sorted(self.source_norm_devices)),
                   normalization='|'.join(sorted(self.normalizations)))
        for k,n in self.finite.items():
            out.update({k+'_finite_events':n,k+'_nonfinite_events':self.events-n,
                k+'_exact_boundary_ties':self.ties[k],k+'_tie_rate':self.ties[k]/n if n else None,
                k+'_margin_mean':self.margin_sum[k]/n if n else None,k+'_margin_min':self.margin_min[k]})
        for k in self.pair_sum:
            out['fate_pair_'+k+'_mean']=self.pair_sum[k]/self.pairs if self.pairs else None
            out['fate_pair_'+k+'_maximum']=self.pair_max[k]
        return out


def _csv(path,rows):
    from .five_core_evaluation import _csv as write
    write(path,rows)


def _memory():
    import torch
    from .five_core_live import _rss
    return dict(_rss(),gpu_allocated=torch.cuda.memory_allocated(),gpu_reserved=torch.cuda.memory_reserved(),
                gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_peak_reserved=torch.cuda.max_memory_reserved())


def run(job):
    import torch
    from safetensors.torch import load_file
    from .five_core_prepare import ROOT,REVISION,budget
    from .five_core_protocol import verify
    from .history_capture_v2 import GateBank,runtime_precision
    from .joint_collector import verify_official_assets
    from .noextra_precision import settings
    from .five_core_methods import FiveCoreHistory
    check_lease(job['lease_path']);root=Path(job['output_dir']).resolve();config=verify()
    if (root!=ROOT.resolve() or job.get('model_key')!='deepseek' or job.get('revision')!=REVISION
            or job.get('seed')!=17 or job.get('result_limit_bytes')!=24<<30
            or job.get('run_config_sha256')!=sha_file(root/'run_config.json')
            or job.get('source_manifest_sha256')!=sha_file(root/'source_manifest.json')
            or job.get('sidecars_sha256')!=sha_file(root/'sidecars.complete.json')
            or job.get('accuracy_sha256')!=sha_file(root/'accuracy.complete.json')):
        raise ValueError('Gate replay audit identity differs')
    late=_late(root,job);manifest=read_json(root/'source_manifest.json')
    accuracy=read_json(root/'accuracy.complete.json')
    evaluation=read_json(_checked(root/'evaluation/complete.json',accuracy.get('evaluation_sha256')))
    if (accuracy.get('passed') is not True or evaluation.get('passed') is not True
            or evaluation.get('requests_per_method')!=50):raise ValueError('Complete fifty-request accuracy required')
    for key in ('source_manifest_sha256','sidecars_sha256','run_config_sha256'):
        if evaluation.get('binding',{}).get(key)!=job[key]:raise ValueError('Sealed evaluation source binding differs')
    if (Path(job['model_path']).resolve()!=Path(manifest['model_path']).resolve()
            or Path(job['source_dir']).resolve()!=Path(manifest['source_dir']).resolve()):
        raise ValueError('Pinned source/model path differs')
    calibration=read_json(_checked(Path(manifest['source_dir'])/'route_replay_audit.json',manifest['calibration_sha256']))
    precision=runtime_precision();reduction=settings()
    reduction_path=_checked(config['precision_settings_path'],config['precision_settings_sha256'])
    if (precision!=calibration['precision'] or reduction!=read_json(reduction_path).get('settings')
            or not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='NVIDIA L20'
            or torch.get_num_threads()!=4):raise ValueError('Native device/runtime/precision/thread settings differ')
    if verify_official_assets(job)!=manifest['model_proof']:raise ValueError('Pinned checkpoint proof differs')
    base=root/'gate_tie_audit';base.mkdir(parents=True,exist_ok=True)
    identity=digest({k:v for k,v in job.items() if k!='lease_path'})
    existing=base/'complete.json'
    if existing.exists():
        done=read_json(existing)
        if done.get('passed') is not True or done.get('identity')!=identity:raise ValueError('Committed Gate audit identity changed')
        for name,wanted in done['outputs'].items():_checked(base/name,wanted)
        for relative,wanted in done['trial_receipts'].items():
            marker=_checked(base/relative,wanted);trial=read_json(marker)
            for name,sha in trial['outputs'].items():_checked(marker.parent/name,sha)
        return done
    if (base/'mismatch.json').exists():raise ValueError('A prior Gate audit mismatch requires explicit diagnosis')
    budget(128<<20);started=time.perf_counter_ns();records={};metadata={};load_started=time.perf_counter_ns()
    for item in manifest['traces']:
        check_lease(job['lease_path'])
        meta=read_json(_checked(item['metadata_path'],item['metadata_sha256']))
        values=load_file(str(_checked(item['trace_path'],item['trace_sha256'])),device='cpu')
        rid=item['id'];n=item['n_decode']
        if (meta.get('id')!=rid or meta.get('n_decode')!=n or meta.get('document_group')!=item['document_group']
                or values['a'].dtype!=torch.bfloat16 or values['ffn'].dtype!=torch.bfloat16
                or values['router_residual'].dtype!=torch.bfloat16
                or tuple(values['a'].shape)!=(n,27,2048) or tuple(values['ffn'].shape)!=(n,27,2048)
                or tuple(values['router_residual'].shape)!=(n,26,2048)):
            raise ValueError('Original current/history trace dimensions differ')
        records[rid]=dict(item,**values);metadata[rid]=meta
    if len(records)!=50:raise ValueError('Exactly fifty immutable GSM8K trajectories required')
    disk_seconds=(time.perf_counter_ns()-load_started)/1e9
    gate=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    # Verify that the minimal Gate bank remains identical to real native
    # checkpoint states; this does not substitute for prediction-event checks.
    native_checks=0
    with torch.inference_mode():
        for rid in sorted(records)[:2]:
            record=records[rid]
            for t in (0,record['n_decode']//2,record['n_decode']-1):
                for l in (2,14,26):
                    logits,weights,ids=gate.native_details(l,record['router_residual'][t,l-1])
                    if (not torch.equal(logits.reshape(-1).cpu(),record['router_logits'][t,l-1])
                            or not torch.equal(weights.reshape(-1).cpu(),record['expert_weights'][t,l-1])
                            or not torch.equal(ids.reshape(-1).cpu(),record['expert_ids'][t,l-1])):
                        raise ValueError('Native bank fails original true-state bitwise calibration')
                    native_checks+=1
    setup={'identity':identity,'precision':precision,'reduction_settings':reduction,
        'cpu_threads':torch.get_num_threads(),'cpu_interop_threads':torch.get_num_interop_threads(),
        'gpu_name':torch.cuda.get_device_name(0),'checkpoint_proof':manifest['model_proof'],
        'raw_trace_load_seconds':disk_seconds,'raw_trace_bytes':sum(x.numel()*x.element_size() for r in records.values() for x in r.values() if isinstance(x,torch.Tensor)),
        'native_true_state_bitwise_checks':native_checks,'initial_memory':_memory(),
        'minimal_bank_only':True,'full_model_loaded':False,'methods':[]}
    commits={};request_layers=[];request_rows=[];probe_details=[];event_count=0;pair_count=0
    for method in METHODS:
        check_lease(job['lease_path']);budget(32<<20)
        cpu_history=FiveCoreHistory([],gate,'fate_cpu',lease_path=job['lease_path']) if method=='fate_cpu' else None
        cpu_gate=cpu_history.cpu_gates if cpu_history is not None else None
        setup['methods'].append({'method':method,'memory_before':_memory(),
            'cpu_gate_representation':cpu_history.memory_manifest() if cpu_history is not None else None})
        for rid in sorted(records):
            check_lease(job['lease_path']);budget(8<<20)
            current=records[rid];path,source_receipt=_events(root,method,rid,evaluation)
            folder=base/'requests'/method/hashlib.sha256(rid.encode()).hexdigest()[:24]
            marker=folder/'complete.json';rid_identity=digest({'parent':identity,'method':method,'request_id':rid,'events_sha256':sha_file(path)})
            if marker.exists():
                saved=read_json(marker)
                if saved.get('identity')!=rid_identity or saved.get('passed') is not True:raise ValueError('Resumed request audit identity differs')
                for name,wanted in saved['outputs'].items():_checked(folder/name,wanted)
                with (folder/'by_request_layer.csv').open() as stream:request_layers.extend(csv.DictReader(stream))
                with (folder/'by_request.csv').open() as stream:request_rows.extend(csv.DictReader(stream))
                event_count+=saved['events'];pair_count+=saved['fate_pair_events'];probe_details.extend(saved.get('probability_probe',[]))
                commits[str(marker.relative_to(base))]=sha_file(marker);continue
            gpu_reference={}
            if method=='fate_cpu':
                gpu_path,_=_events(root,'fate_gpu',rid,evaluation)
                with gzip.open(gpu_path,'rt') as stream:
                    for line in stream:
                        event=json.loads(line);key=event_key(event)
                        if event.get('request_id')!=rid or event.get('method')!='fate_gpu' or key in gpu_reference:
                            raise ValueError('Paired Fate-GPU reference coordinates differ')
                        gpu_reference[key]=event
            folder.mkdir(parents=True,exist_ok=True)
            temporary=folder/'events.csv.gz.partial';target=folder/'events.csv.gz'
            aggregates={};seen=set();state_checks=0;rows=0;paired=0;probes=[]
            try:
                with gzip.open(path,'rt',encoding='utf-8') as source,gzip.open(temporary,'wt',encoding='utf-8',newline='') as output,torch.inference_mode():
                    writer=None
                    for line in source:
                        event=json.loads(line);t,l,stage=event_key(event)
                        if event.get('method')!=method or (t,l,stage) in seen:raise ValueError('Sealed event method or uniqueness differs')
                        seen.add((t,l,stage));validate_candidate(event,current,records)
                        if (event.get('input_token_id')!=int(current['input_token_ids'][t])
                                or event.get('absolute_position')!=int(current['absolute_positions'][t])
                                or set(event.get('native_selected_experts',[]))!=set(current['expert_ids'][t,l-1].tolist())):
                            raise ValueError('Sealed event token/position/native truth belongs to another context')
                        if rows%128==0:check_lease(job['lease_path'])
                        capture=(rid==sorted(records)[0] and t==0 and l==2)
                        logits,probabilities,source_norm,checked,device,probe,ordered=_main_route(gate,cpu_gate,event,current,records,capture=capture)
                        if probe is not None:probes.append(dict(probe,method=method,stage=stage))
                        raw=logits.detach().reshape(-1).cpu().tolist();prob=probabilities.detach().reshape(-1).cpu().tolist()
                        a,b=boundary(raw),boundary(prob)
                        row={'request_id':rid,'method':method,'decode_step':t,'target_layer':l,'stage':stage,
                            'trigger':event['trigger'],'gate_device':device,'state_hash_checked':checked,
                            'source_norm_device':'cuda:0' if source_norm is not None else None,
                            'normalization':'source_norm_then_target_gate' if source_norm is not None else 'target_norm_then_target_gate',
                            'ordered_ids_equal':ordered,'top6_set_equal':True,'fallback_reason':event.get('fallback_reason'),
                            'candidate_request_id':(event.get('candidate') or {}).get('request_id'),
                            'candidate_decode_step':(event.get('candidate') or {}).get('decode_step'),
                            **{'logit_'+k:v for k,v in a.items()},**{'probability_'+k:v for k,v in b.items()},
                            **{'pair_'+k:None for k in ('finite','logit_abs_max','logit_abs_mean','probability_abs_max','probability_abs_mean','top6_sets_equal')}}
                        if method=='fate_cpu':
                            reference=gpu_reference.get((t,l,stage))
                            if reference is None:raise ValueError('Fate-GPU counterpart is missing')
                            pair=_fate_pair(gate,source_norm,logits,probabilities,event,reference)
                            if pair is not None:row.update({'pair_'+k:v for k,v in pair.items()});paired+=1
                        if writer is None:writer=csv.DictWriter(output,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row)
                        for scope in SCOPES:
                            if ((scope=='main' and t==0) or (scope=='cold_start' and t!=0)
                                    or (scope=='main_route_prefix' and (t==0 or l==2))):continue
                            aggregates.setdefault((stage,l,scope),Aggregate()).add(row)
                        state_checks+=int(checked);rows+=1
                        del logits,probabilities,source_norm
                expected={(t,l,s) for t in range(current['n_decode']) for l in LAYERS
                          for s in (('first','corrected') if method in DUAL else ('first',))}
                if seen!=expected or rows!=source_receipt['rows']:raise ValueError('Gate request audit coverage is incomplete')
                os.replace(temporary,target)
            except (BusinessBusy,KeyboardInterrupt,SystemExit):
                raise
            except BaseException as exc:
                atomic_json(base/'mismatch.json',{'method':method,'request_id':rid,'checked_events':rows,
                    'exception':type(exc).__name__,'message':str(exc),'time':now()})
                raise
            layer_rows=[dict(request_id=rid,method=method,stage=s,target_layer=l,scope=scope,**acc.result())
                        for (s,l,scope),acc in sorted(aggregates.items())]
            summary_rows=_summarize(layer_rows,by='request')
            _csv(folder/'by_request_layer.csv',layer_rows);_csv(folder/'by_request.csv',summary_rows)
            names=('events.csv.gz','by_request_layer.csv','by_request.csv')
            done={'passed':True,'identity':rid_identity,'method':method,'request_id':rid,'events':rows,
                'state_hash_checks':state_checks,'fate_pair_events':paired,'probability_probe':probes,
                'source_events_sha256':sha_file(path),'source_trace_sha256':current['trace_sha256'],
                'outputs':{n:sha_file(folder/n) for n in names},'completed_at':now()}
            check_lease(job['lease_path']);budget(8<<20);atomic_json(marker,done)
            request_layers.extend(layer_rows);request_rows.extend(summary_rows);event_count+=rows;pair_count+=paired
            probe_details.extend(probes);commits[str(marker.relative_to(base))]=sha_file(marker)
        setup['methods'][-1]['memory_after']=_memory()
        cpu_gate=None;cpu_history=None;gc.collect()
    expected_total=sum(r['n_decode'] for r in records.values())*25*8
    if len(commits)!=300 or event_count!=expected_total:raise ValueError('Complete Gate audit requires all six methods and fifty requests')
    _csv(base/'by_request_layer.csv',request_layers);_csv(base/'by_request.csv',request_rows)
    _csv(base/'by_layer.csv',_summarize(request_layers,by='layer'));_csv(base/'overall.csv',_summarize(request_rows,by='overall'))
    setup['worker_wall_seconds']=(time.perf_counter_ns()-started)/1e9
    setup['final_memory']=_memory();atomic_json(base/'setup_and_memory.json',setup)
    names=('by_request_layer.csv','by_request.csv','by_layer.csv','overall.csv','setup_and_memory.json')
    result={'passed':True,'identity':identity,'methods':list(METHODS),'requests_per_method':50,
        'events':event_count,'expected_events':expected_total,'fate_pair_events':pair_count,
        'state_sha_checked_for':'Direct/Local and any native-Direct fallback; Fate normal path has no saved state hash',
        'prediction_top6_sets_equal':True,'original_prediction_logits_saved':False,
        'interpretation':'same-device same-implementation replay scores with sealed Top-6 consistency; not historical full-logit bitwise verification',
        'probability_scores':'native device FP32 softmax, exact score6==score7; no tolerance',
        'margin_arithmetic':'float64 difference of native FP32 score values',
        'fate_pair_interpretation':'current replay GPU/CPU target Gates share the same freshly computed GPU sourceNorm; no targetNorm; no historical score-equality claim',
        'source_manifest_sha256':job['source_manifest_sha256'],'sidecars_sha256':job['sidecars_sha256'],
        'run_config_sha256':job['run_config_sha256'],'accuracy_sha256':job['accuracy_sha256'],
        'evaluation_complete_sha256':sha_file(root/'evaluation/complete.json'),
        'late_source_manifest_sha256':job['late_source_manifest_sha256'],'late_source':late,
        'native_true_state_bitwise_checks':native_checks,'probability_probe':probe_details,
        'trial_receipts':commits,'outputs':{n:sha_file(base/n) for n in names},'completed_at':now()}
    check_lease(job['lease_path']);budget(8<<20);atomic_json(base/'complete.json',result)
    return result


def _summarize(rows,*,by):
    """Request/layer equal derived statistics; counts remain ordinary counts."""
    groups={}
    for row in rows:
        key=(row['method'],row['stage'],row['scope'])
        if by=='request':key+=(row['request_id'],)
        elif by=='layer':key+=(str(row['target_layer']),)
        elif by!='overall':raise ValueError('Unknown Gate audit summary axis')
        groups.setdefault(key,[]).append(row)
    def number(value):return None if value is None or value=='' else float(value)
    output=[]
    for key,items in sorted(groups.items()):
        row={'method':key[0],'stage':key[1],'scope':key[2],
             'weighting':'layers equal within request; requests equal across requests'}
        if by=='request':row['request_id']=key[3]
        if by=='layer':row['target_layer']=key[3]
        for field in ('gate_device','source_norm_device','normalization'):
            row[field]='|'.join(sorted({part for x in items for part in str(x.get(field) or '').split('|') if part}))
        for field in ('events','state_hash_checks','top6_set_checks','ordered_ids_equal','fallback_events',
                      'logit_finite_events','probability_finite_events','logit_nonfinite_events','probability_nonfinite_events',
                      'logit_exact_boundary_ties','probability_exact_boundary_ties','fate_pairs'):
            row[field]=sum(int(float(x.get(field) or 0)) for x in items)
        keys={k for x in items for k in x if k.endswith('_tie_rate') or k.endswith('_margin_mean')
              or k.startswith('fate_pair_') and k.endswith(('_mean','_rate'))}
        for field in keys:
            values=[number(x.get(field)) for x in items if number(x.get(field)) is not None]
            row[field]=sum(values)/len(values) if values else None
        for field in ('logit_margin_min','probability_margin_min'):
            values=[number(x.get(field)) for x in items if number(x.get(field)) is not None]
            row[field]=min(values) if values else None
        for field in {k for x in items for k in x if k.endswith('_maximum')}:
            values=[number(x.get(field)) for x in items if number(x.get(field)) is not None]
            row[field]=max(values) if values else None
        row['n_distinct_requests']=len({x.get('request_id') for x in items if x.get('request_id') is not None}) if by!='request' else 1
        output.append(row)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    args=parser.parse_args();result=run(read_json(args.job))
    print(json.dumps({'passed':result['passed'],'events':result['events'],'requests_per_method':50}),flush=True)


if __name__=='__main__':main()
