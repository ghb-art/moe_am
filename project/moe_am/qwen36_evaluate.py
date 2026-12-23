"""Causal CPU replay of Qwen3.6 INT8 values and FP32 joint retrieval keys.

True target states stay in this evaluator. The predictor receives only the
branches available at its one-layer-ahead trigger; scoring follows sealing.
"""
from pathlib import Path
import gc
import gzip
import hashlib
import json
import statistics
import time

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

LAYERS=tuple(range(2,40))
REVISION='995ad96eacd98c81ed38be0c5b274b04031597b0'
METRICS=('recall_at8','exact_set_rate','fallback_rate','mean_raw_candidates',
         'mean_valid_candidates','online_selection_rate')


def csv_rows(path,rows):
    """Rows may have different optional fields, including missing observations."""
    import csv
    rows=list(rows);fields=list(dict.fromkeys(k for row in rows for k in row))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        if rows:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def tensor_sha(value):
    import torch
    value=value.detach().cpu().contiguous()
    return hashlib.sha256(str(value.dtype).encode()+str(tuple(value.shape)).encode()+
                          value.view(torch.uint8).numpy().tobytes()).hexdigest()


def manifest_items(path,expected_requests=50):
    manifest=path if isinstance(path,dict) else read_json(path)
    if (not manifest.get('passed') or manifest.get('model_key')!='qwen36'
            or manifest.get('model_revision')!=REVISION):raise ValueError('Expected sealed Qwen3.6 traces')
    items=manifest.get('traces',[])
    if len(items)!=expected_requests or len({str(v['id']) for v in items})!=len(items):
        raise ValueError('Expected distinct complete request traces')
    for item in items:
        if (type(item.get('n_decode')) is not int or not 0<=item['n_decode']<=64
                or not isinstance(item.get('document_group'),str) or not item['document_group']):
            raise ValueError('Missing decode length or document identity')
        for p,h in (('trace_path','trace_sha256'),('metadata_path','metadata_sha256')):
            if sha_file(item[p])!=item[h]:raise ValueError('Original Qwen trace changed: '+str(item['id']))
    return manifest,sorted(items,key=lambda v:str(v['id']))


def manifest_sha(path,root):
    if not isinstance(path,dict):return sha_file(path)
    saved=Path(root)/'trace_manifest.json'
    if saved.exists():
        if read_json(saved)!=path:raise ValueError('In-memory manifest differs from persisted source')
        return sha_file(saved)
    return digest(path)


def load_record(item,*,history_only=False):
    import torch
    from safetensors import safe_open
    record={'id':str(item['id']),'dataset':'gsm8k','document_group':item['document_group'],
            'n_decode':item['n_decode'],'trace_path':item['trace_path'],'trace_sha256':item['trace_sha256']}
    with safe_open(item['trace_path'],framework='pt',device='cpu') as stream:
        names=('a','ffn') if history_only else ('a','ffn','router_residual','expert_ids','router_logits')
        for name in names:record[name]=stream.get_tensor(name)
        if not history_only:
            for name in ('input_token_ids','absolute_positions'):
                if name in stream.keys():record[name]=stream.get_tensor(name)
    d=item['n_decode']
    for name in ('a','ffn',*(() if history_only else ('router_residual',))):
        if record[name].dtype!=torch.bfloat16 or tuple(record[name].shape)!=(d,40,2048):
            raise ValueError('Native BF16 trajectory shape differs')
    if not history_only:
        ids=record['expert_ids']
        if tuple(ids.shape)!=(d,40,8) or ids.dtype!=torch.int64:
            raise ValueError('Expected actual physical-layer Top8 IDs')
        if ids.numel() and (not bool(((ids>=0)&(ids<256)).all()) or
                not bool((ids.sort(dim=-1).values.diff(dim=-1)!=0).all())):
            raise ValueError('Invalid or duplicated native expert IDs')
        if tuple(record['router_logits'].shape)!=(d,40,256):raise ValueError('Native router logits shape differs')
    return record


def build_history(model_path,items,lease=None):
    from .qwen36_cpu import Gate,History
    start=time.monotonic();gate=Gate.from_checkpoint(model_path)
    records=[]
    for item in items:
        check_lease(lease);records.append(load_record(item,history_only=True))
    history=History(records,gate,lease=lease)
    del records;gc.collect()
    return history,gate,(time.monotonic()-start)*1000


def metrics(rows,rid,decode_steps):
    by_layer=[];result={}
    for scope in ('main','cold'):
        per=[]
        for layer in LAYERS:
            selected=[r for r in rows if r['target_layer']==layer and (r['decode_step']==0)==(scope=='cold')]
            expected=max(0,decode_steps-1) if scope=='main' else min(1,decode_steps)
            if len(selected)!=expected:raise ValueError('Incomplete request/layer event grid')
            if selected:
                vals=[]
                for row in selected:
                    hit=len(set(row['ids'])&set(row['truth_ids']))
                    vals.append((hit/8,float(set(row['ids'])==set(row['truth_ids'])),
                        float(row['fallback_reason'] is not None),row['raw_candidates'],row['valid_candidates'],
                        float(row['candidate'] is not None and row['candidate']['request_id']==rid)))
                avg={n:statistics.mean(v[i] for v in vals) for i,n in enumerate(METRICS)}
                per.append(avg)
            else:avg={n:None for n in METRICS}
            by_layer.append({'request_id':rid,'scope':scope,'target_layer':layer,'events':len(selected),
                'missing_reason':None if selected else ('no_decode' if not decode_steps else 'no_noninitial_decode'),**avg})
        result[scope]={'events':sum(r['events'] for r in by_layer if r['scope']==scope),
            'valid_layers':len(per),'decode_steps':decode_steps,
            **{n:statistics.mean(v[n] for v in per) if per else None for n in METRICS}}
    return result,by_layer


def cpu_true_gate_calibration(gate,layer,z,truth_ids,native_logits,epsilon):
    """Numerical audit only, after forecasting; never used as a prediction."""
    import torch
    import torch.nn.functional as F
    gain,weight=gate.layers[layer]
    value=z.reshape(1,1,2048).float()
    normalized=value*torch.rsqrt(value.square().mean(dim=-1,keepdim=True)+epsilon)
    state=(normalized*gain).bfloat16()
    logits=F.linear(state.float(),weight)
    if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(native_logits).all()):
        return {'valid':False,'reason':'nonfinite_real_state_or_logits'}
    ids=logits.softmax(-1,dtype=torch.float32).topk(8,dim=-1,sorted=False).indices.reshape(-1).tolist()
    truth=truth_ids.reshape(-1).tolist()
    return {'valid':True,'ids':ids,'set_equal':set(ids)==set(truth),
        'recall_at8':len(set(ids)&set(truth))/8,
        'max_abs_logit_delta':float((logits.reshape(-1)-native_logits.reshape(-1).float()).abs().max())}


def _close(pred):
    if getattr(pred,'step',None) is None:
        pred.end_request()


def replay(history,record,*,steps=None,measure=False,epsilon=1e-6):
    import numpy as np
    import torch
    d=record['n_decode'] if steps is None else min(steps,record['n_decode'])
    if type(d) is not int or d<0:raise ValueError('Invalid decode prefix')
    pred=history.for_request(record);reference=None if measure else history.for_request(record,reference=True)
    rows=[];selected=[];native_audit=[]
    ids=np.empty((d*len(LAYERS),8),np.int64);events=np.empty((d*len(LAYERS),3),np.float64)
    tokens=np.empty((d,3),np.float64);peak=None;score_error=0.;start=time.perf_counter_ns()
    try:
        with torch.inference_mode():
            for step in range(d):
                begin=time.perf_counter_ns();pred.begin_token(step)
                if reference is not None:reference.begin_token(step)
                z=None
                for j,layer in enumerate(LAYERS):
                    event_start=time.perf_counter_ns()
                    m,a=record['ffn'][step,layer-2],record['a'][step,layer-1]
                    z=record['router_residual'][step,1].reshape(-1) if layer==2 else (z+m)+a
                    pred.reveal('m',layer-2,m);pred.reveal('a',layer-1,a)
                    actual=pred.first(layer,z)
                    end=time.perf_counter_ns();i=step*len(LAYERS)+j
                    if measure:
                        ids[i]=actual['ids'];events[i]=((end-event_start)/1000,actual['raw_candidates'],actual['valid_candidates'])
                        selected.append((actual['candidate'],actual['fallback_reason']))
                    else:
                        truth_source=record['router_residual'][step,layer-1].reshape(-1)
                        if not torch.equal(z.view(torch.uint16),truth_source.view(torch.uint16)):
                            raise ValueError('Sequential BF16 true residual reconstruction differs')
                        reference.reveal('m',layer-2,m);reference.reveal('a',layer-1,a)
                        expected=reference.first(layer,z)
                        for field in ('candidate','fallback_reason','ids','raw_candidates','valid_candidates'):
                            if actual[field]!=expected[field]:raise ValueError('CPU reference differs in '+field)
                        if not torch.equal(actual['state'].view(torch.uint16),expected['state'].view(torch.uint16)):
                            raise ValueError('CPU reference BF16 predicted state differs')
                        if actual.get('score') is not None and expected.get('score') is not None:
                            score_error=max(score_error,abs(float(actual['score'])-float(expected['score'])))
                        row={'request_id':record['id'],'decode_step':step,'target_layer':layer,
                            'input_token_id':int(record['input_token_ids'][step]) if 'input_token_ids' in record else None,
                            'absolute_position':int(record['absolute_positions'][step]) if 'absolute_positions' in record else None,
                            'ids':actual['ids'],'truth_ids':record['expert_ids'][step,layer].tolist(),
                            'candidate':actual['candidate'],'fallback_reason':actual['fallback_reason'],
                            'raw_candidates':actual['raw_candidates'],'valid_candidates':actual['valid_candidates'],
                            'state_sha256':tensor_sha(actual['state']),'source_z_sha256':tensor_sha(z),
                            'reference_equal':True,'trace_path':record['trace_path'],'trace_sha256':record['trace_sha256']}
                        rows.append(row)
                        audit=cpu_true_gate_calibration(history.gate,layer,record['router_residual'][step,layer],
                            record['expert_ids'][step,layer],record['router_logits'][step,layer],epsilon)
                        native_audit.append({'request_id':record['id'],'decode_step':step,'target_layer':layer,**audit})
                for branch,layer,value in (('m',38,record['ffn'][step,38]),('a',39,record['a'][step,39])):
                    pred.reveal(branch,layer,value)
                    if reference is not None:reference.reveal(branch,layer,value)
                commit_start=time.perf_counter_ns();pred.commit_token()
                if reference is not None:reference.commit_token()
                end=time.perf_counter_ns()
                if measure:tokens[step]=((end-begin)/1000,(end-commit_start)/1000,len(LAYERS))
        request_storage=pred.storage();peak=request_storage.get('native_workspace_bytes')
        pred.end_request();pred=None
        if reference is not None:reference.end_request();reference=None
        wall=(time.perf_counter_ns()-start)/1e6
        return {'rows':rows,'ids':ids,'events':events,'tokens':tokens,'selected':selected,
            'wall_ms':wall,'workspace_bytes':peak,'request_storage':request_storage,
            'native_audit':native_audit,'reference_score_max_abs_error':score_error,'decode_steps':d}
    finally:
        if pred is not None:_close(pred)
        if reference is not None:_close(reference)


def write_events(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);partial=path.with_suffix(path.suffix+'.partial')
    with gzip.open(partial,'wt') as stream:
        for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    partial.replace(path)


def native_summary(rows):
    valid=[r for r in rows if r.get('valid')]
    return {'events':len(rows),'valid_events':len(valid),'invalid_events':len(rows)-len(valid),
        'set_mismatches':sum(not r['set_equal'] for r in valid),
        'set_mismatch_rate':statistics.mean(not r['set_equal'] for r in valid) if valid else None,
        'recall_at8':statistics.mean(r['recall_at8'] for r in valid) if valid else None,
        'max_abs_logit_delta':max((r['max_abs_logit_delta'] for r in valid),default=None)}


def _epsilon(model_path):
    config=read_json(Path(model_path)/'config.json');config=config.get('text_config',config)
    value=float(config['rms_norm_eps'])
    if not 0<value<1:raise ValueError('Invalid native RMS epsilon')
    return value


def accuracy(root,model_path,trace_manifest,identity,lease=None,budget=None):
    import torch
    root=Path(root);guard=lambda:check_lease(lease);budget=budget or (lambda additional=0:None)
    manifest,items=manifest_items(trace_manifest);guard();start=time.monotonic()
    history,gate,build_ms=build_history(model_path,items,lease);epsilon=_epsilon(model_path)
    receipt_hashes={};request_metrics=[];all_layers=[];calibrations=[];raw_events=0
    for item in items:
        guard();budget(2<<20);rid=str(item['id']);folder=root/'accuracy/requests'/rid.replace(':','_');seal=folder/'complete.json'
        if seal.exists():
            proof=read_json(seal)
            if (not proof.get('passed') or proof.get('identity')!=identity
                    or sha_file(folder/'events.jsonl.gz')!=proof['events_sha256']):raise ValueError('Accuracy receipt changed')
        else:
            record=load_record(item);result=replay(history,record,epsilon=epsilon)
            summary,layers=metrics(result['rows'],rid,item['n_decode'])
            write_events(folder/'events.jsonl.gz',result['rows'])
            atomic_json(folder/'metrics.json',{'results':summary,'layers':layers})
            write_events(folder/'cpu_native_audit.jsonl.gz',result['native_audit'])
            atomic_json(folder/'cpu_native_summary.json',native_summary(result['native_audit']))
            atomic_json(seal,{'passed':True,'identity':identity,'request_id':rid,'n_decode':item['n_decode'],
                'events':item['n_decode']*len(LAYERS),'reference_equal':True,
                'reference_score_max_abs_error':result['reference_score_max_abs_error'],
                'events_sha256':sha_file(folder/'events.jsonl.gz'),'metrics_sha256':sha_file(folder/'metrics.json'),
                'cpu_native_audit_sha256':sha_file(folder/'cpu_native_audit.jsonl.gz'),
                'cpu_native_summary_sha256':sha_file(folder/'cpu_native_summary.json'),
                'workspace_bytes':result['workspace_bytes'],'request_storage':result['request_storage'],'at':now()})
            del result,record
        proof=read_json(seal)
        for name,key in (('metrics.json','metrics_sha256'),('cpu_native_summary.json','cpu_native_summary_sha256'),
                         ('cpu_native_audit.jsonl.gz','cpu_native_audit_sha256')):
            if sha_file(folder/name)!=proof[key]:raise ValueError('Accuracy audit source changed')
        metric=read_json(folder/'metrics.json');cal=read_json(folder/'cpu_native_summary.json')
        receipt_hashes[rid]=sha_file(seal);request_metrics.append({'request_id':rid,**metric['results']})
        all_layers.extend(metric['layers']);calibrations.append({'request_id':rid,**cal});raw_events+=proof['events']
        print(json.dumps({'stage':'accuracy','requests':len(receipt_hashes),'total':len(items),'events':raw_events}),flush=True)
    results={}
    for scope in ('main','cold'):
        valid=[m[scope] for m in request_metrics if m[scope]['events']]
        results[scope]={'valid_requests':len(valid),'missing_requests':len(items)-len(valid),
            'events':sum(m[scope]['events'] for m in request_metrics),
            **{n:statistics.mean(v[n] for v in valid) if valid else None for n in METRICS}}
    csv_rows(root/'accuracy/by_layer_request.csv',all_layers)
    csv_rows(root/'accuracy/cpu_native_by_request.csv',calibrations)
    atomic_json(root/'cpu_gate_calibration.json',{'passed':True,'requests':len(items),'by_request':calibrations,
        'description':'CPU complete RMSNorm with effective Qwen gain and FP32 Gate on real target z, scored against native BF16 GPU router. Includes device, reduction and precision differences; not retrieval error.',
        'epsilon':epsilon,'at':now()})
    if torch.cuda.is_initialized():raise ValueError('CPU evaluation initializedCUDA')
    atomic_json(root/'accuracy/complete.json',{'passed':True,'identity':identity,'requests':len(items),
        'events':raw_events,'target_layers':list(LAYERS),'reference_equal':True,'results':results,
        'request_receipts':receipt_hashes,'storage':history.storage(),'history_build_ms':build_ms,
        'evaluation_wall_ms':(time.monotonic()-start)*1000,'trace_manifest_sha256':manifest_sha(trace_manifest,root),
        'cpu_gate_calibration_sha256':sha_file(root/'cpu_gate_calibration.json'),'cuda_initialized':False,'at':now()})
    return read_json(root/'accuracy/complete.json')


def benchmark(root,model_path,trace_manifest,identity,lease=None,budget=None):
    import numpy as np
    import torch
    from .gamma_async_report import REQUEST_IDS
    from .five_core_live import _rss
    root=Path(root);guard=lambda:check_lease(lease);budget=budget or (lambda additional=0:None)
    _,items=manifest_items(trace_manifest);by_id={str(x['id']):x for x in items}
    if any(rid not in by_id for rid in REQUEST_IDS):raise ValueError('Original fixed five timing IDs are required')
    history,gate,build_ms=build_history(model_path,items,lease);all_receipts={}
    for rnd in range(3):
        base=root/'benchmark'/str(rnd);seal=base/'complete.json'
        if seal.exists():
            proof=read_json(seal)
            if proof.get('identity')!=identity or not proof.get('passed'):raise ValueError('Benchmark identity changed')
            all_receipts[str(rnd)]=sha_file(seal);continue
        guard();budget(4<<20);warm_start=time.monotonic();warm_steps=0
        for rid in REQUEST_IDS:
            if warm_steps>=8:break
            record=load_record(by_id[rid]);count=min(8-warm_steps,record['n_decode'])
            if count:
                warm=replay(history,record,steps=count,measure=True);del warm;warm_steps+=count
            del record
        gc.collect();warmup_ms=(time.monotonic()-warm_start)*1000;receipts={}
        ids=list(REQUEST_IDS);ids=ids[rnd:]+ids[:rnd]
        for rid in ids:
            guard();item=by_id[rid];folder=base/rid.replace(':','_');done=folder/'complete.json'
            if done.exists():
                proof=read_json(done)
                if proof.get('identity')!=identity or not proof.get('passed'):raise ValueError('Timing request changed')
            else:
                record=load_record(item);before=_rss();result=replay(history,record,measure=True);after=_rss()
                with gzip.open(root/'accuracy/requests'/rid.replace(':','_')/'events.jsonl.gz','rt') as stream:
                    expected=[json.loads(x) for x in stream]
                if len(expected)!=item['n_decode']*len(LAYERS):raise ValueError('Accuracy grid missing')
                for i,row in enumerate(expected):
                    if result['ids'][i].tolist()!=row['ids'] or result['selected'][i]!=(row['candidate'],row['fallback_reason']):
                        raise ValueError('Timing path altered forecast')
                folder.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(folder/'timing.npz',events=result['events'],tokens=result['tokens'])
                atomic_json(done,{'passed':True,'identity':identity,'request_id':rid,'round':rnd,
                    'n_decode':item['n_decode'],'events':item['n_decode']*len(LAYERS),
                    'predictor_replay_wall_ms':result['wall_ms'],'workspace_bytes':result['workspace_bytes'],
                    'request_storage':result['request_storage'],'CPU_before':before,'CPU_after':after,
                    'timing_sha256':sha_file(folder/'timing.npz'),'equivalent_to_accuracy':True,
                    'missing_reason':None if item['n_decode'] else 'no_decode_events','at':now()})
                del result,record,expected
            receipts[rid]=sha_file(done)
            print(json.dumps({'stage':'benchmark','round':rnd,'requests':len(receipts),'total':5}),flush=True)
        atomic_json(seal,{'passed':True,'identity':identity,'requests':5,'request_receipts':receipts,
            'history_build_ms':build_ms,'warmup_ms':warmup_ms,'warmup_decode_steps':warm_steps,
            'warmup_insufficient':warm_steps<8,'at':now()});all_receipts[str(rnd)]=sha_file(seal)
    if torch.cuda.is_initialized():raise ValueError('CPU timing initializedCUDA')
    atomic_json(root/'benchmark/complete.json',{'passed':True,'identity':identity,'groups':3,'requests':15,
        'request_ids':list(REQUEST_IDS),'receipts':all_receipts,'storage':history.storage(),
        'history_build_ms':build_ms,'cuda_initialized':False,'at':now()})
    return read_json(root/'benchmark/complete.json')
