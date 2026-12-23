"""Accuracy and CPU replay only; never calls model.generate or CUDA."""
import gc
import gzip
import json
from pathlib import Path
import statistics
import time

from .common import atomic_json,check_lease,now,read_json,sha_file


def load_record(item,groups):
    from safetensors import safe_open
    record={'id':str(item['id']),'dataset':'gsm8k','document_group':groups[str(item['id'])]}
    with safe_open(item['trace_path'],framework='pt',device='cpu') as f:
        for name in ('a','ffn','router_residual','expert_ids'):record[name]=f.get_tensor(name)
    if tuple(record['a'].shape)!=(64,27,2048):raise ValueError('Expected64 true decode states')
    return record


def metrics(rows,rid):
    result={};layers=[]
    names=('recall_at6','exact_set_rate','candidate_change_rate','set_change_rate','state_change_rate',
           'recall_improved_rate','recall_unchanged_rate','recall_decreased_rate',
           'different_set_same_recall_rate','fallback_rate')
    for cold in (False,True):
        per=[]
        for layer in range(2,27):
            part=[r for r in rows if r['target_layer']==layer and (r['decode_step']==0)==cold]
            if len(part)!=(1 if cold else 63):raise ValueError('Incomplete accuracy event grid')
            samples=[]
            for r in part:
                hit=len(set(r['ids'])&set(r['truth_ids']));old=r['reference_hits']
                samples.append((hit/6,float(set(r['ids'])==set(r['truth_ids'])),
                    float(not r['candidate_equal']),float(not r['ids_equal']),float(not r['state_equal']),
                    float(hit>old),float(hit==old),float(hit<old),float(not r['ids_equal'] and hit==old),
                    float(r['fallback_reason'] is not None)))
            avg={name:statistics.mean(s[i] for s in samples) for i,name in enumerate(names)}
            per.append(avg);layers.append({'request_id':rid,'scope':'cold' if cold else 'main',
                                        'target_layer':layer,'events':len(part),**avg})
        result['cold' if cold else 'main']={n:statistics.mean(v[n] for v in per) for n in names}
    return result,layers


def write_events(folder,rows):
    folder.mkdir(parents=True,exist_ok=True);p=folder/'events.jsonl.gz';tmp=folder/'events.jsonl.gz.partial'
    with gzip.open(tmp,'wt') as f:
        for row in rows:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(p);return p


def replay(history,record,*,steps=64,measure=False,baseline=None):
    import numpy as np
    import torch
    from .cpu_incremental_actor import RealResidual
    from .five_core_evaluation import _tensor_sha
    pred=history.for_request(record);residual=RealResidual();rows=[]
    ids=np.empty((steps*25,6),np.int64);timing=np.empty((steps*25,3),np.float64)
    tokens=np.empty((steps,3),np.float64);selected=[];workspace=0
    start=time.perf_counter_ns()
    try:
        with torch.inference_mode():
            for step in range(steps):
                token_start=time.perf_counter_ns();pred.begin_token(step);residual.begin_token(step)
                for layer in range(2,27):
                    event_start=time.perf_counter_ns()
                    m,a=record['ffn'][step,layer-2],record['a'][step,layer-1]
                    z=residual.accept(layer,m,a,record['router_residual'][step,0] if layer==2 else None)
                    pred.reveal('m',layer-2,m);pred.reveal('a',layer-1,a)
                    value=pred.first(layer,z)
                    event_end=time.perf_counter_ns();i=step*25+layer-2
                    if measure:
                        ids[i]=value['ids'];timing[i]=(event_end-event_start)/1e3,value['raw_candidates'],value['valid_candidates']
                        selected.append((value['candidate'],value['fallback_reason']))
                    else:
                        if not torch.equal(z.view(torch.int16),record['router_residual'][step,layer-2].reshape(-1).view(torch.int16)):
                            raise ValueError('BF16 true residual reconstruction changed')
                        ref=baseline[step,layer];state=_tensor_sha(value['state'])
                        candidate_equal=value['candidate']==ref['candidate']
                        ids_equal=set(value['ids'])==set(ref['predicted_experts'])
                        state_equal=state==ref['predicted_state_sha256']
                        if history.values.bits==16 and history.keys.bits==32 and (
                                not candidate_equal or not ids_equal or not state_equal
                                or value['fallback_reason']!=ref['fallback_reason']):
                            raise ValueError('Lossless packed-flag baseline differs from sealed80k reference')
                        rows.append({'request_id':record['id'],'decode_step':step,'target_layer':layer,
                            'ids':value['ids'],'truth_ids':record['expert_ids'][step,layer-1].tolist(),
                            'candidate':value['candidate'],'fallback_reason':value['fallback_reason'],
                            'state_sha256':state,'candidate_equal':candidate_equal,'ids_equal':ids_equal,'state_equal':state_equal,
                            'reference_hits':len(set(ref['predicted_experts'])&set(record['expert_ids'][step,layer-1].tolist()))})
                pred.reveal('m',25,record['ffn'][step,25]);pred.reveal('a',26,record['a'][step,26])
                commit_start=time.perf_counter_ns();pred.commit_token();residual.finish_token();end=time.perf_counter_ns()
                if measure:tokens[step]=((end-token_start)/1e3,(end-commit_start)/1e3,25)
        workspace=pred.matcher.workspace_bytes();storage=pred.storage()
        pred.end_request();wall=(time.perf_counter_ns()-start)/1e6
        return {'rows':rows,'ids':ids,'timing':timing,'tokens':tokens,'selected':selected,
                'wall_ms':wall,'workspace_bytes':workspace,'request_storage':storage}
    finally:
        if pred.step is None and not pred.closed:pred.end_request()


def source_context():
    from .gamma_async_accuracy import _prior
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_single_cpu_core import CpuGateBank
    from .cpu_native_core import numpy_blas_provider
    from .history_bitwidth_native import load
    from . import history_bitwidth as main
    manifest,_,_,binding=_prior()
    metadata=read_json(main.BASE/'metadata.json')
    return manifest,metadata,CpuGammaGate(CpuGateBank.from_checkpoint(manifest['model_path'])),load(),numpy_blas_provider(),binding


def accuracy(lease):
    import torch
    from . import history_bitwidth as main
    from .history_bitwidth_codec import ValueBank,KeyBank
    from .history_bitwidth_core import History
    from .cpu_klook_accuracy import reference
    manifest,meta,gate,module,provider,binding=source_context();identity=main.freeze()
    guard=lambda:check_lease(lease)
    all_results={}
    for vb in main.VALUE_BITS:
        guard();values=ValueBank(manifest,vb,guard)
        for kb in main.KEY_BITS:
            combo=main.combo_name(vb,kb);out=main.ROOT/'accuracy'/combo
            if (out/'complete.json').exists():
                result=read_json(out/'complete.json')
                if result.get('identity')!=identity:raise ValueError('Accuracy identity differs')
                all_results[combo]=result;continue
            guard();main.space(4<<20);build_start=time.monotonic();keys=KeyBank(main.BASE,kb)
            history=History(values,keys,gate,module,meta,provider);build_ms=(time.monotonic()-build_start)*1000
            receipts={};request_metrics=[];layer_rows=[]
            for item in sorted(manifest['traces'],key=lambda x:str(x['id'])):
                guard();main.space(2<<20);rid=str(item['id']);folder=out/rid.replace(':','_');seal=folder/'complete.json'
                if seal.exists():
                    proof=read_json(seal)
                    if proof.get('identity')!=identity or sha_file(folder/'events.jsonl.gz')!=proof.get('events_sha256'):
                        raise ValueError('Existing packed history receipt changed')
                    metric=read_json(folder/'metrics.json')
                else:
                    record=load_record(item,meta['record_groups']);baseline=reference('l1k6',rid)
                    result=replay(history,record,baseline=baseline)
                    metric,by_layer=metrics(result['rows'],rid)
                    path=write_events(folder,result['rows']);atomic_json(folder/'metrics.json',{'results':metric,'layers':by_layer})
                    atomic_json(seal,{'passed':True,'identity':identity,'events':1600,'request_id':rid,
                        'events_sha256':sha_file(path),'metrics_sha256':sha_file(folder/'metrics.json'),
                        'workspace_bytes':result['workspace_bytes'],'request_storage':result['request_storage'],'at':now()})
                    metric=read_json(folder/'metrics.json');del result,record,baseline
                proof=read_json(seal)
                if sha_file(folder/'metrics.json')!=proof['metrics_sha256']:raise ValueError('Metrics changed')
                receipts[rid]=sha_file(seal);request_metrics.append(metric['results']);layer_rows.extend(metric['layers'])
                print(json.dumps({'stage':'accuracy','combo':combo,'requests':len(receipts),'total':50,'id':rid}),flush=True)
            if len(receipts)!=50:raise ValueError('All50 requests required')
            result={'passed':True,'identity':identity,'value_bits':vb,'key_bits':kb,'requests':50,'events':80000,
                'main_events':78750,'cold_events':1250,'storage':history.storage(),'key_build_ms':build_ms,
                'results':{scope:{name:statistics.mean(v[scope][name] for v in request_metrics)
                    for name in request_metrics[0][scope]} for scope in ('main','cold')},
                'request_receipts':receipts,'at':now()}
            from .cpu_overlap_report import _csv
            _csv(out/'by_layer_request.csv',layer_rows);atomic_json(out/'complete.json',result);all_results[combo]=result
            del history,keys;gc.collect()
        del values;gc.collect()
    if torch.cuda.is_initialized():raise ValueError('CPU history evaluation initializedCUDA')
    atomic_json(main.ROOT/'accuracy/complete.json',{'passed':True,'identity':identity,'combinations':all_results,
        'source_binding':binding,'cuda_initialized':False,'at':now()})


def benchmark(lease):
    import random
    import numpy as np
    import torch
    from . import history_bitwidth as main
    from .history_bitwidth_codec import ValueBank,KeyBank
    from .history_bitwidth_core import History
    from .gamma_async_report import REQUEST_IDS
    from .five_core_live import _rss
    manifest,meta,gate,module,provider,_=source_context();identity=main.freeze();guard=lambda:check_lease(lease)
    items={str(x['id']):x for x in manifest['traces']}
    order=list(main.COMBINATIONS);random.Random(17).shuffle(order)
    receipts={}
    for rnd in range(3):
        for vb,kb in order[rnd:]+order[:rnd]:
            combo=main.combo_name(vb,kb);base=main.ROOT/'benchmark'/combo/str(rnd)
            if (base/'complete.json').exists():
                done=read_json(base/'complete.json')
                if done.get('identity')!=identity:raise ValueError('Timing identity changed')
                receipts[f'{combo}/{rnd}']=sha_file(base/'complete.json');continue
            guard();main.space(4<<20);start=time.monotonic();values=ValueBank(manifest,vb,guard);keys=KeyBank(main.BASE,kb)
            history=History(values,keys,gate,module,meta,provider);build_ms=(time.monotonic()-start)*1000
            warm_record=load_record(items[REQUEST_IDS[0]],meta['record_groups']);start=time.monotonic()
            warm=replay(history,warm_record,steps=8,measure=True);warmup_ms=(time.monotonic()-start)*1000
            del warm,warm_record;gc.collect();rss_before=_rss();request_receipts={}
            for rid in REQUEST_IDS[rnd:]+REQUEST_IDS[:rnd]:
                guard();record=load_record(items[rid],meta['record_groups']);out=base/rid.replace(':','_');seal=out/'complete.json'
                if seal.exists():
                    proof=read_json(seal)
                    if proof.get('identity')!=identity:raise ValueError('Timing request identity changed')
                else:
                    result=replay(history,record,measure=True)
                    # Same prediction as the accuracy pass, checked after timing.
                    src=main.ROOT/'accuracy'/combo/rid.replace(':','_')/'events.jsonl.gz'
                    with gzip.open(src,'rt') as f:expected=[json.loads(x) for x in f]
                    for i,row in enumerate(expected):
                        if (result['ids'][i].tolist()!=row['ids'] or result['selected'][i]!=(row['candidate'],row['fallback_reason'])):
                            raise ValueError('Timing path changed predictions')
                    out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'timing.npz',events=result['timing'],tokens=result['tokens'])
                    summary={'passed':True,'identity':identity,'request_id':rid,'combo':combo,'round':rnd,
                        'predictor_replay_wall_ms':result['wall_ms'],'workspace_bytes':result['workspace_bytes'],
                        'storage':history.storage(),'request_storage':result['request_storage'],
                        'CPU_before':rss_before,'CPU_after':_rss(),'timing_sha256':sha_file(out/'timing.npz'),'at':now()}
                    atomic_json(seal,summary);del result,expected
                request_receipts[rid]=sha_file(seal);del record
                print(json.dumps({'stage':'benchmark','combo':combo,'round':rnd,'requests':len(request_receipts),'id':rid}),flush=True)
            atomic_json(base/'complete.json',{'passed':True,'identity':identity,'requests':5,'request_receipts':request_receipts,
                'build_ms':build_ms,'warmup_ms':warmup_ms,'at':now()});receipts[f'{combo}/{rnd}']=sha_file(base/'complete.json')
            del history,keys,values;gc.collect()
    if torch.cuda.is_initialized():raise ValueError('Replay initializedCUDA')
    atomic_json(main.ROOT/'benchmark/complete.json',{'passed':True,'identity':identity,'groups':36,
        'requests':180,'receipts':receipts,'cuda_initialized':False,'at':now()})
