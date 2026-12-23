"""Per-request causal replay; no timing claims are made by this worker."""
import argparse
import itertools
import json
import os
from pathlib import Path
import unittest

import torch
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import load_file

from .common import atomic_json,check_lease,digest,now,read_json,sha_file
from .five_core_evaluation import _tensor_sha,load_request_record
from .gamma_fullgpu_tail_v1 import _build
from .mechanism_feature_bank import FeatureBank
from .mechanism_signed_metrics import contributions
from .mechanism_m1_worker import old_events
from .mechanism_session import Session
from .mechanism_event_store import encode,schema

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_mechanism_comparison_v1')
BASE=('B0','B1','M1','M2H2','M2H4','M3','M4')
PERMS=tuple(p for p in itertools.permutations((1,2,3)) if p!=(1,2,3))


def candidates(meta,index,rid):
    result=dict(meta)
    def convert(coord):
        if coord is None:return None
        area,i=coord
        r,u=index.coordinates[i] if area=='offline' else (rid,i)
        return {'request_id':r,'decode_step':u}
    if isinstance(result.get('candidate'),(tuple,list)):result['candidate']=convert(result['candidate'])
    if isinstance(result.get('m1'),dict):
        result['m1']=dict(result['m1'])
        if isinstance(result['m1'].get('candidate'),(tuple,list)):
            result['m1']['candidate']=convert(result['m1']['candidate'])
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);args=p.parse_args()
    job=read_json(args.job);config=read_json(ROOT/'accuracy/config.json')
    if config['identity']!=job['identity']:raise ValueError('Accuracy job identity changed')
    for path,wanted in config['source_sha256'].items():
        if sha_file(path)!=wanted:raise ValueError('Accuracy source changed: '+path)
    suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_mechanism_signed_metrics')
    tested=unittest.TextTestRunner(verbosity=2).run(suite)
    if not tested.wasSuccessful() or tested.skipped:raise ValueError('Signed metric tests failed')
    from . import gamma_async_guard as budget
    from .gamma_gc_budget_guard_v1 import tree_bytes
    budget.OUTPUT,budget.EXECUTION,budget.RUN_LIMIT,budget._tree_bytes=ROOT,EXECUTION,512<<20,tree_bytes
    records,_,ctx,setup=_build(job);atomic_json(ROOT/'accuracy/setup.json',setup)
    anchors=load_file(str(ROOT/'anchors/reference.safetensors'),device='cuda:0')['keys']
    metadata=read_json(ROOT/'anchors/complete.json');coordinates={k:v['coordinates'] for k,v in metadata['layers'].items()}
    gate=ctx.graphs_b[2].gate;index=ctx.gpu_history.index
    features=FeatureBank(records,index,gate,anchors,need_first=True,need_states=True,lease=job['lease_path'])
    eps=float(read_json(Path(job['model_path'])/'config.json')['rms_norm_eps'])
    permutations=[None]+list(PERMS)
    for ri,record in enumerate(records):
        check_lease(job['lease_path']);rid=record['id'];dest=ROOT/'accuracy/requests'/digest(rid)[:24]
        complete=dest/'complete.json'
        if complete.exists():
            receipt=read_json(complete)
            if (not receipt.get('passed') or receipt.get('identity')!=config['identity'] or receipt.get('request_id')!=rid
                    or sha_file(dest/'events.parquet')!=receipt['events_sha256']
                    or sha_file(record['trace_file'])!=receipt['trace_sha256']):raise ValueError('Prior accuracy request changed')
            continue
        budget.run_budget(output=ROOT,execution=EXECUTION,additional=32<<20)
        trace=load_request_record(record);_,old=old_events(rid);dest.mkdir(parents=True,exist_ok=True)
        tmp=dest/'.events.parquet.partial';counts={}
        with pq.ParquetWriter(tmp,schema(),compression='zstd',compression_level=5,
                              use_dictionary=['request_id','method','scope'],write_statistics=False) as writer:
                for method in BASE:
                    for perm in (permutations if method=='M2H4' else [None]):
                        label=method if perm is None else 'M2H4_shuffle_'+''.join(map(str,perm))
                        session=Session(method,record,index,gate,features,anchors,coordinates,records);count=0;rows=[]
                        with torch.inference_mode():
                            for step in range(len(trace['a'])):
                                check_lease(job['lease_path']);session.begin(step);sealed=[]
                                for layer in range(2,27):
                                    value=session.first(layer,trace['router_residual'][step,layer-2].to(index.device),
                                        trace['a'][step,layer-1].to(index.device),trace['ffn'][step,layer-2].to(index.device),
                                        diagnostic_permutation=perm)
                                    meta=candidates(value['metadata'],index,rid)
                                    if method in ('M3','M4'):
                                        history=session.state_history[layer]+[session.states.get(layer)]
                                        meta['query_state_suffix']=history[-4:]
                                        length=1 if method=='M3' else meta.get('suffix_length',0)
                                        meta['selected_table_key']=history[-length:] if meta.get('fallback') is None and length else None
                                    state_sha=_tensor_sha(value['state'])
                                    if method=='M1':
                                        ref=old[step,layer]
                                        if (meta.get('candidate')!=ref['attention']['candidate'] or
                                            state_sha!=ref['predicted_state_sha256'] or set(value['ids'])!=set(ref['predicted_ids'])):
                                            raise ValueError('Standalone M1 differs at '+str((rid,step,layer)))
                                    sealed.append((layer,value,meta,state_sha))
                                # The evaluator alone holds target truth until all predictions are sealed.
                                for layer,value,meta,state_sha in sealed:
                                    truth=trace['expert_ids'][step,layer-1].tolist();hits=len(set(truth)&set(value['ids']))
                                    norm,native_gate=gate.layers[layer]
                                    err=contributions(native_gate.weight,norm.weight,
                                        trace['router_residual'][step,layer-1].to(index.device),value['m'],value['a'],
                                        trace['ffn'][step,layer-1].to(index.device),trace['a'][step,layer].to(index.device),rms_epsilon=eps)
                                    row={'request_id':rid,'decode_step':step,'target_layer':layer,'method':label,
                                        'scope':'cold_start' if step==0 else 'main','history_version':step,
                                        'predicted_ids':value['ids'],'truth_ids':truth,'recall_at_6':hits/6,'exact_set':hits==6,
                                        'predicted_state_sha256':state_sha,'predicted_m_sha256':_tensor_sha(value['m']),
                                        'predicted_a_sha256':_tensor_sha(value['a']),'metadata':meta,'contribution_error':err}
                                    rows.append(encode(row));count+=1
                                pairs={}
                                for layer in range(2,27):
                                    mc=trace['ffn'][step,layer-1];ac=trace['a'][step,layer]
                                    pairs[layer]=(mc.to(index.device),ac.to(index.device),mc,ac)
                                session.commit(pairs)
                        counts[label]=count
                        if count!=1600:raise ValueError('Unexpected request event count')
                        writer.write_table(pa.Table.from_pylist(rows,schema=schema()))
                        del rows
                        if tmp.stat().st_size>32<<20:raise RuntimeError('Single request output exceeded reserved space')
                        budget.run_budget(output=ROOT,execution=EXECUTION,additional=1<<20)
                        del session
                        print(json.dumps({'request':rid,'method':label,'events':count}),flush=True)
        os.replace(tmp,dest/'events.parquet')
        receipt={'passed':True,'identity':config['identity'],'request_id':rid,'counts':counts,
                 'trace_sha256':sha_file(record['trace_file']),'events_sha256':sha_file(dest/'events.parquet'),'completed_at':now()}
        atomic_json(complete,receipt)
        print(json.dumps({'completed_requests':ri+1,'total':50,'id':rid}),flush=True)
    receipts=[read_json(ROOT/'accuracy/requests'/digest(r['id'])[:24]/'complete.json') for r in records]
    if len(receipts)!=50:raise ValueError('Accuracy requests incomplete')
    atomic_json(ROOT/'accuracy/complete.json',{'passed':True,'identity':config['identity'],'requests':50,
        'main_events_per_method':78750,'cold_events_per_method':1250,
        'methods':list(BASE),'diagnostic_permutations':[list(x) for x in PERMS],
        'receipts_sha256':{r['request_id']:sha_file(ROOT/'accuracy/requests'/digest(r['request_id'])[:24]/'complete.json') for r in receipts},
        'completed_at':now()})


if __name__=='__main__':main()
