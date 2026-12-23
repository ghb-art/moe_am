"""Guard-only CPU real-trace score audit; no live predictor or GPU.

Build temporary projected test keys from 49 frozen GSM8K traces and query
one held-out request. Candidate and NumPy references consume the SAME arrays;
no existing history cache/model file is mutated. A mismatch is retained as a
valid research result and blocks any equivalence claim.
"""
from __future__ import annotations
import importlib.metadata
import json
import math
import os
from pathlib import Path

from .common import atomic_json,now
from .local_single_cpu_blas_search import Search,build,compare_area,numpy_area,sha256

PRIOR=Path('/opt/moe/data/results/deepseek_five_core_comparison_v1')
ROOT=Path('/opt/moe/data/results/local_single_cpu_blas_search_v1')
REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
LAYERS=(2,14,26)
STEPS=(0,1,31,63)


def python_choose(off,on,coordinates,request_id):
    choice=None;best=None
    for area,result in (('offline',off),('online',on)):
        i=result['best_index']
        if i<0:continue
        score=result['best_score'];coord=coordinates[i] if area=='offline' else (request_id,i)
        if best is None or score>best or (score==best and coord<choice[1]):
            choice=(area,coord,i);best=score
    return choice


def prepare_inputs():
    import torch
    from safetensors import safe_open
    from .joint_collector import verify_official_assets
    cfg=json.loads((PRIOR/'run_config.json').read_text())
    manifest_path=PRIOR/'source_manifest.json'
    if sha256(manifest_path)!=cfg['source_manifest_sha256']:raise ValueError('Frozen manifest SHA differs')
    manifest=json.loads(manifest_path.read_text());model_path=Path(manifest['model_path'])
    if (manifest.get('passed') is not True or manifest.get('request_count')!=50
            or manifest.get('model_revision')!=REVISION or cfg.get('model_revision')!=REVISION
            or cfg.get('model_path')!=str(model_path) or sha256(model_path/'config.json')!=cfg['model_config_sha256']):
        raise ValueError('Pinned model/data identity differs')
    proof=verify_official_assets({'model_key':'deepseek','model_path':str(model_path),'revision':REVISION})
    if proof!=manifest['model_proof']:raise ValueError('Checkpoint official receipt/stat proof differs')
    selected=sorted(manifest['traces'],key=lambda x:x['id'])
    if len(selected)!=50 or len({x['id'] for x in selected})!=50 or len({x['document_group'] for x in selected})!=50:
        raise ValueError('Fifty disjoint real request groups are required')
    records=[]
    for item in selected:
        trace=Path(item['trace_path']);metadata=Path(item['metadata_path'])
        if trace.is_symlink() or metadata.is_symlink() or sha256(trace)!=item['trace_sha256'] or sha256(metadata)!=item['metadata_sha256']:
            raise ValueError('Real trace or metadata SHA differs')
        with safe_open(str(trace),framework='pt',device='cpu') as f:
            a=f.get_tensor('a');m=f.get_tensor('ffn')
        if a.dtype!=torch.bfloat16 or m.dtype!=torch.bfloat16 or tuple(a.shape)!=(64,27,2048) or m.shape!=a.shape:
            raise ValueError('Expected 64 decoded tokens and native branch geometry')
        records.append({'id':item['id'],'group':item['document_group'],'a':a,'ffn':m,
                        'trace_sha256':item['trace_sha256']})
    return cfg,manifest,proof,records


def build_keys(records,gate,layer):
    import numpy as np
    import torch
    from .history_evaluation import _normalized_projected
    historical,target=records[:-1],records[-1]
    chunks_a=[r['a'][:,layer-1] for r in records]
    chunks_m=[r['ffn'][:,layer-2] for r in records]
    # Reproduce the original all-record batch geometry before excluding u=0.
    av,avalid,_=_normalized_projected(gate,layer,torch.cat(chunks_a),64)
    mv,mvalid,_=_normalized_projected(gate,layer,torch.cat(chunks_m),64)
    offsets=np.array([i*64+u for i in range(len(historical)) for u in range(1,64)],dtype=np.int64)
    off_a=np.ascontiguousarray(av[offsets]);off_m=np.ascontiguousarray(mv[offsets])
    va=np.ascontiguousarray(avalid[offsets]);vm=np.ascontiguousarray(mvalid[offsets])
    value_a=np.asarray([bool(torch.isfinite(r['a'][u,layer]).all()) for r in historical for u in range(1,64)],dtype=np.bool_)
    value_m=np.asarray([bool(torch.isfinite(r['ffn'][u,layer-1]).all()) for r in historical for u in range(1,64)],dtype=np.bool_)
    coordinates=[(r['id'],u) for r in historical for u in range(1,64)]
    # The existing online slot zero is uninitialized but ineligible. Use an
    # explicit zero fixture here; warning/NaN edge tests are separate.
    on_a=np.zeros((64,64),np.float32);on_m=np.zeros_like(on_a)
    ona=np.zeros(64,np.bool_);onm=np.zeros(64,np.bool_)
    onva=np.zeros(64,np.bool_);onvm=np.zeros(64,np.bool_)
    for u in range(1,64):
        a=target['a'][u,layer-1];m=target['ffn'][u,layer-2];dummy=torch.zeros_like(a)
        projected,valid,_=_normalized_projected(gate,layer,torch.stack([dummy,dummy,a,m,dummy]),64)
        on_a[u]=projected[2];on_m[u]=projected[3];ona[u]=valid[2];onm[u]=valid[3]
        onva[u]=bool(torch.isfinite(target['a'][u,layer]).all())
        onvm[u]=bool(torch.isfinite(target['ffn'][u,layer-1]).all())
    return (off_a,off_m,va,vm,value_a,value_m,coordinates),(on_a,on_m,ona,onm,onva,onvm)


def execute():
    import numpy as np
    import torch
    from .history_evaluation import _normalized_projected
    from .local_single_cpu_core import CpuGateBank
    from .local_single_thread_audit import inspect_threads,inspect_new_thread
    if str(torch.__version__)!='2.11.0+cu130' or importlib.metadata.version('transformers')!='5.14.1':
        raise ValueError('Pinned Torch/Transformers runtime differs')
    cfg,manifest,proof,records=prepare_inputs()
    threads={'main':inspect_threads(4),'new_thread':inspect_new_thread(4)}
    library,build_info=build()
    gate=CpuGateBank.from_checkpoint(manifest['model_path'],layers=LAYERS)
    rows=[];mismatches=0;audited_areas=0;max_scratch_bytes=0;nan_payload_mismatches=0;other_bit_mismatches=0
    with Search(library) as engine:
        blas=engine.description
        for layer in LAYERS:
            off,on=build_keys(records,gate,layer);a,m,va,vm,value_a,value_m,coords=off
            for step in STEPS:
                target=records[-1];qa=target['a'][step,layer-1];qm=target['ffn'][step,layer-2]
                q,valid,zero=_normalized_projected(gate,layer,torch.stack([qa,qm]),64)
                q0=np.ascontiguousarray(q[0]);q1=np.ascontiguousarray(q[1])
                options={'a_valid':bool(valid[0]),'m_valid':bool(valid[1])}
                args=(a,m,q0,q1,va,vm,value_a,value_m)
                online_args=(on[0][:step],on[1][:step],q0,q1,*[x[:step] for x in on[2:]])
                with np.errstate(invalid='ignore'):
                    ref_off=numpy_area(*args,**options);new_off=engine.area(*args,**options)
                    ref_on=numpy_area(*online_args,online=True,**options);new_on=engine.area(*online_args,online=True,**options)
                off_diff=compare_area(ref_off,new_off);on_diff=compare_area(ref_on,new_on)
                max_scratch_bytes=max(max_scratch_bytes,new_off['scratch_bytes']+new_on['scratch_bytes'])
                for old_area,new_area in ((ref_off,new_off),(ref_on,new_on)):
                    for key in ('attention_scores','moe_scores','masked_scores'):
                        x,y=old_area[key],new_area[key]
                        if x is None or y is None:continue
                        unequal=x.view(np.uint32)!=y.view(np.uint32)
                        both_nan=np.isnan(x)&np.isnan(y)
                        nan_payload_mismatches+=int(np.count_nonzero(unequal&both_nan))
                        other_bit_mismatches+=int(np.count_nonzero(unequal&~both_nan))
                old_choice=python_choose(ref_off,ref_on,coords,target['id'])
                new_choice=engine.choose(new_off,new_on,coords,target['id'])
                differences={'offline':off_diff,'online':on_diff,'choice_equal':old_choice==new_choice}
                mismatches+=bool(off_diff or on_diff or old_choice!=new_choice);audited_areas+=2
                rows.append({'layer':layer,'decode_step':step,'offline_rows':len(coords),'online_rows':step,
                    'query_valid':[bool(x) for x in valid],'query_zero':[bool(x) for x in zero],
                    'differences':differences,'reference_choice':old_choice,'candidate_choice':new_choice})
    return {'passed':True,'bitwise_score_and_choice_parity':mismatches==0,'mismatched_events':mismatches,
        'events':len(rows),'audited_areas':audited_areas,'layers':list(LAYERS),'steps':list(STEPS),
        'nan_payload_bit_mismatches':nan_payload_mismatches,'other_fp32_bit_mismatches':other_bit_mismatches,
        'candidate_output_scratch_peak_bytes':max_scratch_bytes,
        'scratch_scope':'per-area output arrays: three FP32 plus one bool, 13 bytes/row; sum of offline/online areas retained in audit; excludes NumPy reference arrays, BLAS workspace, projection fixture and total process peak',
        'historical_requests':[r['id'] for r in records[:-1]],'query_request':records[-1]['id'],
        'trace_sha256':{r['id']:r['trace_sha256'] for r in records},'source_manifest_sha256':cfg['source_manifest_sha256'],
        'model_proof':proof,'threads':threads,'build':build_info,'blas':blas,'rows':rows,
        'cpu_affinity':sorted(os.sched_getaffinity(0)),
        'cgroup_cpu_max':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
        'scope':'CPU projected real trace vectors, 49 held-out historical requests, one query request; online slot zero explicitly set to zero. No actual generation, GPU, accuracy or latency.',
        'warning':'Candidate does not reproduce NumPy warning/np.seterr translation; this is reported separately and prevents blanket behavioral equivalence. NaN payload mismatch counts are distinct. CPU-rebuilt projections are not proven identical to original GPU-built keys. Other BLAS geometries require separate audit.'}


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    result=execute();result['completed_at']=now()
    atomic_json(ROOT/'real_score_audit.json',result)
    print(json.dumps({'events':result['events'],'mismatched_events':result['mismatched_events'],
                      'bitwise_score_and_choice_parity':result['bitwise_score_and_choice_parity']}),flush=True)

if __name__=='__main__':main()
