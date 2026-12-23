"""Guarded CPU-only local-router operation microbenchmark, not request timing.

Offline keys are reconstructed on CPU from SHA-bound real histories.  This is
not bitwise identity evidence for the original GPU-built historical keys.
"""
from __future__ import annotations
import hashlib
import os
import random
import statistics
import time
from pathlib import Path
from .common import atomic_json, check_lease, read_json, sha_file
from .five_core_prepare import REVISION
from .history_evaluation import _normalized_projected
from .local_single_benchmark import _stage_receipt
from .local_single_cpu_core import CpuGateBank
from .local_single_pipeline import budget, validate_config, verify
from .local_single_projection_reference4 import PRIOR, IDS, checked_model, project_reference
from .local_single_thread_audit import inspect_threads, inspect_new_thread

LAYERS=(2,14,26)
REFERENCE=Path('/opt/moe/data/results/local_single_projection_reference4_v1/projection_reference4/manifest.json')


def choose(scores_a,scores_m,valid,coordinates):
    """Preserve original float32 arithmetic and sorted-coordinate tie rule."""
    import numpy as np
    if len(scores_a)!=len(scores_m) or len(valid)!=len(scores_a) or len(coordinates)!=len(valid):
        raise ValueError('Candidate arrays differ')
    scores=np.float32(.5)*(scores_a+scores_m)
    scores[~valid]=-np.inf
    if not len(scores) or not np.isfinite(scores).any(): return None
    # Caller supplies ascending coordinates, matching the original offline
    # contiguous region where NumPy argmax resolves exact ties by first row.
    return coordinates[int(np.argmax(scores))]


def measure(fn, *, warmups=5, repeats=20):
    if warmups<1 or repeats<2: raise ValueError('Insufficient warmup/repeats')
    for _ in range(warmups): fn()
    times=[]
    for _ in range(repeats):
        start=time.perf_counter_ns(); fn(); times.append((time.perf_counter_ns()-start)/1000)
    ordered=sorted(times)
    return {'count':len(times),'mean_us':statistics.mean(times),'p50_us':statistics.median(times),
            'p95_us':ordered[min(len(ordered)-1, int(.95*(len(ordered)-1)))],
            'raw_us':times}


def _rss():
    out={}
    for name in ('status','smaps_rollup'):
        for line in Path('/proc/self',name).read_text().splitlines():
            key,_,rest=line.partition(':')
            if key in ('VmRSS','VmHWM','Pss','Rss'):
                words=rest.split()
                if words and words[0].isdigit():out[name+'_'+key+'_bytes']=int(words[0])*1024
    return out


def _sample_history(records, layer, excluded_group, gate):
    import numpy as np
    import torch
    from safetensors import safe_open
    aa=[];mm=[];va=[];vm=[];coordinates=[]
    for r in records:
        if r['document_group']==excluded_group: continue
        with safe_open(r['trace_path'],framework='pt',device='cpu') as f:
            a=f.get_slice('a');m=f.get_slice('ffn')
            aa.append(a[1:,layer-1,:]);mm.append(m[1:,layer-2,:])
            va.append(torch.isfinite(a[1:,layer,:]).all(-1));vm.append(torch.isfinite(m[1:,layer-1,:]).all(-1))
            coordinates.extend((str(r['id']),u) for u in range(1,r['n_decode']))
    av,avalid,_=_normalized_projected(gate,layer,torch.cat(aa),64)
    mv,mvalid,_=_normalized_projected(gate,layer,torch.cat(mm),64)
    mask=avalid & mvalid & torch.cat(va).numpy() & torch.cat(vm).numpy()
    if len(coordinates)!=len(mask):raise ValueError('History row alignment differs')
    if coordinates!=sorted(coordinates):raise ValueError('History tie ordering differs')
    return av,mv,mask,coordinates


def _bits_diff(a,b):
    import torch
    return int(torch.count_nonzero(a.contiguous().view(torch.int32)!=b.contiguous().view(torch.int32)))


def run(job):
    count=job.get('threads')
    if count not in (1,2,4) or job.get('gpu') is not False or job.get('stage') != f'cpu_microbench_{count}':
        raise ValueError('Expected CPU-only isolated thread stage')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]=str(count)
    import numpy as np
    import torch
    from safetensors import safe_open
    torch.set_num_threads(count)
    root=Path(job['output_dir']);cfg=read_json(job['run_config_path'])
    if cfg.get('identity')!=job.get('identity') or job.get('model_revision')!=REVISION or torch.__version__!='2.11.0+cu130':
        raise ValueError('Frozen config/runtime differs')
    verify(cfg,root);_,execution,_,_=validate_config(cfg['config']); check_lease(job['lease_path'])
    budget(16<<20,execution=execution);before=inspect_threads(count);fresh=inspect_new_thread(count)
    ref=read_json(REFERENCE); manifest=read_json(PRIOR)
    if (sha_file(REFERENCE)!=cfg['inputs'].get(str(REFERENCE)) or not ref.get('passed') or
        ref.get('source_manifest_sha256')!=sha_file(PRIOR)):raise ValueError('Reference identity differs')
    model=checked_model(job['model_path'],manifest);gate=CpuGateBank.from_checkpoint(job['model_path'],layers=LAYERS)
    records=sorted(manifest['traces'],key=lambda x:str(x['id']))
    if len(records)!=50:raise ValueError('Need 50 frozen history requests')
    for r in records:
        check_lease(job['lease_path'])
        if sha_file(Path(r['trace_path']))!=r['trace_sha256']:raise ValueError('Trace SHA differs')
    by_id={r['id']:r for r in records};samples=[];geometry_differences={'raw_bits':0,'normalized_bits':0,'valid':0,'zero':0}
    history_bytes={};generator=random.Random(17)
    for rid in IDS:
        item=by_id[rid]; ref_item=ref['requests'][rid];path=Path(ref_item['artifact'])
        if sha_file(path)!=ref_item['artifact_sha256']:raise ValueError('Reference artifact SHA differs')
        with safe_open(str(path),framework='pt',device='cpu') as f: reference={k:f.get_tensor(k) for k in f.keys()}
        with safe_open(item['trace_path'],framework='pt',device='cpu') as f:
            a=f.get_tensor('a');m=f.get_tensor('ffn');z=f.get_tensor('router_residual')
        for layer in LAYERS:
            check_lease(job['lease_path'])
            ak,mk,mask,coords=_sample_history(records,layer,item['document_group'],gate)
            history_bytes[f'{rid}/{layer}']={'candidate_count':len(coords),'keys_and_mask_bytes':ak.nbytes+mk.nbytes+mask.nbytes}
            steps=list(range(1,8));generator.shuffle(steps)
            for step in steps:
                attention,old_m=a[step,layer-1],m[step,layer-2]
                two=[attention,old_m];dummy=torch.zeros_like(attention);five=[dummy,dummy,attention,old_m,dummy]
                q, qn, qv, qz=project_reference(gate,layer,two,64)
                fraw, fn, fv, fz=project_reference(gate,layer,five,64)
                for prefix, values, i in (('two',(q,qn,qv,qz),step),('five',(fraw,fn,fv,fz),step-1)):
                    prior=[reference[prefix+'_'+suffix][i,layer-2] for suffix in ('raw','normalized','valid','zero')]
                    geometry_differences['raw_bits']+=_bits_diff(values[0],prior[0])
                    geometry_differences['normalized_bits']+=_bits_diff(values[1],prior[1])
                    geometry_differences['valid']+=int(torch.count_nonzero(values[2]!=prior[2]))
                    geometry_differences['zero']+=int(torch.count_nonzero(values[3]!=prior[3]))
                if not bool(qv.all()):continue
                qa,qm=qn[0].numpy(),qn[1].numpy(); sa=ak@qa;sm=mk@qm
                common={'request_id':rid,'decode_step':step,'target_layer':layer,'candidate_count':len(coords)}
                ops={'project_two':lambda:gate.project(layer,torch.stack(two)),
                     'project_five':lambda:gate.project(layer,torch.stack(five)),
                     'project_normalize_two':lambda:_normalized_projected(gate,layer,torch.stack(two),64),
                     'two_gemv':lambda:(ak@qa,mk@qm),
                     'mask_argmax':lambda:choose(sa,sm,mask,coords),
                     'native_norm_gate_top6_cpu':lambda:gate.native_details(layer,z[step,layer-2])}
                for name in generator.sample(list(ops),len(ops)):
                    check_lease(job['lease_path']);samples.append(dict(common,operation=name,**measure(ops[name])))
    out=root/job['stage'];out.mkdir(parents=True,exist_ok=True)
    report={'passed':True,'threads':count,'layers':list(LAYERS),'request_ids':list(IDS),
        'source_manifest_sha256':sha_file(PRIOR),'reference_sha256':sha_file(REFERENCE),'model':model,
        'history_bytes':history_bytes,'reference_differences':geometry_differences,
        'thread_before':before,'fresh_thread_before':fresh,'thread_after':inspect_threads(count),
        'fresh_thread_after':inspect_new_thread(count),'rss_end':_rss(),'timing':samples,
        'note':'Hot CPU operations; offline keys rebuilt on CPU from real trace, online region excluded; no D2H, GPU contention or full request timing. Cold cache not measured.'}
    atomic_json(out/'summary.json',report)
    return _stage_receipt(job,[out/'summary.json'],samples=len(samples),threads=count)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);args=p.parse_args();run(read_json(args.job))
