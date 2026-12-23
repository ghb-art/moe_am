"""Bind and compare original four-thread trace-replayed projection bits."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .common import atomic_json,read_json,sha_file
from .five_core_prepare import TIMING_IDS
from .history_evaluation import _normalized_projected
from .local_single_cpp_projection import normalize_projected
from .local_single_pipeline import check_worker_receipt,verify

LAYERS=tuple(range(2,27))


def validate_reference(config,root):
    root=Path(root);prior=read_json(root/'run_config.json');verify(prior,root)
    receipt=check_worker_receipt(root,'projection_reference4',prior['identity'])
    path=root/'projection_reference4/manifest.json';manifest=read_json(path)
    if (manifest.get('passed') is not True or manifest.get('events')!=400 or
            manifest.get('two_row_events')!=400 or manifest.get('five_row_events')!=350 or
            set(manifest.get('requests',{}))!=set(TIMING_IDS[:2])):
        raise ValueError('Four-thread projection reference incomplete')
    for p in (receipt,root/'run_config.json',path):
        if config.get('inputs',{}).get(str(p))!=sha_file(p):raise ValueError('Four-thread evidence not pinned')
    for name,digest in prior['sources'].items():
        if config.get('sources',{}).get(name)!=digest:raise ValueError('Four-thread source differs: '+name)
    for rid,item in manifest['requests'].items():
        for name,sha_name in (('artifact','artifact_sha256'),('metadata','metadata_sha256'),('trace_path','trace_sha256')):
            p=Path(item[name])
            if p.is_symlink() or not p.is_file() or sha_file(p)!=item[sha_name]:
                raise ValueError('Four-thread reference input SHA differs: '+rid)
    return {'identity':prior['identity'],'manifest':str(path),'manifest_sha256':sha_file(path),
            'receipt_sha256':sha_file(receipt),'requests':manifest['requests'],
            'model_proof':manifest['model_proof'],
            'note':'Original four-thread raw/key reference was replayed from frozen traces, not captured in prior live smoke.'}


def validate_gate(gate,reference):
    import torch
    rows=reference['model_proof']['loaded_gate_tensors']
    for layer in LAYERS:
        gamma,weight=gate.layers[layer]
        a=hashlib.sha256(gamma.view(torch.int16).numpy().tobytes()).hexdigest()
        b=hashlib.sha256(weight.numpy().tobytes()).hexdigest()
        if (rows[str(layer)]['gamma_bf16_sha256']!=a or rows[str(layer)]['weight_fp32_sha256']!=b):
            raise ValueError('Four-thread gate parameters differ at layer '+str(layer))


def compare_two_thread_geometry(rid,record,gate,projection,reference,base,*,trace_sha):
    import numpy as np
    import torch
    from safetensors import safe_open
    item=reference['requests'][rid]
    if item['trace_sha256']!=trace_sha:raise ValueError('Four-thread reference uses a different trace')
    with safe_open(item['artifact'],framework='pt',device='cpu') as f:
        tensors={name:f.get_tensor(name) for name in
                 ('two_raw','two_normalized','two_valid','two_zero','five_raw','five_normalized','five_valid','five_zero')}
    for name,steps,rows in (('two',8,2),('five',7,5)):
        if (tuple(tensors[name+'_raw'].shape)!=(steps,25,rows,64)
                or tuple(tensors[name+'_normalized'].shape)!=(steps,25,rows,64)
                or tuple(tensors[name+'_valid'].shape)!=(steps,25,rows)
                or tuple(tensors[name+'_zero'].shape)!=(steps,25,rows)):
            raise ValueError('Four-thread reference tensor shape differs')
    two=five=0
    for step in range(8):
        for pos,layer in enumerate(LAYERS):
            a,m=record['a'][step,layer-1],record['ffn'][step,layer-2]
            groups=[('two',step,[a,m])]
            if step:
                dummy=torch.zeros_like(a);groups.append(('five',step-1,[dummy,dummy,a,m,dummy]))
            for name,index,values in groups:
                stacked=torch.stack([v.reshape(-1) for v in values]);gamma,weight=gate.layers[layer]
                with torch.inference_mode():
                    pyraw=gate.project(layer,stacked);cppraw=projection.project_rows(values,gamma,weight)
                with np.errstate(all='ignore'):
                    pynorm=_normalized_projected(gate,layer,stacked,64)
                    cppnorm=normalize_projected(cppraw,len(values),64)
                refraw=tensors[name+'_raw'][index,pos]
                refnorm=tensors[name+'_normalized'][index,pos]
                expected=(refnorm.numpy(),tensors[name+'_valid'][index,pos].numpy(),tensors[name+'_zero'][index,pos].numpy())
                for mode,raw,normal in (('original',pyraw,pynorm),('cpp',cppraw,cppnorm)):
                    bad=[]
                    if not torch.equal(raw.contiguous().view(torch.int32),refraw.contiguous().view(torch.int32)):
                        bad.append('raw_fp32_bits')
                    for label,left,right in zip(('normalized_fp32_bits','valid','zero'),normal,expected):
                        if label=='normalized_fp32_bits':
                            left=np.asarray(left,dtype=np.float32).view(np.uint32)
                            right=np.asarray(right,dtype=np.float32).view(np.uint32)
                        if not np.array_equal(left,right):bad.append(label)
                    if bad:
                        atomic_json(Path(base)/'mismatch.json',{'scope':'four_thread_replayed_projection',
                            'request_id':rid,'step':step,'layer':layer,'geometry':name,'method':mode,'differences':bad})
                        raise ValueError('Two-thread raw/key differs from four-thread replay')
                if name=='two':two+=1
                else:five+=1
    if (two,five)!=(200,175):raise ValueError('Projection reference coverage differs')
    return {'request_id':rid,'two_row':two,'five_row':five,'mismatches':0}
