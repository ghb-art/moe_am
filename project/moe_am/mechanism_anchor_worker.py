"""Build fixed C4 reference states without using C4 future branch values."""
import argparse
import os
from pathlib import Path
import random

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .common import atomic_json,check_lease,now,read_json,sha_file
from .history_capture_v2 import GateBank,runtime_precision
from .history_evaluation import _normalized_projected
from .noextra_precision import settings

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);args=p.parse_args()
    job=read_json(args.job);config=read_json(ROOT/'anchors/config.json')
    if job['identity']!=config['identity']:raise ValueError('Anchor job identity differs')
    for path,wanted in config['source_sha256'].items():
        if sha_file(path)!=wanted:raise ValueError('Anchor source changed: '+path)
    check_lease(job['lease_path'])
    if not torch.cuda.is_available():raise ValueError('GPU anchor projection required')
    prior=read_json('/opt/moe/data/results/deepseek_history_prediction_v2/route_replay_audit.json')
    if runtime_precision()!=prior['precision']:raise ValueError('Precision differs from native calibration')
    frozen=read_json('/opt/moe/data/results/local_cross_layer_noextra_v1/precision_settings.json')
    if settings()!=frozen['settings']:raise ValueError('Reduction settings changed')
    manifest=read_json(ROOT/'audit/trace_manifest.json')
    items=sorted((r for r in manifest['records'] if r['dataset']=='c4'),key=lambda x:x['id'])
    if len(items)!=200:raise ValueError('Independent C4 source count changed')
    samples=[];coords=[]
    for idx,row in enumerate(items):
        check_lease(job['lease_path']);path=Path(row['trace_path'])
        if sha_file(path)!=row['trace_sha256']:raise ValueError('C4 trace changed: '+row['id'])
        with safe_open(str(path),framework='pt',device='cpu') as handle:
            a=handle.get_tensor('a');m=handle.get_tensor('ffn')
        if a.dtype!=torch.bfloat16 or m.dtype!=torch.bfloat16 or a.shape!=m.shape:
            raise ValueError('C4 branch dtype/shape changed')
        samples.append((a,m));coords.extend((row['id'],step) for step in range(a.shape[0]))
        if (idx+1)%50==0:print('c4_traces_loaded',idx+1,flush=True)
    if coords!=sorted(coords):raise ValueError('C4 coordinate order changed')
    gate=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    anchors=[];layers={}
    for target in range(2,27):
        check_lease(job['lease_path'])
        # Match M1's full-dataset, per-branch batch projection and NumPy
        # center/normalization. No C4 deeper values enter the state table.
        a=torch.cat([x[:,target-1] for x,_ in samples],dim=0)
        m=torch.cat([x[:,target-2] for _,x in samples],dim=0)
        ak,av,_=_normalized_projected(gate,target,a,64)
        mk,mv,_=_normalized_projected(gate,target,m,64)
        indices=[i for i,((_,step),ok) in enumerate(zip(coords,av & mv)) if step>=1 and ok]
        if len(indices)<32:raise ValueError('Insufficient C4 valid anchors at layer '+str(target))
        picked=sorted(random.Random(17).sample(indices,32),key=lambda i:coords[i])
        anchors.append(torch.from_numpy(np.stack((ak[picked],mk[picked]),axis=1).copy()))
        layers[str(target)]={'eligible_count':len(indices),'coordinates':[list(coords[i]) for i in picked]}
        print('anchor_layer',target,'eligible',len(indices),flush=True)
        del a,m,ak,mk
    tensors={'keys':torch.stack(anchors).contiguous()};dest=ROOT/'anchors/reference.safetensors'
    tmp=dest.with_name('.'+dest.name+'.partial');save_file(tensors,str(tmp));os.replace(tmp,dest)
    data={'passed':True,'identity':config['identity'],'seed':17,'sampling':'random.Random(17).sample on each target; sorted coordinates and final reference tie order',
          'c4_requests':len(items),'future_outputs_used':False,'layers':layers,'shape':list(tensors['keys'].shape),
          'reference_sha256':sha_file(dest),'completed_at':now()}
    atomic_json(ROOT/'anchors/complete.json',data)


if __name__=='__main__':main()
