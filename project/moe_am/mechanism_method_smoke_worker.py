"""Two-request causal integration smoke for each mechanism (not a benchmark)."""
import argparse
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file

from .common import atomic_json,check_lease,now,read_json,sha_file
from .five_core_evaluation import _tensor_sha,load_request_record
from .gamma_fullgpu_tail_v1 import _build
from .mechanism_feature_bank import FeatureBank
from .mechanism_m1_worker import old_events
from .mechanism_session import Session

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')
METHODS=('B0','B1','M1','M2H2','M2H4','M3','M4')


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);args=p.parse_args()
    job=read_json(args.job);config=read_json(ROOT/'method_smoke/config.json')
    if config['identity']!=job['identity']:raise ValueError('Smoke identity changed')
    for path,wanted in config['source_sha256'].items():
        if sha_file(path)!=wanted:raise ValueError('Smoke source changed: '+path)
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in
        ('tests.test_mechanism_core','tests.test_mechanism_tables','tests.test_mechanism_window_index',
         'tests.test_mechanism_windows_gpu','tests.test_mechanism_strategies','tests.test_mechanism_statistics'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:raise ValueError('Updated method contracts failed')
    records,_,ctx,setup=_build(job);atomic_json(ROOT/'method_smoke/setup.json',setup)
    anchors=load_file(str(ROOT/'anchors/reference.safetensors'),device='cuda:0')['keys']
    metadata=read_json(ROOT/'anchors/complete.json');coordinates={k:v['coordinates'] for k,v in metadata['layers'].items()}
    gate=ctx.graphs_b[2].gate;index=ctx.gpu_history.index
    features=FeatureBank(records,index,gate,anchors,need_first=True,need_states=True,lease=job['lease_path'])
    results=[]
    for record in records[:2]:
        trace=load_request_record(record);_,refs=old_events(record['id'])
        for method in METHODS:
            check_lease(job['lease_path'])
            session=Session(method,record,index,gate,features,anchors,coordinates,records)
            count=0;fallbacks=0
            with torch.inference_mode():
                for step in range(8):
                    check_lease(job['lease_path']);session.begin(step)
                    for layer in range(2,27):
                        value=session.first(layer,trace['router_residual'][step,layer-2].to(index.device),
                            trace['a'][step,layer-1].to(index.device),trace['ffn'][step,layer-2].to(index.device))
                        if method=='M1':
                            old=refs[step,layer];candidate=value['metadata'].get('candidate')
                            if candidate is None:coord=None
                            elif candidate[0]=='offline':
                                rid,u=index.coordinates[candidate[1]];coord={'request_id':rid,'decode_step':u}
                            else:coord={'request_id':record['id'],'decode_step':candidate[1]}
                            if (coord!=old['attention']['candidate'] or _tensor_sha(value['state'])!=old['predicted_state_sha256']
                                    or set(value['ids'])!=set(old['predicted_ids'])):
                                raise ValueError('Standalone M1 differs from old Graph: '+str((record['id'],step,layer)))
                        if value['metadata'].get('fallback') is not None:fallbacks+=1
                        count+=1
                    # Only now reveal the target branch outputs and publish the Token.
                    pairs={}
                    for layer in range(2,27):
                        mc=trace['ffn'][step,layer-1];ac=trace['a'][step,layer]
                        pairs[layer]=(mc.to(index.device),ac.to(index.device),mc,ac)
                    session.commit(pairs)
            torch.cuda.synchronize(index.device)
            if count!=200 or session.publication.next_step!=8:raise ValueError('Smoke event or commit coverage')
            results.append({'request_id':record['id'],'method':method,'events':count,'fallbacks':fallbacks,
                            'm1_old_exact':True if method=='M1' else None})
            print('method_smoke',record['id'],method,'events',count,flush=True)
            del session
    atomic_json(ROOT/'method_smoke/complete.json',{'passed':True,'identity':config['identity'],'results':results,
        'scope':'two requests, first eight decode steps, 25 targets, causal replay; not accuracy or timing result',
        'contracts_passed':result.testsRun,'completed_at':now()})


if __name__=='__main__':main()
