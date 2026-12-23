"""Check standalone query projection against the live frozen M1 Graph."""
import argparse
from pathlib import Path
import unittest

import torch

from .common import atomic_json,check_lease,now,read_json,sha_file
from .mechanism_gpu import project_query

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);args=p.parse_args()
    job=read_json(args.job);config=read_json(ROOT/'smoke/config.json')
    if config['identity']!=job['identity']:raise ValueError('Smoke job identity changed')
    for path,wanted in config['source_sha256'].items():
        if sha_file(path)!=wanted:raise ValueError('Smoke source changed: '+path)
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in
        ('tests.test_mechanism_core','tests.test_mechanism_tables','tests.test_mechanism_window_index',
         'tests.test_mechanism_windows_gpu','tests.test_mechanism_statistics'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:raise ValueError('Mechanism CPU contracts failed')
    from .gamma_fullgpu_tail_v1 import _build
    from .gamma_async_trial import _upload
    from .gamma_async_lifecycle import rebind_graphs
    from .gamma_gc_worker_v1 import cleanup
    from .five_core_evaluation import load_request_record
    from .local_single_graph_serial import SerialOrigin,SerialGraphRequest
    records,_,ctx,setup=_build(job);atomic_json(ROOT/'smoke/setup.json',setup)
    records=records[:2];checks=[]
    for record in records:
        trace=load_request_record(record);rid=record['id'];rebind_graphs([*ctx.graphs_a.values(),*ctx.graphs_b.values()],ctx.delivery,ctx.model_stream,
            request_id=rid,mode='serial',previous_actor=None)
        ctx.sink.reset(rid);ctx.arena.begin_request(rid);origin=SerialOrigin();ctx.claim()
        try:
            request=SerialGraphRequest(ctx.graphs_b,ctx.gpu_history.index.coordinates,record,torch,ctx.model_stream,origin)
            with torch.inference_mode():
                for step in range(len(trace['a'])):
                    check_lease(job['lease_path'])
                    with origin.scope('root_pre'):request.begin_token(step)
                    for target in range(2,27):
                        m=_upload(ctx.arena,step,trace['ffn'][step,target-2]);a=_upload(ctx.arena,step,trace['a'][step,target-1])
                        z=_upload(ctx.arena,step,trace['router_residual'][step,target-2])
                        with origin.scope('moe',target-2):request.reveal('ffn',target-2,m)
                        with origin.scope('attention',target-1):request.reveal('a',target-1,a)
                        with origin.scope('norm_pre',target-1):request.first(target,z)
                        if step in (0,1,31,63) and target in (2,12,25):
                            graph=ctx.graphs_b[target];norm,gate=graph.gate.layers[target]
                            q,v,zero=project_query(a,m,norm.weight,gate.weight);out=graph.out
                            same=torch.equal(q,out['query_keys']) and torch.equal(v,out['query_valid']) and torch.equal(zero,out['query_zero'])
                            err=float((q-out['query_keys']).abs().max().item())
                            checks.append({'request_id':rid,'step':step,'layer':target,'bitwise_equal':same,'max_abs_difference':err})
                            if not same:
                                atomic_json(ROOT/'smoke/projection_failed.json',checks[-1])
                                raise ValueError('Standalone GPU query differs from M1 Graph')
                    m=_upload(ctx.arena,step,trace['ffn'][step,25]);a=_upload(ctx.arena,step,trace['a'][step,26])
                    with origin.scope('moe',25):request.reveal('ffn',25,m)
                    with origin.scope('attention',26):request.reveal('a',26,a)
                    with origin.scope('root_post'):request.finish_token()
            ctx.model_stream.synchronize();ctx.sink.check_complete(len(trace['a']),expected=len(trace['a'])*25)
            if ctx.arena.counts[:len(trace['a'])]!=[77]*len(trace['a']):raise ValueError('Unexpected input count')
            ctx.arena.request_id=None;ctx.arena.counts=None
        finally:ctx.release()
        cleanup(ctx)
    if len(checks)!=24:raise ValueError('Incomplete projection smoke coverage')
    atomic_json(ROOT/'smoke/complete.json',{'passed':True,'identity':config['identity'],'checks':checks,'cpu_contracts':result.testsRun,
        'scope':'two existing replay requests, four decode steps, three target layers; no new-model forward',
        'completed_at':now()})


if __name__=='__main__':main()
