"""Single guarded worker: exactly one version/method owns the interpreter."""
from __future__ import annotations
import argparse
from contextlib import contextmanager, nullcontext
import gc
import gzip
import json
from pathlib import Path
import time
import unittest
import uuid
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .gamma_gc_lifecycle_v1 import GCPolicy, GCLog
from .gamma_gc_request_v1 import ROOT, EXECUTION, METHODS, VERSIONS, verify

def storage_inventory(ctx, pool=None):
    """Unique reachable Tensor/NumPy storage, no tensor clone or heap scan."""
    import torch
    import numpy as np
    seen=set(); storages={}
    def walk(value):
        ident=id(value)
        if ident in seen: return
        seen.add(ident)
        if isinstance(value,torch.Tensor):
            s=value.untyped_storage(); key=('torch',str(value.device),s._cdata)
            storages[key]=(s.nbytes(),bool(value.is_pinned()) if value.device.type=='cpu' else False)
        elif isinstance(value,np.ndarray):
            while isinstance(value.base,np.ndarray): value=value.base
            key=('numpy','cpu',int(value.__array_interface__['data'][0]))
            storages[key]=(value.nbytes,False)
        elif isinstance(value,torch.nn.Module):
            for x in value.parameters(): walk(x)
            for x in value.buffers(): walk(x)
        elif isinstance(value,dict):
            for x in value.values(): walk(x)
        elif isinstance(value,(tuple,list,set)):
            for x in value: walk(x)
        elif type(value).__module__.startswith('moe_am.') and hasattr(value,'__dict__'):
            for x in vars(value).values(): walk(x)
    walk(ctx)
    if pool is not None: walk(pool)
    totals={}
    for key,(n,pinned) in storages.items():
        label=key[0]+':'+key[1]+(':pinned' if pinned else '')
        totals[label]=totals.get(label,0)+n
    return {'unique_storage_count':len(storages),'totals':totals,
            'identity_digest':digest(sorted((list(k),list(v)) for k,v in storages.items()))}

def gzip_rows(path,rows):
    with gzip.open(path,'wt',encoding='utf-8') as fp:
        for row in rows: fp.write(json.dumps(row,separators=(',',':'))+'\n')

def memory(ctx):
    from .gamma_async_trial import _rss
    rss,pss=_rss(); t=ctx.torch; d=ctx.model_stream.device
    return {'rss_bytes':rss,'pss_bytes':pss,'allocated_bytes':t.cuda.memory_allocated(d),
        'reserved_bytes':t.cuda.memory_reserved(d),'peak_allocated_bytes':t.cuda.max_memory_allocated(d),
        'peak_reserved_bytes':t.cuda.max_memory_reserved(d),'pinned_fixed_bytes':ctx.delivery.storage_bytes+ctx.cpu_pool.storage.untyped_storage().nbytes()
            if hasattr(ctx.cpu_pool,'storage') else ctx.delivery.storage_bytes,
        'native_id_storage_bytes':ctx.native_ids.untyped_storage().nbytes()}

def cleanup(ctx):
    """No live request/event/reference may survive the maintenance boundary."""
    ctx.model_stream.synchronize(); ctx.prediction_stream.synchronize(); ctx.copy_stream.synchronize()
    if ctx.active: raise RuntimeError('Request owner was not released')
    for graph in (*ctx.graphs_a.values(),*ctx.graphs_b.values()):
        if graph.schedule.step is not None: raise RuntimeError('Incomplete graph Token')
        graph.current.clear()
    if any(not r['gpu_id_copy_done'].query() for r in ctx.delivery.records.values()):
        raise RuntimeError('Undrained CPU delivery')
    ctx.delivery.records.clear(); ctx.delivery.seen.clear(); ctx.last_gpu_actor=None

@contextmanager
def trace_hooks(ctx,log):
    handles=[]
    def root(module,args,kwargs):
        ids=kwargs.get('input_ids',args[0] if args else None)
        log.mark('prefill_forward' if ids is not None and ids.shape[1]>1 else 'decode_forward')
    handles.append(ctx.model.register_forward_pre_hook(root,with_kwargs=True))
    for layer in (14,15):
        for label,module in (('norm',ctx.modules[layer][3]),('gate',ctx.modules[layer][2].gate)):
            handles.append(module.register_forward_pre_hook(lambda *args,l=layer,n=label:log.mark(f'native_{n}_{l}_pre')))
            handles.append(module.register_forward_hook(lambda *args,l=layer,n=label:log.mark(f'native_{n}_{l}_post')))
        for label,module in (('moe',ctx.modules[layer][2]),('attention',ctx.modules[layer][1])):
            handles.append(module.register_forward_pre_hook(lambda *args,l=layer,n=label:log.mark(f'native_{n}_{l}_pre')))
            handles.append(module.register_forward_hook(lambda *args,l=layer,n=label:log.mark(f'native_{n}_{l}_post')))
    try: yield
    finally:
        for h in handles: h.remove()

def replay(ctx, record, trace, refs, reuse):
    """Serial causal producer of original BF16 vectors; no model re-collection."""
    import torch
    from .gamma_async_trial import _upload, _gpu_candidate
    from .gamma_async_lifecycle import rebind_graphs
    from .local_single_graph_serial import SerialOrigin,SerialGraphRequest
    from .five_core_evaluation import _tensor_sha
    rid=record['id']; seen=set(); rows=[]; method=replay.method
    graphs=ctx.graphs_a if method=='A-S' else ctx.graphs_b
    rebind_graphs([*ctx.graphs_a.values(),*ctx.graphs_b.values()],ctx.delivery,ctx.model_stream,
        request_id=rid,mode='serial',previous_actor=None)
    ctx.sink.reset(rid); ctx.arena.begin_request(rid)
    origin=SerialOrigin(); ctx.claim()
    def audit(step,layer,stage,value):
        key=(step,layer); ref=refs[key]
        if (key in seen or stage!='first' or _tensor_sha(value['state'])!=ref['predicted_state_sha256']
                or set(value['ids'])!=set(ref['predicted_experts']) or value['candidate']!=ref.get('candidate')
                or value['fallback_reason']!=ref.get('fallback_reason')):
            raise ValueError('Per-event candidate/fallback/BF16 state/Top6 mismatch: '+str((rid,key)))
        seen.add(key)
    try:
        p=SerialGraphRequest(graphs,ctx.gpu_history.index.coordinates,record,torch,ctx.model_stream,origin,audit_callback=audit)
        steps=len(trace['a'])
        with torch.inference_mode():
            for step in range(steps):
                check_lease(ctx.lease_path)
                with origin.scope('root_pre'): p.begin_token(step)
                for target in range(2,27):
                    mv=_upload(ctx.arena,step,trace['ffn'][step,target-2]); av=_upload(ctx.arena,step,trace['a'][step,target-1])
                    zv=_upload(ctx.arena,step,trace['router_residual'][step,target-2])
                    with origin.scope('moe',target-2): p.reveal('ffn',target-2,mv)
                    with origin.scope('attention',target-1): p.reveal('a',target-1,av)
                    with origin.scope('norm_pre',target-1): p.first(target,zv)
                mv=_upload(ctx.arena,step,trace['ffn'][step,25]); av=_upload(ctx.arena,step,trace['a'][step,26])
                with origin.scope('moe',25): p.reveal('ffn',25,mv)
                with origin.scope('attention',26): p.reveal('a',26,av)
                with origin.scope('root_post'): p.finish_token()
        ctx.model_stream.synchronize(); ctx.sink.check_complete(steps,expected=steps*25)
        for key in sorted(seen):
            item=ctx.delivery.records[key]; cand,fall=_gpu_candidate(item,ctx.gpu_history.index.coordinates,rid)
            ref=refs[key]
            if cand!=ref.get('candidate') or fall!=ref.get('fallback_reason'): raise ValueError('Delivery differs')
            truth=set(int(x) for x in trace['expert_ids'][key[0],key[1]-1].reshape(-1).tolist())
            ids=ctx.sink.get(*key); hits=len(truth.intersection(ids))
            rows.append({'request_id':rid,'step':key[0],'layer':key[1],'hits':hits,'exact':hits==6,
                'ids':ids,'candidate':cand,'fallback_reason':fall,'predicted_state_sha256':ref['predicted_state_sha256']})
        receipt={'request_id':rid,'events':len(seen),'candidate_fallback_state_top6_equal':True,
                 'trace_sha256':sha_file(record['trace_file']),'events_digest':digest(rows)}
        if ctx.arena.counts[:steps]!=[77]*steps or any(ctx.arena.counts[steps:]):
            raise RuntimeError('Serial replay producer did not fill exact existing arena')
        ctx.arena.request_id=None; ctx.arena.counts=None
        return receipt,rows
    finally:
        ctx.release()

def run(job):
    config=verify()
    if job['identity']!=config['identity']: raise ValueError('Worker identity differs')
    check_lease(job['lease_path']); stage=job['stage']; started=time.perf_counter_ns()
    attempt=ROOT/stage/'attempts'/uuid.uuid4().hex; attempt.mkdir(parents=True)
    outputs={}
    def add(p): outputs[str(p.relative_to(ROOT))]=sha_file(p)
    def commit(summary):
        summary.update(passed=True,identity=job['identity'],stage=stage,worker_wall_ms=(time.perf_counter_ns()-started)/1e6)
        p=attempt/'summary.json'; atomic_json(p,summary); add(p)
        out={'passed':True,'identity':job['identity'],'stage':stage,'attempt':str(attempt.relative_to(ROOT)),
             'outputs':outputs,'completed_at':now()}
        atomic_json(ROOT/stage/'complete.json',out); return out
    if stage=='contracts':
        suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_gamma_gc_request_v1')
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful() or result.skipped: raise RuntimeError('CPU contracts failed')
        return commit({'tests':result.testsRun,'skipped':0})

    from .gamma_fullgpu_tail_v1 import _build,PRIOR
    from .gamma_async_experiment import _full_reference
    from .local_single_benchmark import _reference
    from .five_core_evaluation import load_request_record
    from .gamma_async_report import REQUEST_IDS
    from .gamma_gc_reuse_v1 import Reuse
    from .gamma_gc_trial_v1 import run_trial
    from safetensors import safe_open
    import torch
    load_start=time.perf_counter_ns(); records,prepared,ctx,setup=_build(job)
    setup['build_wall_ms']=(time.perf_counter_ns()-load_start)/1e6
    p=attempt/'setup.json'; atomic_json(p,setup); add(p)
    labels={}; refs={}
    def reference(rid,method):
        key=(rid,method)
        if key not in refs: refs[key]=_reference(rid)[0] if method=='A-S' else _full_reference(PRIOR,rid)['gpu']
        return refs[key]
    def native(rid):
        if rid not in labels:
            with safe_open(prepared[rid][0]['trace_file'],framework='pt',device='cpu') as fp:
                labels[rid]=fp.get_tensor('expert_ids')
        return labels[rid]
    def trial(rid,method,rnd,maximum,log,diagnostic=False):
        rec,meta=prepared[rid]
        return run_trial(ctx,method=method,round_index=rnd,record=rec,prompt=rec['prompt'],metadata=meta,
            native_reference=native(rid),maximum=maximum,phases=log,
            diagnostic_trace=load_request_record(rec) if diagnostic else None,
            reference_predictions=None if method=='Pure' else reference(rid,method))
    # All reference disk I/O is setup, not continuous service work.
    for rid in REQUEST_IDS:
        native(rid)
        for method in METHODS[1:]: reference(rid,method)
    if stage=='equivalence':
        receipts=[]
        for method in METHODS[1:]:
            for version in VERSIONS:
                pool=Reuse(ctx,method) if version=='C' else None
                with pool.installed() if pool else nullcontext():
                    with GCPolicy(version) as policy:
                        for i,rec in enumerate(records):
                            check_lease(job['lease_path']); rid=rec['id']; trace=load_request_record(rec)
                            ref=reference(rid,method); replay.method=method
                            if pool: pool.begin()
                            policy.enter_request()
                            receipt,rows=replay(ctx,rec,trace,ref,pool)
                            receipt.update(version=version,method=method)
                            p=attempt/(version+'_'+method+'_'+str(i)+'.json'); atomic_json(p,receipt); add(p)
                            if version=='A':
                                p=attempt/('accuracy_'+method+'_'+str(i)+'.jsonl.gz'); gzip_rows(p,rows); add(p)
                            del rows,trace; cleanup(ctx)
                            if pool: pool.finish(sealed=True)
                            policy.exit_request(); policy.maintain()
                            receipts.append(receipt)
                            if rid not in REQUEST_IDS: refs.pop((rid,method),None)
                            print(json.dumps({'stage':stage,'method':method,'version':version,'requests':i+1}),flush=True)
                        policy.maintain(final=True)
                del pool
        return commit({'requests_per_version_method':50,'receipts':receipts,
                       'events_per_version_method':80000,'all_exact':True})

    cells=[(v,m) for v in VERSIONS for m in METHODS] if stage=='smoke' else (
        [('A','A-S'),('A','B-S')] if stage=='trace' else [(stage.split('_')[1],stage.split('_')[2])])
    all_summaries=[]
    for version,method in cells:
        before_pool=storage_inventory(ctx)
        pool_start=time.perf_counter_ns(); pool=Reuse(ctx,method) if version=='C' else None
        pool_init=(time.perf_counter_ns()-pool_start)/1e6
        after_pool=storage_inventory(ctx,pool)
        if after_pool!=before_pool: raise RuntimeError('Object pool increased persistent tensor/array storage')
        log=GCLog(trace=stage=='trace'); warmup=[]
        with pool.installed() if pool else nullcontext():
            # Same five input warmups, outside the continuous wall boundary.
            for i,rid in enumerate(REQUEST_IDS):
                if pool: pool.begin()
                row,events=trial(rid,method,0,9,log)
                warmup.append({'request_id':rid,'decode':row['decode_forwards']})
                del row,events; cleanup(ctx)
                if pool: pool.finish(sealed=True)
            loops=1 if stage=='smoke' else 3 if stage=='trace' else 9
            ids=REQUEST_IDS[:2] if stage=='smoke' else REQUEST_IDS
            rows=[]; mem=[]; maintenance=[]; cell=attempt/(version+'_'+method); cell.mkdir()
            request_index=0
            with log, GCPolicy(version) as policy:
                sequence_start=time.perf_counter_ns()
                for cycle in range(loops):
                    order=list(ids)[cycle%len(ids):]+list(ids)[:cycle%len(ids)]
                    for rid in order:
                        check_lease(job['lease_path']); log.request=request_index
                        if pool: pool.begin()
                        log.inside=1; policy.enter_request(); before=time.perf_counter_ns()
                        with trace_hooks(ctx,log) if stage=='trace' else nullcontext():
                            row,events=trial(rid,method,cycle,9 if stage=='smoke' else 65,log,diagnostic=stage=='smoke')
                        row.update(version=version,sequence=request_index,scope='formal' if cycle<3 else 'stability',
                                   gc_version=version)
                        p=cell/(str(request_index)+'.events.jsonl.gz'); gzip_rows(p,events); add(p)
                        log.mark('sealed_reference_cleanup'); del events; cleanup(ctx)
                        if pool: pool.finish(sealed=True)
                        row['inclusive_request_and_seal_ms']=(time.perf_counter_ns()-before)/1e6
                        row['sealed_results_before_pool_reuse']=True
                        log.inside=0; policy.exit_request(); log.mark('maintenance')
                        policy.maintain()
                        row['memory_after_maintenance']=memory(ctx)
                        mem.append({'sequence':request_index,**row['memory_after_maintenance'],
                            'pool':pool.inventory() if pool else None})
                        p=cell/(str(request_index)+'.trial.json'); atomic_json(p,row); add(p)
                        rows.append(row); request_index+=1
                        log.validate(version)
                        print(json.dumps({'stage':stage,'version':version,'method':method,'completed':request_index,
                            'request_ms':row['request_complete_ms']}),flush=True)
                log.mark('segment_final_cleanup'); cleanup(ctx); policy.maintain(final=True)
                maintenance=list(policy.rows)
                segment_end=time.perf_counter_ns()
            log.validate(version)
            final_inventory=storage_inventory(ctx,pool)
            if final_inventory!=before_pool: raise RuntimeError('Persistent storage identity or bytes grew after sequence')
            p=cell/'gc_events.jsonl.gz'; gzip_rows(p,log.rows()); add(p)
            p=cell/'gc_trace.json'; atomic_json(p,{'stages':log.stages,'boundaries':log.stage_rows,'gen2_stacks':log.stacks}); add(p)
            p=cell/'maintenance.json'; atomic_json(p,maintenance); add(p)
            p=cell/'memory.json'; atomic_json(p,mem); add(p)
            p=cell/'sequence.json'; summary={'version':version,'method':method,'requests':len(rows),
                'continuous_wall_ms':(segment_end-sequence_start)/1e6,
                'decode_forwards':sum(r['decode_forwards'] for r in rows),
                'request_latencies_sum_ms':sum(r['request_complete_ms'] for r in rows),
                'memory_after_final_full_gc':memory(ctx),'pool_init_ms':pool_init,
                'pool':pool.inventory() if pool else None,'warmup':warmup,'gc_state_restored':gc.isenabled(),
                'storage_before_pool':before_pool,'storage_after_pool':after_pool,'storage_after_sequence':final_inventory,
                'gc_requests_excluded':False,'request_boundary':'input tokenization through text and all serial IDs ready',
                'continuous_includes':'result sealing/writes, hooks cleanup, manual GC, final full GC; excludes final CSV/report'}
            atomic_json(p,summary); add(p); all_summaries.append(summary)
        del pool
    unload=time.perf_counter_ns(); del ctx; gc.collect(2); torch.cuda.synchronize()
    return commit({'cells':all_summaries,'model_unload_and_final_cleanup_ms':(time.perf_counter_ns()-unload)/1e6,
                   'model_setup_wall_ms':setup['build_wall_ms']})

def main():
    p=argparse.ArgumentParser(); p.add_argument('--job',required=True); a=p.parse_args()
    print(json.dumps(run(read_json(a.job)),ensure_ascii=False),flush=True)

if __name__=='__main__': main()
