"""Guarded single-layer CUDA-graph causal replay against existing final Triton.

This is not a live model hook or production timing benchmark.  It reads real
sealed trajectories and isolates the GPU graph comparison from model forward.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import weakref

from .common import BusinessBusy,atomic_json,check_lease,now,read_json,sha_file
from .five_core_prepare import TIMING_IDS
from .local_single_benchmark import _inputs,_stage_receipt
from .local_single_incremental_async import REQUIRED_SOURCES as PRIOR_SOURCES,cache_inventory
from .local_single_pipeline import budget,check_worker_receipt,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_graph_probe_v3')
FINAL_ROOT=Path('/opt/moe/data/results/local_single_final_probe_v1')
LAYERS=(2,14,26)
EXTRA=frozenset({'moe_am/local_single_graph.py','moe_am/local_single_graph_kernels.py',
    'moe_am/local_single_graph_probe.py','tests/test_local_single_graph.py',
    'tests/test_local_single_graph_kernels.py','tests/test_local_single_graph_probe.py'})
REQUIRED_SOURCES=PRIOR_SOURCES | EXTRA


def validate_final_reference(config):
    prior=read_json(FINAL_ROOT/'run_config.json');verify(prior,FINAL_ROOT)
    receipt=check_worker_receipt(FINAL_ROOT,'final_probe',prior['identity'])
    summary_path=FINAL_ROOT/'fused_probe/fused_probe.json';summary=read_json(summary_path)
    if (summary.get('passed') is not True or summary.get('events')!=75
            or summary.get('backend')!='triton' or summary.get('fused_executed') is not True
            or summary.get('old_reference_any_difference_events')!=0
            or summary.get('candidate_method')!='final_reduction_and_bf16_gather'):
        raise ValueError('Existing final Triton reference probe is incomplete')
    for path in (FINAL_ROOT/'run_config.json',receipt,summary_path):
        if config.get('inputs',{}).get(str(path))!=sha_file(path):
            raise ValueError('Final reference receipt is not bound')
    for name,digest in prior['sources'].items():
        if config.get('sources',{}).get(name)!=digest:
            raise ValueError('Final reference source changed: '+name)
    return {'identity':prior['identity'],'receipt_sha256':sha_file(receipt),
            'summary_sha256':sha_file(summary_path)}


def _ids(value):return [int(x) for x in value]


def compare_prediction(ref,graph,history,request_id,layer):
    """Synchronize diagnostic tensors and require exact output/reference."""
    import torch
    area,index,reason,count=(int(x.item()) for x in (graph.area,graph.index,graph.reason,graph.valid_candidates))
    reasons={0:None,1:'zero_query',2:'nonfinite_query',3:'no_history',4:'no_valid_candidate',5:'nonfinite_composed_state'}
    if area==0:
        rid,step=history.index.coordinates[index];candidate={'request_id':rid,'decode_step':step}
    elif area==1:candidate={'request_id':request_id,'decode_step':index}
    elif area==-1:candidate=None
    else:raise ValueError('Graph candidate area is invalid')
    cache=ref.inner._query_cache[layer]
    checks={'candidate':candidate==ref.last['candidate'],
            'fallback':reasons.get(reason,'invalid')==ref.last['fallback_reason'],
            'valid_candidates':count==ref.last['valid_candidates'],
            'raw_candidates':graph.raw_candidates==ref.last['raw_candidates'],
            'score':(float(graph.score.item())==ref.last['score']) if reason==0 else ref.last['score'] is None,
            'state_bf16_bits':torch.equal(graph.state.view(torch.int16),ref.last['state'].view(torch.int16)),
            'ordered_top6':_ids(graph.ids)==_ids(ref.last['ids']),
            'query_fp32_bits':torch.equal(graph.query_keys.view(torch.int32),cache[0].view(torch.int32)),
            'query_valid':torch.equal(graph.query_valid,cache[1]),'query_zero':torch.equal(graph.query_zero,cache[2])}
    if not all(checks.values()):raise RuntimeError('Graph/reference output mismatch: '+json.dumps(checks,sort_keys=True))
    return {'checks':checks,'candidate':candidate,'fallback':reasons[reason],'valid_candidates':count}


class CaptureRef:
    def __init__(self,request):self.request=request;self.last=None
    def __getattr__(self,name):return getattr(self.request,name)
    def first(self,layer,z):self.last=self.request.first(layer,z);return self.last


def run_pair(graph,ref,history,record,layer,step,values,stream,*,kind='real',patch=None,producer_ready=None,overrides=None,graph_first=False,late_factory=None):
    import torch
    with torch.cuda.stream(stream):
        ref.begin_token(step);graph.begin_token(step)
        a=values['a'][layer-1];m=values['ffn'][layer-2];z=values['router_residual'][layer-2]
        if overrides is not None:a,m,z=overrides['a'],overrides['m'],overrides['z']
        if patch=='zero':a=torch.zeros_like(a);m=torch.zeros_like(m)
        elif patch=='nonfinite':a=a.clone();a[0]=float('nan')
        # A reference running on the consumer stream also needs the producer
        # dependency. Graph inputs separately wait on the actual producer
        # event and record their allocator stream before any read.
        if producer_ready is not None:
            if patch is not None:raise ValueError('Cross-stream fixture must use unmodified producer values')
            if not graph_first:stream.wait_event(producer_ready)
            ready=producer_ready
        else:
            ready=torch.cuda.Event(enable_timing=False);ready.record(stream)
        if graph_first:
            # No consumer-side wait was submitted before calling the Graph
            # API: only its own producer event dependency protects the reads.
            if ready.query():raise RuntimeError('Producer no longer pending immediately before Graph consumption')
            graph.reveal('m',layer-2,m,producer_ready=ready);graph.reveal('a',layer-1,a,producer_ready=ready)
            result=graph.first(z,producer_ready=ready)
            ref.reveal('m',layer-2,m);ref.reveal('a',layer-1,a);ref.first(layer,z)
        else:
            ref.reveal('m',layer-2,m);ref.reveal('a',layer-1,a)
            graph.reveal('m',layer-2,m,producer_ready=ready);graph.reveal('a',layer-1,a,producer_ready=ready)
            ref.first(layer,z);result=graph.first(z,producer_ready=ready)
        checked=compare_prediction(ref,result,history,str(record['id']),layer)
        late_m=values['ffn'][layer-1] if overrides is None else overrides['late_m']
        late_a=values['a'][layer] if overrides is None else overrides['late_a']
        if late_factory is not None:
            if not graph_first:raise ValueError('Delayed late stage requires graph-first fixture')
            late_ready=late_factory()
            if late_ready.query():raise RuntimeError('Late producer no longer pending before Graph stage reads')
            graph.reveal('m',layer-1,late_m,producer_ready=late_ready)
            graph.reveal('a',layer,late_a,producer_ready=late_ready)
            graph.stage()
            ref.reveal('m',layer-1,late_m);ref.reveal('a',layer,late_a);ref.finish_token()
        else:
            ref.reveal('m',layer-1,late_m);ref.reveal('a',layer,late_a)
            graph.reveal('m',layer-1,late_m,producer_ready=ready)
            graph.reveal('a',layer,late_a,producer_ready=ready)
            graph.stage();ref.finish_token()
        # Offline replay's token-complete event is an explicit test boundary;
        # this does not certify any future model-hook provenance.
        done=torch.cuda.Event(enable_timing=False);done.record(stream);graph.publish(done)
        o=graph.online;r=ref.inner.online[layer]
        for name in ('attention_key','old_moe_key','attention_value','moe_value','attention_valid',
                     'old_moe_valid','attention_value_valid','moe_value_valid'):
            left,right=getattr(o,name)[step],getattr(r,name)[step]
            if left.dtype==torch.float32:left,right=left.view(torch.int32),right.view(torch.int32)
            elif left.dtype==torch.bfloat16:left,right=left.view(torch.int16),right.view(torch.int16)
            if not torch.equal(left,right):
                raise RuntimeError('Graph private-stage mismatch: '+name)
    return {'request_id':str(record['id']),'layer':layer,'step':step,'case':kind,**checked}


def cross_stream_case(graph,history,record,layer,stream):
    """Delay actual non-contiguous branch writes; assert event is pending."""
    import torch
    from .five_core_evaluation import stage_token
    graph.reset_request(str(record['id']),str(record['document_group']))
    with torch.cuda.stream(stream):ref=CaptureRef(history.for_request(record,audit=True))
    if not hasattr(torch.cuda,'_sleep'):raise RuntimeError('Controlled CUDA delay is unavailable')
    producer=torch.cuda.Stream(device=history.index.device)
    error=None;result=None
    try:
        with torch.cuda.stream(producer):
            values=stage_token(record,0,history.index.device)
            inputs={'a':values['a'][layer-1], 'm':values['ffn'][layer-2],
                    'z':values['router_residual'][layer-2], 'late_a':values['a'][layer],
                    'late_m':values['ffn'][layer-1]}
            # Allocate first: a synchronous allocator call after queuing the
            # delay could itself wait and invalidate the pending-event test.
            overrides={name:torch.empty((64,32),device=source.device,dtype=source.dtype).transpose(0,1)
                       for name,source in inputs.items()}
            ready=torch.cuda.Event(enable_timing=False)
            torch.cuda._sleep(100_000_000)
            for name in ('a','m','z'):
                source=inputs[name]
                target=overrides[name];target.copy_(source.reshape(32,64))
                if target.is_contiguous():raise RuntimeError('Expected non-contiguous fixture')
            ready.record(producer)
        if ready.query():raise RuntimeError('Controlled producer finished before pending-event check')
        def late_factory():
            with torch.cuda.stream(producer):
                event=torch.cuda.Event(enable_timing=False)
                torch.cuda._sleep(100_000_000)
                for name in ('late_a','late_m'):
                    overrides[name].copy_(inputs[name].reshape(32,64))
                event.record(producer)
            return event
        result=run_pair(graph,ref,history,record,layer,0,values,stream,
                        kind='cross_stream_noncontiguous_pending',producer_ready=ready,
                        overrides=overrides,graph_first=True,late_factory=late_factory)
    except BaseException as exc:error=exc
    errors=[]
    for owned in (stream,producer):
        try:owned.synchronize()
        except BaseException as exc:errors.append(exc)
    if error is not None:
        if errors:raise error from errors[0]
        raise error
    if errors:raise RuntimeError('Cross-stream diagnostic drain failed') from errors[0]
    for name,source in inputs.items():
        if not torch.equal(overrides[name].reshape(-1).view(torch.int16),source.reshape(-1).view(torch.int16)):
            raise RuntimeError('Delayed non-contiguous source differs from original trace: '+name)
    result['producer_event_pending_before_consumer']=True
    result['late_producer_event_pending_before_stage']=True
    result['noncontiguous_values_bitwise_equal_to_trace']=True
    result['controlled_delay_cycles']=100_000_000
    return result


def synthetic_cases(graph,history,record,peer_id,layer,values,stream):
    """Exercise fallback, zero-history, and a forced exact score tie."""
    import torch
    results=[]
    for case in ('zero','nonfinite','no_candidate','tie'):
        graph.reset_request(str(record['id']),str(record['document_group']))
        with torch.cuda.stream(stream):ref=CaptureRef(history.for_request(record,audit=True))
        restore=None
        if case in ('no_candidate','tie'):
            with torch.cuda.stream(stream):
                if case=='tie':
                    off=history.index.layers[layer]
                    valid=(ref.inner.allowed & off.attention_valid & off.old_moe_valid &
                           off.attention_value_valid & off.moe_value_valid)
                    idx=valid.nonzero().reshape(-1)[:2].cpu().tolist()
                    if len(idx)!=2:raise ValueError('Tie fixture lacks two valid allowed rows')
                    i,j=map(int,idx)
                    restore=(j,off.attention_key[j].clone(),off.old_moe_key[j].clone())
                    off.attention_key[j].copy_(off.attention_key[i]);off.old_moe_key[j].copy_(off.old_moe_key[i])
                graph.allowed.zero_();ref.inner.allowed.zero_()
                if case=='tie':
                    graph.allowed[i]=True;graph.allowed[j]=True;ref.inner.allowed[i]=True;ref.inner.allowed[j]=True
                count=2 if case=='tie' else 0
                graph.allowed_count=count;ref.inner.allowed_count=count;graph.raw_d.fill_(count)
        try:
            result=run_pair(graph,ref,history,record,layer,0,values,stream,kind=case,
                            patch=case if case in ('zero','nonfinite') else None)
            if case=='zero' and result['fallback']!='zero_query':raise ValueError('Zero-query fixture did not fall back')
            if case=='nonfinite' and result['fallback']!='nonfinite_query':raise ValueError('Nonfinite fixture did not fall back')
            if case=='no_candidate' and result['fallback']!='no_history':raise ValueError('Zero-history fixture did not fall back')
            if case=='tie':
                if not bool(graph.out['query_valid'].all().item()) or result['fallback'] is not None:
                    raise ValueError('Tie fixture query is not valid')
                rank=ref.inner.offline_rank
                expected=i if int(rank[i].item())<int(rank[j].item()) else j
                if int(graph.out['index'].item())!=expected or int(graph.out['area'].item())!=0:
                    raise ValueError('Tie fixture did not choose canonical candidate rank')
            results.append(result)
        finally:
            if restore is not None:
                j,a,m=restore
                with torch.cuda.stream(stream):
                    off.attention_key[j].copy_(a);off.old_moe_key[j].copy_(m)
                stream.synchronize()
    # Construct a metadata-only same-source-group fixture using the same
    # immutable candidate tensors, then restore the original group table.
    original_groups=history.index.groups;sentinel='graph-probe-same-group'
    if sentinel in original_groups:raise ValueError('Synthetic group sentinel collides')
    try:
        history.index.groups=tuple(sentinel if rid in (str(record['id']),str(peer_id)) else group
                                   for (rid,_),group in zip(history.index.coordinates,original_groups))
        synthetic=dict(record,document_group=sentinel)
        graph.reset_request(str(record['id']),sentinel)
        with torch.cuda.stream(stream):ref=CaptureRef(history.for_request(synthetic,audit=True))
        with torch.cuda.stream(stream):
            if not torch.equal(graph.allowed,ref.inner.allowed):raise ValueError('Synthetic same-group masks differ')
            positions=[i for i,(rid,_) in enumerate(history.index.coordinates) if rid in (str(record['id']),str(peer_id))]
            if not positions or bool(graph.allowed[positions].any().item()):
                raise ValueError('Same-source-group candidates remain eligible')
        results.append(run_pair(graph,ref,history,synthetic,layer,0,values,stream,kind='same_group'))
    finally:
        history.index.groups=original_groups
    return results


def probe_layer(layer,records,gate,byid,stream,lease,execution):
    import torch
    from .five_core_evaluation import load_request_record,stage_token
    from .local_single_final_adapter import FinalHistory
    from .local_single_graph import SingleLayerGraph
    check_lease(lease);budget(16<<20,execution=execution)
    memory_before={'allocated':torch.cuda.memory_allocated(gate.device),'reserved':torch.cuda.memory_reserved(gate.device)}
    begin=time.perf_counter_ns()
    try:
        with torch.cuda.stream(stream):
            history=FinalHistory(records,gate,layers=(layer,),capacity=64,lease_path=lease,backend='triton')
            setup_ready=torch.cuda.Event(enable_timing=False);setup_ready.record(stream)
        stream.synchronize()
    except BaseException as original:
        try:stream.synchronize()
        except BaseException as drain_error:raise original from drain_error
        raise
    build={'layer':layer,'history_build_ms':(time.perf_counter_ns()-begin)/1e6,
           'offline_bytes':history.offline_bytes,'before':memory_before}
    graph=None;ref=None
    try:
        graph=SingleLayerGraph(history.index,gate,layer,stream=stream,setup_ready=setup_ready,capacity=64)
        first=load_request_record(byid[TIMING_IDS[0]]);cases=[]
        with torch.inference_mode():
            graph.reset_request(str(first['id']),str(first['document_group']))
            capture={'layer':layer,**graph.capture()}
            for rid in TIMING_IDS[:2]:
                record=load_request_record(byid[rid])
                # Reference request masks/ranks and online buffers must be
                # created on the same stream that consumes them.
                with torch.cuda.stream(stream):ref=CaptureRef(history.for_request(record,audit=True))
                graph.reset_request(str(record['id']),str(record['document_group']))
                with torch.cuda.stream(stream):
                    if not torch.equal(graph.allowed,ref.inner.allowed):raise ValueError('Group exclusion differs')
                    if not torch.equal(graph.offline_rank,ref.inner.offline_rank) or not torch.equal(graph.online_rank,ref.inner.online_rank):
                        raise ValueError('Candidate rank mapping differs')
                if int(record['n_decode'])!=64:raise ValueError('Expected fixed full decode trace')
                for step in range(64):
                    check_lease(lease)
                    with torch.cuda.stream(stream):values=stage_token(record,step,gate.device)
                    cases.append(run_pair(graph,ref,history,record,layer,step,values,stream))
                if graph.schedule.completed!=64 or ref.inner.completed!=64:raise ValueError('Full token publication incomplete')
            with torch.cuda.stream(stream):values=stage_token(first,0,gate.device)
            cases.extend(synthetic_cases(graph,history,first,TIMING_IDS[1],layer,values,stream))
            cases.append(cross_stream_case(graph,history,first,layer,stream))
        graph.close()
    except BaseException as original:
        try:
            if graph is not None:graph.abort()
            else:stream.synchronize()
        except BaseException as drain_error:
            raise original from drain_error
        raise
    # Drop the final reference request before the next layer is built.  The
    # allocator may retain reserved blocks; empty_cache is deliberately not used.
    del values
    owners={'history':weakref.ref(history),'index':weakref.ref(history.index),
            'graph':weakref.ref(graph),'online_key':weakref.ref(graph.online.attention_key)}
    del ref,graph,history;gc.collect();stream.synchronize()
    remaining=[name for name,reference in owners.items() if reference() is not None]
    if remaining:raise RuntimeError('Prior layer ownership survived drain: '+','.join(remaining))
    build['after_release']={'allocated':torch.cuda.memory_allocated(gate.device),
                            'reserved':torch.cuda.memory_reserved(gate.device),
                            'weakref_owners_alive':remaining}
    return cases,capture,build


def probe(job):
    if (job.get('stage')!='single_layer_graph_probe' or job.get('gpu') is not True
            or not job.get('lease_path') or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()
            or ROOT.is_symlink()):raise ValueError('Expected guarded single-layer graph probe')
    config=read_json(job['run_config_path'])
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=ROOT.resolve() or
            not REQUIRED_SOURCES.issubset(config.get('sources',{}))):raise ValueError('Graph probe identity incomplete')
    verify(config,ROOT);_,execution,_,_=validate_config(config['config']);check_lease(job['lease_path'])
    budget(128<<20,execution=execution)
    final_reference=validate_final_reference(config)
    base=ROOT/'single_layer_graph_probe';base.mkdir(parents=True,exist_ok=True)
    cache=base/'triton_cache'
    if cache.is_symlink():raise ValueError('Private compiler cache may not be a symlink')
    cache.mkdir(parents=True,exist_ok=True);os.environ['TRITON_CACHE_DIR']=str(cache)
    before_cache=cache_inventory(cache,with_sha=True)
    import torch
    records,gate,manifest,_,_,binding,precision,settings=_inputs(dict(job,stage='smoke'))
    byid={str(r['id']):r for r in records};cases=[];captures=[];builds=[]
    stream=torch.cuda.Stream(device='cuda:0')
    # GateBank is populated on the loader's current stream; all history
    # building and capture on the side stream must follow those writes.
    stream.wait_stream(torch.cuda.current_stream(device=gate.device))
    for layer in LAYERS:
        layer_cases,capture,build=probe_layer(layer,records,gate,byid,stream,job['lease_path'],execution)
        cases.extend(layer_cases);captures.append(capture);builds.append(build)
    if len(cases)!=len(LAYERS)*(2*64+6):raise ValueError('Graph probe event coverage differs')
    cache_after=cache_inventory(cache,with_sha=True)
    result={'passed':True,'layers':list(LAYERS),'requests':TIMING_IDS[:2],
        'real_events':len(LAYERS)*2*64,'synthetic_events':len(LAYERS)*6,'mismatches':0,
        'candidates_full_and_cutoff_dynamic':True,'group_masks_and_rank_equal':True,
        'native_state_ordered_top6_and_query_bits_equal':True,'private_stage_equal':True,
        'cross_stream_pending_event_noncontiguous_fixture':True,
        'capture_metrics':captures,'history_build':builds,'cache_before':before_cache,'cache_after':cache_after,
        'precision':precision,'precision_settings':settings,'source':binding,'final_reference':final_reference,'events':cases,
        'note':'One graph per sequentially tested layer; real sealed trace replay, not model-forward smoke or timing. Producer completion is evaluator-simulated. Graph memory reported per layer and not extrapolated.'}
    path=base/'summary.json';atomic_json(path,result)
    return _stage_receipt(job,[path],events=len(cases),mismatches=0)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True,type=Path);args=parser.parse_args()
    job=read_json(args.job)
    try:probe(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'single_layer_graph_probe_error.json',
                    {'identity':job.get('identity'),'stage':job.get('stage'),'error_type':type(exc).__name__,
                     'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
