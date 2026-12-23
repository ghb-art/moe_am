"""Guarded 25-layer graph adapter: two real DeepSeek requests, eight decodes.

Diagnostic-only: history projection/capture and native snapshot verification
are measured and reported separately. This is not a performance benchmark.
"""
from __future__ import annotations
import argparse
import contextlib
import json
from pathlib import Path
import time

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .five_core_prepare import TIMING_IDS
from .local_single_benchmark import _inputs, _stage_receipt, _diagnostic_callback
from .local_single_graph_probe import REQUIRED_SOURCES as GRAPH_SOURCES
from .local_single_incremental_async import cache_inventory, _rows, _summary
from .local_single_pipeline import PRIOR, REVISION, budget, check_worker_receipt, validate_config, verify

ROOT=Path('/opt/moe/data/results/local_single_graph_live_smoke_v1')
GRAPH_ROOT=Path('/opt/moe/data/results/local_single_graph_probe_v3')
STAGE='graph_live_smoke'
EXTRA=frozenset({'moe_am/local_single_graph_live.py','moe_am/local_single_graph_live_smoke.py',
    'tests/test_local_single_graph_live.py','tests/test_local_single_graph_live_smoke.py'})
REQUIRED_SOURCES=GRAPH_SOURCES | EXTRA | frozenset({'moe_am/local_single_packet.py',
    'moe_am/local_single_no_clone.py','moe_am/local_single_no_clone_v2.py',
    'moe_am/local_single_no_clone_smoke.py'})


def validate_graph_reference(config):
    old=read_json(GRAPH_ROOT/'run_config.json');verify(old,GRAPH_ROOT)
    receipt=check_worker_receipt(GRAPH_ROOT,'single_layer_graph_probe',old['identity'])
    summary=GRAPH_ROOT/'single_layer_graph_probe/summary.json';data=read_json(summary)
    if (data.get('passed') is not True or data.get('layers')!=[2,14,26]
            or data.get('real_events')!=384 or data.get('synthetic_events')!=18
            or data.get('mismatches')!=0 or data.get('cross_stream_pending_event_noncontiguous_fixture') is not True):
        raise ValueError('Single-layer graph prerequisite has not passed')
    for path in (GRAPH_ROOT/'run_config.json',receipt,summary):
        if config.get('inputs',{}).get(str(path))!=sha_file(path):
            raise ValueError('Single-layer graph prerequisite is not SHA bound')
    for name,digest in old['sources'].items():
        if config.get('sources',{}).get(name)!=digest:raise ValueError('Graph prerequisite source differs: '+name)
    return {'identity':old['identity'],'receipt_sha256':sha_file(receipt),'summary_sha256':sha_file(summary)}


def memory(torch):
    from .five_core_live import _rss
    return {'allocated':torch.cuda.memory_allocated(0),'reserved':torch.cuda.memory_reserved(0),
            'peak_allocated':torch.cuda.max_memory_allocated(0),'peak_reserved':torch.cuda.max_memory_reserved(0),
            'free_device':torch.cuda.mem_get_info(0)[0], 'process_cpu_memory':_rss()}


def cleanup_failed_request(actor,graph_request,streams,original):
    """Try every cleanup action; never replace the triggering exception."""
    cleanup_errors=[]
    if actor is not None and not actor.closed:
        try:
            with actor.lock:
                if actor.error is None:actor.error=original
            actor.finish()
        except BaseException as exc:cleanup_errors.append(exc)
    if graph_request is not None:
        try:graph_request.poison()
        except BaseException as exc:cleanup_errors.append(exc)
    drain=[]
    for owned in streams:
        try:owned.synchronize()
        except BaseException as exc:drain.append(exc)
    for exc in cleanup_errors:original.add_note('Request cleanup also failed: '+repr(exc))
    if drain:raise original from drain[0]


def run_trial(model,tokenizer,spec,modules,graphs,index,record,prompt,meta,lease,stream,source_sha):
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    from .five_core_live import SerialMethodObserver
    from .history_live_clock import GPUClockProbe,clock_origin_bounds,take_cuda_anchor
    from .local_single_graph_live import GraphLiveRequest,PacketLedger,graph_observer_class,make_graph_actor
    from .local_single_no_clone_smoke import _diagnostic_owner
    from .local_single_async import SingleDecodeObserver
    from .local_cross_layer_request import _text_sha

    check_lease(lease);counts={'events':0,'mismatches':0};differences=[]
    callback=_diagnostic_callback(record['id'],8,differences,counts)
    model_stream=torch.cuda.current_stream();producer_handle=int(model_stream.cuda_stream)
    Observer=graph_observer_class()
    class BoundObserver(Observer):
        def __init__(self):
            super().__init__(model,spec,modules,actor,target_layers=tuple(range(2,27)),
                prediction_stream=stream,revision=REVISION,lease_path=lease,
                diagnostic_source_sha256=source_sha,audit_snapshots=True,ledger=ledger)
            self._diagnostic_authorized=False
        def _pre(self,module,args,kwargs):
            if self.calls==0 and not self._diagnostic_authorized:
                self.authorize_readonly_diagnostic(_diagnostic_owner(self));self._diagnostic_authorized=True
            return super()._pre(module,args,kwargs)
    actor=None;clock=None;graph_request=None
    started=time.perf_counter_ns(); error=None;anchors=[];generated=None;results=None;queue_stats=None
    try:
        graph_request=GraphLiveRequest(graphs,index.coordinates,record['id'],record['document_group'],
                                       audit_callback=callback,execution_context=torch.inference_mode)
        # Arena reset and actor work are enqueued on the same stream.
        ledger=PacketLedger(record['id'],producer_handle)
        actor=make_graph_actor(graph_request,stream,ledger,lease_path=lease,max_pending_bytes=1<<30,max_messages=32768)
        observer=BoundObserver()
        native=SerialMethodObserver(model,spec,modules,'pure',None,lease,expected_trace=record,verify_inputs=True)
        first=take_cuda_anchor(torch,model_stream)
        clock=GPUClockProbe(torch,torch.device('cuda:0'),interval_seconds=0.05);clock.start()
        ids=tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
        if ids!=record['input_ids'] or _text_sha(prompt)!=record['text_sha256']:
            raise ValueError('Actual request token or text differs from frozen data')
        inputs=torch.tensor([ids],dtype=torch.long,device=input_device(model));reset_request_state(model)
        torch.manual_seed(17)
        with torch.inference_mode(),contextlib.ExitStack() as stack:
            stack.enter_context(observer);stack.enter_context(native)
            output=model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                generation_config=generation_config(model,9))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            model_stream.synchronize()
        results,queue_stats=actor.finish()
        queue_stats['retained_snapshot_accounting_upper_bound_bytes']=queue_stats.pop('retained_snapshot_bytes')
        queue_stats['max_pending_and_retained_accounting_bound_bytes']=queue_stats.pop('max_pending_and_retained_bytes')
        # Complete graph staged writes and source lifetime before next request.
        stream.synchronize()
    except BaseException as exc:
        error=exc
        cleanup_failed_request(actor,graph_request,(model_stream,stream),exc)
        raise
    finally:
        if clock is not None:
            try:anchors=clock.close()
            except BaseException as close_error:
                if error is None:raise
                error.add_note('GPU clock cleanup also failed: '+repr(close_error))
    last=take_cuda_anchor(torch,model_stream);calibration=clock_origin_bounds(first,last,intermediate=anchors)
    if generated!=meta['generated_token_ids'][:9] or observer.calls!=len(generated) or len(generated)!=9:
        raise ValueError('Real greedy generation or natural decode count differs')
    steps=len(generated)-1
    expected={(t,l) for t in range(8) for l in range(2,27)}
    if (steps!=8 or len(results)!=200 or len(observer.boundaries)!=200
            or callback.seen!=set(callback.reference) or counts['events']!=200 or counts['mismatches']):
        raise ValueError('Exact 200-event Graph reference comparison failed: '+json.dumps(differences[:4]))
    wanted={k:steps*(27 if k in ('a','ffn') else 26) for k in native.smoke_checks}
    if native.smoke_checks!=wanted:raise ValueError('Native branch/residual/router diagnostic incomplete')
    consumed=torch.cat(native.input_ids).cpu().tolist() if native.input_ids else []
    if consumed!=generated[:-1]:raise ValueError('Real single-token decode IDs differ')
    snapshot=observer.verify_snapshots_after_drain()
    if not snapshot['passed'] or snapshot['snapshots']!=616:
        raise ValueError('Actual forward no-clone snapshot check failed')
    packet_proof=ledger.complete()
    if packet_proof['by_kind']!={'begin':8,'predict':200,'finish':8}:
        raise ValueError('Authentic model hook packet coverage incomplete')
    if any(g.schedule.completed!=8 or g.schedule.step is not None for g in graphs.values()):
        raise ValueError('Graph published cutoff or token state differs')
    rows=_rows(record['id'],'graph_async',0,results,observer.boundaries,first,calibration,details_audited=True)
    summary={'request_id':record['id'],'decode_steps':steps,'prediction_events':counts,
        'generated_token_ids':generated,'expected_token_ids_match':True,'native_checks':native.smoke_checks,
        'snapshot':snapshot,'observer_source':observer.source_receipt,'packet_provenance':packet_proof,
        'queue':queue_stats,'deadline_main':_summary([x for x in rows if x['scope']=='main']),
        'clock_valid':calibration['valid'],'clock_failure_reason':calibration['failure_reason'],
        'cpu_consumer':True,'actor_drained':not actor.worker.is_alive(),'prediction_stream_drained':True,
        'whole_diagnostic_request_ms':(time.perf_counter_ns()-started)/1e6,
        'note':'Diagnostic copies and reference comparisons are included; not a performance result.'}
    observer.audit_pairs.clear();observer.actor=None;observer.prediction_stream=None
    return summary,rows


def run(job):
    if (job.get('stage')!=STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected the independently guarded 25-layer Graph live smoke')
    config=read_json(job['run_config_path']);verify(config,ROOT)
    if config.get('identity')!=job.get('identity') or not REQUIRED_SOURCES.issubset(config['sources']):
        raise ValueError('Graph live worker source identity differs')
    _,execution,_,_=validate_config(config['config']);check_lease(job['lease_path']);budget(64<<20,execution=execution)
    prior=validate_graph_reference(config)
    from .local_single_incremental_async import configure_private_cache
    cache,before_cache=configure_private_cache(ROOT)
    import torch
    from .history_capture_v2 import validate_architecture
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .history_live_b import _device_map
    from .five_core_live import assemble_input,_load_diagnostic
    from .local_single_final_adapter import FinalHistory
    from .local_single_graph import SingleLayerGraph
    records,gate,manifest,prompts,items,binding,precision,settings=_inputs(dict(job,stage='smoke'))
    start=time.perf_counter_ns()
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
                                         'revision':REVISION,'lease_path':job['lease_path']})
    if proof!=manifest['model_proof']:raise ValueError('Native checkpoint proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    model_load_ms=(time.perf_counter_ns()-start)/1e6
    torch.cuda.synchronize();before=memory(torch)
    stream=torch.cuda.Stream(device=gate.device)
    stream.wait_stream(torch.cuda.current_stream(device=gate.device))
    start=time.perf_counter_ns()
    with torch.cuda.stream(stream):
        history=FinalHistory(records,gate,layers=tuple(range(2,27)),capacity=64,
                             lease_path=job['lease_path'],backend='triton')
        setup=torch.cuda.Event(enable_timing=False);setup.record(stream)
    stream.synchronize();after_history=memory(torch)
    byid={str(r['id']):r for r in records};first=byid[TIMING_IDS[0]]
    graphs={};captures=[]
    try:
        with torch.inference_mode():
            for layer in range(2,27):
                check_lease(job['lease_path']);budget(2<<20,execution=execution)
                if torch.cuda.mem_get_info(0)[0] < (1<<30):raise RuntimeError('Graph allocation stopped at 1 GiB GPU safety reserve')
                graph=SingleLayerGraph(history.index,gate,layer,stream=stream,setup_ready=setup,capacity=64)
                graph.reset_request(str(first['id']),str(first['document_group']))
                captures.append({'layer':layer,**graph.capture()});graphs[layer]=graph
        stream.synchronize();after_graphs=memory(torch)
        history_build_and_capture_ms=(time.perf_counter_ns()-start)/1e6
        rows=[];events=[]
        for rid in TIMING_IDS[:2]:
            check_lease(job['lease_path']);budget(2<<20,execution=execution)
            meta=read_json(items[rid]['metadata_path'])
            plain=assemble_input(prompts[rid],items[rid],meta)
            record,_=_load_diagnostic(items[rid],plain,PRIOR)
            # Each prior request has already drained the actor and stream.
            row,event=run_trial(model,tokenizer,spec,modules,graphs,history.index,record,
                                prompts[rid]['prompt'],meta,job['lease_path'],stream,
                                config['sources']['moe_am/five_core_live.py'])
            rows.append(row);events.extend(event)
            if len(rows)==1:
                before_reset=memory(torch)
        if len(rows)!=2 or len(events)!=400:raise ValueError('Two real requests and 400 events required')
        stream.synchronize()
    except BaseException as original:
        # Each request has already stopped its actor. Never reuse a bank after
        # failure; retain tensor references until both streams have drained.
        for graph in graphs.values():graph.poisoned=True;graph.schedule.poison()
        failures=[]
        for owned in (torch.cuda.current_stream(),stream):
            try:owned.synchronize()
            except BaseException as exc:failures.append(exc)
        if failures:raise original from failures[0]
        raise
    final_memory=memory(torch)
    summary={'passed':True,'method':'single_layer_graphs_packet_actor','model_revision':REVISION,
        'requests':rows,'events':events,'real_requests':2,'real_decode_tokens':16,
        'prediction_events':400,'prediction_mismatches':0,'trace_probe_reference':prior,
        'model_proof':proof,'model_load_ms':model_load_ms,'model_device_map':_device_map(model),
        'precision':precision,'precision_settings':settings,'source':binding,
        'history_build_and_capture_ms':history_build_and_capture_ms,
        'immutable_history_bytes':history.offline_bytes,
        'shared_history_policy':'one FinalHistory index shared by all 25 layer graphs',
        'graph_unique_arena_bytes':sum(x['arena_unique_storage_bytes'] for x in captures),
        'capture_metrics':captures,'memory_before_history':before,'memory_after_history':after_history,
        'memory_after_all_graphs':after_graphs,'memory_after_first_request':before_reset,
        'memory_after_second_request':final_memory,
        'capture_peak_allocated_bytes':max(x['after']['peak_allocated'] for x in captures),
        'capture_peak_reserved_bytes':max(x['after']['peak_reserved'] for x in captures),
        'peak_measurement_scope':'Capture resets CUDA peak counters separately for each layer; listed capture peak is the maximum of those intervals, not a continuous process lifetime peak.',
        'allocator_cache_cleared':False,'compiler_cache_before':before_cache,'compiler_cache_after':cache_inventory(cache,with_sha=True),
        'consumer':'CPU IDs; packet actor joined and prediction stream synchronized before reset',
        'provenance':'Packet identity registered only by audited source norm/root pre/post hooks on pinned producer stream',
        'timing_warning':'Snapshot and 400 reference checks make this a correctness smoke, not performance timing.'}
    base=ROOT/STAGE;base.mkdir(parents=True,exist_ok=True);path=base/'summary.json';atomic_json(path,summary)
    return _stage_receipt(job,[path],real_requests=2,decode_tokens=16,prediction_events=400,prediction_mismatches=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    job=read_json(parser.parse_args().job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'graph_live_smoke_error.json',{'stage':job.get('stage'),
            'identity':job.get('identity'),'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
