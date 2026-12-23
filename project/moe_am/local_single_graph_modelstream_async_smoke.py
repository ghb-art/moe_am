"""Guarded same-model-stream asynchronous ID delivery smoke, never a benchmark.

Graphs are captured on an idle side stream, then replayed only on the native
model stream. Two real requests exercise eight decode tokens each; there is no
claim of 80k Graph parity until a separately guarded full audit is performed.
"""
from __future__ import annotations
import argparse
import json
import resource
import sys
from pathlib import Path
import time
from .common import BusinessBusy,atomic_json,check_lease,now,read_json
from .five_core_prepare import TIMING_IDS
from .local_single_benchmark import _inputs,_diagnostic_callback,_stage_receipt
from .local_single_graph_serial_pinned_benchmark import REQUIRED_SOURCES as PRIOR_SOURCES,validate_priors
from .local_single_graph_live_smoke import memory
from .local_single_pipeline import PRIOR,REVISION,budget,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_graph_modelstream_async_smoke_v1')
STAGE='modelstream_async_smoke'
EXTRA=frozenset({'moe_am/local_single_graph_modelstream_async.py',
 'moe_am/local_single_graph_modelstream_async_smoke.py','tests/test_local_single_graph_modelstream_async.py',
 'tests/test_local_single_graph_modelstream_async_smoke.py'})
REQUIRED_SOURCES=PRIOR_SOURCES | EXTRA


def memlock_observation():
    limits=resource.getrlimit(resource.RLIMIT_MEMLOCK)
    try:
        lines=Path('/proc/self/status').read_text().splitlines()
        vmlck=next((line for line in lines if line.startswith('VmLck:')),None)
    except OSError:
        vmlck=None
    return {'rlimit_memlock_bytes':list(limits),'proc_vmlck':vmlck,
            'note':'VmLck may not account for CUDA pinned allocations; allocator stats are reported separately.'}


def trial(model,tokenizer,spec,modules,graphs,coordinates,record,prompt,meta,extra,model_stream,lease):
    import contextlib
    import queue
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    from .five_core_live import SerialMethodObserver
    from .local_cross_layer_request import _text_sha
    from .history_live_clock import GPUClockProbe,clock_origin_bounds,deadline_delta,take_cuda_anchor
    from .local_single_graph_live import REASONS
    from .local_single_graph_modelstream_async import ModelStreamAsyncDelivery,model_stream_observer_class
    from .local_single_graph_serial import SerialOrigin,SerialGraphRequest
    from .local_single_pinned_delivery import _host_pinned_stats

    rid=str(record['id']);consumer_sink=queue.SimpleQueue()
    def consume(metadata,ids):
        # This is the specified CPU consumer: publication into a thread-safe
        # queue is complete before the delivery records CPU-ready time.
        consumer_sink.put((metadata['step'],metadata['layer'],tuple(ids)))
    if any(g.schedule.step is not None or g.current or g.delivery is not None for g in graphs.values()):
        raise RuntimeError('Previous request graph state has not completed')
    before=memory(torch);host_before=_host_pinned_stats(torch);lock_before=memlock_observation()
    delivery=None;probe=None;intermediate=[];predictor=None
    start=time.perf_counter_ns()
    try:
        delivery=ModelStreamAsyncDelivery(torch,model_stream,consumer=consume,max_steps=8)
        after_slots=memory(torch);host_after=_host_pinned_stats(torch);lock_after=memlock_observation()
        for graph in graphs.values():graph.delivery=delivery
        ids=tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
        if ids!=record['input_ids'] or _text_sha(prompt)!=record['text_sha256']:
            raise ValueError('Actual input identity differs from saved trace')
        tensor=torch.tensor([ids],dtype=torch.long,device=input_device(model))
        reset_request_state(model);torch.manual_seed(17)
        origin=SerialOrigin()
        with torch.inference_mode():
            predictor=SerialGraphRequest(graphs,coordinates,record,torch,model_stream,origin)
        Observer=model_stream_observer_class(SerialMethodObserver,origin,len(ids))
        observer=Observer(model,spec,modules,'local_first',predictor,lease,trigger='E0',
                          expected_trace=record,expected_embeddings=extra['embeddings'],verify_inputs=True)
        first=take_cuda_anchor(torch,model_stream)
        probe=GPUClockProbe(torch,torch.device(model_stream.device),interval_seconds=.05);probe.start()
        with torch.inference_mode(),contextlib.ExitStack() as stack:
            stack.enter_context(observer)
            output=model.generate(input_ids=tensor,attention_mask=torch.ones_like(tensor),
                                  generation_config=generation_config(model,9))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            model_stream.synchronize()
        results,stats=delivery.finish()
        if delivery.worker.is_alive():raise RuntimeError('Consumer thread did not exit after drain')
        intermediate=probe.close();probe_error=probe.error;probe=None
        last=take_cuda_anchor(torch,model_stream)
        try:
            if probe_error is not None:raise RuntimeError('clock probe failed: '+repr(probe_error))
            calibration=clock_origin_bounds(first,last,intermediate=intermediate)
        except (ValueError,RuntimeError) as exc:
            calibration={'valid':False,'failure_reason':type(exc).__name__+': '+str(exc)}
        expected={(t,l) for t in range(8) for l in range(2,27)}
        actual={(r['step'],r['layer']) for r in results}
        if (generated!=meta['generated_token_ids'][:9] or observer.calls!=len(generated) or
                len(generated)!=9 or observer.cache_checks!=8 or observer.prediction_count!=200 or
                observer.target_count!=200 or actual!=expected or len(results)!=200 or
                stats['submitted']!=200 or stats['completed']!=200 or stats['pending']!=0 or
                stats['failed_events']!=0 or not delivery.closed):
            raise RuntimeError('Native decoding, cache, submission or consumer coverage differs')
        observed=torch.cat(observer.input_ids).cpu().tolist()
        if observed!=generated[:-1]:raise RuntimeError('Actual consumed decode IDs differ')
        wanted={k:8*(27 if k in ('a','ffn') else 26) for k in observer.smoke_checks}
        if observer.smoke_checks!=wanted or observer.embedding_checks!=8:
            raise RuntimeError('Native branch, router or embedding checks incomplete')
        if observer.boundary_counts!={k:200 for k in observer.boundary_counts}:
            raise RuntimeError('Native hook boundaries incomplete')
        consumed=[]
        while not consumer_sink.empty():consumed.append(consumer_sink.get_nowait())
        if len(consumed)!=200 or {(t,l) for t,l,_ in consumed}!=expected:
            raise RuntimeError('CPU consumer queue publication incomplete')
        consumed_map={(t,l):list(v) for t,l,v in consumed}
        differences=[];counts={'events':0,'mismatches':0}
        callback=_diagnostic_callback(rid,8,differences,counts);events=[];snapshot_bytes=0
        for row in results:
            key=(row['step'],row['layer']);snap=row['snapshot']
            if consumed_map[key]!=row['ids'] or not isinstance(snap,dict):
                raise RuntimeError('CPU consumer or diagnostic snapshot differs')
            snapshot_bytes+=sum(x.numel()*x.element_size() for x in snap.values())
            area,index,reason,count=(int(snap[k].item()) for k in ('area','index','reason','valid_candidates'))
            if area==0:
                candidate_id,candidate_step=coordinates[index]
                candidate={'request_id':candidate_id,'decode_step':candidate_step}
            elif area==1:candidate={'request_id':rid,'decode_step':index}
            elif area==-1:candidate=None
            else:raise ValueError('Unexpected historical candidate area')
            if reason not in REASONS:raise ValueError('Unexpected graph fallback reason')
            value={'ids':row['ids'],'state':snap['state'],'candidate':candidate,
                'fallback_reason':REASONS[reason],'raw_candidates':row['raw_candidates'],'valid_candidates':count}
            callback(row['step'],row['layer'],'first',value)
            boundary=observer.deadline_markers.get(key,{})
            if set(boundary)!={'first_trigger','target_gate_entry'}:
                raise RuntimeError('Native Gate deadline marker is missing')
            deadline=deadline_delta(first,boundary['target_gate_entry'],calibration,row['cpu_result_ready_ns'])
            events.append({'request_id':rid,'decode_step':key[0],'target_layer':key[1],
                'ids':row['ids'],'cpu_id_ready_ns':row['cpu_result_ready_ns'],
                'enqueue_ns':row['enqueued_ns'],'worker_start_ns':row['worker_started_ns'],
                'queue_wait_ns':row['queue_wait_ns'],'gate_entry_deadline':deadline})
        if counts!={'events':200,'mismatches':0} or callback.seen!=set(callback.reference):
            raise ValueError('Graph candidate/state/Top6 mismatch: '+json.dumps(differences[:4]))
        if any(g.schedule.completed!=8 or g.schedule.step is not None or g.current for g in graphs.values()):
            raise RuntimeError('Token publication or request cutoff incomplete')
        snapshot_memory=memory(torch)
        # Diagnostic snapshots and the old per-request pool must not remain
        # referenced by the 25 graphs when the next request allocates slots.
        for graph in graphs.values():graph.delivery=None
        delivery.results.clear();results.clear()
        del row,snap,value
        import gc
        gc.collect()
        after_release=memory(torch)
        text=tokenizer.decode(generated,skip_special_tokens=True)
        return {'request_id':rid,'events':200,'native_checks':observer.smoke_checks,
            'hook_boundary_counts':observer.boundary_counts,'cache_checks':observer.cache_checks,
            'token_ids_equal':True,'consumer_sink_publications':len(consumed),
            'prediction_counts':counts,'reference_sha256':callback.source_sha,'events_detail':events,
            'delivery':stats,'slot_is_pinned':delivery.slots.is_pinned(),
            'pinned_allocator_before':host_before,'pinned_allocator_after':host_after,
            'memlock_before':lock_before,'memlock_after':lock_after,
            'memory_before':before,'memory_after_slots':after_slots,
            'memory_with_diagnostic_snapshots':snapshot_memory,'memory_after_snapshot_release':after_release,
            'memory_release_note':'After-snapshot measurement still retains this request\'s pinned slot until trial returns.',
            'request_graph_delivery_detached':all(g.delivery is None for g in graphs.values()),
            'diagnostic_snapshot_logical_bytes':snapshot_bytes,'clock_calibration':calibration,
            'request_diagnostic_wall_ms':(time.perf_counter_ns()-start)/1e6,
            'output_text_sha256':_text_sha(text),'prediction_ids_are_submission_tickets':True}
    except BaseException as original:
        errors=[]
        if predictor is not None:
            try:predictor.poison()
            except BaseException as exc:errors.append(exc)
        try:model_stream.synchronize()
        except BaseException as exc:errors.append(exc)
        if delivery is not None and not delivery.closed:
            try:delivery.finish()
            except BaseException as exc:errors.append(exc)
        if delivery is not None and delivery.worker.is_alive():
            errors.append(RuntimeError('CPU ID consumer thread remains alive; request is poisoned'))
        if probe is not None:
            try:probe.close()
            except BaseException as exc:errors.append(exc)
        if errors:
            original.add_note('Async smoke cleanup errors: '+repr(errors));raise original from errors[0]
        raise


def _run(job):
    if (job.get('stage')!=STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected independent guarded serial graph smoke')
    config=read_json(job['run_config_path']);verify(config,ROOT)
    if config.get('identity')!=job.get('identity') or not REQUIRED_SOURCES.issubset(config['sources']):
        raise ValueError('Serial graph source identity incomplete')
    _,execution,_,_=validate_config(config['config']);check_lease(job['lease_path']);budget(64<<20,execution=execution)
    prior=validate_priors(config)
    from .local_single_incremental_async import configure_private_cache,cache_inventory
    cache,before_cache=configure_private_cache(ROOT)
    import torch
    from .history_capture_v2 import validate_architecture
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .history_live_b import _device_map
    from .five_core_live import assemble_input,_load_diagnostic,run_trial
    from . import five_core_live as live
    from .local_single_final_adapter import FinalHistory
    from .local_single_graph_modelstream_async import AsyncModelStreamGraph
    from .local_single_pinned_delivery import _host_pinned_stats
    from .local_single_graph_serial import SerialOrigin,SerialGraphRequest,bind_graphs_to_model_stream,origin_observer_class
    from .local_single_no_clone_v2 import audit_model_v2

    records,gate,manifest,prompts,items,binding,precision,settings=_inputs(dict(job,stage='smoke'))
    start=time.perf_counter_ns()
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
                                         'revision':REVISION,'lease_path':job['lease_path']})
    if proof!=manifest['model_proof']:raise ValueError('Native model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    source_review,_=audit_model_v2(model,spec,modules,revision=REVISION,torch=torch)
    load_ms=(time.perf_counter_ns()-start)/1e6
    torch.cuda.synchronize();before=memory(torch)
    model_stream=torch.cuda.current_stream(device=gate.device)
    capture_stream=torch.cuda.Stream(device=gate.device);capture_stream.wait_stream(model_stream)
    start=time.perf_counter_ns()
    graphs={};captures=[]
    original_observer=live.SerialMethodObserver
    delivery=None
    try:
        with torch.cuda.stream(capture_stream):
            history=FinalHistory(records,gate,layers=tuple(range(2,27)),capacity=64,
                                 lease_path=job['lease_path'],backend='triton')
            setup=torch.cuda.Event(enable_timing=False);setup.record(capture_stream)
        capture_stream.synchronize();after_history=memory(torch)
        byid={str(r['id']):r for r in records};first=byid[TIMING_IDS[0]]

        with torch.inference_mode():
            for layer in range(2,27):
                check_lease(job['lease_path']);budget(2<<20,execution=execution)
                if torch.cuda.mem_get_info(0)[0]<(1<<30):raise RuntimeError('Graph capture stopped at 1 GiB reserve')
                graph=AsyncModelStreamGraph(history.index,gate,layer,stream=capture_stream,setup_ready=setup,capacity=64,delivery=None,diagnostic=True)
                graph.reset_request(str(first['id']),str(first['document_group']))
                captures.append({'layer':layer,**graph.capture()});graphs[layer]=graph
        ownership=bind_graphs_to_model_stream(graphs,capture_stream,model_stream)
        after_graphs=memory(torch);build_ms=(time.perf_counter_ns()-start)/1e6
        reports=[]
        for rid in TIMING_IDS[:2]:
            check_lease(job['lease_path']);budget(4<<20,execution=execution)
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            record,extra=_load_diagnostic(items[rid],plain,PRIOR)
            report=trial(model,tokenizer,spec,modules,graphs,history.index.coordinates,record,
                prompts[rid]['prompt'],meta,extra,model_stream,job['lease_path'])
            reports.append(report)
            del record,extra
        model_stream.synchronize()
    except BaseException as original:
        for graph in graphs.values():graph.poisoned=True;graph.schedule.poison()
        errors=[]
        for stream in (model_stream,capture_stream):
            try:stream.synchronize()
            except BaseException as exc:errors.append(exc)
        if delivery is not None and not delivery.inflight and not delivery.drain_failed:
            try:delivery.close()
            except BaseException as exc:errors.append(exc)
        if errors:raise original from errors[0]
        raise
    finally:
        live.SerialMethodObserver=original_observer
    if len(reports)!=2 or any(r['events']!=200 for r in reports):
        raise ValueError('Expected two requests and 400 asynchronous deliveries')
    result={'passed':True,'method':'model_stream_graph_async_cpu_delivery',
        'requests':reports,'real_requests':2,'real_decode_tokens':16,'prediction_events':400,
        'prediction_mismatches':0,'capture_to_model_stream':ownership,'model_source_review':source_review,
        'prior_graph_evidence':prior,'model_proof':proof,'model_device_map':_device_map(model),
        'model_load_ms':load_ms,'history_build_and_capture_ms':build_ms,'source':binding,
        'precision':precision,'precision_settings':settings,'immutable_history_bytes':history.offline_bytes,
        'graph_arena_unique_bytes':sum(c['arena_unique_storage_bytes'] for c in captures),
        'capture_metrics':captures,'memory_before_history':before,'memory_after_history':after_history,
        'memory_after_all_graphs':after_graphs,'memory_after_smoke':memory(torch),'allocator_cache_cleared':False,
        'compiler_cache_before':before_cache,'compiler_cache_after':cache_inventory(cache,with_sha=True),
        'capture_peak_scope':'Per-layer capture peaks are individual intervals, not global peak.',
        'consumer':'CPU list produced only after per-event D2H completion; request includes full consumer drain.',
        'clock_scope':'Clock probe uses a separate calibration stream, not a prediction stream.',
        'scope':'Two requests, eight decode steps, 25 layers; diagnostic snapshot copies and native checks.',
        'timing_warning':'Diagnostic synchronizations, clock probe and snapshot copies prevent performance claims.'}
    base=ROOT/STAGE;base.mkdir(parents=True,exist_ok=True);path=base/'summary.json';atomic_json(path,result)
    return _stage_receipt(job,[path],requests=2,decode_tokens=16,events=400,mismatches=0)


def run(job):
    try:
        return _run(job)
    except BaseException as original:
        # Covers partial CUDA initialization, weight loading and _inputs too;
        # never initialize CUDA solely to clean up an early validation failure.
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize()
            except BaseException as drain:
                original.add_note('CUDA initialization cleanup could not synchronize: '+repr(drain))
                raise original from drain
        raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True)
    job=read_json(parser.parse_args().job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'modelstream_async_smoke_error.json',{'stage':job.get('stage'),
            'identity':job.get('identity'),'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
