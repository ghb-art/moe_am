"""Guarded 25-layer pinned-ID serial Graph correctness smoke, never a benchmark.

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
from .local_single_graph_serial_benchmark import REQUIRED_SOURCES as PRIOR_SOURCES,validate_priors
from .local_single_graph_live_smoke import memory
from .local_single_pipeline import PRIOR,REVISION,budget,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_graph_serial_pinned_smoke_v1')
STAGE='serial_graph_pinned_smoke'
EXTRA=frozenset({'moe_am/local_single_graph_serial_pinned.py','moe_am/local_single_graph_serial_pinned_smoke.py',
                 'moe_am/local_single_pinned_delivery.py','tests/test_local_single_graph_serial_pinned.py',
                 'tests/test_local_single_graph_serial_pinned_smoke.py'})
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
    from .local_single_graph_serial_pinned import PinnedSerialLayerGraph,SharedPinnedIds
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
        pinned_before=_host_pinned_stats(torch)
        before_slot=memory(torch)
        memlock_before=memlock_observation()
        delivery=SharedPinnedIds(torch,model_stream)
        pinned_after_slot=_host_pinned_stats(torch)
        after_slot=memory(torch)
        memlock_after=memlock_observation()
        with torch.inference_mode():
            for layer in range(2,27):
                check_lease(job['lease_path']);budget(2<<20,execution=execution)
                if torch.cuda.mem_get_info(0)[0]<(1<<30):raise RuntimeError('Graph capture stopped at 1 GiB reserve')
                graph=PinnedSerialLayerGraph(history.index,gate,layer,stream=capture_stream,setup_ready=setup,capacity=64,delivery=delivery)
                graph.reset_request(str(first['id']),str(first['document_group']))
                captures.append({'layer':layer,**graph.capture()});graphs[layer]=graph
        ownership=bind_graphs_to_model_stream(graphs,capture_stream,model_stream)
        after_graphs=memory(torch);build_ms=(time.perf_counter_ns()-start)/1e6
        origin=SerialOrigin();live.SerialMethodObserver=origin_observer_class(original_observer,origin)
        reports=[]
        for rid in TIMING_IDS[:2]:
            check_lease(job['lease_path']);budget(2<<20,execution=execution)
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            record,extra=_load_diagnostic(items[rid],plain,PRIOR)
            counts={'events':0,'mismatches':0};differences=[]
            callback=_diagnostic_callback(rid,8,differences,counts)
            predictor=SerialGraphRequest(graphs,history.index.coordinates,record,torch,model_stream,origin,
                                         audit_callback=callback)
            summary,events,tokens=run_trial(model,tokenizer,spec,modules,predictor,record,prompts[rid]['prompt'],
                meta,'local_first',job['lease_path'],maximum=9,verify=True,
                probabilities=extra['probabilities'],embeddings=extra['embeddings'],probability_probe=True)
            model_stream.synchronize()
            if (summary['real_decode_forwards']!=8 or summary['prediction_calls']!=200 or
                    not summary['token_ids_equal'] or counts['events']!=200 or counts['mismatches']!=0
                    or callback.seen!=set(callback.reference) or len(events)!=200 or len(tokens)!=8
                    or any(g.schedule.completed!=8 or g.schedule.step is not None or g.current for g in graphs.values())):
                raise ValueError('Serial Graph native/causal/reference smoke mismatch: '+json.dumps(differences[:4]))
            reports.append({'request_id':rid,'native_checks':summary['bitwise_native_checks'],
                'prediction_counts':counts,'token_ids_equal':summary['token_ids_equal'],
                'hook_boundary_counts':summary['hook_boundary_counts'],
                'reference_sha256':callback.source_sha,'decode_steps':8,'events':200,
                'completed_cutoff_all_layers':8})
            del predictor,record,extra
        model_stream.synchronize()
        delivery.close()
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
    if len(reports)!=2 or delivery.delivered!=400 or not delivery.closed or delivery.poisoned:
        raise ValueError('Expected two real requests and 400 completed pinned CPU deliveries')
    result={'passed':True,'method':'serial_graph_shared_pinned_ids_model_stream','requests':reports,'real_requests':2,
        'real_decode_tokens':16,'prediction_events':400,'prediction_mismatches':0,
        'per_token_cutoff_checked':True,'capture_to_model_stream':ownership,'model_source_review':source_review,
        'prior_graph_evidence':prior,'pinned_slot_logical_bytes':48,'pinned_slot_count':1,
        'pinned_allocator_before':pinned_before,'pinned_allocator_after_allocation':pinned_after_slot,
        'pinned_allocator_after_smoke':_host_pinned_stats(torch),'pinned_slot_is_pinned':delivery.slot.is_pinned(),
        'pinned_delivery_completed':delivery.delivered,'pinned_delivery_closed':delivery.closed,
        'memlock_before':memlock_before,'memlock_after_allocation':memlock_after,
        'memory_before_pinned_slot':before_slot,'memory_after_pinned_slot':after_slot,'model_proof':proof,'model_device_map':_device_map(model),
        'model_load_ms':load_ms,'history_build_and_capture_ms':build_ms,'source':binding,
        'precision':precision,'precision_settings':settings,'immutable_history_bytes':history.offline_bytes,
        'graph_arena_unique_bytes':sum(c['arena_unique_storage_bytes'] for c in captures),'capture_metrics':captures,
        'memory_before_history':before,'memory_after_history':after_history,'memory_after_all_graphs':after_graphs,
        'memory_after_smoke':memory(torch),'allocator_cache_cleared':False,
        'compiler_cache_before':before_cache,'compiler_cache_after':cache_inventory(cache,with_sha=True),
        'capture_peak_scope':'Each capture resets peak counters; per-layer peaks are capture interval values.',
        'consumer':'CPU expert IDs ready before native forward continues; not an async deadline measurement',
        'scope':'Pinned delivery checked on two requests, eight decode steps and 25 layers; full pinned 80k parity not performed.',
        'timing_warning':'Diagnostic native checks and scalar audits run in smoke; no performance claim.'}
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
        atomic_json(Path(job['output_dir'])/'serial_graph_pinned_smoke_error.json',{'stage':job.get('stage'),
            'identity':job.get('identity'),'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
