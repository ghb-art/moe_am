"""Guarded pure/CPU-async local prediction with post-forward GPU calibration.

CPU prediction consumes real CUDA branch snapshots over an explicit transfer
stream, then uses only CPU FP32 projection/search and CPU native-order Gate.
It never feeds predictions into the native model. Smoke calibration replays
sealed predictions on the independent GPU Gate only *after* model completion.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .five_core_live import SerialMethodObserver, _csv, _load_diagnostic, assemble_input
from .five_core_prepare import TIMING_IDS
from .history_live_b import PureDecodeObserver, _device_map
from .local_cross_layer_request import _stop_reason, _text_sha
from .local_single_async_benchmark import _rows, _summary, compare_recorded_predictions
from .local_single_async_report import paired_bootstrap, summarize_events
from .local_single_async_v2 import ReusablePredictionStream
from .local_single_benchmark import (_commit, _inputs, _receipt, _reference, _stage_receipt,
                                     compare_event)
from .local_single_pipeline import PRIOR, REVISION, budget, check_worker_receipt, verify

LAYERS = tuple(range(2,27))
METHODS = ('pure', 'cpu_async')
REQUIRED_SOURCES = frozenset({
    'moe_am/local_single_cpu_benchmark.py','moe_am/local_single_cpu_core.py',
    'moe_am/local_single_cpu_actor.py','moe_am/local_single_async.py',
    'moe_am/local_single_async_v2.py','moe_am/local_single_async_benchmark.py',
    'moe_am/local_single_async_report.py','moe_am/local_single_reference.py',
    'moe_am/local_cross_layer_index.py','moe_am/local_single_benchmark.py',
    'moe_am/history_live_clock.py','moe_am/history_live_hooks.py',
    'moe_am/history_live_queue.py','moe_am/five_core_live.py',
    'moe_am/five_core_evaluation.py','tests/test_local_single_cpu_benchmark.py',
    'tests/test_local_single_cpu_core.py','tests/test_local_single_cpu_actor.py',
})
BARE_ROOT = Path('/opt/moe/data/results/local_single_bare_pure_v1')


def design(rounds=3):
    if type(rounds) is not int or rounds < 3:
        raise ValueError('At least three timing rounds required')
    methods = list(METHODS); random.Random(17).shuffle(methods)
    return [(rid,method,rnd) for rnd in range(rounds) for i,rid in enumerate(TIMING_IDS)
            for method in (methods[(rnd+i)%2:] + methods[:(rnd+i)%2])]


class CaptureCpuPrediction:
    """Smoke-only CPU snapshot; no GPU routing or true future is revealed."""
    def __init__(self, inner):
        self.inner, self.step, self.rows = inner, None, []
        self.inner.profile = True

    def begin_token(self, step):
        self.inner.begin_token(step); self.step = step

    def reveal(self, branch, layer, value):
        self.inner.reveal(branch,layer,value)

    def first(self, layer, z):
        result = self.inner.first(layer,z)
        ready_ns = time.perf_counter_ns()
        # This clone is CPU-only and diagnostic. It is not part of formal
        # timing and the reference GPU cannot affect this already-sealed row.
        self.rows.append({'step':self.step,'layer':layer,'cpu_first_return_ns':ready_ns,
            'ids':list(result['ids']),'state':result['state'].detach().clone(),
            'candidate':result.get('candidate'),'fallback_reason':result.get('fallback_reason'),
            'raw_candidates':result.get('raw_candidates'),'valid_candidates':result.get('valid_candidates'),
            'cpu_profile_ms':result.get('profile')})
        return result

    def finish_token(self):
        self.inner.finish_token(); self.step = None


def _resources(torch):
    import contextlib as _contextlib
    import io
    import numpy as np
    output = io.StringIO()
    with _contextlib.redirect_stdout(output):
        np.show_config()
    try:
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
    except ImportError:
        pools = None
    return {'torch_version':torch.__version__,'torch_threads':torch.get_num_threads(),
        'torch_interop_threads':torch.get_num_interop_threads(),
        'omp_mkl_openblas_environment':{k:os.environ.get(k) for k in
            ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
        'affinity_cpu_count':len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
        'numpy_version':np.__version__,'numpy_build_config':output.getvalue(),
        'actual_threadpools_if_available':pools}


def _rss():
    result={}
    for filename,keys in (('/proc/self/status',('VmRSS','VmHWM')),('/proc/self/smaps_rollup',('Pss',))):
        for line in Path(filename).read_text().splitlines():
            if any(line.startswith(key+':') for key in keys):
                result[line.split(':')[0]+'_bytes']=int(line.split()[1])*1024
    return result


def _history_bytes(history):
    """Size each unique NumPy backing buffer once, excluding source traces."""
    seen, total = set(), 0
    for columns in history.keys.values():
        for group in columns.values():
            for value in group if isinstance(group,tuple) else (group,):
                owner=value
                while getattr(owner,'base',None) is not None and hasattr(owner.base,'nbytes'):
                    owner=owner.base
                ident=id(owner)
                if ident not in seen:
                    seen.add(ident); total+=int(owner.nbytes)
    return total


def request_equal_layer_metrics(trials, layers=LAYERS):
    """Keep native GPU timeline and CPU worker/queue times separate."""
    output=[]
    for layer in layers:
        by_request={}
        for trial in trials:
            values=[e for e in trial['events'] if e['decode_step']>0 and e['target_layer']==layer]
            if not values:continue
            row={name:statistics.mean(e[name] for e in values) for name in
                 ('native_gpu_trigger_to_gate_entry_ms','native_gpu_gate_interval_ms')}
            by_request.setdefault(trial['request_id'],[]).append(row)
        request_rows=[{name:statistics.mean(x[name] for x in rounds) for name in
                      ('native_gpu_trigger_to_gate_entry_ms','native_gpu_gate_interval_ms')}
                     for rounds in by_request.values()]
        output.append({'target_layer':layer,'requests':len(request_rows),
            'native_gpu_trigger_to_gate_entry_ms':statistics.mean(x['native_gpu_trigger_to_gate_entry_ms'] for x in request_rows) if request_rows else None,
            'native_gpu_gate_interval_ms':statistics.mean(x['native_gpu_gate_interval_ms'] for x in request_rows) if request_rows else None,
            'note':'native-stream CUDA event elapsed; may include contention, not exclusive compute'})
    return output


def maintenance_summary(rows):
    """Report actor message intervals without adding overlapping wall clocks."""
    output={}
    for row in rows:
        kind=row['kind'];cell=output.setdefault(kind,{'calls':0,'worker_wall_ms':0.,'queue_wait_ms':0.})
        cell['calls']+=1
        cell['worker_wall_ms']+=(row['completed_ns']-row['worker_started_ns'])/1e6
        cell['queue_wait_ms']+=row['queue_wait_ns']/1e6
    return output


def _bare_baseline():
    """Read a separately completed no-history reference without mixing timing."""
    from .local_single_pipeline import check_stage
    config=read_json(BARE_ROOT/'run_config.json')
    if not check_stage(BARE_ROOT,'bare_pure',config['identity']):
        raise ValueError('Separate bare-pure baseline has not completed')
    summary=read_json(BARE_ROOT/'bare_pure/summary.json')
    if (summary.get('no_prediction_history_loaded') is not True
            or summary.get('source_model_revision') != REVISION
            or set(summary.get('per_request_mean_ms',{})) != set(TIMING_IDS)):
        raise ValueError('Separate bare-pure baseline identity differs')
    return {'summary':summary,'summary_sha256':sha_file(BARE_ROOT/'bare_pure/summary.json'),
        'stage_sha256':sha_file(BARE_ROOT/'stages/bare_pure.json'),
        'note':'Different worker/stage and time; auxiliary only, not a paired same-run control.'}


def posthoc_calibrate(rid, record, captured, cpu_gate, gpu_gate, cpu_history, *, lease):
    """All GPU reference predictions and Gate checks occur after model output."""
    import copy
    import torch
    from .five_core_evaluation import _tensor_sha
    from .local_single_reference import SingleLocalRequest
    from .local_single_cpu_core import compare_sealed_predictions

    # The exact GPU-built offline keys are shared; only the runtime projection,
    # online commit and native routing differ. No true future enters either
    # predictor before its event. CPU predictions were already sealed.
    reference, old_sha = _reference(rid, maximum=8)
    by_key={(r['step'],r['layer']):r for r in captured}
    if len(by_key) != len(captured) or set(by_key) != set(reference):
        raise ValueError('Captured CPU events and old GPU reference coordinates differ')
    gpu_history=copy.copy(cpu_history);gpu_history.gate=gpu_gate
    gpu=SingleLocalRequest(gpu_history,record,capacity=64,audit=True)
    rows=[]; gpu_reference_differences=[]
    with torch.inference_mode():
        for step in range(8):
            check_lease(lease)
            # Only current-token local sources are staged for this offline
            # replay. The unrelated embedding/probability sidecar is neither
            # required nor exposed to either predictor.
            values={name:record[name][step].to(gpu_gate.device)
                    for name in ('a','ffn','router_residual')}
            gpu.begin_token(step);gpu.reveal('m',0,values['ffn'][0])
            for layer in LAYERS:
                gpu.reveal('a',layer-1,values['a'][layer-1])
                z=values['router_residual'][layer-2]
                gr=gpu.first(layer,z); cr=by_key[(step,layer)]
                old, old_ids, diff=compare_event(step,layer,gr,reference)
                if diff:
                    gpu_reference_differences.append({'step':step,'layer':layer,'differences':diff})
                same=compare_sealed_predictions(layer,cr,gr,cpu_gate,gpu_gate)
                native=set(old['native_selected_experts']); cpuset=set(cr['ids']); gpuset=set(old_ids)
                rows.append({'decode_step':step,'target_layer':layer,
                    'cpu_candidate':cr['candidate'],'gpu_candidate':gr.get('candidate'),
                    'cpu_ids':cr['ids'],'gpu_ids':old_ids,'native_ids':old['native_selected_experts'],
                    'cpu_state_sha256':_tensor_sha(cr['state']),'gpu_state_sha256':_tensor_sha(gr['state']),
                    'cpu_fallback':cr['fallback_reason'],'gpu_fallback':gr.get('fallback_reason'),
                    'cpu_valid_candidates':cr['valid_candidates'],'gpu_valid_candidates':gr.get('valid_candidates'),
                    'cpu_raw_candidates':cr['raw_candidates'],'gpu_raw_candidates':gr.get('raw_candidates'),
                    'cpu_first_return_ns':cr['cpu_first_return_ns'],
                    'cpu_profile_ms':cr['cpu_profile_ms'],
                    'cpu_recall_at_6':len(cpuset & native)/6.,'gpu_recall_at_6':len(gpuset & native)/6.,
                    'cpu_exact':cpuset==native,'gpu_exact':gpuset==native,**same})
                gpu.reveal('m',layer-1,values['ffn'][layer-1])
            gpu.reveal('a',26,values['a'][26]);gpu.finish_token()
    if len(rows)!=8*len(LAYERS):raise ValueError('Post-forward calibration coverage is incomplete')
    if gpu_reference_differences:
        raise ValueError('Replayed native GPU reference diverges from previous sealed events')
    checks=('candidate_equal','fallback_equal','predicted_topk_set_equal',
            'predicted_bf16_state_bitwise_equal','same_state_norm_bitwise_equal',
            'same_state_gate_topk_set_equal')
    return rows, {'events':len(rows),'old_gpu_reference_event_differences':0,
        'difference_counts':{k:sum(not bool(r[k]) for r in rows) for k in checks},
        'same_state_gate_logits_max_abs':max(r['same_state_gate_logits_max_abs'] for r in rows),
        'reference_sha256':old_sha,
        'timing':'offline after model output and CPU actor drain; not in request wall'}


def _trial(model,tokenizer,spec,modules,history,record,prompt,meta,*,method,maximum,
           lease,round_index,prediction_stream,diagnostic=False):
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    from .history_live_clock import GPUClockProbe,clock_origin_bounds,take_cuda_anchor
    from .local_single_async import SingleDecodeObserver
    from .local_single_cpu_actor import make_cpu_actor
    if method not in METHODS:raise ValueError('Unknown CPU asynchronous comparison method')
    check_lease(lease);prediction_stream.require_idle()
    rss_before=_rss(); alloc_before=torch.cuda.memory_allocated(0); reserved_before=torch.cuda.memory_reserved(0)
    torch.cuda.reset_peak_memory_stats(0)
    actor=work_stream=capture=None
    model_stream=torch.cuda.current_stream();first_anchor=take_cuda_anchor(torch,model_stream)
    probe=GPUClockProbe(torch,torch.device('cuda:0'),interval_seconds=.05 if diagnostic else .25)
    probe.start(); started=time.perf_counter_ns()
    try:
        ids=tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
        inputs=torch.tensor([ids],dtype=torch.long,device=input_device(model))
        reset_request_state(model);torch.manual_seed(17)
        if method=='cpu_async':
            predictor=history.for_request(record,capacity=64,audit=diagnostic)
            if diagnostic:
                capture=CaptureCpuPrediction(predictor);predictor=capture
            work_stream=prediction_stream.acquire()
            # Only D2H transfers use this stream; query projection, scoring and
            # Gate arithmetic remain on CPU.
            actor=make_cpu_actor(predictor,work_stream,lease_path=lease)
            observer=SingleDecodeObserver(model,spec,modules,actor,target_layers=LAYERS,lease_path=lease)
        else:observer=PureDecodeObserver(model,lease)
        native_audit=(SerialMethodObserver(model,spec,modules,'pure',None,lease,
                      expected_trace=record,verify_inputs=True) if diagnostic else None)
        with torch.inference_mode(),contextlib.ExitStack() as stack:
            stack.enter_context(observer)
            if native_audit is not None:stack.enter_context(native_audit)
            output=model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                  generation_config=generation_config(model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            torch.cuda.current_stream().synchronize();generation_end=time.perf_counter_ns()
        if actor is not None:
            results,queue_stats=actor.finish()
            if actor.worker.is_alive():raise RuntimeError('CPU actor did not exit')
            queue_stats['retained_snapshot_accounting_upper_bound_bytes']=queue_stats.pop('retained_snapshot_bytes')
            queue_stats['max_pending_and_retained_accounting_bound_bytes']=queue_stats.pop('max_pending_and_retained_bytes')
            prediction_stream.release()
        else:results,queue_stats=[],None
        drained=time.perf_counter_ns()
        text=tokenizer.decode(generated,skip_special_tokens=True);finished=time.perf_counter_ns()
    except BaseException as error:
        if actor is not None and not actor.closed:
            with actor.lock:
                if actor.error is None:actor.error=error
            try:actor.finish()
            except BaseException:pass
        if work_stream is not None and prediction_stream.busy:
            try:prediction_stream.release()
            except BaseException:pass
        raise
    finally:
        intermediate=probe.close()
    last_anchor=take_cuda_anchor(torch,model_stream)
    calibration=clock_origin_bounds(first_anchor,last_anchor,intermediate=intermediate)
    if ids!=record['input_ids'] or _text_sha(prompt)!=record['text_sha256']:
        raise ValueError('Actual prompt or encoded IDs differ')
    if generated!=meta['generated_token_ids'][:maximum] or observer.calls!=len(generated):
        raise RuntimeError('Native generated tokens or decode count differ')
    stop=_stop_reason(generated,model.generation_config.eos_token_id,maximum)
    if maximum==65 and stop!=meta['stop_reason']:raise RuntimeError('Natural stopping reason differs')
    steps=len(generated)-1
    if steps<0:raise RuntimeError('Generation returned no token')
    if actor is not None and (len(results)!=steps*len(LAYERS) or len(observer.boundaries)!=steps*len(LAYERS)):
        raise RuntimeError('CPU prediction/target event coverage incomplete')
    if native_audit is not None:
        wanted={k:steps*(27 if k in ('a','ffn') else 26) for k in native_audit.smoke_checks}
        if native_audit.smoke_checks!=wanted:raise RuntimeError('Native branch or Gate smoke checks incomplete')
        consumed=torch.cat(native_audit.input_ids).cpu().tolist() if native_audit.input_ids else []
        if consumed!=generated[:-1]:raise RuntimeError('Consumed decode IDs differ')
    events=[] if actor is None else _rows(record['id'],method,round_index,results,
        observer.boundaries,first_anchor,calibration,details_audited=diagnostic)
    for event in events:
        markers=observer.boundaries[(event['decode_step'],event['target_layer'])]
        event['native_gpu_trigger_to_gate_entry_ms']=float(
            markers['first_trigger'].elapsed_time(markers['target_gate_entry']))
        event['native_gpu_gate_interval_ms']=float(
            markers['target_gate_entry'].elapsed_time(markers['target_gate_ready']))
    first_ready=observer.first_ready_ns if actor else observer.decode_start_ns
    gpu_start=observer.prefill_start_event if actor else observer.prefill_gpu_start
    gpu_end=observer.prefill_end_event if actor else observer.prefill_gpu_end
    summary={'request_id':record['id'],'method':method,'round':round_index,'diagnostic':diagnostic,
        'generated_token_ids':generated,'token_ids_equal':True,'stop_reason':stop,
        'stop_reason_equal':(stop==meta['stop_reason']) if maximum==65 else None,
        'real_decode_forwards':steps,'request_wall_ms':(finished-started)/1e6,
        'prefill_first_token_ready_wall_ms':(first_ready-observer.prefill_start_ns)/1e6 if first_ready else None,
        'prefill_gpu_ms':gpu_start.elapsed_time(gpu_end),
        'decode_wall_ms':(generation_end-first_ready)/1e6 if first_ready else None,
        'decode_including_drain_ms':(drained-first_ready)/1e6 if first_ready else None,
        'decode_ms_per_token':(drained-first_ready)/1e6/steps if first_ready and steps else None,
        'post_model_drain_wall_ms':(drained-generation_end)/1e6,'queue':queue_stats,
        'deadline_main':_summary([x for x in events if x['scope']=='main']),
        'clock_calibrated':calibration['valid'],'clock_failure_reason':calibration['failure_reason'],
        'gpu_allocated_before_bytes':alloc_before,'gpu_reserved_before_bytes':reserved_before,
        'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(0),
        'rss_before':rss_before,'rss_after':_rss(),'cpu_consumer':True,
        'execution':'CPU FIFO actor with GPU D2H transfer' if actor else 'pure',
        'prediction_compute_device':'cpu' if actor else None,
        'actor_maintenance':maintenance_summary(actor.maintenance) if actor else {},
        'native_checks':native_audit.smoke_checks if native_audit else None,
        'note':'smoke timings include diagnostic CPU snapshots and native hooks' if diagnostic else None,
        'timing_endpoint':'tokenization start through model completion, CPU actor drain, transfer stream completion and text ready'}
    anchors=[{'low_ns':a['low_ns'],'high_ns':a['high_ns'],
              'gpu_ms_from_initial':float(first_anchor['event'].elapsed_time(a['event']))}
             for a in [first_anchor,*intermediate,last_anchor]]
    return (summary,events,{'calibration':calibration,'anchors':anchors},
            capture.rows if capture else [], actor.maintenance if actor else [])


def run(job):
    import torch
    from .history_capture_v2 import validate_architecture
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .local_single_cpu_core import CpuGateBank,CpuSingleHistory
    from .local_single_pipeline import validate_config
    stage=job.get('stage')
    if stage not in ('cpu_async_smoke','cpu_async_benchmark') or job.get('gpu') is not True:
        raise ValueError('Expected a guarded CPU-async GPU-model stage')
    root=Path(job['output_dir'])
    config=read_json(job['run_config_path'])
    if (config.get('identity')!=job.get('identity') or Path(config['config']['output_dir']).resolve()!=root.resolve()
            or not REQUIRED_SOURCES.issubset(config.get('sources',{}))):
        raise ValueError('Dedicated CPU-async source identity is incomplete')
    verify(config,root)
    _,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution)
    if stage=='cpu_async_benchmark':
        smoke=read_json(check_worker_receipt(root,'cpu_async_smoke',job['identity']))
        if smoke.get('trials')!=4 or smoke.get('calibrated_events')!=400:
            raise ValueError('CPU/GPU post-forward smoke calibration is incomplete')
    alias='smoke' if stage=='cpu_async_smoke' else 'benchmark'
    records,gpu_gate,manifest,prompts,items,binding,precision,settings=_inputs(dict(job,stage=alias))
    start=time.perf_counter_ns();cpu_gate=CpuGateBank.from_checkpoint(job['model_path'])
    cpu_load_ms=(time.perf_counter_ns()-start)/1e6
    start=time.perf_counter_ns()
    # CpuSingleHistory capacity is per-request, not a global index parameter.
    history=CpuSingleHistory(records,cpu_gate,history_gate=gpu_gate,layers=LAYERS,lease_path=job['lease_path'])
    torch.cuda.synchronize();history_build_ms=(time.perf_counter_ns()-start)/1e6
    start=time.perf_counter_ns()
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
                                         'revision':REVISION,'lease_path':job['lease_path']})
    model_load_ms=(time.perf_counter_ns()-start)/1e6
    if proof!=manifest['model_proof']:raise ValueError('Native model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    if stage=='cpu_async_benchmark':
        # The reference Gate is needed only for initial offline key creation;
        # formally timed model prediction and its actor perform no GPU Gate.
        gpu_gate=None;gc.collect();torch.cuda.synchronize()
    prediction_stream=ReusablePredictionStream(torch,device='cuda:0')
    setup={'model_load_ms':model_load_ms,'cpu_gate_checkpoint_load_ms':cpu_load_ms,
        'shared_history_build_gpu_reference_keys_ms':history_build_ms,
        'history_key_origin':history.history_key_origin,'history_cpu_key_bytes':_history_bytes(history),
        'cpu_gate':cpu_gate.description(),'resources':_resources(torch),
        'model_parameter_devices':_device_map(model),'precision':precision,'precision_settings':settings,
        'baseline_policy':'pure and cpu_async share the same resident CPU history and CPU Gate; neither uses GPU prediction routing',
        'transfer_policy':'GPU snapshot + CUDA event then D2H on reusable actor stream; CPU owns query/search/Gate',
        'lease_policy':'existing external guard plus per-message cached-identity lease check',
        'reference_gate_resident':'smoke post-forward only' if gpu_gate else False,
        'same_run_prediction_only_gpu_search_or_gate':False,'separate_bare_pure':_bare_baseline(),
        'gpu_allocated_at_setup':torch.cuda.memory_allocated(0),'gpu_reserved_at_setup':torch.cuda.memory_reserved(0)}
    by_id={str(x['id']):x for x in records};base=root/stage;base.mkdir(parents=True,exist_ok=True)
    entries=([(rid,method,0) for rid in TIMING_IDS[:2] for method in METHODS]
             if stage=='cpu_async_smoke' else design(job.get('rounds',3)))
    maximum=9 if stage=='cpu_async_smoke' else 65
    warmed=set();rows=[];files=[];all_cal=[]
    for rid,method,rnd in entries:
        check_lease(job['lease_path']);budget(2<<20,execution=execution)
        token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
        folder=base/'trials'/token
        identity=hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
        done=_receipt(folder/'complete.json',identity)
        if done is None:
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            record=by_id[rid]
            warmup=None
            if stage=='cpu_async_smoke':record,_=_load_diagnostic(items[rid],plain,PRIOR)
            else:
                record=dict(record,**plain)
                if (rid,method) not in warmed:
                    warm_started=time.perf_counter_ns()
                    warm_summary,_,_,_,_=_trial(model,tokenizer,spec,modules,history,record,prompts[rid]['prompt'],meta,
                                                method=method,maximum=9,lease=job['lease_path'],round_index=-1,
                                                prediction_stream=prediction_stream)
                    warmup={'whole_warmup_wall_ms':(time.perf_counter_ns()-warm_started)/1e6,
                            'real_decode_forwards':warm_summary['real_decode_forwards'],
                            'prediction_actor_drained':True,'included_in_formal_request_wall':False}
                    warmed.add((rid,method))
            summary,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,history,record,
                prompts[rid]['prompt'],meta,method=method,maximum=maximum,lease=job['lease_path'],
                round_index=rnd,prediction_stream=prediction_stream,diagnostic=stage=='cpu_async_smoke')
            prediction_stream.require_idle()
            summary['warmup_outside_formal_timing']=warmup
            if stage=='cpu_async_smoke' and summary['real_decode_forwards']!=8:
                raise ValueError('Expected eight real smoke decode steps')
            calibrated=[];cal_summary=None
            if stage=='cpu_async_smoke' and method=='cpu_async':
                calibrated,cal_summary=posthoc_calibrate(rid,record,captured,cpu_gate,gpu_gate,history,lease=job['lease_path'])
                summary['posthoc_calibration']=cal_summary
            if stage=='cpu_async_benchmark' and method=='cpu_async':
                summary['reference_quality']=compare_recorded_predictions(rid,events,summary['real_decode_forwards'])
            folder.mkdir(parents=True,exist_ok=True)
            atomic_json(folder/'request.json',summary);atomic_json(folder/'clock_audit.json',clock)
            _csv(folder/'events.csv',events);_csv(folder/'posthoc_calibration.csv',calibrated)
            _csv(folder/'actor_maintenance.csv',maintenance)
            check_lease(job['lease_path']);budget(1<<20,execution=execution)
            done=_commit(folder,identity,{'request_id':rid,'method':method,'round':rnd},
                         ['request.json','clock_audit.json','events.csv','posthoc_calibration.csv','actor_maintenance.csv'])
        row=read_json(folder/'request.json');rows.append(row)
        if row.get('posthoc_calibration'):all_cal.append(row['posthoc_calibration'])
        files.extend([folder/'complete.json',folder/'request.json',folder/'clock_audit.json',
                      folder/'events.csv',folder/'posthoc_calibration.csv',folder/'actor_maintenance.csv'])
        gc.collect()
    if len(rows)!=len(entries):raise ValueError('CPU-async trial coverage incomplete')
    atomic_json(base/'setup.json',setup);files.append(base/'setup.json')
    count=sum(x['events'] for x in all_cal)
    if stage=='cpu_async_smoke' and count!=400:raise ValueError('Expected 400 post-forward CPU/GPU comparisons')
    report={'passed':True,'stage':stage,'trials':len(rows),'calibrated_events':count,'requests':rows,
        'cpu_gpu_smoke_differences':all_cal,'cpu_prediction_device':'cpu','gpu_transfer_only_during_prediction':True,
        'reference_gate_calibration':'separate post-forward smoke replay',
        'same_residency_pure_control':True,'bare_pure_auxiliary':setup['separate_bare_pure'],
        'note':'CPU/GPU candidate, BF16 state, norm and Top6 differences are reported; equal Recall does not imply event equivalence.'}
    if stage=='cpu_async_benchmark':
        means={method:{rid:statistics.mean(r['request_wall_ms'] for r in rows if r['request_id']==rid and r['method']==method)
                       for rid in TIMING_IDS} for method in METHODS}
        pairs=[(means['cpu_async'][rid],means['pure'][rid]) for rid in TIMING_IDS]
        report['paired_request_comparison']=paired_bootstrap(pairs)
        report['request_mean_ms']={m:statistics.mean(means[m].values()) for m in METHODS}
        bare=setup['separate_bare_pure']['summary']['request_mean_ms']
        if not isinstance(bare,(int,float)) or bare<=0:
            raise ValueError('Invalid auxiliary no-history pure baseline')
        report['bare_pure_auxiliary_comparison']={
            'bare_pure_mean_ms':bare,
            'cpu_async_mean_ratio':report['request_mean_ms']['cpu_async']/bare,
            'same_residency_pure_mean_ratio':report['request_mean_ms']['pure']/bare,
            'note':'Different worker/stage; descriptive only and not paired.'}
        # Events already carry direct original-trajectory Top6 and actual
        # native routing comparisons, with request/target-layer equal weights.
        all_events=[]
        for rid,method,rnd in entries:
            if method!='cpu_async':continue
            token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
            trial=next(x for x in rows if (x['request_id'],x['method'],x['round'])==(rid,method,rnd))
            # _load_events validates its original method name, so use a small
            # direct parser for the equally SHA-bound CPU-async event files.
            path=base/'trials'/token/'events.csv'
            with path.open(newline='',encoding='utf-8') as f:
                parsed=[];seen=set()
                for e in csv.DictReader(f):
                    step,layer=int(e['decode_step']),int(e['target_layer'])
                    if (e['method']!='cpu_async' or e['request_id']!=rid or int(e['round'])!=rnd
                            or (step,layer) in seen or layer not in LAYERS
                            or not 0<=step<trial['real_decode_forwards']
                            or e['scope']!=('cold_start' if step==0 else 'main')
                            or e['entry_classification'] not in ('on_time','late','uncertain','unmeasured')
                            or (not trial['clock_calibrated'] and e['entry_classification']!='unmeasured')):
                        raise ValueError('CPU event identity, clock or coordinate differs')
                    seen.add((step,layer))
                    parsed.append({'decode_step':step,'target_layer':layer,
                        'entry_classification':e['entry_classification'],
                        'reference_top6_equal':e['reference_top6_equal']=='True',
                        'native_recall_at_6':float(e['native_recall_at_6']),
                        'native_exact_match':e['native_exact_match']=='True',
                        'queue_wait_ms':float(e['queue_wait_ms']),'worker_wall_ms':float(e['worker_wall_ms']),
                        'native_gpu_trigger_to_gate_entry_ms':float(e['native_gpu_trigger_to_gate_entry_ms']),
                        'native_gpu_gate_interval_ms':float(e['native_gpu_gate_interval_ms']),
                        'trigger_to_ready_low_ms':float(e['trigger_to_ready_low_ms']) if e['trigger_to_ready_low_ms'] else None,
                        'trigger_to_ready_high_ms':float(e['trigger_to_ready_high_ms']) if e['trigger_to_ready_high_ms'] else None})
            if seen!={(step,layer) for step in range(trial['real_decode_forwards']) for layer in LAYERS}:
                raise ValueError('CPU event coverage incomplete')
            all_events.append({'request_id':rid,'round':rnd,'events':parsed})
        layer,request_layer,request_rows,overall=summarize_events(all_events)
        gpu_layer={x['target_layer']:x for x in request_equal_layer_metrics(all_events)}
        for row in layer:
            row.update({k:v for k,v in gpu_layer[row['target_layer']].items() if k not in ('target_layer','requests')})
        _csv(base/'by_layer.csv',layer);_csv(base/'by_request_layer.csv',request_layer);_csv(base/'by_request.csv',request_rows)
        files.extend([base/'by_layer.csv',base/'by_request_layer.csv',base/'by_request.csv'])
        report['main_accuracy_and_gate_entry_deadline']=overall
    atomic_json(base/'summary.json',report);files.append(base/'summary.json')
    prediction_stream.require_idle()
    return _stage_receipt(job,files,trials=len(rows),calibrated_events=count)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
