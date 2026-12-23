"""Four-level CPU predictor overhead isolation with guarded real decode."""
from __future__ import annotations

import gc
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from .common import atomic_json, check_lease, read_json
from .five_core_prepare import REVISION
from .history_capture_v2 import validate_architecture
from .history_live_clock import GPUClockProbe, clock_origin_bounds, deadline_delta, take_cuda_anchor
from .joint_adapters import decoder_spec
from .joint_collector import load_native
from .local_single_async import SingleDecodeObserver
from .local_single_async_benchmark import compare_recorded_predictions
from .local_single_async_report import paired_bootstrap
from .local_single_async_v2 import ReusablePredictionStream
from .local_single_benchmark import _commit, _inputs, _receipt, _stage_receipt
from .local_single_cpu_benchmark import (LAYERS, REQUIRED_SOURCES, TIMING_IDS, _csv,
    _history_bytes, _resources, _trial, assemble_input)
from .local_single_cpu_core import CpuGateBank
from .local_single_cpu_isolation_observers import ObserverOnlyActor, ObserverOnlyDecodeObserver, CaptureTransferActor
from .local_single_cpu_prestage import PrestagedCpuHistory
from .local_single_cpu_prestage_benchmark import validate_smoke, enforce_predictions
from .local_single_pipeline import budget, validate_config, verify

METHODS=('pure','observer_only','capture_transfer','cpu_async')


def design():
    methods=list(METHODS); random.Random(17).shuffle(methods)
    return [(rid,method,rnd) for rnd in range(4) for i,rid in enumerate(TIMING_IDS)
            for method in methods[(rnd+i)%4:]+methods[:(rnd+i)%4]]


def layer_summary(trials):
    """Equal-weight requests after averaging each request's layer events."""
    cells={}
    for trial in trials:
        for row in trial['events']:
            if int(row['decode_step'])==0:continue
            key=(trial['method'],trial['request_id'],int(row['target_layer']))
            cells.setdefault(key,[]).append(row)
    out=[]
    for method in ('observer_only','capture_transfer','cpu_async'):
        for layer in LAYERS:
            groups=[events for (m,_,l),events in cells.items() if m==method and l==layer]
            if len(groups)!=len(TIMING_IDS):raise ValueError('Layer request coverage incomplete')
            def weighted(key):
                means=[statistics.mean(float(r[key]) for r in group if r.get(key) not in ('',None))
                       for group in groups if any(r.get(key) not in ('',None) for r in group)]
                return statistics.mean(means) if means else None
            row={'method':method,'target_layer':layer,'requests':len(groups),
                 'events':sum(map(len,groups)),
                 'native_gpu_trigger_to_gate_entry_ms':weighted('native_gpu_trigger_to_gate_entry_ms'),
                 'queue_wait_ms':weighted('queue_wait_ms')}
            metric='transfer_ready_entry_classification' if method=='capture_transfer' else 'entry_classification'
            row['completion_semantics']=('cpu_transfer_only' if method=='capture_transfer' else
                                         'cpu_expert_ids' if method=='cpu_async' else 'no_cpu_completion')
            for status in ('on_time','late','uncertain','unmeasured'):
                row[status+'_fraction']=(statistics.mean(statistics.mean(r[metric]==status for r in group)
                    for group in groups) if method!='observer_only' else None)
            out.append(row)
    return out


def _isolation_trial(model,tokenizer,spec,modules,record,prompt,meta,*,method,lease,round_index,stream,maximum=65):
    """Native decode with only hooks or snapshot transfers; no prediction."""
    import contextlib
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .local_single_cpu_benchmark import _stop_reason, _text_sha
    from .five_core_live import _rss

    if method not in ('observer_only','capture_transfer'): raise ValueError('Unexpected isolation mode')
    check_lease(lease);stream.require_idle()
    rss_before=_rss();allocated_before=torch.cuda.memory_allocated(0);reserved_before=torch.cuda.memory_reserved(0)
    torch.cuda.reset_peak_memory_stats(0)
    model_stream=torch.cuda.current_stream(); first_anchor=take_cuda_anchor(torch,model_stream)
    probe=GPUClockProbe(torch,torch.device('cuda:0'),interval_seconds=.25)
    probe.start(); started=time.perf_counter_ns(); actor=work_stream=None
    try:
        ids=tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
        inputs=torch.tensor([ids],dtype=torch.long,device=input_device(model))
        reset_request_state(model);torch.manual_seed(17)
        if method=='observer_only':
            actor=ObserverOnlyActor()
            observer=ObserverOnlyDecodeObserver(model,spec,modules,actor,target_layers=LAYERS,lease_path=lease)
        else:
            work_stream=stream.acquire()
            actor=CaptureTransferActor(work_stream,lease_path=lease)
            observer=SingleDecodeObserver(model,spec,modules,actor,target_layers=LAYERS,lease_path=lease)
        with torch.inference_mode(),contextlib.ExitStack() as stack:
            stack.enter_context(observer)
            output=model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                  generation_config=generation_config(model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            torch.cuda.current_stream().synchronize();generation_end=time.perf_counter_ns()
        results,queue_stats=actor.finish()
        if work_stream is not None: stream.release()
        drained=time.perf_counter_ns()
        text=tokenizer.decode(generated,skip_special_tokens=True);finished=time.perf_counter_ns()
    except BaseException as error:
        if actor is not None and hasattr(actor,'closed') and not actor.closed:
            if hasattr(actor,'lock'):
                with actor.lock:
                    if actor.error is None:actor.error=error
            try:actor.finish()
            except BaseException:pass
        if work_stream is not None and stream.busy:
            try:stream.release()
            except BaseException:pass
        raise
    finally:
        intermediate=probe.close()
    last_anchor=take_cuda_anchor(torch,model_stream)
    calibration=clock_origin_bounds(first_anchor,last_anchor,intermediate=intermediate)
    if (ids!=record['input_ids'] or _text_sha(prompt)!=record['text_sha256']
            or generated!=meta['generated_token_ids'][:maximum] or observer.calls!=len(generated)):
        raise ValueError('Isolation forward, prompt or generated IDs differ')
    if maximum==65 and _stop_reason(generated,model.generation_config.eos_token_id,maximum)!=meta['stop_reason']:
        raise ValueError('Isolation natural stopping reason differs')
    steps=len(generated)-1
    if len(observer.boundaries)!=steps*len(LAYERS): raise ValueError('Missing native layer timing boundaries')
    if method=='capture_transfer' and len(results)!=steps*len(LAYERS):
        raise ValueError('Missing capture-transfer completion events')
    if method=='observer_only' and results: raise ValueError('Observer-only must not produce capture results')
    rows=[]
    by_key={(r['step'],r['layer']):r for r in results}
    if method=='capture_transfer' and set(by_key)!={(s,l) for s in range(steps) for l in LAYERS}:
        raise ValueError('Capture-transfer events are duplicated or have invalid coordinates')
    for (step,layer),markers in sorted(observer.boundaries.items()):
        row={'request_id':record['id'],'round':round_index,'method':method,
             'decode_step':step,'target_layer':layer,
             'native_gpu_trigger_to_gate_entry_ms':float(markers['first_trigger'].elapsed_time(markers['target_gate_entry']))}
        if method=='capture_transfer':
            event=by_key[(step,layer)]
            deadline=deadline_delta(first_anchor,markers['target_gate_entry'],calibration,event['cpu_result_ready_ns'])
            row.update({'transfer_ready_entry_classification':deadline['classification'],
                        'queue_wait_ms':event['queue_wait_ns']/1e6,
                        'transfer_worker_wall_ms':(event['cpu_result_ready_ns']-event['worker_started_ns'])/1e6})
        rows.append(row)
    start=observer.first_ready_ns
    summary={'request_id':record['id'],'method':method,'round':round_index,'token_ids_equal':True,
        'stop_reason_equal':True,'real_decode_forwards':steps,'request_wall_ms':(finished-started)/1e6,
        'prefill_first_token_ready_wall_ms':(start-observer.prefill_start_ns)/1e6,
        'decode_wall_ms':(generation_end-start)/1e6,'decode_including_drain_ms':(drained-start)/1e6,
        'decode_ms_per_token':(drained-start)/1e6/steps,'post_model_drain_wall_ms':(drained-generation_end)/1e6,
        'queue':queue_stats,'clock_calibrated':calibration['valid'],'cpu_consumer':True,
        'rss_before':rss_before,'rss_after':_rss(),
        'gpu_allocated_before_bytes':allocated_before,'gpu_reserved_before_bytes':reserved_before,
        'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),
        'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(0),
        'note':'Transfer completion is not a predicted expert ID; no retrieval or Gate in this mode.'}
    return summary,rows,{'calibration':calibration},getattr(actor,'maintenance',[])


def run(job):
    import torch
    stage=job['stage'];root=Path(job['output_dir']);config=read_json(job['run_config_path'])
    if stage!='cpu_isolation_benchmark' or job.get('gpu') is not True:
        raise ValueError('Expected guarded CPU isolation benchmark')
    required=set(REQUIRED_SOURCES)|{'moe_am/local_single_cpu_isolation_benchmark.py',
        'moe_am/local_single_cpu_isolation_observers.py','moe_am/local_single_cpu_prestage.py',
        'moe_am/local_single_cpu_staged.py','moe_am/local_single_cpu_prestage_smoke.py',
        'moe_am/local_single_cpu_prestage_benchmark.py','tests/test_local_single_cpu_isolation_observers.py',
        'tests/test_local_single_cpu_isolation_benchmark.py'}
    if (config.get('identity')!=job.get('identity') or
            Path(config['config']['output_dir']).resolve()!=root.resolve() or
            not required.issubset(config.get('sources',{}))): raise ValueError('Isolation source identity incomplete')
    verify(config,root);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(64<<20,execution=execution);smoke=validate_smoke(config)
    records,gpu_gate,manifest,prompts,items,binding,precision,settings=_inputs(dict(job,stage='benchmark'))
    t=time.perf_counter_ns();cpu_gate=CpuGateBank.from_checkpoint(job['model_path']);gate_load=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();history=PrestagedCpuHistory(records,cpu_gate,history_gate=gpu_gate,
        layers=LAYERS,lease_path=job['lease_path']);torch.cuda.synchronize();history_build=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
        'revision':REVISION,'lease_path':job['lease_path']});load=(time.perf_counter_ns()-t)/1e6
    if proof!=manifest['model_proof']:raise ValueError('Model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    gpu_gate=None;gc.collect();torch.cuda.synchronize()
    stream=ReusablePredictionStream(torch,device='cuda:0');base=root/stage;base.mkdir(parents=True,exist_ok=True)
    by_id={str(r['id']):r for r in records};rows=[];outputs=[];warmed=set()
    for rid,method,rnd in design():
        check_lease(job['lease_path']);budget(2<<20,execution=execution)
        token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
        folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+stage+':'+token).encode()).hexdigest()
        done=_receipt(folder/'complete.json',identity)
        if done is None:
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            record=dict(by_id[rid],**plain)
            warmup=None
            if (rid,method) not in warmed:
                warm_started=time.perf_counter_ns()
                if method in ('pure','cpu_async'):
                    warm,*_=_trial(model,tokenizer,spec,modules,history,record,prompts[rid]['prompt'],meta,
                        method=method,maximum=9,lease=job['lease_path'],round_index=-1,
                        prediction_stream=stream,diagnostic=False)
                else:
                    warm,*_=_isolation_trial(model,tokenizer,spec,modules,record,prompts[rid]['prompt'],meta,
                        method=method,lease=job['lease_path'],round_index=-1,stream=stream,maximum=9)
                if warm['real_decode_forwards']!=8:raise ValueError('Warmup must cover eight real decode forwards')
                warmup={'wall_ms':(time.perf_counter_ns()-warm_started)/1e6,'decode_forwards':8,
                        'outside_request_wall':True}
                warmed.add((rid,method))
            if method in ('pure','cpu_async'):
                trial,events,clock,captured,maintenance=_trial(model,tokenizer,spec,modules,history,record,
                    prompts[rid]['prompt'],meta,method=method,maximum=65,lease=job['lease_path'],
                    round_index=rnd,prediction_stream=stream,diagnostic=False)
                if captured:raise ValueError('Formal timing unexpectedly captured diagnostic tensors')
                if method=='cpu_async':
                    quality=compare_recorded_predictions(rid,events,trial['real_decode_forwards'])
                    enforce_predictions(quality);trial['reference_quality']=quality
            else:
                trial,events,clock,maintenance=_isolation_trial(model,tokenizer,spec,modules,record,prompts[rid]['prompt'],meta,
                    method=method,lease=job['lease_path'],round_index=rnd,stream=stream)
            trial['warmup_outside_formal_timing']=warmup
            folder.mkdir(parents=True,exist_ok=True)
            atomic_json(folder/'request.json',trial);atomic_json(folder/'clock.json',clock)
            _csv(folder/'events.csv',events);_csv(folder/'maintenance.csv',maintenance)
            done=_commit(folder,identity,{'request_id':rid,'method':method,'round':rnd},
                         ['request.json','clock.json','events.csv','maintenance.csv'])
        trial=read_json(folder/'request.json');rows.append(trial)
        if method=='cpu_async':enforce_predictions(trial['reference_quality'])
        outputs += [folder/'complete.json']+[folder/name for name in done['outputs']]
        stream.require_idle();gc.collect()
    if len(rows)!=80:raise ValueError('Expected 5 requests × 4 methods × 4 rounds')
    means={m:{rid:statistics.mean(r['request_wall_ms'] for r in rows if r['request_id']==rid and r['method']==m)
              for rid in TIMING_IDS} for m in METHODS}
    pairs={m:paired_bootstrap([(means[m][rid],means['pure'][rid]) for rid in TIMING_IDS])
           for m in METHODS if m!='pure'}
    event_trials=[]
    for rid,method,rnd in design():
        if method=='pure':continue
        token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
        with (base/'trials'/token/'events.csv').open(newline='',encoding='utf-8') as handle:
            event_trials.append({'method':method,'request_id':rid,'events':list(csv.DictReader(handle))})
    _csv(base/'by_layer.csv',layer_summary(event_trials));outputs.append(base/'by_layer.csv')
    report={'passed':True,'trials':len(rows),'smoke':smoke,'requests':rows,
        'request_mean_ms':{m:statistics.mean(means[m].values()) for m in METHODS},
        'paired_vs_pure':pairs,'same_cpu_history_residency':True,
        'setup':{'model_load_ms':load,'cpu_gate_load_ms':gate_load,'history_build_ms':history_build,
                 'history_cpu_key_bytes':_history_bytes(history),'resources':_resources(torch),
                 'precision':precision,'precision_settings':settings},
        'note':'Transfer-ready is not expert-prediction ready. Four methods are independent, warmed separately, and request walls include complete drains.'}
    atomic_json(base/'summary.json',report);outputs.append(base/'summary.json')
    return _stage_receipt(job,outputs,trials=len(rows))


def main():
    import argparse
    from .common import BusinessBusy
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
