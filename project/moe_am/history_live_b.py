"""Guarded real-decode asynchronous experiment B.

Invoked only inside an admitted GPU experiment container. Each request is an
atomic trial; native generation is unchanged and predictor jobs use the FIFO
actor. Unsupported boundaries produce an explicit unmeasured receipt.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import time

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget

METHODS=('pure','baseline','time','space','full')
ROOT=Path('/opt/moe/data/results/gsm8k_full_trace_timing_v1')
SOURCE=Path('/opt/moe/data/results/deepseek_history_prediction_v2')


class TimedGate:
    """Native Gate wrapper; CUDA events measure stream intervals, not occupancy."""
    def __init__(self,bank):self.bank=bank;self.device=bank.device;self._marks=None
    def begin_measurement(self):self._marks=[]
    def end_measurement(self):
        value=self._marks or [];self._marks=None;return value
    def _start(self,name):
        import torch
        if self._marks is None:return None
        event=torch.cuda.Event(enable_timing=True);event.record();return name,event
    def _end(self,pair):
        import torch
        if pair is None:return
        event=torch.cuda.Event(enable_timing=True);event.record()
        self._marks.append((pair[0],pair[1],event))
    def project(self,layer,vector):
        pair=self._start('projection');value=self.bank.project(layer,vector);self._end(pair);return value
    def route(self,layer,z,mode):
        if mode!='native':raise ValueError('Only globally calibrated native route is allowed')
        pair=self._start('native_gate');_,_,ids=self.bank.native_details(layer,z);self._end(pair)
        return ids.detach().reshape(-1).cpu()


class PureDecodeObserver:
    """Root hooks only: same single prefill/decode boundary as other methods."""
    def __init__(self,model,lease_path):
        import torch
        self.torch=torch;self.model=model;self.lease_path=lease_path;self.calls=0;self.phase=None
        self.decode_start_ns=None;self.prefill_start_ns=None;self.prefill_gpu_start=None;self.prefill_gpu_end=None
        self.handles=[]
    def _marker(self):
        event=self.torch.cuda.Event(enable_timing=True);event.record();return event
    def pre(self,module,args,kwargs):
        check_lease(self.lease_path)
        ids=kwargs.get('input_ids',args[0] if args else None)
        if not isinstance(ids,self.torch.Tensor) or ids.ndim!=2 or ids.shape[0]!=1:raise RuntimeError('Batch must be one')
        if self.calls==0:
            self.phase='prefill';self.prefill_start_ns=time.perf_counter_ns();self.prefill_gpu_start=self._marker()
        else:
            if ids.shape[1]!=1:raise RuntimeError('Real decode requires one input token')
            if self.calls==1:
                self.torch.cuda.current_stream().synchronize();self.decode_start_ns=time.perf_counter_ns()
            self.phase='decode'
        self.calls+=1
    def post(self,module,args,kwargs,output):
        if self.phase=='prefill':self.prefill_gpu_end=self._marker()
    def __enter__(self):
        self.handles=[self.model.register_forward_pre_hook(self.pre,with_kwargs=True),
                      self.model.register_forward_hook(self.post,with_kwargs=True)]
        return self
    def __exit__(self,*args):
        for handle in self.handles:handle.remove()


def _trial_id(request_id,method,round_index,mode):
    return hashlib.sha256((mode+'\0'+request_id+'\0'+method+'\0'+str(round_index)).encode()).hexdigest()[:24]


def _identity(job,precheck,ids,mode,limit):
    return digest({'mode':mode,'revision':job['revision'],'source_requests':precheck['requests_sha256'],
        'calibration':precheck['calibration_sha256'],'timing_ids':ids,'seed':17,'limit_bytes':limit,
        'implementation':{name:sha_file(Path(__file__).with_name(name)) for name in
          ('history_live_b.py','history_live_queue.py','history_live_hooks.py','history_live_clock.py',
           'history_full_online.py','history_full_accuracy.py')}})


def _validate_smoke(base,identity):
    receipt=read_json(base/'smoke.complete.json')
    if (receipt.get('passed') is not True or receipt.get('mode')!='smoke'
            or receipt.get('identity')!=identity or receipt.get('request_count')!=1
            or receipt.get('trials')!=5 or receipt.get('token_ids_equal_native') is not True
            or receipt.get('setup_sha256')!=sha_file(base/'smoke.setup.json')):
        raise ValueError('Live B smoke receipt differs from the fixed run')
    commits=receipt.get('trial_receipts',{})
    if not isinstance(commits,dict) or len(commits)!=5:raise ValueError('Live B smoke inventory incomplete')
    seen=set()
    for token,expected in commits.items():
        if Path(token).name!=token:raise ValueError('Unsafe smoke trial identifier')
        path=base/'trials'/token/'complete.json'
        if sha_file(path)!=expected:raise ValueError('Live B smoke trial receipt changed')
        trial=read_json(path)
        if trial.get('identity')!=identity or trial.get('passed') is not True:raise ValueError('Live smoke trial identity changed')
        summary=trial.get('summary',{});method=summary.get('method')
        if (method not in METHODS or method in seen or summary.get('mode')!='smoke'
                or summary.get('round')!=0 or summary.get('decode_tokens')!=8
                or summary.get('token_ids_equal_native') is not True):
            raise ValueError('Live smoke method, token count or output verification differs')
        seen.add(method)
        if method in ('time','space') and summary.get('legacy_event_checks')!=400:
            raise ValueError('Live smoke did not reproduce all legacy events')
        if method=='full' and summary.get('full_accuracy_event_checks')!=400:
            raise ValueError('Live smoke did not reproduce all full-trajectory events')
        outputs=trial.get('outputs',{})
        if set(outputs)!={'timing_events.csv','maintenance.csv','clock_audit.json'}:raise ValueError('Live smoke artifact inventory differs')
        for name,sha in outputs.items():
            if Path(name).name!=name or sha_file(path.parent/name)!=sha:raise ValueError('Live smoke output changed')
    if seen!=set(METHODS):raise ValueError('Live smoke did not cover every method')
    return receipt


def _write_csv(path,rows):
    rows=list(rows);tmp=path.with_name('.'+path.name+'.partial')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        if rows:
            names=list(dict.fromkeys(k for row in rows for k in row))
            writer=csv.DictWriter(f,fieldnames=names);writer.writeheader();writer.writerows(rows)
        f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def _gpu_ms(markers,name):
    return sum(float(a.elapsed_time(b)) for label,a,b in markers if label==name)


def _event_rows(request_id,method,round_index,actor,observer,first,calibration):
    from .history_live_clock import deadline_delta
    rows=[]
    for value in actor.results:
        t=value['step'];layer=value['layer'];stage=value['stage'];markers=observer.boundaries[(t,layer)]
        if set(markers)!={'first_trigger','moe_ready','target_gate_ready'}:
            raise RuntimeError('Missing required native model timing boundary')
        ready=value['cpu_result_ready_ns'];gate=deadline_delta(first,markers['target_gate_ready'],calibration,ready)
        moe=deadline_delta(first,markers['moe_ready'],calibration,ready) if stage=='first' else None
        prediction=value['value'];trigger=markers['first_trigger'] if stage=='first' else markers['moe_ready']
        trigger_delta=deadline_delta(first,trigger,calibration,ready)
        # Actual latency is CPU completion minus trigger: the sign is the
        # opposite of the target-minus-result interval.
        low=trigger_delta['delta_low_ns'];high=trigger_delta['delta_high_ns']
        rows.append({'request_id':request_id,'decode_step':t,'layer':layer,'method':method,'stage':stage,
            'round':round_index,'scope':'cold_start' if t==0 else 'main',
            'candidate_count':prediction.get('valid_candidates'),'branch_count':prediction.get('branch_count'),
            'prediction_ids':json.dumps(prediction.get('ids')),'candidate':json.dumps(prediction.get('candidate')),
            'fallback_reason':prediction.get('fallback_reason'),
            'queue_wait_ms':value['queue_wait_ns']/1e6,'worker_wall_ms':(ready-value['worker_started_ns'])/1e6,
            'query_to_ready_ms_low':None if high is None else -high/1e6,
            'query_to_ready_ms_high':None if low is None else -low/1e6,
            'query_to_ready_status':trigger_delta['classification'],
            'projection_gpu_stream_span_ms':_gpu_ms(value['gpu_markers'],'projection'),
            'native_gate_gpu_stream_span_ms':_gpu_ms(value['gpu_markers'],'native_gate'),
            'moe_deadline_status':None if moe is None else moe['classification'],
            'moe_deadline_delta_low_ms':None if moe is None or moe['delta_low_ns'] is None else moe['delta_low_ns']/1e6,
            'moe_deadline_delta_high_ms':None if moe is None or moe['delta_high_ns'] is None else moe['delta_high_ns']/1e6,
            'gate_deadline_status':gate['classification'],
            'gate_deadline_delta_low_ms':None if gate['delta_low_ns'] is None else gate['delta_low_ns']/1e6,
            'gate_deadline_delta_high_ms':None if gate['delta_high_ns'] is None else gate['delta_high_ns']/1e6,
            'clock_failure_reason':calibration.get('failure_reason'), 'consumer':'cpu',
            'execution':'asynchronous_single_fifo_worker'})
    return rows


def _device_map(model):
    counts={}
    for p in model.parameters():counts[str(p.device)]=counts.get(str(p.device),0)+p.numel()
    modules={}
    for name,module in model.named_modules():
        params=list(module.parameters(recurse=False))
        if params:modules[name]=sorted({str(p.device) for p in params})
    return {'parameter_elements_by_device':counts,'parameter_module_devices':modules,
            'hf_device_map':getattr(model,'hf_device_map',None)}


def _rss_bytes():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):return int(line.split()[1])*1024
    raise RuntimeError('Unable to observe process RSS')


def _load_records(job,precheck):
    from safetensors.torch import load_file
    from .history_capture_v2 import checked_trace, load_rows
    source=Path(job['source_dir']).resolve()
    if source!=SOURCE.resolve():raise ValueError('Unexpected source dataset directory')
    collect=read_json(source/'collect/complete.json');requests=source/'requests.jsonl'
    if (sha_file(requests)!=precheck['requests_sha256'] or sha_file(source/'collect/complete.json')!=precheck['collect_sha256']
            or sha_file(source/'route_replay_audit.json')!=precheck['calibration_sha256']
            or not collect.get('passed')):
        raise ValueError('Previously validated source identities changed')
    records=[];metas={}
    for row in load_rows(requests):
        if row['dataset']!='gsm8k':continue
        check_lease(job['lease_path']);meta=checked_trace(source,row,collect['identity'])
        if meta is None:raise ValueError('Missing native GSM8K trace')
        trace=load_file(str(source/meta['trace_path']),device='cpu')
        records.append(dict(row,**trace,prompt_length=meta['prompt_length'],trace_sha256=meta['trace_sha256']))
        metas[row['id']]=meta
    if len(records)!=50:raise ValueError('Real-decode B requires all50 fixed GSM8K traces')
    ids=precheck.get('timing_request_ids')
    if not isinstance(ids,list) or len(ids)!=5 or len(set(ids))!=5 or any(x not in metas for x in ids):
        raise ValueError('Frozen five-request timing sample differs')
    return records,metas,ids


def _predictor_template(records,request,bank,method,lease):
    from .history_full_online import CausalPredictor
    # The current request is removed before indexing, not only filtered later.
    offline=[r for r in records if r['id']!=request['id']]
    return CausalPredictor(offline,bank,method,request,lease_path=lease)


def _fresh_predictor(template):
    value=copy.copy(template)
    value.completed=[];value.step=None;value.current={};value._online_cache={}
    return value


def _run_trial(model,spec,modules,request,meta,template,method,round_index,mode,lease):
    import torch
    from .adapters import input_device, reset_request_state
    from .collector import generation_config
    from .history_live_clock import GPUClockProbe, take_cuda_anchor, clock_origin_bounds
    from .history_live_hooks import LiveDecodeObserver, cuda_actor_prepare
    from .history_live_queue import AsyncPredictorActor

    maximum=9 if mode in ('smoke','warmup') else 65
    baseline_rss=_rss_bytes()
    baseline_gpu_allocated=torch.cuda.memory_allocated(0)
    torch.cuda.reset_peak_memory_stats(0)
    prompt=torch.tensor([request['input_ids']],dtype=torch.long,device=input_device(model))
    reset_request_state(model);torch.manual_seed(17);check_lease(lease)
    stream=torch.cuda.current_stream();anchor_first=take_cuda_anchor(torch,stream)
    probe=GPUClockProbe(torch,torch.device('cuda:0'));probe.start()
    actor=None;work_stream=None
    if method=='pure':observer=PureDecodeObserver(model,lease)
    else:
        predictor=_fresh_predictor(template);work_stream=torch.cuda.Stream(device='cuda:0')
        actor=AsyncPredictorActor(predictor,lease_path=lease,max_pending_bytes=1<<30,max_messages=32768,
                                  prepare=lambda msg:cuda_actor_prepare(work_stream,msg))
        observer=LiveDecodeObserver(model,spec,modules,actor,method=method,lease_path=lease)
    start=time.perf_counter_ns();generation_done=None;predictions=None
    try:
        with torch.inference_mode(),observer:
            output=model.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),
                generation_config=generation_config(model,maximum))
            generated=output.sequences[0,prompt.shape[1]:].detach().cpu().tolist()
            generation_done=time.perf_counter_ns()
        if generated!=meta['generated_token_ids'][:maximum]:
            raise RuntimeError('Live greedy token IDs differ from stored native generation')
        if observer.decode_start_ns is None:raise RuntimeError('No real decode token')
        expected=len(generated)-1
        if observer.calls!=len(generated):raise RuntimeError('Live forward and generated token counts differ')
        if actor is not None:
            predictions=actor.finish();work_stream.synchronize()
            if len(predictions)!=expected*25*2:raise RuntimeError('Incomplete live prediction events')
        drained=time.perf_counter_ns()
    except BaseException as error:
        if actor is not None and not actor.closed:
            with actor.lock:
                if actor.error is None:actor.error=error
            try:actor.finish()
            except BaseException:pass
        raise
    finally:
        intermediate=probe.close()
    anchor_last=take_cuda_anchor(torch,stream)
    calibration=clock_origin_bounds(anchor_first,anchor_last,intermediate=intermediate)
    rows=[] if actor is None else _event_rows(request['id'],method,round_index,actor,observer,anchor_first,calibration)
    maintenance=[] if actor is None else actor.maintenance
    summary={'request_id':request['id'],'method':method,'round':round_index,'mode':mode,'decode_tokens':expected,
        'prefill_gpu_ms':float(observer.prefill_gpu_start.elapsed_time(observer.prefill_gpu_end)),
        'prefill_and_first_sample_wall_ms':(observer.decode_start_ns-observer.prefill_start_ns)/1e6,
        'model_decode_wall_ms':(generation_done-observer.decode_start_ns)/1e6,
        'model_ms_per_decode_token':(generation_done-observer.decode_start_ns)/1e6/expected,
        'all_jobs_drained_wall_ms':(drained-observer.decode_start_ns)/1e6,
        'post_model_drain_wall_ms':(drained-generation_done)/1e6,
        'hook_submission_ms':sum(observer.maintenance_ns.values())/1e6 if actor else 0.0,
        'worker_history_maintenance_ms':sum(x['completed_ns']-x['worker_started_ns'] for x in maintenance)/1e6,
        'queue_max_snapshot_and_reference_bytes':actor.max_observed_bytes if actor else 0,
        'queue_retained_history_bytes':actor.retained_bytes if actor else 0,
        'queue_max_messages':actor.max_observed_messages if actor else 0,
        'gpu_baseline_allocated_bytes':baseline_gpu_allocated,
        'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),
        'gpu_peak_increment_bytes':max(0,torch.cuda.max_memory_allocated(0)-baseline_gpu_allocated),
        'process_rss_before_bytes':baseline_rss,'process_rss_after_bytes':_rss_bytes(),
        'process_rss_delta_bytes':_rss_bytes()-baseline_rss,
        'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'clock_calibrated':calibration['valid'],'clock_failure_reason':calibration['failure_reason'],
        'clock_anchor_count':calibration['anchor_count'],'clock_max_anchor_residual_ns':calibration['max_anchor_residual_ns'],
        'clock_max_gap_ns':calibration['max_gap_ns'],'clock_tolerance_ns':calibration['tolerance_ns'],
        'execution':'asynchronous_single_fifo_worker' if actor else 'pure_model_root_timing_hooks',
        'consumer':'cpu','token_ids_equal_native':True,'generated_token_ids':json.dumps(generated),
        'global_start_ns':start,'global_model_done_ns':generation_done}
    raw_anchors=[{'low_ns':a['low_ns'],'high_ns':a['high_ns'],
                  'gpu_ms_from_initial':float(anchor_first['event'].elapsed_time(a['event']))}
                 for a in [anchor_first,*intermediate,anchor_last]]
    return summary,rows,maintenance,dict(calibration=calibration,anchors=raw_anchors)


def _deadline_summary(summary,events):
    for stage in ('first','corrected'):
        subset=[row for row in events if row['stage']==stage and row['scope']=='main']
        for boundary in ('moe','gate'):
            if boundary=='moe' and stage!='first':continue
            values=[row[boundary+'_deadline_status'] for row in subset]
            sure=sum(x in ('on_time','late') for x in values)
            summary[stage+'_'+boundary+'_confirmed_events']=sure
            summary[stage+'_'+boundary+'_uncertain_events']=sum(x=='uncertain' for x in values)
            summary[stage+'_'+boundary+'_unmeasured_events']=sum(x=='unmeasured' for x in values)
            summary[stage+'_'+boundary+'_ontime_fraction']=sum(x=='on_time' for x in values)/sure if sure else None
            summary[stage+'_'+boundary+'_late_fraction']=sum(x=='late' for x in values)/sure if sure else None
    return summary


def _validate_old_predictions(source,request_id,method,rows):
    import gzip
    if method not in ('time','space'):return 0
    index=source/'evaluation/gsm8k/events_index.jsonl';name=None
    for line in index.read_text().splitlines():
        item=json.loads(line)
        if item['request_id']==request_id:name=item['file'];break
    if name is None:raise ValueError('Missing old request events')
    target=(source/'evaluation/gsm8k'/name).resolve();base=(source/'evaluation/gsm8k').resolve()
    if not target.is_relative_to(base):raise ValueError('Old event path escapes dataset')
    expected={(r['decode_step'],r['layer'],r['stage']):r for r in rows};checked=0
    with gzip.open(target,'rt',encoding='utf-8') as f:
        for line in f:
            event=json.loads(line);t=event['decode_step'];layer=event['target_layer']
            if not event['evaluable']:continue
            for stage in ('first','corrected'):
                row=expected.get((t,layer,stage))
                if row is None:continue
                old=event['stages'][stage][method]
                if (json.loads(row['prediction_ids'])!=old['predicted_experts']
                        or json.loads(row['candidate'])!=old['candidate']
                        or row['fallback_reason']!=old['fallback_reason']):
                    raise RuntimeError('Live legacy prediction differs from saved native event')
                checked+=1
    if checked!=len(rows):raise ValueError('Not all live legacy events had a saved comparison')
    return checked


def _validate_full_predictions(root,request_id,rows):
    """Check native-live full outputs against the completed offline run."""
    import gzip
    marker=read_json(root/'accuracy'/'complete.json')
    if marker.get('passed') is not True or marker.get('requests')!=50:
        raise ValueError('Complete 50-request full accuracy is required for live B')
    prefix=hashlib.sha256(request_id.encode()).hexdigest()[:12]
    names=[name for name in marker.get('request_receipts',{}) if name.endswith('_'+prefix)]
    if len(names)!=1 or Path(names[0]).name!=names[0]:raise ValueError('Full accuracy request receipt is not unique')
    folder=root/'accuracy'/'requests'/names[0];receipt_path=folder/'complete.json'
    if sha_file(receipt_path)!=marker['request_receipts'][names[0]]:raise ValueError('Full accuracy request receipt changed')
    receipt=read_json(receipt_path);path=folder/'events.jsonl.gz'
    if (receipt.get('passed') is not True or receipt.get('request_id')!=request_id
            or receipt.get('events_sha256')!=sha_file(path)):
        raise ValueError('Full accuracy event SHA or identity differs')
    expected={(r['decode_step'],r['layer'],r['stage']):r for r in rows};checked=0
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            event=json.loads(line)
            if not event['evaluable']:continue
            for stage in ('first','corrected'):
                row=expected.get((event['decode_step'],event['target_layer'],stage))
                if row is None:continue
                old=event['full'][stage]
                if (json.loads(row['prediction_ids'])!=old['predicted_experts']
                        or json.loads(row['candidate'])!=old['candidate']
                        or row['fallback_reason']!=old['fallback_reason']):
                    raise RuntimeError('Live full prediction differs from offline full accuracy event')
                checked+=1
    if checked!=len(rows):raise ValueError('Not all live full events had an accuracy comparison')
    return checked


def _save_trial(base,summary,events,maintenance,clock,identity,limit):
    token=_trial_id(summary['request_id'],summary['method'],summary['round'],summary['mode'])
    folder=base/'trials'/token;folder.mkdir(parents=True,exist_ok=True)
    v2_budget(4<<20,limit_bytes=limit)
    _write_csv(folder/'timing_events.csv',events);_write_csv(folder/'maintenance.csv',maintenance)
    atomic_json(folder/'clock_audit.json',clock)
    receipt={'passed':True,'identity':identity,'summary':summary,
             'outputs':{name:sha_file(folder/name) for name in ('timing_events.csv','maintenance.csv','clock_audit.json')},
             'completed_at':now()}
    atomic_json(folder/'complete.json',receipt)
    return receipt


def _load_trial(base,request_id,method,round_index,mode,identity):
    folder=base/'trials'/_trial_id(request_id,method,round_index,mode);path=folder/'complete.json'
    if not path.exists():return None
    value=read_json(path)
    if value.get('passed') is not True or value.get('identity')!=identity:
        raise ValueError('Committed live trial identity changed')
    for name,expected in value['outputs'].items():
        if Path(name).name!=name or sha_file(folder/name)!=expected:raise ValueError('Committed live trial changed')
    return value


def _assemble_event_outputs(base,receipts,limit):
    paths=[]
    for receipt in receipts:
        s=receipt['summary']
        if s['method']=='pure':continue
        path=base/'trials'/_trial_id(s['request_id'],s['method'],s['round'],s['mode'])/'timing_events.csv'
        paths.append(path)
    v2_budget(sum(p.stat().st_size for p in paths)+(16<<20),limit_bytes=limit)
    output=base/'timing_events.csv';tmp=base/'.timing_events.csv.partial';fields=None;groups={}
    with tmp.open('w',encoding='utf-8',newline='') as out:
        writer=None
        for path in paths:
            with path.open(encoding='utf-8',newline='') as src:
                reader=csv.DictReader(src)
                if reader.fieldnames is None:raise ValueError('Live event file has no schema')
                if fields is None:
                    fields=reader.fieldnames;writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
                elif fields!=reader.fieldnames:raise ValueError('Live event schemas differ')
                for row in reader:
                    writer.writerow(row)
                    key=(row['method'],row['stage'],int(row['layer']),row['scope'])
                    groups.setdefault(key,[]).append(row)
        out.flush();os.fsync(out.fileno())
    tmp.replace(output)
    def summarize(values):
        values=sorted(values)
        if not values:return (None,None,None)
        def q(p):
            index=p*(len(values)-1);a=int(index);b=min(a+1,len(values)-1)
            return values[a]+(values[b]-values[a])*(index-a)
        return statistics.mean(values),q(.5),q(.95)
    rows=[]
    for (method,stage,layer,scope),values in sorted(groups.items()):
        row={'method':method,'stage':stage,'layer':layer,'scope':scope,'events':len(values)}
        for field in ('query_to_ready_ms_low','query_to_ready_ms_high','queue_wait_ms','worker_wall_ms',
                      'projection_gpu_stream_span_ms','native_gate_gpu_stream_span_ms'):
            numbers=[float(x[field]) for x in values if x.get(field) not in ('',None)]
            mean,p50,p95=summarize(numbers)
            row[field+'_n']=len(numbers);row[field+'_mean']=mean;row[field+'_p50']=p50;row[field+'_p95']=p95
        rows.append(row)
    _write_csv(base/'timing_summary.csv',rows)
    return ['timing_events.csv','timing_summary.csv']


def run(job):
    import gc
    import torch
    from .history_capture_v2 import GateBank, validate_architecture
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    check_lease(job['lease_path'])
    root=Path(job['output_dir']).resolve();source=Path(job['source_dir']).resolve()
    if root!=ROOT.resolve() or source!=SOURCE.resolve():raise ValueError('Live B must use dedicated paths')
    mode=job.get('mode')
    if mode not in ('smoke','run'):raise ValueError('Live B mode must be smoke or run')
    precheck_path=Path(job['precheck_path']);precheck=read_json(precheck_path)
    if (not precheck.get('passed') or precheck.get('old_route_mode')!='native'
            or job.get('seed')!=17 or job.get('model_key')!='deepseek'):
        raise ValueError('Native precheck or scientific configuration is missing')
    accuracy=read_json(root/'accuracy'/'complete.json')
    if (accuracy.get('passed') is not True or accuracy.get('requests')!=50
            or accuracy.get('binding',{}).get('requests_sha256')!=precheck['requests_sha256']
            or accuracy.get('binding',{}).get('calibration_sha256')!=precheck['calibration_sha256']):
        raise ValueError('Full accuracy does not match the verified source')
    if mode=='run' and not (root/'decode/smoke.complete.json').is_file():
        raise ValueError('Live timing smoke must pass before formal B')
    base=root/'decode';base.mkdir(parents=True,exist_ok=True)
    limit=job.get('result_limit_bytes',16<<30);v2_budget(16<<20,limit_bytes=limit)
    disk_start=time.perf_counter_ns();records,metas,ids=_load_records(job,precheck)
    disk_load_seconds=(time.perf_counter_ns()-disk_start)/1e9
    records_by_id={str(r['id']):r for r in records}
    if mode=='smoke':ids=ids[:1]
    else:_validate_smoke(base,_identity(job,precheck,ids[:1],'smoke',limit))
    identity=_identity(job,precheck,ids,mode,limit)
    start=time.perf_counter_ns();model,tokenizer,loading,proof=load_native(dict(job,model_key='deepseek'))
    del tokenizer,loading
    model_seconds=(time.perf_counter_ns()-start)/1e9
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    if proof!=precheck['model_proof']:raise ValueError('Native model proof changed')
    bank=TimedGate(GateBank.from_checkpoint(job['model_path'],device='cuda:0'))
    raw_history_bytes=sum(value.numel()*value.element_size() for record in records
                          for key,value in record.items() if isinstance(value,torch.Tensor))
    setup={'model_load_seconds':model_seconds,'trace_load_seconds':disk_load_seconds,
           'raw_history_tensor_bytes':raw_history_bytes,'actual_device_map':_device_map(model),'precheck_sha256':sha_file(precheck_path),
           'method_order':list(METHODS),'result_consumer':'cpu','warmup_decode_tokens':8,
           'max_pending_bytes':1<<30,'max_queue_messages':32768,'clock_probe_interval_seconds':1.0,
           'clock_bound_assumptions':'nominal CPU/CUDA rate checked by at least 1 intermediate independent anchor',
           'gpu_timing_interpretation':'GPU stream spans; can include scheduling stalls and are not GPU occupancy',
           'prefill_boundary':'single model-stream synchronize once per request, identical in all methods',
           'decode_wall_ends':'model IDs ready; separately reported all prediction jobs drained',
           'source_sha256':identity,'source_model_proof':proof}
    atomic_json(base/(mode+'.setup.json'),setup)
    receipts=[];build_times={};index_memory={};trial_count=0
    for request_id in ids:
        check_lease(job['lease_path']);request=records_by_id[request_id];meta=metas[request_id]
        templates={}
        for method in METHODS[1:]:
            memory_before=_rss_bytes();before=time.perf_counter_ns()
            templates[method]=_predictor_template(records,request,bank,method,job['lease_path'])
            build_times[request_id+'|'+method]=(time.perf_counter_ns()-before)/1e9
            index_memory[request_id+'|'+method]={'rss_before_bytes':memory_before,'rss_after_bytes':_rss_bytes(),
                                               'note':'process RSS delta includes allocator behavior; not index object size'}
        if mode=='run':
            for method in METHODS:
                check_lease(job['lease_path'])
                # Warmup is real and excluded from recorded measurement rows.
                warm=_load_trial(base,request_id,method,-1,'warmup',identity)
                if warm is None:
                    value,ev,maint,clock=_run_trial(model,spec,modules,request,meta,templates.get(method),method,-1,'warmup',job['lease_path'])
                    _save_trial(base,value,[],[],clock,identity,limit)
        rounds=1 if mode=='smoke' else 3
        for turn in range(rounds):
            order=METHODS[turn:]+METHODS[:turn]
            for method in order:
                check_lease(job['lease_path'])
                receipt=_load_trial(base,request_id,method,turn,mode,identity)
                if receipt is None:
                    summary,events,maintenance,clock=_run_trial(model,spec,modules,request,meta,templates.get(method),method,turn,mode,job['lease_path'])
                    if method in ('time','space'):
                        summary['legacy_event_checks']=_validate_old_predictions(source,request_id,method,events)
                    if method=='full':summary['full_accuracy_event_checks']=_validate_full_predictions(root,request_id,events)
                    if method!='pure':_deadline_summary(summary,events)
                    receipt=_save_trial(base,summary,events,maintenance,clock,identity,limit)
                receipts.append(receipt);trial_count+=1
                print(json.dumps({'phase':'history_live_b_trial','request_id':request_id,'method':method,
                                  'round':turn,'mode':mode,'trials_completed':trial_count}),flush=True)
        del templates;gc.collect()
    setup['offline_build_seconds_by_request_method']=build_times
    setup['offline_index_process_rss_by_request_method']=index_memory
    setup['whole_job_seconds']=(time.perf_counter_ns()-start)/1e9
    atomic_json(base/(mode+'.setup.json'),setup)
    summaries=[r['summary'] for r in receipts]
    if mode=='run':
        controls={(r['request_id'],r['round']):r['model_ms_per_decode_token'] for r in summaries if r['method']=='pure'}
        for row in summaries:
            baseline=controls[(row['request_id'],row['round'])]
            row['extra_ms_per_token_vs_pure']=row['model_ms_per_decode_token']-baseline
        _write_csv(base/'decode_overhead.csv',summaries)
        event_outputs=_assemble_event_outputs(base,receipts,limit)
    name='smoke.complete.json' if mode=='smoke' else 'complete.json'
    result={'passed':True,'mode':mode,'request_count':len(ids),'trials':len(receipts),'identity':identity,
            'token_ids_equal_native':all(r['summary']['token_ids_equal_native'] for r in receipts),
            'clock_uncalibrated_trials':sum(not r['summary']['clock_calibrated'] for r in receipts),
            'scientific_timings_unmeasured_when_clock_invalid':True,
            'trial_receipts':{_trial_id(r['summary']['request_id'],r['summary']['method'],r['summary']['round'],mode):
                              sha_file(base/'trials'/_trial_id(r['summary']['request_id'],r['summary']['method'],r['summary']['round'],mode)/'complete.json')
                              for r in receipts},'setup_sha256':sha_file(base/(mode+'.setup.json')),
            'completed_at':now()}
    if mode=='run':
        result['output_sha256']={name:sha_file(base/name) for name in ['decode_overhead.csv',*event_outputs]}
    check_lease(job['lease_path']);v2_budget(limit_bytes=limit);atomic_json(base/name,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);args=p.parse_args()
    job=read_json(args.job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        # An asynchronous worker wraps its real failure as __cause__. Business
        # revocation is retryable, capacity/OOM is a hard operational failure;
        # neither is an unsupported-scientific-measurement receipt.
        chain=[];item=exc;seen=set()
        while item is not None and id(item) not in seen:
            seen.add(id(item));chain.append(item);item=item.__cause__ or item.__context__
        if any(isinstance(x,BusinessBusy) for x in chain):raise SystemExit(75)
        if any(type(x).__name__ in ('OutOfMemoryError','CudaOutOfMemoryError')
               or 'cuda out of memory' in str(x).lower()
               or 'global results budget reached' in str(x).lower()
               or 'disk reserve of 20 gib reached' in str(x).lower() for x in chain):
            raise
        # Stop B explicitly; no false event or success markers are published.
        check_lease(job.get('lease_path'))
        v2_budget(16<<10,limit_bytes=job.get('result_limit_bytes',16<<30))
        path=Path(job['output_dir'])/'decode'/'unmeasured.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(path,{'passed':False,'status':'unmeasured','mode':job.get('mode'),
                          'reason':type(exc).__name__+': '+str(exc),'recorded_at':now()})
        print(json.dumps({'phase':'history_live_b_unmeasured','reason':type(exc).__name__+': '+str(exc)}),flush=True)
        raise SystemExit(0)


if __name__=='__main__':main()
