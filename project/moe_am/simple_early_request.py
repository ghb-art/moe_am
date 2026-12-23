"""Guarded serial real-model request timing for one locked simple predictor.

This worker does not start services or containers. It keeps the old model,
gate, 50-request history and one shared index; each trial has at most one
request view. Prediction results never modify native model routing.
"""
from __future__ import annotations

import argparse
from array import array
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time
import uuid

from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .history_v2_budget import v2_budget
from . import local_cross_layer_request as previous

ROOT=Path('/opt/moe/data/results/simple_early_routing_v1')
PARENT=Path('/opt/moe/data/results/local_cross_layer_noextra_v1')
LAYERS=tuple(range(2,27))
LIMIT=24 << 30
METHODS=('pure','zero','A','selected')
SOURCE_NAMES=('simple_early_request.py','simple_early_online.py','local_cross_layer_request.py',
    'local_cross_layer_index.py','noextra_candidates.py','history_live_b.py','history_capture_v2.py',
    'history_evaluation.py','joint_adapters.py','joint_collector.py','collector.py','adapters.py',
    'noextra_measure.py','noextra_precision.py','history_v2_budget.py','common.py')


class Timer:
    """Same fixed-capacity CPU timing storage for each of the four groups."""
    def __init__(self, capacity=64):
        if capacity!=64:raise ValueError('The fixed 64-token capacity is required')
        self.capacity=capacity;self.step=None
        self.first=array('d',[-1.0])*(capacity*len(LAYERS))
        self.corrected=array('d',[-1.0])*(capacity*len(LAYERS))
        self.maintenance={k:array('d',[-1.0])*capacity for k in ('begin','reveal','commit','native_id_capture')}
        self.maintenance_count={k:array('i',[0])*capacity for k in self.maintenance}

    def begin_step(self, step):
        if type(step) is not int or not 0 <= step < self.capacity:raise ValueError('Invalid timed decode step')
        self.step=step

    def event(self, stage, layer, start):
        if self.step is None or stage not in ('first','corrected') or layer not in LAYERS:
            raise ValueError('Invalid prediction timing coordinate')
        values=self.first if stage=='first' else self.corrected
        index=self.step*len(LAYERS)+layer-2
        if values[index]>=0:raise ValueError('Duplicate prediction timing')
        values[index]=(time.perf_counter_ns()-start)/1e6

    def add_maintenance(self, kind, start):
        if self.step is None or kind not in self.maintenance:raise ValueError('Invalid maintenance timing')
        elapsed=(time.perf_counter_ns()-start)/1e6
        values=self.maintenance[kind];counts=self.maintenance_count[kind]
        if counts[self.step]==0:values[self.step]=0.0
        values[self.step]+=elapsed;counts[self.step]+=1

    def snapshot(self, steps, active):
        if type(steps) is not int or not 0<=steps<=self.capacity:raise ValueError('Invalid timing sample count')
        rows=[]
        for step in range(steps):
            a=list(self.first[step*25:(step+1)*25]);b=list(self.corrected[step*25:(step+1)*25])
            if active and (any(v<0 for v in a) or any(v<0 for v in b)):
                raise ValueError('Prediction event timing is incomplete')
            if not active and (any(v>=0 for v in a) or any(v>=0 for v in b)):
                raise ValueError('Pure model must not record prediction events')
            maintenance={k:(values[step] if self.maintenance_count[k][step] else None)
                         for k,values in self.maintenance.items()}
            # All these CPU intervals are serial/non-overlapping. This is not
            # the independent whole-token or request wall clock.
            occupied=([*a,*b] if active else [])+[v for v in maintenance.values() if v is not None]
            rows.append({'decode_step':step,'first_ms':a if active else None,
                'corrected_ms':b if active else None,'maintenance_ms':maintenance,
                'maintenance_counts':{k:int(v[step]) for k,v in self.maintenance_count.items()},
                'prediction_and_maintenance_active_ms':sum(occupied) if occupied else None})
        return rows


class TimedPredictor:
    """Wrap A or SimpleRequest without allocating another request view."""
    def __init__(self, inner, timer, reference=None, state_verifier=None):
        self.inner=inner;self.timer=timer;self.reference=reference;self.reference_checks=0
        self.state_verifier=state_verifier;self.state_checks=0;self.direct_state_not_applicable=0
    def __getattr__(self,name):return getattr(self.inner,name)
    def _maintenance(self,name,*args):
        start=time.perf_counter_ns()
        try:return getattr(self.inner,name)(*args)
        finally:self.timer.add_maintenance({'begin_token':'begin','finish_token':'commit',
             'reveal':'reveal','capture_native_ids':'native_id_capture'}[name],start)
    def begin_token(self,step):return self._maintenance('begin_token',step)
    def reveal(self,*args):return self._maintenance('reveal',*args)
    def finish_token(self):return self._maintenance('finish_token')
    def capture_native_ids(self,*args):return self._maintenance('capture_native_ids',*args)
    def first(self,layer,z):
        start=time.perf_counter_ns()
        try:result=self.inner.first(layer,z)
        finally:self.timer.event('first',layer,start)
        return self._verify('first',layer,result)
    def correct(self,layer,z,m):
        start=time.perf_counter_ns()
        try:result=self.inner.correct(layer,z,m)
        finally:self.timer.event('corrected',layer,start)
        return self._verify('corrected',layer,result)
    def _verify(self,stage,layer,result):
        if self.reference is not None:
            expected=self.reference[(self.timer.step,layer,stage)]
            if (set(result['ids'])!=set(expected['predicted_experts'])
                    or result.get('fallback_reason')!=expected.get('fallback_reason')):
                raise ValueError('Real-model prediction differs from locked native replay')
            self.reference_checks+=1
        if self.state_verifier is not None:
            if self.state_verifier(self.timer.step,layer,stage,result):self.state_checks+=1
            else:self.direct_state_not_applicable+=1
        return result


def observer_class(timer, chosen):
    """Install hooks only on the original model, never the separate GateBank."""
    base=previous.SerialObserver
    class Observer(base):
        def pre(self,module,args,kwargs):
            if self.calls>0:timer.begin_step(self.calls-1)
            return super().pre(module,args,kwargs)
        def norm(self,layer):
            if self.method=='baseline':
                def baseline(module,args,kwargs):
                    if self.phase!='decode':return
                    target=layer+1;z=self.hidden_input(args,kwargs).detach();self.verify('residual',layer,z)
                    if layer==26:return
                    self.z[target]=z
                    start=time.perf_counter_ns()
                    try:self.bank.route(target,z,'native')
                    finally:timer.event('first',target,start)
                    self.ready[target]=1;self.prediction_count+=1
                return baseline
            hook=super().norm(layer)
            return hook
        def moe(self,layer):
            if self.method=='baseline':
                def baseline(module,args,output):
                    if self.phase!='decode':return
                    value=self.tensor_output(output).detach();self.verify('ffn',layer,value)
                    if 1<=layer<=25:
                        target=layer+1;z=self.z.pop(target)
                        # The BF16 z+real_m operation is part of the corrected
                        # CPU-ready timing, not a free argument computation.
                        start=time.perf_counter_ns()
                        try:self.bank.route(target,z+value,'native')
                        finally:timer.event('corrected',target,start)
                        if self.ready.get(target)!=1:raise RuntimeError('Correction preceded first prediction')
                        self.ready[target]=2;self.prediction_count+=1
                return baseline
            hook=super().moe(layer)
            return hook
        def gate(self,layer):
            hook=super().gate(layer)
            def capture(module,args,output):
                result=hook(module,args,output)
                if self.phase=='decode' and chosen=='previous_ids' and self.predictor is not None and layer in LAYERS:
                    if not isinstance(output,tuple) or len(output)!=3:raise ValueError('Native gate return changed')
                    self.predictor.capture_native_ids(layer,output[2])
                return result
            return capture
    return Observer


def _trial(*args, timer, chosen, **kwargs):
    original=previous.SerialObserver
    try:
        previous.SerialObserver=observer_class(timer,chosen)
        return previous._trial(*args,**kwargs)
    finally:
        previous.SerialObserver=original


def _safe(folder,rel,wanted):
    folder=Path(folder).resolve();raw=folder/rel;path=raw.resolve()
    if raw.is_symlink() or not path.is_relative_to(folder) or not path.is_file() or sha_file(path)!=wanted:
        raise ValueError('Missing, unsafe or changed artifact: '+str(raw))
    return path


def _confirmation(job,root,protocol,manifest,sources):
    selection_path=root/'selection.json';selection=read_json(selection_path)
    if (sha_file(selection_path)!=job['selection_sha256'] or selection.get('passed') is not True
            or selection.get('protocol_sha256')!=job['protocol_sha256']
            or selection.get('winner') not in protocol['candidate_complexity_order']):
        raise ValueError('A predeclared locked winner is required')
    explore=root/'explore/complete.json';confirm=root/'confirm/complete.json'
    summary=root/'confirm_summary/complete.json';rec=read_json(summary)
    if (rec.get('passed') is not True or rec.get('accuracy_only') is not True
            or rec.get('phase')!='confirm_summary' or rec.get('winner')!=selection['winner']
            or rec.get('selection_sha256')!=job['selection_sha256']
            or rec.get('protocol_sha256')!=job['protocol_sha256']
            or rec.get('event_manifest_sha256')!=job['event_manifest_sha256']
            or rec.get('exploration_complete_sha256')!=sha_file(explore)
            or rec.get('confirmation_complete_sha256')!=sha_file(confirm)
            or rec.get('run_config_sha256')!=sha_file(root/'run_config.json')
            or rec.get('source_sha256')!=sources or rec.get('requests_confirmation')!=25
            or rec.get('requests_descriptive')!=50
            or rec.get('statistics_source_sha256')!=sha_file(Path(__file__).parent/'simple_early_stats.py')
            or rec.get('results_source_sha256')!=sha_file(Path(__file__).parent/'simple_early_results.py')
            or selection.get('exploration_complete_sha256')!=sha_file(explore)
            or rec.get('coverage_verified') is not True or rec.get('coverage_complete') is not True
            or not isinstance(rec.get('outputs'),dict) or not rec['outputs']):
        raise ValueError('Complete, independently covered confirmation accuracy is required')
    for name,wanted in rec['outputs'].items():_safe(summary.parent,name,wanted)
    done=read_json(confirm)
    if (done.get('passed') is not True or done.get('requests')!=25 or done.get('mode')!='confirm'
            or done.get('selection_sha256')!=job['selection_sha256']
            or done.get('protocol_sha256')!=job['protocol_sha256']
            or done.get('event_manifest_sha256')!=job['event_manifest_sha256']
            or done.get('source_sha256')!=sources or done.get('request_ids')!=protocol['split']['confirmation_ids']
            or done.get('methods')!=['zero',selection['winner'],'A']):
        raise ValueError('Confirmation replay identity differs')
    from .simple_early_experiment import _folder
    ids=done['request_ids'];inventory=done.get('request_receipts')
    if not isinstance(inventory,dict) or set(inventory)!={_folder(rid) for rid in ids}:
        raise ValueError('Confirmation request receipts are incomplete')
    for rid in ids:
        folder=confirm.parent/'requests'/_folder(rid)
        path=_safe(folder,'complete.json',inventory[folder.name]);entry=read_json(path)
        n=manifest['requests'][rid]['n_decode']
        if (entry.get('passed') is not True or entry.get('request_id')!=rid
                or entry.get('identity')!=done.get('identity')
                or entry.get('trace_sha256')!=manifest['requests'][rid]['trace_sha256']
                or entry.get('rows')!=n*len(LAYERS)*2*3):
            raise ValueError('Confirmation request coverage differs')
        _safe(folder,'events.jsonl.gz',entry['events_sha256'])
    return selection,sha_file(summary)


def _request_sources(job):
    wanted=job.get('request_source_sha256')
    actual={name:sha_file(Path(__file__).parent/name) for name in SOURCE_NAMES}
    if not isinstance(wanted,dict) or wanted!=actual:
        raise ValueError('Frozen timing worker, adapter or original helper sources differ')
    return actual


def _inputs(job,protocol):
    """Bind the exact parent inputs, source precheck and old device placement."""
    supplement=read_json(PARENT/'summary_supplement.complete.json')
    parent_config=read_json(_safe(PARENT,'run_config.json',supplement['run_config_sha256']))
    audit=read_json(_safe(PARENT,'audit.json',parent_config['source_audit_sha256']))
    receipt=read_json(_safe(PARENT/'inputs','complete.json',audit['original_inputs_receipt_sha256']))
    path=_safe(PARENT/'inputs','gsm8k_50.jsonl',audit['original_inputs_sha256'])
    if (not audit.get('passed') or not receipt.get('passed') or receipt.get('inputs_sha256')!=sha_file(path)
            or audit.get('source_requests_sha256')!=protocol['requests_sha256']):
        raise ValueError('Recovered original GSM8K inputs are not bound to A')
    prepath=Path(job['precheck_path']).resolve()
    if sha_file(prepath)!=audit['precheck_sha256']:
        raise ValueError('Original source precheck SHA differs')
    pre=read_json(prepath)
    if (not pre.get('passed') or pre.get('requests_sha256')!=protocol['requests_sha256']
            or pre.get('timing_request_ids')!=protocol['timing_request_ids']
            or len(pre['timing_request_ids'])!=5 or len(set(pre['timing_request_ids']))!=5):
        raise ValueError('The fixed five timing requests differ')
    inputs={row['id']:row['prompt'] for row in previous._load_rows(path)}
    if len(inputs)!=50 or any(rid not in inputs for rid in pre['timing_request_ids']):
        raise ValueError('Recovered original question inputs are incomplete')
    parent=read_json(PARENT/'complete.json');selection=read_json(_safe(PARENT,'selection.json',parent['selection_sha256']))
    run=(PARENT/selection['request_run_rel']).resolve()
    if not run.is_relative_to(PARENT.resolve()):raise ValueError('Parent timing path escapes parent')
    _safe(run,'complete.json',parent['request_complete_sha256'])
    prior=read_json(run/'setup.json')
    parent_memory=read_json(_safe(PARENT,'setup_and_memory.json',parent['outputs']['setup_and_memory.json']))
    if prior!=parent_memory.get('request_setup'):
        raise ValueError('Parent timing setup differs from its hash-bound final output')
    actual=prior.get('model_devices',{}).get('parameter_elements_by_device')
    if not isinstance(actual,dict) or actual.get('cuda:0')!=15706484224:
        raise ValueError('Parent actual model placement is not the required A placement')
    return pre,inputs,actual,sha_file(run/'setup.json')


def _smoke_prediction_reference(root,rid,method,protocol,selection,job):
    """Read only the relevant locked accuracy phase, outside request timing."""
    import gzip
    from .simple_early_experiment import _folder
    phase='explore' if rid in protocol['split']['exploration_ids'] else 'confirm'
    if phase=='confirm' and rid not in protocol['split']['confirmation_ids']:
        raise ValueError('Smoke request is outside both registered partitions')
    expected_phase=(selection['exploration_complete_sha256'] if phase=='explore'
                    else read_json(root/'confirm_summary/complete.json')['confirmation_complete_sha256'])
    phase_dir=root/phase;complete=read_json(_safe(phase_dir,'complete.json',expected_phase))
    folder=phase_dir/'requests'/_folder(rid)
    receipt=read_json(_safe(folder,'complete.json',complete['request_receipts'][folder.name]))
    if receipt.get('passed') is not True or receipt.get('request_id')!=rid:
        raise ValueError('Prediction smoke reference request differs')
    path=_safe(folder,'events.jsonl.gz',receipt['events_sha256'])
    reference={}
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row.get('method')!=method:continue
            key=(row['decode_step'],row['layer'],row['stage'])
            if row.get('request_id')!=rid or key in reference:
                raise ValueError('Prediction smoke reference coordinates differ')
            reference[key]=row
    if not reference:raise ValueError('Selected prediction smoke reference is absent')
    return reference


def _smoke_state_verifier(record,gate,winner):
    """Construct only legally available expected inputs after actual sealing."""
    import torch
    from .simple_early_experiment import _revealed
    from .simple_early_methods import BranchValue,predict,predict_corrected
    def verify(step,layer,stage,actual):
        event=_revealed(record,step,layer,gate.device)
        if stage=='first':
            expected=predict(winner,event)
        else:
            true_m=BranchValue(str(record['id']),step,layer-1,'m',
                               record['ffn'][step,layer-1].to(gate.device))
            expected=predict_corrected(winner,event,true_m)
        state=actual.get('state');wanted=expected.state
        if state is None or wanted is None:
            if (state is not None or wanted is not None or expected.direct_ids is None
                    or stage!='first' or winner!='previous_ids' or step==0):
                raise ValueError('Real smoke direct-ID/state form differs from legal replay')
            return False
        if (state.dtype!=torch.bfloat16 or wanted.dtype!=torch.bfloat16
                or not torch.equal(state.reshape(-1),wanted.reshape(-1))):
            raise ValueError('Real selected BF16 prediction state differs from legal replay')
        return True
    return verify


def _smoke_evidence(folder, identity, ids, winner):
    rec=_validate_complete(folder,identity,ids,('A','selected'),1)
    if (rec.get('passed') is not True or rec.get('identity')!=identity or rec.get('mode')!='request_smoke'
            or rec.get('request_ids')!=ids or rec.get('winner')!=winner or rec.get('trials')!=4
            or rec.get('methods')!=['A','selected']):
        raise ValueError('Two-request real-model smoke is incomplete')
    expected={(rid,method) for rid in ids for method in ('A','selected')}
    seen=set()
    for name,wanted in rec.get('trials_sha256',{}).items():
        trial=read_json(_safe(folder/'trials',name,wanted));key=(trial.get('request_id'),trial.get('method'))
        steps=trial.get('real_decode_forwards');counts=trial.get('bitwise_native_smoke_checks')
        if type(steps) is not int or steps<=0 or key in seen or key not in expected:
            raise ValueError('Real-model smoke request coordinates differ')
        wanted_counts={k:steps*(27 if k in ('a','ffn') else 26)
                       for k in ('a','ffn','residual','logits','weights','ids')}
        if (counts!=wanted_counts or not trial.get('passed')
                or trial.get('live_prediction_reference_checks')!=steps*25*2):
            raise ValueError('Real native branch/residual/Gate smoke was not complete')
        if trial.get('method')=='selected':
            checked=trial.get('live_prediction_state_checks');direct=trial.get('direct_state_not_applicable')
            if type(checked) is not int or type(direct) is not int or checked+direct!=steps*25*2:
                raise ValueError('Real selected prediction state coverage is incomplete')
        seen.add(key)
    if seen!=expected:raise ValueError('Real-model smoke trial inventory missing')
    return sha_file(folder/'complete.json')


def _validate_complete(folder,identity,ids,methods,rounds,*,done=None):
    done=read_json(folder/'complete.json') if done is None else done
    if (done.get('passed') is not True or done.get('identity')!=identity or done.get('request_ids')!=ids
            or done.get('methods')!=list(methods) or done.get('rounds')!=rounds
            or done.get('trials')!=len(ids)*len(methods)*rounds):
        raise ValueError('Committed timing phase identity or scope differs')
    groups=done.get('groups_sha256');trials=done.get('trials_sha256')
    if not isinstance(groups,dict) or len(groups)!=len(ids) or not isinstance(trials,dict):
        raise ValueError('Committed timing groups are incomplete')
    if sha_file(folder/'setup.json')!=done.get('setup_sha256'):
        raise ValueError('Committed timing setup changed')
    setup=read_json(folder/'setup.json');session_inventory=setup.get('sessions_sha256')
    if not isinstance(session_inventory,dict) or not session_inventory:
        raise ValueError('Committed timing worker sessions are absent')
    for name,wanted in session_inventory.items():
        entry=read_json(_safe(folder/'sessions',name,wanted))
        if (entry.get('passed') is not True or entry.get('identity')!=identity
                or not name.endswith('.json') or entry.get('session')!=name[:-5]
                or entry.get('actual_parameter_devices',{}).get('parameter_elements_by_device',{}).get('cuda:0')!=15706484224):
            raise ValueError('Committed worker loading session identity or device differs')
    seen=set();matched=set();generated={};used_sessions={}
    for group_name,wanted in groups.items():
        group=read_json(_safe(folder/'groups',group_name,wanted));rid=group.get('request_id')
        if (not group.get('passed') or group.get('identity')!=identity or rid not in ids or rid in matched
                or not group.get('session') or len(group.get('trials_sha256',{}))!=len(methods)*rounds):
            raise ValueError('Timing request group identity differs')
        if tuple(methods)==METHODS:
            warmups=group.get('warmups')
            if not isinstance(warmups,dict) or set(warmups)!=set(METHODS):
                raise ValueError('Per-method request warmup receipts are incomplete')
            for value in warmups.values():
                if (not isinstance(value,dict) or type(value.get('decode_forwards')) is not int
                        or value['decode_forwards']!=8 or not isinstance(value.get('wall_ms'),(int,float))
                        or value['wall_ms']<0):
                    raise ValueError('Invalid observed request warmup')
        session_name=group['session']+'.json'
        if session_inventory.get(session_name)!=group.get('setup_session_sha256'):
            raise ValueError('Timing group session setup differs')
        used_sessions[session_name]=group['setup_session_sha256']
        matched.add(rid)
        for name,wanted_trial in group['trials_sha256'].items():
            if trials.get(name)!=wanted_trial:raise ValueError('Trial inventory differs from request group')
            trial=read_json(_safe(folder/'trials',name,wanted_trial))
            key=(rid,trial.get('method'),trial.get('round'))
            if (not trial.get('passed') or trial.get('identity')!=identity or trial.get('request_id')!=rid
                    or trial.get('session')!=group['session'] or key in seen
                    or trial.get('method') not in methods or trial.get('round') not in range(rounds)):
                raise ValueError('Timing trial identity differs')
            rnd=trial['round'];order=methods[rnd%len(methods):]+methods[:rnd%len(methods)]
            start,end=trial.get('trial_outer_start_monotonic_ns'),trial.get('trial_outer_end_monotonic_ns')
            if (trial.get('execution_position')!=order.index(trial['method'])
                    or type(start) is not int or type(end) is not int or not 0<start<end
                    or not trial.get('generated_token_ids') or not trial.get('stop_reason')):
                raise ValueError('Actual trial position, boundary or output is invalid')
            signature=(tuple(trial['generated_token_ids']),trial['stop_reason'])
            if rid in generated and generated[rid]!=signature:
                raise ValueError('Real generated tokens or stop reasons differ between methods')
            generated[rid]=signature
            seen.add(key)
    if used_sessions!=session_inventory or len(seen)!=len(ids)*len(methods)*rounds or set(trials)!={k for g in groups for k in
            read_json(folder/'groups'/g)['trials_sha256']}:
        raise ValueError('Timing trial coordinates are incomplete')
    outputs=done.get('outputs')
    required={'request_latency.csv','token_timing.csv','event_timing.csv','timing_summary.csv','request_summary.csv'}
    if tuple(methods)==METHODS:required.add('paired_request_ci.json')
    if not isinstance(outputs,dict) or not required.issubset(outputs):
        raise ValueError('Timing output inventory is incomplete')
    for name,wanted in outputs.items():_safe(folder,name,wanted)
    return done


def _csv(path,rows,fields):
    tmp=path.with_name('.'+path.name+'.partial')
    with tmp.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)


def _stats(values):
    values=sorted(float(v) for v in values if v is not None)
    if not values:return {'n':0,'mean':None,'p50':None,'p95':None}
    def quantile(p):
        point=(len(values)-1)*p;lo=int(point);hi=min(lo+1,len(values)-1)
        return values[lo]+(values[hi]-values[lo])*(point-lo)
    return {'n':len(values),'mean':statistics.mean(values),'p50':quantile(.5),'p95':quantile(.95)}


def _summaries(trials,events,tokens):
    timing=[];requests=[]
    for method in METHODS:
        for stage in ('first','corrected'):
            for period in ('all','early','late'):
                for layer in ('all',*LAYERS):
                    data=[r['elapsed_ms'] for r in events if r['method']==method and r['stage']==stage
                          and (layer=='all' or r['layer']==layer)
                          and (period=='all' or r['token_period']==period)]
                    if data:timing.append({'method':method,'stage':stage,'period':period,'layer':layer,**_stats(data)})
        for period in ('all','early','late'):
            data=[r['prediction_and_maintenance_active_ms'] for r in tokens if r['method']==method
                  and r['prediction_and_maintenance_active_ms'] is not None
                  and (period=='all' or r['token_period']==period)]
            if data:timing.append({'method':method,'stage':'prediction_plus_maintenance',
                                   'period':period,'layer':'all',**_stats(data)})
        sample=[r for r in trials if r['method']==method]
        if not sample:continue
        result={'method':method,'trials':len(sample)}
        for field in ('request_wall_ms','prefill_first_token_ready_wall_ms','decode_wall_ms',
                      'decode_ms_per_token','real_decode_forwards','constructor_ms','release_with_gc_ms'):
            info=_stats(r.get(field) for r in sample)
            for key,value in info.items():result[field+'_'+key]=value
        for group,field,label in (('memory_after_index','rss_bytes','rss_steady_bytes'),
                ('memory_after_index','pss_bytes','pss_steady_bytes'),
                ('memory_after_index','cuda_allocated_bytes','cuda_allocated_steady_bytes'),
                ('memory_after_index','cuda_reserved_bytes','cuda_reserved_steady_bytes'),
                ('memory_after_release','rss_bytes','rss_after_release_bytes'),
                ('memory_after_release','pss_bytes','pss_after_release_bytes'),
                ('memory_after_release','cuda_allocated_bytes','cuda_allocated_after_release_bytes'),
                ('memory_after_release','cuda_reserved_bytes','cuda_reserved_after_release_bytes'),
                ('gpu_peak','allocated_bytes','cuda_allocated_peak_bytes'),
                ('gpu_peak','reserved_bytes','cuda_reserved_peak_bytes')):
            info=_stats(r.get(group,{}).get(field) for r in sample)
            result[label+'_mean']=info['mean']
            values=[r.get(group,{}).get(field) for r in sample]
            result[label+'_max']=max((x for x in values if x is not None),default=None)
        for field in ('rss_bytes','pss_bytes','cuda_allocated_bytes','cuda_reserved_bytes'):
            values=[]
            for row in sample:
                before=row.get('memory_before',{}).get(field);after=row.get('memory_after_index',{}).get(field)
                if before is not None and after is not None:values.append(after-before)
            result['predictor_increment_'+field+'_mean']=statistics.mean(values) if values else None
            result['predictor_increment_'+field+'_max']=max(values) if values else None
        requests.append(result)
    return timing,requests


def _paired_request_ci(trials,ids,methods,*,seed=17,repetitions=2000):
    if tuple(methods)!=METHODS:return None
    by={(r['request_id'],r['method'],r['round']):r for r in trials}
    if len(by)!=len(ids)*len(methods)*4:
        raise ValueError('Paired request timing grid incomplete')
    output={}
    for reference in ('pure','zero','A'):
        deltas=[]
        for rid in ids:
            pairs=[]
            for rnd in range(4):
                a=by[rid,'selected',rnd];b=by[rid,reference,rnd]
                if a['session']!=b['session']:raise ValueError('Paired methods use different request sessions')
                pairs.append(float(a['request_wall_ms'])-float(b['request_wall_ms']))
            deltas.append(statistics.mean(pairs))
        rng=random.Random(seed)
        draws=sorted(statistics.mean(deltas[rng.randrange(len(deltas))] for _ in deltas)
                     for _ in range(repetitions))
        def q(p):
            position=(len(draws)-1)*p;lo=int(position);hi=min(lo+1,len(draws)-1)
            return draws[lo]+(draws[hi]-draws[lo])*(position-lo)
        output['selected_minus_'+reference]={'mean_delta_ms':statistics.mean(deltas),
            'ci_low_ms':q(.025),'ci_high_ms':q(.975),'per_request_delta_ms':dict(zip(ids,deltas)),
            'requests':len(ids),'rounds_per_request':4,'seed':seed,'bootstrap_repetitions':repetitions,
            'scope':'conditional on these five fixed requests and serial measurement conditions'}
    return output


def run(job):
    import torch
    from .simple_early_experiment import configuration
    from .history_capture_v2 import GateBank,validate_architecture,runtime_precision
    from .history_live_b import _device_map,_load_records
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .local_cross_layer_index import SharedLocalIndex
    from .noextra_candidates import candidate_for_request
    from .simple_early_online import SimpleRequest
    from .noextra_measure import memory_snapshot
    from .noextra_precision import settings as precision_settings

    lease=job['lease_path'];check_lease(lease);v2_budget(32 << 20,limit_bytes=LIMIT)
    root,protocol,manifest,sources=configuration(job)
    if root!=ROOT.resolve() or job.get('mode') not in ('request_smoke','request_run') or job.get('seed')!=17:
        raise ValueError('Wrong timing phase or registered experiment identity')
    precision_path=Path(protocol['precision_settings_path']).resolve()
    if (precision_path!=(PARENT/'precision_settings.json').resolve()
            or sha_file(precision_path)!=protocol['precision_settings_sha256']):
        raise ValueError('Frozen precision settings source differs')
    precision=read_json(precision_path)
    if precision.get('passed') is not True or precision.get('settings')!=precision_settings():
        raise ValueError('BF16/FP16 reduction settings differ from frozen precision')
    request_sources=_request_sources(job)
    selection,summary_sha=_confirmation(job,root,protocol,manifest,sources)
    winner=selection['winner']
    pre,inputs,wanted_devices,parent_setup_sha=_inputs(job,protocol)
    smoke_ids=pre['timing_request_ids'][:2]
    smoke_identity=digest({'protocol':job['protocol_sha256'],'event_manifest':job['event_manifest_sha256'],
        'selection':job['selection_sha256'],'confirmation_summary':summary_sha,'request_sources':request_sources,
        'parent_setup_sha256':parent_setup_sha,'mode':'request_smoke','ids':smoke_ids,'winner':winner})
    is_smoke=job['mode']=='request_smoke';ids=smoke_ids if is_smoke else pre['timing_request_ids']
    methods=('A','selected') if is_smoke else METHODS;rounds=1 if is_smoke else 4
    smoke_sha=None if is_smoke else _smoke_evidence(root/'request_timing/smoke',smoke_identity,smoke_ids,winner)
    identity=smoke_identity if is_smoke else digest({'protocol':job['protocol_sha256'],
        'event_manifest':job['event_manifest_sha256'],'selection':job['selection_sha256'],
        'confirmation_summary':summary_sha,'request_sources':request_sources,'parent_setup_sha256':parent_setup_sha,
        'mode':'request_run','ids':ids,'winner':winner,'smoke_sha256':smoke_sha})
    folder=root/'request_timing'/('smoke' if is_smoke else 'run')
    folder.mkdir(parents=True,exist_ok=True);(folder/'groups').mkdir(exist_ok=True);(folder/'trials').mkdir(exist_ok=True)
    (folder/'sessions').mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        return _validate_complete(folder,identity,ids,methods,rounds)
    started=time.perf_counter();records,metas,timing_ids=_load_records(job,pre);trace_load=time.perf_counter()-started
    byid={str(row['id']):row for row in records}
    if len(byid)!=50 or set(byid)!=set(inputs) or timing_ids!=protocol['timing_request_ids']:
        raise ValueError('Raw 50-request history or fixed timing sample differs')
    for rid,record in byid.items():
        if (record['trace_sha256']!=manifest['requests'][rid]['trace_sha256']
                or record['a'].shape[0]!=manifest['requests'][rid]['n_decode']):
            raise ValueError('Real request trace differs from frozen independent manifest')
    calibration=read_json(Path(job['source_dir'])/'route_replay_audit.json')
    if calibration.get('precision')!=runtime_precision():raise ValueError('Original native precision differs')
    started=time.perf_counter();model,tokenizer,loading,proof=load_native(job);model_load=time.perf_counter()-started
    if proof!=pre['model_proof']:raise ValueError('Official model proof differs')
    devices=_device_map(model)
    if devices.get('parameter_elements_by_device')!=wanted_devices:
        raise ValueError('Actual model parameter residency differs from frozen A')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    started=time.perf_counter();bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0');gate_load=time.perf_counter()-started
    started=time.perf_counter();shared=SharedLocalIndex(records,bank,lease_path=lease);index_build=time.perf_counter()-started
    session=uuid.uuid4().hex
    setup={'passed':True,'identity':identity,'session':session,'winner':winner,'trace_load_seconds':trace_load,
        'model_load_seconds':model_load,'gate_load_seconds':gate_load,'shared_index_build_seconds':index_build,
        'actual_parameter_devices':devices,'original_parent_setup_sha256':parent_setup_sha,
        'runtime_precision':runtime_precision(),'reduction_settings':precision['settings'],
        'model_and_index_memory':memory_snapshot(),
        'request_sources_sha256':request_sources,'execution':'serial','consumer':'cpu',
        'timing_storage':'same fixed CPU arrays for pure, zero, A, and selected; not prediction storage'}
    session_path=folder/'sessions'/(session+'.json');atomic_json(session_path,setup)

    def make_predictor(method,row,timer,reference=None,state_verifier=None):
        if method not in ('A','selected'):return None
        view=candidate_for_request(shared,row,version='A',capacity=64,enabled=[])
        inner=view if method=='A' else SimpleRequest(view,winner)
        return TimedPredictor(inner,timer,reference,state_verifier)

    groups={};trials={};sessions={}
    for rid in ids:
        row=byid[rid];meta=metas[rid];prompt=inputs[rid]
        group_name=hashlib.sha256(rid.encode()).hexdigest()[:24]+'.json';group_path=folder/'groups'/group_name
        if group_path.exists():
            group=read_json(group_path)
            if (not group.get('passed') or group.get('identity')!=identity or group.get('request_id')!=rid
                    or len(group.get('trials_sha256',{}))!=len(methods)*rounds):
                raise ValueError('Previously committed request group differs')
            session_name=group['session']+'.json'
            _safe(folder/'sessions',session_name,group['setup_session_sha256'])
            sessions[session_name]=group['setup_session_sha256']
            for name,wanted in group['trials_sha256'].items():_safe(folder/'trials',name,wanted)
            groups[group_name]=sha_file(group_path);trials.update(group['trials_sha256']);continue
        warmups={}
        if not is_smoke:
            for method in methods:
                check_lease(lease);timer=Timer();pred=make_predictor(method,row,timer)
                warm_started=time.perf_counter_ns()
                warm_result,_=_trial(model,tokenizer,spec,modules,bank,pred,row,prompt,meta,
                    'optimized_local' if pred is not None else 'baseline' if method=='zero' else 'pure',
                    lease,9,timer=timer,chosen=winner if method=='selected' else None)
                warmups[method]={'wall_ms':(time.perf_counter_ns()-warm_started)/1e6,
                                 'decode_forwards':warm_result['real_decode_forwards'],
                                 'stop_reason':warm_result['stop_reason']}
                if warm_result['real_decode_forwards']!=8:
                    raise ValueError('Natural EOS prevented the required eight-decode warmup')
                del pred,timer;gc.collect()
        group_trials={}
        for round_id in range(rounds):
            offset=round_id%len(methods);order=methods[offset:]+methods[:offset]
            for position,method in enumerate(order):
                check_lease(lease);v2_budget(2 << 20,limit_bytes=LIMIT)
                timer=Timer();before=memory_snapshot()
                reference=(_smoke_prediction_reference(root,rid,'A' if method=='A' else winner,protocol,selection,job)
                           if is_smoke else None)
                state_verifier=_smoke_state_verifier(row,bank,winner) if is_smoke and method=='selected' else None
                start=time.perf_counter_ns()
                pred=make_predictor(method,row,timer,reference,state_verifier);constructor_ms=(time.perf_counter_ns()-start)/1e6
                after_index=memory_snapshot();torch.cuda.reset_peak_memory_stats(0)
                begin=time.monotonic_ns()
                result,count=_trial(model,tokenizer,spec,modules,bank,pred,row,prompt,meta,
                    'optimized_local' if pred is not None else 'baseline' if method=='zero' else 'pure',
                    lease,9 if is_smoke else 65,verify_inputs=is_smoke,timer=timer,
                    chosen=winner if method=='selected' else None)
                end=time.monotonic_ns()
                peak={'allocated_bytes':torch.cuda.max_memory_allocated(0),'reserved_bytes':torch.cuda.max_memory_reserved(0)}
                steps=result['real_decode_forwards'];timings=timer.snapshot(steps,method!='pure')
                prediction_checks=pred.reference_checks if is_smoke else None
                if is_smoke and prediction_checks!=steps*25*2:
                    raise ValueError('Real prediction smoke did not cover all locked replay events')
                state_checks=pred.state_checks if state_verifier is not None else None
                state_direct=pred.direct_state_not_applicable if state_verifier is not None else None
                if state_verifier is not None and state_checks+state_direct!=steps*25*2:
                    raise ValueError('Real selected state smoke coverage is incomplete')
                for sample in timings:
                    count_ids=sample['maintenance_counts']['native_id_capture']
                    expected_ids=25 if method=='selected' and winner=='previous_ids' else 0
                    if count_ids!=expected_ids:
                        raise ValueError('Real native Gate capture coverage differs')
                    if method in ('A','selected') and (sample['maintenance_counts']['begin']!=1
                            or sample['maintenance_counts']['commit']!=1):
                        raise ValueError('Real request history begin/commit coverage differs')
                start=time.perf_counter_ns();del pred;gc.collect();release_ms=(time.perf_counter_ns()-start)/1e6
                after=memory_snapshot();del timer
                item={**result,'passed':True,'identity':identity,'session':session,'method':method,
                    'round':round_id,'execution_position':position,'trial_outer_start_monotonic_ns':begin,
                    'trial_outer_end_monotonic_ns':end,'prediction_event_count':count,'constructor_ms':constructor_ms,
                    'live_prediction_reference_checks':prediction_checks,
                    'live_prediction_state_checks':state_checks,'direct_state_not_applicable':state_direct,
                    'release_with_gc_ms':release_ms,'memory_before':before,'memory_after_index':after_index,
                    'memory_after_release':after,'gpu_peak':peak,'timing_tokens':timings,
                    'timing_scope':'CPU-ready event walls and nonoverlapping maintenance intervals; '
                        'request_wall_ms is independently measured; serial model execution',
                    'result_storage':'identical preallocated CPU timing arrays for every group',
                    'outer_timestamp_scope':'brackets _trial, including post-wall output validation; '
                                            'request_wall_ms is the independent tokenizer-to-text boundary'}
                key=hashlib.sha256(f'{rid}\0{method}\0{round_id}'.encode()).hexdigest()[:24]
                path=folder/'trials'/(key+'_'+session+'.json');atomic_json(path,item)
                group_trials[path.name]=sha_file(path)
        if len(group_trials)!=len(methods)*rounds:raise ValueError('Request trial group incomplete')
        check_lease(lease);atomic_json(group_path,{'passed':True,'identity':identity,'request_id':rid,
                    'session':session,'setup_session_sha256':sha_file(session_path),
                    'warmups':warmups,'trials_sha256':group_trials})
        sessions[session_path.name]=sha_file(session_path)
        groups[group_name]=sha_file(group_path);trials.update(group_trials)
        print(json.dumps({'phase':job['mode'],'request_id':rid,'completed':len(groups),'total':len(ids)}),flush=True)
    if len(groups)!=len(ids) or len(trials)!=len(ids)*len(methods)*rounds:
        raise ValueError('Timing phase coverage incomplete')
    outputs={}
    # Formatting and writing are outside every timed request boundary.
    trial_rows=[];event_rows=[];token_rows=[];full_trials=[]
    for name in sorted(trials):
        item=read_json(folder/'trials'/name);full_trials.append(item)
        common={k:item[k] for k in ('request_id','method','round','execution_position')}
        trial_rows.append({**common,**{k:item.get(k) for k in ('request_wall_ms','prefill_first_token_ready_wall_ms',
            'decode_wall_ms','decode_ms_per_token','real_decode_forwards','input_prepare_wall_ms',
            'output_text_prepare_wall_ms','constructor_ms','release_with_gc_ms','trial_outer_start_monotonic_ns',
            'trial_outer_end_monotonic_ns')}})
        for tok in item['timing_tokens']:
            period='early' if tok['decode_step']<item['real_decode_forwards']/2 else 'late'
            token_rows.append({**common,'decode_step':tok['decode_step'],
                'token_period':period,
                'prediction_and_maintenance_active_ms':tok['prediction_and_maintenance_active_ms'],
                **{k+'_ms':v for k,v in tok['maintenance_ms'].items()}})
            for stage in ('first','corrected'):
                if tok[stage+'_ms'] is not None:
                    for layer,elapsed in zip(LAYERS,tok[stage+'_ms']):
                        event_rows.append({**common,'decode_step':tok['decode_step'],'token_period':period,
                                           'layer':layer,'stage':stage,'elapsed_ms':elapsed})
    timing_summary,request_summary=_summaries(full_trials,event_rows,token_rows)
    check_lease(lease);v2_budget(64 << 20,limit_bytes=LIMIT)
    atomic_json(folder/'setup.json',{'passed':True,'identity':identity,'sessions_sha256':sessions,
                                  'note':'Each request group is bound to its actual worker loading session.'})
    for name,rows,fields in (
        ('request_latency.csv',trial_rows,list(trial_rows[0])),
        ('token_timing.csv',token_rows,list(token_rows[0]) if token_rows else ['request_id','method','round','execution_position','decode_step']),
        ('event_timing.csv',event_rows,list(event_rows[0]) if event_rows else ['request_id','method','round','execution_position','decode_step','layer','stage','elapsed_ms']),
        ('timing_summary.csv',timing_summary,list(timing_summary[0]) if timing_summary else ['method','stage','period','layer','n','mean','p50','p95']),
        ('request_summary.csv',request_summary,list(request_summary[0]) if request_summary else ['method','trials'])):
        # Count the bounded result write before allocating disk space. JSON
        # encodes field names for every row and is a conservative CSV proxy.
        estimated=sum(len(json.dumps(row,ensure_ascii=False).encode('utf-8'))+64 for row in rows)
        check_lease(lease);v2_budget(estimated+(1 << 20),limit_bytes=LIMIT)
        _csv(folder/name,rows,fields);outputs[name]=sha_file(folder/name)
    paired=_paired_request_ci(full_trials,ids,methods)
    if paired is not None:
        check_lease(lease);v2_budget(1 << 20,limit_bytes=LIMIT)
        atomic_json(folder/'paired_request_ci.json',paired);outputs['paired_request_ci.json']=sha_file(folder/'paired_request_ci.json')
    done={'passed':True,'identity':identity,'mode':job['mode'],'request_ids':ids,'requests':len(ids),
        'methods':list(methods),'rounds':rounds,'trials':len(trials),'winner':winner,'trials_sha256':trials,
        'groups_sha256':groups,'outputs':outputs,'setup_sha256':sha_file(folder/'setup.json'),
        'protocol_sha256':job['protocol_sha256'],'event_manifest_sha256':job['event_manifest_sha256'],
        'selection_sha256':job['selection_sha256'],'confirmation_summary_sha256':summary_sha,
        'smoke_sha256':smoke_sha,'request_source_sha256':request_sources,'completed_at':now(),
        'scope':'serial actual model; CPU-ready prediction and independently timed request wall'}
    check_lease(lease);configuration(job)
    _validate_complete(folder,identity,ids,methods,rounds,done=done)
    atomic_json(folder/'complete.json',done)
    return done


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    try:print(json.dumps(run(read_json(parser.parse_args().job)),ensure_ascii=False))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
