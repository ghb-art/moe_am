"""Guarded same-worker pure/final/Graph real-request benchmark.

One immutable FinalHistory and all 25 Graph arenas remain resident in every
trial. Formal prediction is CPU-ready and contains no per-event candidate,
state or source snapshots. Native trace comparison is post-drain only.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import time

from .common import BusinessBusy,atomic_json,check_lease,now,read_json,sha_file
from .five_core_prepare import TIMING_IDS
from .local_single_graph_live_smoke import REQUIRED_SOURCES as PRIOR_SOURCES,cleanup_failed_request,memory
from .local_single_benchmark import _inputs,_stage_receipt,_receipt,_commit
from .local_single_incremental_async import _rows,_summary,compare_recorded_predictions,cache_inventory
from .local_single_pipeline import REVISION,budget,check_worker_receipt,validate_config,verify

ROOT=Path('/opt/moe/data/results/local_single_graph_benchmark_v1')
SMOKE_ROOT=Path('/opt/moe/data/results/local_single_graph_live_smoke_v1')
STAGE='graph_benchmark'
METHODS=('pure','final_async','graph_async')
LAYERS=tuple(range(2,27))
EXTRA=frozenset({'moe_am/local_single_graph_benchmark.py','tests/test_local_single_graph_benchmark.py'})
REQUIRED_SOURCES=PRIOR_SOURCES | EXTRA


def design():
    order=list(METHODS);random.Random(17).shuffle(order);out=[]
    for rnd in range(4):
        for i,rid in enumerate(TIMING_IDS):
            shift=(rnd+i)%len(order)
            out.extend((rid,method,rnd) for method in order[shift:]+order[:shift])
    return out


def validate_smoke(config):
    old=read_json(SMOKE_ROOT/'run_config.json');verify(old,SMOKE_ROOT)
    receipt=check_worker_receipt(SMOKE_ROOT,'graph_live_smoke',old['identity'])
    path=SMOKE_ROOT/'graph_live_smoke/summary.json';data=read_json(path)
    if (data.get('passed') is not True or data.get('real_requests')!=2
            or data.get('real_decode_tokens')!=16 or data.get('prediction_events')!=400
            or data.get('prediction_mismatches')!=0 or len(data.get('requests',[]))!=2
            or any(not x.get('expected_token_ids_match') or not (x.get('snapshot') or {}).get('passed')
                   or (x.get('snapshot') or {}).get('snapshots')!=616
                   or x.get('actor_drained') is not True or x.get('prediction_stream_drained') is not True
                   for x in data['requests'])):
        raise ValueError('Prior real Graph forward smoke is incomplete')
    for item in (SMOKE_ROOT/'run_config.json',receipt,path):
        if config.get('inputs',{}).get(str(item))!=sha_file(item):
            raise ValueError('Graph smoke proof is not SHA-bound')
    for name,digest in old['sources'].items():
        if config.get('sources',{}).get(name)!=digest:raise ValueError('Prior graph smoke source changed: '+name)
    return {'identity':old['identity'],'receipt_sha256':sha_file(receipt),'summary_sha256':sha_file(path),
            'prior_diagnostic_history_and_capture_ms':data.get('history_build_and_capture_ms')}


def validate_result(row,events):
    if (row.get('method') not in METHODS or row.get('request_id') not in TIMING_IDS
            or type(row.get('round')) is not int or not 0<=row['round']<4
            or row.get('token_ids_equal') is not True or row.get('stop_reason_equal') is not True
            or type(row.get('real_decode_forwards')) is not int or not 0<=row['real_decode_forwards']<=64):
        raise ValueError('Request identity, native token sequence or stop reason differs')
    steps=row['real_decode_forwards']
    if row['method']=='pure':
        if events or row.get('actor_drained') is not None or row.get('prediction_stream_drained') is not None:
            raise ValueError('Pure request must have no predictor actor or prediction rows')
        return True
    if row.get('actor_drained') is not True or row.get('prediction_stream_drained') is not True:
        raise ValueError('Prediction actor and stream must both drain')
    validate_request_cleanup(row.get('request_cleanup') or {})
    proof=row.get('packet_provenance') or {}
    if (proof.get('request_id')!=row['request_id'] or proof.get('registered')!=steps*27
            or proof.get('claimed')!=steps*27
            or proof.get('by_kind')!={'begin':steps,'predict':steps*25,'finish':steps}):
        raise ValueError('Authenticated packet provenance coverage differs')
    if type(row.get('clock_valid')) is not bool:
        raise ValueError('Clock calibration result must be recorded')
    expected={(t,l) for t in range(steps) for l in LAYERS};seen=set()
    for event in events:
        key=(event.get('decode_step'),event.get('target_layer'))
        if (key in seen or key not in expected or event.get('request_id')!=row['request_id']
                or event.get('method')!=row['method'] or event.get('round')!=row['round']
                or event.get('scope')!=('cold_start' if key[0]==0 else 'main')):
            raise ValueError('Prediction coordinates, scope or request/method identity differ')
        seen.add(key)
        try:ids=json.loads(event['predicted_ids'])
        except (KeyError,TypeError,ValueError) as exc:raise ValueError('Prediction IDs malformed') from exc
        if (not isinstance(ids,list) or len(ids)!=6 or len(set(ids))!=6
                or any(type(x) is not int or not 0<=x<64 for x in ids)
                or type(event.get('cpu_id_ready_ns')) is not int or event['cpu_id_ready_ns']<=0
                or event.get('reference_top6_equal') is not True):
            raise ValueError('CPU-ready IDs or old-reference Top6 differ')
        cls=event.get('entry_classification')
        if cls not in ('on_time','late','uncertain','unmeasured'):
            raise ValueError('Invalid deadline classification')
        if row.get('clock_valid') is not True and cls!='unmeasured':
            raise ValueError('Uncalibrated event cannot receive a timed classification')
        for metric in ('native_gate_gpu_ms','source_trigger_to_gate_entry_gpu_ms'):
            value=event.get(metric)
            if type(value) not in (int,float) or not math.isfinite(value) or value<0:
                raise ValueError('Native GPU timing boundary is missing or invalid: '+metric)
    if seen!=expected:raise ValueError('Prediction coverage incomplete')
    return True


def validate_bridge_reports(reports):
    if not isinstance(reports,list) or len(reports)!=4:
        raise ValueError('Four bridge smoke reports are required')
    expected={(rid,method) for rid in TIMING_IDS[:2] for method in ('final_async','graph_async')}
    if {(r.get('request_id'),r.get('method')) for r in reports}!=expected:
        raise ValueError('Bridge smoke request/method coverage differs')
    wanted={k:8*(27 if k in ('a','ffn') else 26) for k in ('a','ffn','residual','logits','weights','ids')}
    for item in reports:
        row=item.get('summary') or {};comparison=item.get('comparison') or {}
        snap=row.get('snapshot_audit') or {};count=row.get('diagnostic_counts') or {}
        if (row.get('request_id')!=item['request_id'] or row.get('method')!=item['method']
                or row.get('diagnostic') is not True or row.get('real_decode_forwards')!=8
                or row.get('token_ids_equal') is not True or row.get('native_checks')!=wanted
                or snap.get('passed') is not True or snap.get('snapshots')!=616
                or count.get('events')!=200 or count.get('mismatches')!=0
                or comparison.get('events')!=200 or comparison.get('mismatch_events_including_first')!=0):
            raise ValueError('Bridge smoke diagnostics are incomplete')
        validate_request_cleanup(row.get('request_cleanup') or {})
    return True


def validate_attempt_artifacts(base,row):
    attempt=row.get('attempt_id')
    if not isinstance(attempt,str) or re.fullmatch(r'[0-9a-f]{32}',attempt) is None:
        raise ValueError('Invalid request attempt identity')
    directory=Path(base)/'attempts'/attempt;setup=directory/'setup.json';bridge=directory/'bridge_smoke.json'
    for path,key in ((setup,'attempt_setup_sha256'),(bridge,'attempt_bridge_sha256')):
        if path.is_symlink() or not path.is_file() or sha_file(path)!=row.get(key):
            raise ValueError('Attempt setup or bridge receipt changed')
    setup_data=read_json(setup);bridge_data=read_json(bridge)
    if (setup_data.get('passed') is not True or setup_data.get('attempt_id')!=attempt or bridge_data.get('attempt_id')!=attempt
            or bridge_data.get('passed') is not True):raise ValueError('Attempt identity mismatch')
    validate_bridge_reports(bridge_data.get('reports'))
    warm=row.get('warmup_before_trial')
    if warm is not None and (warm.get('attempt_id')!=attempt or warm.get('request_id')!=row['request_id']
            or warm.get('method')!=row['method']):raise ValueError('Warmup attempt identity mismatch')
    return setup,bridge


class FastGraphRequest:
    """Compose the smoke-proven causal bridge but omit audit-only scalar reads."""
    def __init__(self,graphs,coordinates,record,torch):
        from .local_single_graph_live import GraphLiveRequest
        class Fast(GraphLiveRequest):
            def first(self,layer,z):
                def execute():
                    packet=self.packet
                    if (self.step is None or packet is None or packet.kind!='predict' or packet.layer!=layer
                            or z is not packet.z or layer in self.predicted):
                        raise ValueError('Prediction is not the legal packet trigger')
                    result=self.graphs[layer].first(z,producer_ready=packet.ready)
                    self.predicted.add(layer)
                    return {'ids':result.ids,'candidate':None,'fallback_reason':None}
                return self._checked(execute)
        self.inner=Fast(graphs,coordinates,record['id'],record['document_group'],execution_context=torch.inference_mode)
    def __getattr__(self,name):return getattr(self.inner,name)


class FinalPacketRequest:
    """Apply the same packet/lease bridge to the existing incremental final."""
    def __init__(self,history,record,torch):
        self.inner=history.for_request(record,audit=False);self.torch=torch
        self.packet=None;self.step=None;self.next_step=0;self.poisoned=False
    def _run(self,fn):
        if self.poisoned:raise RuntimeError('Final packet request poisoned')
        try:
            with self.torch.inference_mode():return fn()
        except BaseException:self.poisoned=True;raise
    def poison(self):self.poisoned=True;self.inner._poisoned=True
    def set_packet(self,packet):
        from .local_single_packet import Packet
        def op():
            if (not isinstance(packet,Packet) or packet.kind not in ('begin','predict','finish')
                    or packet.step!=self.next_step or (packet.kind!='begin' and packet.ready is None)):
                raise ValueError('Invalid final packet identity or event')
            self.packet=packet
        return self._run(op)

    def begin_token(self,step):
        def op():
            if self.packet is None or self.packet.kind!='begin' or self.step is not None or step!=self.next_step:
                raise ValueError('Invalid final token start')
            self.inner.begin_token(step);self.step=step
        return self._run(op)
    def reveal(self,branch,layer,value):
        def op():
            p=self.packet;kind='ffn' if branch=='m' else branch
            if (self.step is None or p is None or p.kind not in ('predict','finish') or kind not in ('a','ffn')
                    or value is not (p.a if kind=='a' else p.m)):
                raise ValueError('Final branch differs from authenticated packet')
            target=p.layer if p.kind=='predict' else 27
            if layer!=(target-1 if kind=='a' else target-2):raise ValueError('Final physical layer mismatch')
            self.inner.reveal(kind,layer,value)
        return self._run(op)
    def first(self,layer,z):
        def op():
            p=self.packet
            if p is None or p.kind!='predict' or p.layer!=layer or p.z is not z:
                raise ValueError('Final prediction trigger differs')
            value=self.inner.first(layer,z)
            if value.get('projection_backend')!='triton' or value.get('match_backend')!='triton':
                raise RuntimeError('Final method did not execute the frozen Triton kernels')
            return value
        return self._run(op)
    def finish_token(self):
        def op():
            if self.packet is None or self.packet.kind!='finish' or self.packet.ready is None:
                raise ValueError('Final root token completion event missing')
            self.inner.finish_token();self.next_step+=1;self.step=None;self.packet=None
        return self._run(op)


class AuditedFastGraphRequest(FastGraphRequest):
    """Observe the exact fast bridge after it returns CPU IDs (smoke only)."""
    def __init__(self,graphs,coordinates,record,torch,callback):
        super().__init__(graphs,coordinates,record,torch);self.callback=callback
    def first(self,layer,z):
        value=self.inner.first(layer,z);graph=self.inner.graphs[layer];out=graph.out
        area,index,reason,count=(int(out[name].item()) for name in ('area','index','reason','valid_candidates'))
        if area==0:
            rid,step=self.inner.coordinates[index];candidate={'request_id':rid,'decode_step':step}
        elif area==1:candidate={'request_id':self.inner.request_id,'decode_step':index}
        elif area==-1:candidate=None
        else:raise ValueError('Invalid smoke candidate area')
        from .local_single_graph_live import REASONS
        if reason not in REASONS:raise ValueError('Invalid smoke fallback reason')
        audited={'ids':value['ids'],'state':out['state'],'candidate':candidate,
                 'fallback_reason':REASONS[reason],'raw_candidates':graph.allowed_count+max(0,graph.schedule.completed-1),
                 'valid_candidates':count}
        self.callback(self.inner.step,layer,'first',audited)
        return value


class AuditedFinalPacketRequest(FinalPacketRequest):
    """Keep original final bridge and enable existing diagnostic details."""
    def __init__(self,history,record,torch,callback):
        super().__init__(history,record,torch);self.inner.audit=True;self.callback=callback
    def first(self,layer,z):
        value=super().first(layer,z);self.callback(self.step,layer,'first',value);return value


def validate_residency(info):
    if (info.get('model_loaded') is not True or info.get('history_instances')!=1
            or info.get('graph_count')!=25 or info.get('shared_history') is not True
            or info.get('all_methods_same_residency') is not True
            or info.get('prediction_streams')!=1 or info.get('allocator_cache_cleared') is not False):
        raise ValueError('Shared model/history/Graph resident policy differs')
    for key in ('model_only','after_history','after_graphs'):
        value=info.get(key)
        if not isinstance(value,dict) or type(value.get('allocated')) is not int or value['allocated']<0:
            raise ValueError('Missing measured residency: '+key)
    if type(info.get('arena_storage_bytes')) is not int or info['arena_storage_bytes']<=0:
        raise ValueError('Graph arena capacity not accounted')
    return True


def validate_request_cleanup(info):
    if (info.get('actor_drained') is not True or info.get('stream_drained') is not True
            or info.get('ledger_empty') is not True or info.get('request_released') is not True
            or info.get('inner_request_released') is not True or info.get('actor_released') is not True
            or info.get('graph_token_state_complete') is not True):
        raise ValueError('Request resources did not drain, release or reach a reusable token boundary')
    return True


def trial(model,tokenizer,spec,modules,history,graphs,record,prompt,meta,*,method,maximum,
          lease,stream,round_index,source_sha,diagnostic=False):
    import torch,weakref
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    from .history_live_b import PureDecodeObserver
    from .history_live_clock import GPUClockProbe,clock_origin_bounds,take_cuda_anchor
    from .local_cross_layer_request import _stop_reason,_text_sha
    from .local_single_graph_live import PacketLedger,graph_observer_class,make_graph_actor
    from .five_core_live import SerialMethodObserver
    from .local_single_benchmark import _diagnostic_callback
    from .local_single_no_clone_smoke import _diagnostic_owner
    check_lease(lease)
    if method not in METHODS:raise ValueError('Unknown same-residency benchmark method')
    if _text_sha(prompt)!=record['text_sha256']:raise ValueError('Frozen text digest differs')
    model_stream=torch.cuda.current_stream();first=take_cuda_anchor(torch,model_stream)
    clock=None;actor=None;predictor=None;error=None;anchors=[];results=[];queue_stats=None
    started=time.perf_counter_ns();generated=None;observer=None;native=None
    counts={'events':0,'mismatches':0};differences=[]
    callback=_diagnostic_callback(record['id'],maximum-1,differences,counts) if diagnostic else None
    try:
        ids=tokenizer.encode(prompt,add_special_tokens=True,truncation=False)
        if ids!=record['input_ids']:raise ValueError('Frozen input token IDs differ')
        inputs=torch.tensor([ids],dtype=torch.long,device=input_device(model));reset_request_state(model)
        torch.manual_seed(17)
        if method!='pure':
            stream.wait_stream(model_stream)
            with torch.cuda.stream(stream),torch.inference_mode():
                if method=='final_async':
                    predictor=(AuditedFinalPacketRequest(history,record,torch,callback) if diagnostic
                               else FinalPacketRequest(history,record,torch))
                else:
                    predictor=(AuditedFastGraphRequest(graphs,history.index.coordinates,record,torch,callback) if diagnostic
                               else FastGraphRequest(graphs,history.index.coordinates,record,torch))
            ledger=PacketLedger(record['id'],int(model_stream.cuda_stream))
            actor=make_graph_actor(predictor,stream,ledger,lease_path=lease,max_pending_bytes=1<<30,max_messages=32768)
            Observer=graph_observer_class()
            class BoundObserver(Observer):
                def __init__(self):
                    super().__init__(model,spec,modules,actor,target_layers=LAYERS,prediction_stream=stream,
                        revision=REVISION,lease_path=lease,diagnostic_source_sha256=source_sha,
                        audit_snapshots=diagnostic,ledger=ledger)
                    self._diagnostic_authorized=False
                def _pre(self,module,args,kwargs):
                    if diagnostic and self.calls==0 and not self._diagnostic_authorized:
                        self.authorize_readonly_diagnostic(_diagnostic_owner(self));self._diagnostic_authorized=True
                    return super()._pre(module,args,kwargs)
            observer=BoundObserver()
            if diagnostic:
                native=SerialMethodObserver(model,spec,modules,'pure',None,lease,expected_trace=record,verify_inputs=True)
        else:observer=PureDecodeObserver(model,lease)
        clock=GPUClockProbe(torch,torch.device('cuda:0'),interval_seconds=0.25);clock.start()
        with torch.inference_mode(),contextlib.ExitStack() as stack:
            stack.enter_context(observer)
            if native is not None:stack.enter_context(native)
            output=model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                  generation_config=generation_config(model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            model_stream.synchronize();generation_end=time.perf_counter_ns()
        if actor is not None:
            results,queue_stats=actor.finish();stream.synchronize()
            if diagnostic:
                snapshots=observer.verify_snapshots_after_drain()
                expected_steps=len(generated)-1
                wanted={k:expected_steps*(27 if k in ('a','ffn') else 26) for k in native.smoke_checks}
                consumed=torch.cat(native.input_ids).cpu().tolist() if native.input_ids else []
                if (not snapshots['passed'] or snapshots['snapshots']!=expected_steps*77
                        or native.smoke_checks!=wanted or consumed!=generated[:-1]
                        or counts['mismatches'] or counts['events']!=expected_steps*25
                        or callback.seen!=set(callback.reference)):
                    raise ValueError('Bridge native/snapshot/state/candidate/Top6 audit failed: '+json.dumps(differences[:4]))
            queue_stats['retained_snapshot_accounting_upper_bound_bytes']=queue_stats.pop('retained_snapshot_bytes')
            queue_stats['max_pending_and_retained_accounting_bound_bytes']=queue_stats.pop('max_pending_and_retained_bytes')
            proof=ledger.complete()
            expected_steps=len(generated)-1
            if proof['by_kind']!={'begin':expected_steps,'predict':expected_steps*25,'finish':expected_steps}:
                raise ValueError('Packet producer provenance incomplete')
            if method=='graph_async' and any(g.schedule.completed!=expected_steps or g.schedule.step is not None
                                             or g.current for g in graphs.values()):
                raise ValueError('Graph token publish incomplete')
            actor_drained=not actor.worker.is_alive();actor_ref=weakref.ref(actor)
            request_ref=weakref.ref(predictor);inner_ref=weakref.ref(predictor.inner)
            observer.actor=None;observer.prediction_stream=None
            actor=None;predictor=None
            cleanup={'actor_drained':actor_drained,'stream_drained':True,'ledger_empty':True,
                'request_released':request_ref() is None,'inner_request_released':inner_ref() is None,
                'actor_released':actor_ref() is None,
                'graph_token_state_complete':all(g.schedule.step is None and not g.current for g in graphs.values())}
            validate_request_cleanup(cleanup)
        else:proof=None;cleanup=None
        drained=time.perf_counter_ns()
        text=tokenizer.decode(generated,skip_special_tokens=True)
        finished=time.perf_counter_ns()
    except BaseException as exc:
        error=exc;cleanup_failed_request(actor,predictor,(model_stream,stream),exc);raise
    finally:
        if clock is not None:
            try:anchors=clock.close()
            except BaseException as exc:
                if error is None:raise
                error.add_note('GPU clock cleanup also failed: '+repr(exc))
    last=take_cuda_anchor(torch,model_stream);calibration=clock_origin_bounds(first,last,intermediate=anchors)
    if generated!=meta['generated_token_ids'][:maximum] or observer.calls!=len(generated):
        raise ValueError('Native generated Token IDs or forward count changed')
    steps=len(generated)-1
    if steps<0:raise ValueError('No generated token')
    stop=_stop_reason(generated,model.generation_config.eos_token_id,maximum)
    if maximum==65 and stop!=meta['stop_reason']:raise ValueError('Native stopping condition changed')
    if method!='pure':
        if len(results)!=steps*25 or len(observer.boundaries)!=steps*25:raise ValueError('Missing prediction or gate deadline')
        events=_rows(record['id'],method,round_index,results,observer.boundaries,first,calibration,details_audited=False)
        for event in events:
            marks=observer.boundaries[(event['decode_step'],event['target_layer'])]
            event['native_gate_gpu_ms']=marks['target_gate_entry'].elapsed_time(marks['target_gate_ready'])
            event['source_trigger_to_gate_entry_gpu_ms']=marks['first_trigger'].elapsed_time(marks['target_gate_entry'])
    else:events=[]
    ready=observer.first_ready_ns if method!='pure' else observer.decode_start_ns
    pre_start=observer.prefill_start_ns
    pre_gpu_start=observer.prefill_start_event if method!='pure' else observer.prefill_gpu_start
    pre_gpu_end=observer.prefill_end_event if method!='pure' else observer.prefill_gpu_end
    row={'request_id':record['id'],'method':method,'round':round_index,'max_new_tokens':maximum,
        'real_decode_forwards':steps,'generated_token_ids':generated,'token_ids_equal':True,
        'stop_reason':stop,'stop_reason_equal':stop==meta['stop_reason'] if maximum==65 else None,
        'actor_drained':cleanup['actor_drained'] if cleanup is not None else None,
        'prediction_stream_drained':cleanup['stream_drained'] if cleanup is not None else None,
        'cpu_consumer':True if cleanup is not None else None,'request_cleanup':cleanup,
        'request_wall_ms':(finished-started)/1e6,'prefill_first_token_ms':(ready-pre_start)/1e6 if ready else None,
        'prefill_gpu_ms':pre_gpu_start.elapsed_time(pre_gpu_end),
        'decode_model_wall_ms':(generation_end-ready)/1e6 if ready else None,
        'decode_including_drain_ms':(drained-ready)/1e6 if ready else None,
        'post_model_drain_ms':(drained-generation_end)/1e6,
        'decode_ms_per_token':(drained-ready)/1e6/steps if ready and steps else None,
        'packet_provenance':proof,'queue':queue_stats,'clock_valid':calibration['valid'],
        'diagnostic':diagnostic,'diagnostic_counts':counts if diagnostic else None,
        'native_checks':native.smoke_checks if native is not None else None,
        'snapshot_audit':snapshots if diagnostic else None,
        'clock_failure_reason':calibration['failure_reason'],
        'entry_deadline_main':_summary([x for x in events if x['scope']=='main']),
        'note':'CPU-ready at actual ID delivery; comparison to frozen native trace happens after request endpoint.'}
    return row,events


def summarize(rows,all_events):
    if len(rows)!=60:raise ValueError('Sixty formal requests required')
    coordinates={(r['request_id'],r['method'],r['round']) for r in rows}
    if coordinates!=set(design()):raise ValueError('Formal request design incomplete')
    grouped={key:[] for key in coordinates}
    for event in all_events:
        key=(event.get('request_id'),event.get('method'),event.get('round'))
        if key not in grouped:raise ValueError('Orphan event in aggregate')
        grouped[key].append(event)
    for row in rows:
        validate_result(row,grouped[(row['request_id'],row['method'],row['round'])])
    pairs={m:{rid:statistics.mean(r['request_wall_ms'] for r in rows
             if r['method']==m and r['request_id']==rid) for rid in TIMING_IDS} for m in METHODS}
    summary={}
    for method in METHODS:
        group=[r for r in rows if r['method']==method];ev=[e for e in all_events if e['method']==method and e['scope']=='main']
        summary[method]={'trials':len(group),'request_equal_wall_ms':statistics.mean(pairs[method].values()),
            'trial_wall_ms_p50':statistics.median(r['request_wall_ms'] for r in group),
            'mean_post_model_drain_ms':statistics.mean(r['post_model_drain_ms'] for r in group),
            'main_deadlines':_summary(ev),'main_native_recall_at_6':statistics.mean(e['native_recall_at_6'] for e in ev) if ev else None,
            'main_native_exact_match':statistics.mean(e['native_exact_match'] for e in ev) if ev else None}
    rng=random.Random(17);intervals={}
    for base in ('pure','final_async'):
        ids=list(TIMING_IDS);diff=[pairs['graph_async'][i]-pairs[base][i] for i in ids]
        samples=[[rng.randrange(len(ids)) for _ in ids] for _ in range(2000)]
        reps=sorted(statistics.mean(diff[k] for k in sample) for sample in samples)
        ratios=sorted(100*(statistics.mean(pairs['graph_async'][ids[k]] for k in sample)/
                           statistics.mean(pairs[base][ids[k]] for k in sample)-1) for sample in samples)
        intervals['graph_minus_'+base]={'paired_mean_ms':statistics.mean(diff),'bootstrap_95_low_ms':reps[49],
            'bootstrap_95_high_ms':reps[1949],'relative_percent':100*(statistics.mean(pairs['graph_async'].values())/
                statistics.mean(pairs[base].values())-1),'relative_percent_bootstrap_95_low':ratios[49],
            'relative_percent_bootstrap_95_high':ratios[1949],'request_count':len(ids)}
    layer_stats=[]
    for method in ('final_async','graph_async'):
        for layer in LAYERS:
            values=[e for e in all_events if e['method']==method and e['scope']=='main' and e['target_layer']==layer]
            layer_stats.append({'method':method,'target_layer':layer,'deadline':_summary(values),
                'mean_native_recall_at_6':statistics.mean(e['native_recall_at_6'] for e in values) if values else None,
                'native_gate_gpu_mean_ms':statistics.mean(e['native_gate_gpu_ms'] for e in values) if values else None,
                'source_trigger_to_gate_entry_gpu_mean_ms':statistics.mean(e['source_trigger_to_gate_entry_gpu_ms'] for e in values) if values else None})
    return {'methods':summary,'paired_bootstrap':intervals,'per_layer':layer_stats,
        'statistics':'Each request first averaged over four trials, then five requests weighted equally. Bootstrap resamples five requests.',
        'native_reference_scope':'Native expert IDs are frozen prior trajectory values, not newly captured in formal trials; 2x8 native live smoke independently passed.',
        'gpu_event_scope':'Gate and source-to-gate event intervals are measured on the model stream and may include scheduling/contention; they do not represent exclusive kernel time.',
        'residency':'All groups include the same resident history and 25 graph arenas; pure is a same-residency pure model.'}


def run(job):
    if (job.get('stage')!=STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected independently guarded Graph benchmark')
    config=read_json(job['run_config_path']);verify(config,ROOT)
    if config.get('identity')!=job.get('identity') or not REQUIRED_SOURCES.issubset(config['sources']):
        raise ValueError('Graph benchmark identity missing')
    _,execution,_,_=validate_config(config['config']);check_lease(job['lease_path']);budget(128<<20,execution=execution)
    prior=validate_smoke(config)
    from .local_single_incremental_async import configure_private_cache
    cache,cache_before=configure_private_cache(ROOT)
    import gc,torch,uuid
    from .history_capture_v2 import validate_architecture,GateBank
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .history_live_b import _device_map
    from .five_core_live import assemble_input,_load_diagnostic
    from .local_single_pipeline import PRIOR
    from .local_single_final_adapter import FinalHistory
    from .local_single_incremental import IncrementalHistory
    from .local_single_graph import SingleLayerGraph
    start=time.perf_counter_ns()
    records,gate,manifest,prompts,items,binding,precision,settings=_inputs(dict(job,stage='benchmark'))
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
                                         'revision':REVISION,'lease_path':job['lease_path']})
    if proof!=manifest['model_proof']:raise ValueError('Native model proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    load_ms=(time.perf_counter_ns()-start)/1e6
    # Drop the temporary validation GateBank before a measured model-only snapshot.
    gate=None;gc.collect();torch.cuda.synchronize();model_only=memory(torch)
    build=time.perf_counter_ns();gate=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    torch.cuda.synchronize();after_gate=memory(torch)
    stream=torch.cuda.Stream(device=gate.device);stream.wait_stream(torch.cuda.current_stream(device=gate.device))
    with torch.cuda.stream(stream):
        final=FinalHistory(records,gate,layers=LAYERS,capacity=64,lease_path=job['lease_path'],backend='triton')
        ready=torch.cuda.Event(enable_timing=False);ready.record(stream)
    stream.synchronize();after_history=memory(torch);history=IncrementalHistory(final)
    byid={str(x['id']):x for x in records};first=byid[TIMING_IDS[0]];graphs={};captures=[]
    try:
        with torch.inference_mode():
            for layer in LAYERS:
                check_lease(job['lease_path']);budget(2<<20,execution=execution)
                if torch.cuda.mem_get_info(0)[0]<(1<<30):raise RuntimeError('1 GiB graph GPU safety reserve reached')
                graph=SingleLayerGraph(final.index,gate,layer,stream=stream,setup_ready=ready,capacity=64)
                graph.reset_request(str(first['id']),str(first['document_group']))
                captures.append({'layer':layer,**graph.capture()});graphs[layer]=graph
        stream.synchronize();after_graphs=memory(torch)
        build_ms=(time.perf_counter_ns()-build)/1e6
        residency={'model_loaded':True,'history_instances':1,'graph_count':len(graphs),'shared_history':True,
            'all_methods_same_residency':True,'prediction_streams':1,'allocator_cache_cleared':False,
            'model_only':model_only,'after_gate':after_gate,'after_history':after_history,'after_graphs':after_graphs,
            'offline_index_bytes':final.offline_bytes,'arena_storage_bytes':sum(c['arena_unique_storage_bytes'] for c in captures),
            'capture_metrics':captures,'build_and_capture_ms':build_ms,
            'peak_scope':'Capture peak counters reset per layer; individual captures report their own interval peak.'}
        validate_residency(residency)
        base=ROOT/STAGE;base.mkdir(parents=True,exist_ok=True)
        attempt_id=uuid.uuid4().hex
        setup={'passed':True,'previous_smoke':prior,'model_device_map':_device_map(model),'model_load_and_inputs_ms':load_ms,
            'model_proof':proof,'source':binding,'precision':precision,'precision_settings':settings,'residency':residency,
            'cache_before':cache_before,'cache_after_capture':cache_inventory(cache,with_sha=True),
            'method_order':[{'request_id':r,'method':m,'round':n} for r,m,n in design()],
            'order_note':'Three methods and four rounds cannot be perfectly balanced within one request; phase rotates by request.',
            'reference_note':'Formal predictions are compared only after drain to frozen trajectory Top6; no formal live native expert capture.',
            'compile_note':'History and capture wall includes setup and possible cold compilation; isolated compiler cost is not inferred.'}
        setup_path=base/'attempts'/attempt_id/'setup.json';setup_path.parent.mkdir(parents=True,exist_ok=True)
        setup['attempt_id']=attempt_id;atomic_json(setup_path,setup);setup_sha=sha_file(setup_path)
        # The new formal bridges receive their own real native diagnostic
        # before any formal request. Its snapshots and scalar audits are not
        # included in formal timing.
        bridge_reports=[];bridge_outputs=[]
        for rid in TIMING_IDS[:2]:
            for method in ('final_async','graph_async'):
                check_lease(job['lease_path']);budget(4<<20,execution=execution)
                meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
                record,_=_load_diagnostic(items[rid],plain,PRIOR)
                diag,diag_events=trial(model,tokenizer,spec,modules,history,graphs,record,prompts[rid]['prompt'],meta,
                    method=method,maximum=9,lease=job['lease_path'],stream=stream,round_index=-1,
                    source_sha=config['sources']['moe_am/five_core_live.py'],diagnostic=True)
                comparison=compare_recorded_predictions(rid,diag_events,diag['real_decode_forwards'])
                if (diag['real_decode_forwards']!=8 or comparison['mismatch_events_including_first']!=0
                        or diag['diagnostic_counts']['mismatches']!=0 or diag['diagnostic_counts']['events']!=200
                        or not diag['snapshot_audit']['passed'] or diag['snapshot_audit']['snapshots']!=616):
                    raise ValueError('Real bridge smoke failed')
                bridge_reports.append({'request_id':rid,'method':method,'summary':diag,'comparison':comparison})
        validate_bridge_reports(bridge_reports)
        bridge_path=base/'attempts'/attempt_id/'bridge_smoke.json'
        atomic_json(bridge_path,{'passed':True,'requests':4,'events':800,'reference_mismatches':0,
            'attempt_id':attempt_id,'native_forward_and_snapshots_verified':True,'reports':bridge_reports})
        bridge_sha=sha_file(bridge_path)
        all_rows=[];all_events=[];outputs=[setup_path];warmed=set();warmup_reports=[]
        outputs.append(bridge_path)
        for rid,method,rnd in design():
            check_lease(job['lease_path']);budget(8<<20,execution=execution)
            token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
            folder=base/'trials'/token;identity=hashlib.sha256((job['identity']+':'+token).encode()).hexdigest()
            done=_receipt(folder/'complete.json',identity)
            if done is None:
                meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
                record=dict(byid[rid],**plain)
                if (rid,method) not in warmed:
                    warm_start=time.perf_counter_ns()
                    warm,warm_events=trial(model,tokenizer,spec,modules,history,graphs,record,prompts[rid]['prompt'],meta,
                        method=method,maximum=9,lease=job['lease_path'],stream=stream,round_index=-1,
                        source_sha=config['sources']['moe_am/five_core_live.py'])
                    if warm['real_decode_forwards']!=8 or not warm['token_ids_equal']:
                        raise ValueError('Eight-token method warmup differs from frozen sequence')
                    warmup_comparison=(compare_recorded_predictions(rid,warm_events,8) if warm_events else None)
                    if warmup_comparison is not None and warmup_comparison['mismatch_events_including_first']:
                        raise ValueError('Warmup prediction differs from frozen reference')
                    warmup_report={'request_id':rid,'method':method,'whole_wall_ms':(time.perf_counter_ns()-warm_start)/1e6,
                                   'comparison':warmup_comparison,'attempt_id':attempt_id}
                    warmup_reports.append(warmup_report)
                    warmed.add((rid,method))
                else:warmup_report=None
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats(0);before_trial=memory(torch)
                row,events=trial(model,tokenizer,spec,modules,history,graphs,record,prompts[rid]['prompt'],meta,
                    method=method,maximum=65,lease=job['lease_path'],stream=stream,round_index=rnd,
                    source_sha=config['sources']['moe_am/five_core_live.py'])
                row['memory_before']=before_trial;row['memory_after']=memory(torch)
                row['attempt_id']=attempt_id;row['attempt_setup_sha256']=setup_sha
                row['attempt_bridge_sha256']=bridge_sha;row['warmup_before_trial']=warmup_report
                if events:
                    row['recorded_reference']=compare_recorded_predictions(rid,events,row['real_decode_forwards'])
                validate_result(row,events)
                folder.mkdir(parents=True,exist_ok=True)
                atomic_json(folder/'request.json',row);atomic_json(folder/'events.json',events)
                _commit(folder,identity,{'request_id':rid,'method':method,'round':rnd},['request.json','events.json'])
            row=read_json(folder/'request.json');events=read_json(folder/'events.json');validate_result(row,events)
            previous_setup,previous_bridge=validate_attempt_artifacts(base,row)
            outputs.extend([previous_setup,previous_bridge])
            all_rows.append(row);all_events.extend(events);outputs.extend([folder/'complete.json',folder/'request.json',folder/'events.json'])
        report=summarize(all_rows,all_events)
        report.update({'passed':True,'real_requests':60,'methods':list(METHODS),'warmups_this_attempt':warmup_reports,
            'cache_after':cache_inventory(cache,with_sha=True),'final_memory':memory(torch),
            'graph_reuse':'All actors joined and prediction stream drained before each request reset.'})
        path=base/'summary.json';atomic_json(path,report);outputs.append(path)
        return _stage_receipt(job,outputs,trials=60,requests=5,rounds=4,methods=list(METHODS))
    except BaseException as original:
        for graph in graphs.values():graph.poisoned=True;graph.schedule.poison()
        drain=[]
        for owned in (torch.cuda.current_stream(),stream):
            try:owned.synchronize()
            except BaseException as exc:drain.append(exc)
        if drain:raise original from drain[0]
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    job=read_json(parser.parse_args().job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'graph_benchmark_error.json',{'stage':job.get('stage'),
            'identity':job.get('identity'),'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise


if __name__=='__main__':main()
