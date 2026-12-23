"""Same-worker serial Pure/Graph/pinned-Graph benchmark with fixed residency.

Three methods, five requests, three balanced rounds. GPU model, GateBank, one
history index and 25 Graph arenas stay resident for all groups, including Pure.
Expert IDs are captured after CPU delivery in a fixed small CPU buffer for
both prediction methods; reference comparisons happen after request timing.
"""
from __future__ import annotations
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
import uuid
from .common import BusinessBusy,atomic_json,check_lease,now,read_json,sha_file
from .five_core_prepare import TIMING_IDS
from .local_single_benchmark import _inputs,_reference,_stage_receipt
from .local_single_graph_serial_80k import REQUIRED_SOURCES as PRIOR_SOURCES,SMOKE,FINAL,ROOT as AUDIT80K
from .local_single_pipeline import REVISION,budget,check_worker_receipt,validate_config,verify
from .local_single_graph import SingleLayerGraph
from .local_single_graph_serial_pinned import PinnedSerialLayerGraph

ROOT=Path('/opt/moe/data/results/local_single_graph_serial_pinned_benchmark_v1')
STAGE='serial_graph_pinned_benchmark'
METHODS=('pure','serial_graph','pinned_graph')
LAYERS=tuple(range(2,27))
PINNED_SMOKE=Path('/opt/moe/data/results/local_single_graph_serial_pinned_smoke_v1')
OLD_BENCH=Path('/opt/moe/data/results/local_single_graph_serial_benchmark_v1')
EXTRA=frozenset({'moe_am/local_single_graph_serial_pinned_benchmark.py',
 'moe_am/local_single_graph_serial_pinned.py','moe_am/local_single_graph_serial_pinned_smoke.py',
 'moe_am/local_single_pinned_delivery.py','tests/test_local_single_graph_serial_pinned_benchmark.py',
 'tests/test_local_single_graph_serial_pinned.py','tests/test_local_single_graph_serial_pinned_smoke.py'})
REQUIRED_SOURCES=PRIOR_SOURCES|EXTRA


def design():
    methods=list(METHODS);random.Random(17).shuffle(methods);result=[]
    for rnd in range(3):
        for i,rid in enumerate(TIMING_IDS):
            shift=(rnd+i)%3
            result.extend((rid,m,rnd) for m in methods[shift:]+methods[:shift])
    return result


def _validate_base_priors(config):
    result={};inputs=config.get('inputs',{});sources=config.get('sources',{})
    refs=((SMOKE,'serial_graph_smoke','serial_graph_smoke/summary.json'),
          (AUDIT80K,'serial_graph_80k','serial_graph_80k/summary.json'),
          (FINAL,'final_accuracy','accuracy/summary.json'))
    for root,stage,name in refs:
        run=root/'run_config.json';old=read_json(run);verify(old,root)
        receipt=check_worker_receipt(root,stage,old['identity']);path=root/name;data=read_json(path)
        for p in (run,receipt,path):
            if p.is_symlink() or inputs.get(str(p))!=sha_file(p):raise ValueError('Prior evidence SHA differs')
        for name,digest in old['sources'].items():
            if sources.get(name)!=digest:raise ValueError('Prior source hash differs: '+name)
        if stage=='serial_graph_smoke':
            valid=(data.get('passed') is True and data.get('real_requests')==2
                   and data.get('real_decode_tokens')==16 and data.get('prediction_events')==400
                   and data.get('prediction_mismatches')==0 and data.get('per_token_cutoff_checked') is True)
        elif stage=='serial_graph_80k':
            valid=(data.get('passed') is True and data.get('requests')==50 and data.get('events')==80000
                   and data.get('cutoff_checks')==80000 and data.get('mismatches')==0
                   and data.get('ordered_top6_candidate_fallback_counts_bf16_bitwise_match') is True)
        else:
            valid=(data.get('requests')==50 and data.get('events_including_first_decode')==80000
                   and data.get('mismatch_events_including_first_decode')==0 and data.get('exact_event_equivalence') is True)
        if not valid:raise ValueError('Required previous smoke/80k evidence incomplete: '+stage)
        result[stage]={'identity':old['identity'],'receipt_sha256':sha_file(receipt),'summary_sha256':sha_file(path)}
    return result


def validate_priors(config):
    result=_validate_base_priors(config);inputs=config.get('inputs',{});sources=config.get('sources',{})
    for root,stage in ((PINNED_SMOKE,'serial_graph_pinned_smoke'),(OLD_BENCH,'serial_graph_benchmark')):
        run=root/'run_config.json';old=read_json(run);verify(old,root)
        receipt=check_worker_receipt(root,stage,old['identity']);data_receipt=read_json(receipt)
        if stage=='serial_graph_pinned_smoke':
            path=root/stage/'summary.json'
        else:
            attempt=data_receipt.get('attempt_id','')
            if not isinstance(attempt,str) or len(attempt)!=32 or any(c not in '0123456789abcdef' for c in attempt):
                raise ValueError('Prior benchmark attempt identity invalid')
            path=root/stage/'attempts'/attempt/'summary.json'
        for p in (run,receipt,path):
            if p.is_symlink() or inputs.get(str(p))!=sha_file(p):raise ValueError('Pinned prior evidence SHA differs')
        for name,digest in old['sources'].items():
            if sources.get(name)!=digest:raise ValueError('Pinned prior source changed: '+name)
        data=read_json(path)
        if stage=='serial_graph_pinned_smoke':
            requests=data.get('requests')
            valid=(data.get('passed') is True and data.get('real_requests')==2 and
                data.get('real_decode_tokens')==16 and data.get('prediction_events')==400 and
                data.get('prediction_mismatches')==0 and data.get('pinned_slot_count')==1 and
                data.get('pinned_slot_is_pinned') is True and data.get('pinned_delivery_completed')==400 and
                data.get('pinned_delivery_closed') is True and data.get('per_token_cutoff_checked') is True and
                isinstance(requests,list) and len(requests)==2 and
                len({r.get('request_id') for r in requests})==2 and all(
                    r.get('decode_steps')==8 and r.get('events')==200 and r.get('token_ids_equal') is True
                    and r.get('completed_cutoff_all_layers')==8 and
                    r.get('prediction_counts')=={'events':200,'mismatches':0} for r in requests))
        else:
            valid=(data.get('passed') is True and data.get('trials')==45 and data.get('request_count')==5
                and data.get('rounds')==3 and data.get('ordered_final_graph_ids_equal') is True)
        if not valid:raise ValueError('Prior pinned smoke or same-worker benchmark incomplete')
        result[stage]={'identity':old['identity'],'receipt_sha256':sha_file(receipt),'summary_sha256':sha_file(path)}
    return result


class DualDeliveryLayerGraph(PinnedSerialLayerGraph):
    """One captured arena; choose between the two exact CPU delivery paths."""
    mode='ordinary'
    def first(self,z,*,producer_ready):
        if self.mode=='ordinary':return SingleLayerGraph.first(self,z,producer_ready=producer_ready)
        if self.mode=='pinned':return super().first(z,producer_ready=producer_ready)
        raise RuntimeError('Unknown CPU ID delivery mode')


def validate_switch(graphs,delivery):
    if (set(graphs)!=set(LAYERS) or delivery.closed or delivery.poisoned or delivery.inflight
            or not delivery.slot.is_pinned()):
        raise ValueError('Shared pinned slot or graph bank not idle')
    if (len({id(g.index) for g in graphs.values()})!=1 or
            any(g.schedule.step is not None or g.current or g.delivery is not delivery or
                g.poisoned or g.schedule.poisoned or g.stream!=delivery.stream for g in graphs.values())):
        raise ValueError('All 25 idle graph arenas must share one index and pinned slot')
    return True


def require_clear_failures(base,identity):
    """Require a hash-bound, separately produced diagnostic to retry failures."""
    if not isinstance(identity,str) or not identity:raise ValueError('Run identity required')
    attempts=Path(base)/'attempts'
    if not attempts.exists():return True
    if attempts.is_symlink():raise ValueError('Attempt directory must not be a symlink')
    for folder in attempts.iterdir():
        if folder.is_symlink() or not folder.is_dir():raise ValueError('Attempt must be a real directory')
        path=folder/'failure.json'
        if path.is_symlink():raise ValueError('Failure evidence must not be a symlink')
        if not path.is_file():
            summary=folder/'summary.json';receipt=Path(base).parent/'receipts'/f'{STAGE}.json'
            if summary.is_file() and not summary.is_symlink() and receipt.is_file() and not receipt.is_symlink():
                done=read_json(receipt);relative=str(summary.relative_to(Path(base).parent))
                if (done.get('passed') is True and done.get('attempt_id')==folder.name and
                        done.get('identity')==identity and done.get('stage')==STAGE and
                        done.get('outputs',{}).get(relative)==sha_file(summary)):
                    check_worker_receipt(Path(base).parent,STAGE,identity)
                    continue
            path=folder/'started.json'
            if not path.is_file() or path.is_symlink():
                raise RuntimeError('Unclassified incomplete attempt needs independent diagnosis: '+str(folder))
        failure=read_json(path)
        if (failure.get('requires_reaudit') is False and failure.get('exception_type')=='BusinessBusy'
                and failure.get('attempt_id')==path.parent.name and failure.get('cleanup_errors')==[]):continue
        resolution=path.parent/'resolution.json'
        if not resolution.is_file() or resolution.is_symlink():
            raise RuntimeError('Prior failure requires an independent diagnostic and resolution receipt: '+str(path))
        record=read_json(resolution);failure_sha=sha_file(path);evidence=Path(record.get('diagnostic_path',''))
        if (record.get('identity')!=identity or record.get('failure_sha256')!=failure_sha or
                record.get('passed') is not True or not evidence.is_absolute() or evidence.is_symlink() or
                not evidence.is_file() or evidence.resolve() in (path.resolve(),resolution.resolve()) or
                record.get('diagnostic_sha256')!=sha_file(evidence)):
            raise RuntimeError('Failure resolution identity or independent diagnostic SHA invalid: '+str(path))
        diagnostic=read_json(evidence)
        if (diagnostic.get('identity')!=identity or diagnostic.get('failure_sha256')!=failure_sha or
                diagnostic.get('passed') is not True or diagnostic.get('issue_explained') is not True or
                diagnostic.get('safe_to_retry') is not True or not isinstance(diagnostic.get('explanation'),str) or
                not diagnostic['explanation'].strip()):
            raise RuntimeError('Diagnostic does not establish this failure was explained: '+str(path))
    return True


def validate_residency(info):
    if (info.get('graph_count')!=25 or info.get('history_count')!=1 or info.get('pinned_slots')!=1
            or info.get('shared_all_methods') is not True or info.get('slot_is_pinned') is not True
            or info.get('slot_payload_bytes')!=48 or info.get('cache_cleared') is not False
            or any(not isinstance(info.get(key),dict) for key in ('pinned_before','pinned_after','memory_before','memory_after'))):
        raise ValueError('Shared graph/pinned residency or allocator evidence missing')
    for key in ('memory_before','memory_after'):
        values=info[key]
        if any(type(values.get(k)) is not int or values[k]<0 for k in
                ('allocated','reserved','peak_allocated','peak_reserved')):
            raise ValueError('GPU allocation and peak observations required')
        cpu=values.get('process_cpu_memory')
        if not isinstance(cpu,dict) or any(type(cpu.get(k)) is not int or cpu[k]<0
                                          for k in ('VmRSS_bytes','Pss_bytes')):
            raise ValueError('CPU RSS and PSS observations required')
    for key in ('pinned_before','pinned_after'):
        values=info[key]
        if type(values.get('available')) is not bool or (
                values['available'] and not isinstance(values.get('values'),dict)) or (
                not values['available'] and not values.get('reason')):
            raise ValueError('Pinned allocator telemetry status must be explicit')
    return True


def collect_cleanup_errors(graphs,streams,delivery):
    errors=[]
    for graph in graphs.values():
        try:
            graph.poisoned=True;graph.schedule.poison()
        except BaseException as exc:errors.append(exc)
    for stream in streams:
        try:stream.synchronize()
        except BaseException as exc:errors.append(exc)
    if delivery is not None:
        if delivery.inflight or delivery.drain_failed:
            errors.append(RuntimeError('Pinned slot has an outstanding or failed drain'))
        elif not delivery.closed:
            try:delivery.close()
            except BaseException as exc:errors.append(exc)
        if not delivery.closed:
            errors.append(RuntimeError('Pinned slot retirement was not confirmed'))
    return errors


class IdBuffer:
    """Fixed request-local CPU buffer; no tensor, history or GPU result queue."""
    def __init__(self,capacity=64):
        if type(capacity) is not int or capacity!=64:raise ValueError('Fixed decode capacity required')
        self.capacity=capacity;self.values=bytearray(capacity*25*6);self.seen=bytearray(capacity*25)
        self.ready_ns=array('q',[0])*(capacity*25);self.count=0
    def save(self,step,layer,ids,ready_ns):
        if (type(step) is not int or not 0<=step<self.capacity or layer not in LAYERS
                or not isinstance(ids,list) or len(ids)!=6 or len(set(ids))!=6
                or any(type(x) is not int or not 0<=x<64 for x in ids)
                or type(ready_ns) is not int or ready_ns<=0):
            raise ValueError('Invalid CPU-ready ID observation: '+json.dumps(
                {'step':step,'layer':layer,'ids':repr(ids)[:300]}))
        cell=step*25+layer-2
        if self.seen[cell]:raise ValueError('Duplicate serial prediction event')
        self.seen[cell]=1;self.ready_ns[cell]=ready_ns;self.count+=1
        for i,value in enumerate(ids):self.values[cell*6+i]=value
    def get(self,step,layer):
        cell=step*25+layer-2
        if not self.seen[cell]:raise ValueError('Missing CPU-ready event')
        return list(self.values[cell*6:cell*6+6])
    def bytes_owned(self):return len(self.values)+len(self.seen)+len(self.ready_ns)*self.ready_ns.itemsize


class IdCaptureRequest:
    """Observe exactly the IDs already returned to the CPU consumer."""
    def __init__(self,inner,buffer):self.inner=inner;self.buffer=buffer;self.step=None
    def begin_token(self,step):self.inner.begin_token(step);self.step=step
    def reveal(self,*args,**kwargs):return self.inner.reveal(*args,**kwargs)
    def first(self,layer,z,**kwargs):
        result=self.inner.first(layer,z,**kwargs)
        ready_ns=time.perf_counter_ns()
        self.buffer.save(self.step,layer,result['ids'],ready_ns)
        return result
    def finish_token(self):
        result=self.inner.finish_token();self.step=None;return result


class CaptureHistory:
    def __init__(self,history,graphs,origin,method,buffer,torch,stream):
        self.history,self.graphs,self.origin,self.method,self.buffer,self.torch,self.stream=(
            history,graphs,origin,method,buffer,torch,stream)
    def for_request(self,record):
        if self.method in ('serial_graph','pinned_graph'):
            from .local_single_graph_serial import SerialGraphRequest
            inner=SerialGraphRequest(self.graphs,self.history.index.coordinates,record,self.torch,self.stream,self.origin)
        else:raise ValueError('Pure must not construct a predictor')
        return IdCaptureRequest(inner,self.buffer)


def validate_request_cleanup(info):
    if (info.get('model_stream_synchronized') is not True or info.get('request_released') is not True
            or info.get('underlying_released') is not True or info.get('graph_state_idle') is not True):
        raise ValueError('Request state or stream did not fully release')
    return True


def validate_result(row,events):
    if (row.get('request_id') not in TIMING_IDS or row.get('method') not in METHODS
            or type(row.get('round')) is not int or not 0<=row['round']<3
            or row.get('token_ids_equal') is not True or row.get('stop_reason_equal') is not True
            or type(row.get('real_decode_forwards')) is not int or not 0<=row['real_decode_forwards']<=64):
        raise ValueError('Formal request identity, token sequence or stop reason differs')
    expected_deliveries=row['real_decode_forwards']*25 if row['method']=='pinned_graph' else 0
    if type(row.get('pinned_id_deliveries')) is not int or row['pinned_id_deliveries']!=expected_deliveries:
        raise ValueError('Trial did not execute the declared CPU delivery path')
    if row['method']=='pure':
        if events or row.get('request_cleanup') is not None:raise ValueError('Pure unexpectedly made predictions')
        return True
    validate_request_cleanup(row.get('request_cleanup') or {})
    expected={(step,layer) for step in range(row['real_decode_forwards']) for layer in LAYERS};seen=set()
    for e in events:
        key=(e.get('decode_step'),e.get('target_layer'))
        if (key in seen or key not in expected or e.get('request_id')!=row['request_id']
                or e.get('method')!=row['method'] or e.get('round')!=row['round']
                or e.get('scope')!=('cold_start' if key[0]==0 else 'main')):
            raise ValueError('Prediction event identity or coordinate differs')
        seen.add(key);ids=e.get('predicted_ids')
        if (not isinstance(ids,list) or len(ids)!=6 or len(set(ids))!=6
                or any(type(x) is not int or not 0<=x<64 for x in ids)
                or type(e.get('cpu_id_ready_ns')) is not int or e['cpu_id_ready_ns']<=0
                or e.get('reference_top6_equal') is not True):raise ValueError('CPU ID or reference differs')
        native=e.get('native_selected_experts')
        if (not isinstance(native,list) or len(native)!=6 or len(set(native))!=6
                or any(type(x) is not int or not 0<=x<64 for x in native)):
            raise ValueError('Saved native selected IDs missing')
        expected_recall=len(set(ids)&set(native))/6.0;recall=e.get('native_recall_at_6')
        if (type(recall) not in (int,float) or not math.isfinite(recall)
                or abs(recall-expected_recall)>1e-12
                or e.get('native_exact_match') is not (set(ids)==set(native))):
            raise ValueError('Native recall or exact-match does not match the recorded IDs')
        elapsed=e.get('predict_call_wall_ms')
        if type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed<0:
            raise ValueError('CPU-ready prediction wall time invalid')
    if seen!=expected:raise ValueError('Prediction coverage incomplete')
    return True


def seal_events(buffer,rid,method,rnd,steps,timing_events):
    reference,source_sha=_reference(rid,steps)
    if len(reference)!=steps*25 or buffer.count!=steps*25 or len(timing_events)!=steps*25:
        raise ValueError('CPU ID or timing event coverage incomplete')
    rows=[];seen=set()
    for timing in timing_events:
        step,layer=timing['decode_step'],timing['target_layer'];key=(step,layer)
        if key in seen or key not in reference:raise ValueError('Duplicate or unknown timing event')
        seen.add(key);ids=buffer.get(step,layer);old=reference[key]
        native=[int(x) for x in old['native_selected_experts']]
        row={'request_id':rid,'method':method,'round':rnd,'decode_step':step,'target_layer':layer,
             'predicted_ids':ids,'reference_top6_equal':set(ids)==set(old['predicted_experts']),
             'native_selected_experts':native,'native_recall_at_6':len(set(ids)&set(native))/6,
             'native_exact_match':set(ids)==set(native),'cpu_id_ready_ns':int(buffer.ready_ns[step*25+layer-2]),
             'predict_call_wall_ms':timing['predict_call_wall_ms'],
             'scope':'cold_start' if step==0 else 'main'}
        if not row['reference_top6_equal']:
            raise ValueError('CPU Top6 differs from frozen LocalFirst reference: '+json.dumps(
                {'request_id':rid,'method':method,'round':rnd,'step':step,'layer':layer,
                 'predicted_ids':ids,'reference_ids':old['predicted_experts']}))
        rows.append(row)
    if seen!=set(reference):raise ValueError('Prediction reference coordinate coverage differs')
    return rows,source_sha


def summarize(rows,events):
    if len(rows)!=45 or {(r['request_id'],r['method'],r['round']) for r in rows}!=set(design()):
        raise ValueError('Forty-five same-worker balanced trials required')
    for key in ('attempt_id','attempt_setup_sha256'):
        values={r.get(key) for r in rows}
        if len(values)!=1 or not isinstance(next(iter(values)),str) or not next(iter(values)):
            raise ValueError('All trials must share one recorded worker '+key)
    if any(r.get('real_decode_forwards')!=64 for r in rows):
        raise ValueError('Frozen timing panel requires 64 actual decode forwards per trial')
    grouped={key:[] for key in design()}
    for e in events:
        key=(e.get('request_id'),e.get('method'),e.get('round'))
        if key not in grouped:raise ValueError('Orphan prediction event')
        grouped[key].append(e)
    for row in rows:validate_result(row,grouped[(row['request_id'],row['method'],row['round'])])
    for rid in TIMING_IDS:
        for rnd in range(3):
            a={(x['decode_step'],x['target_layer']):x['predicted_ids'] for x in grouped[(rid,'serial_graph',rnd)]}
            b={(x['decode_step'],x['target_layer']):x['predicted_ids'] for x in grouped[(rid,'pinned_graph',rnd)]}
            if a!=b:
                key=next(k for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k))
                raise ValueError('Final and Graph ordered Top6 differ: '+json.dumps(
                    {'request_id':rid,'round':rnd,'step':key[0],'layer':key[1],
                     'graph_ids':a.get(key),'pinned_graph_ids':b.get(key)}))
    means={method:{rid:statistics.mean(x['request_wall_ms'] for x in rows
            if x['method']==method and x['request_id']==rid) for rid in TIMING_IDS} for method in METHODS}
    def quantile(values,q):
        values=sorted(values);return values[int((len(values)-1)*q)] if values else None
    methods={}
    for method in METHODS:
        group=[x for x in rows if x['method']==method];ev=[x for x in events if x['method']==method and x['scope']=='main']
        vals=[float(x['predict_call_wall_ms']) for x in ev]
        methods[method]={'trials':len(group),'request_equal_wall_ms':statistics.mean(means[method].values()),
            'request_values_ms':[means[method][r] for r in TIMING_IDS],
            'prediction_event_mean_ms':statistics.mean(vals) if vals else None,
            'prediction_event_p50_ms':statistics.median(vals) if vals else None,'prediction_event_p95_ms':quantile(vals,.95),
            'native_recall_at_6':statistics.mean(x['native_recall_at_6'] for x in ev) if ev else None,
            'native_exact_match':statistics.mean(x['native_exact_match'] for x in ev) if ev else None}
    rng=random.Random(17);comparisons={}
    for baseline in ('pure','serial_graph'):
        delta=[means['pinned_graph'][rid]-means[baseline][rid] for rid in TIMING_IDS];indices=range(len(TIMING_IDS))
        samples=[[rng.choice(indices) for _ in TIMING_IDS] for _ in range(2000)]
        diffs=sorted(statistics.mean(delta[i] for i in sample) for sample in samples)
        ratios=sorted(100*(statistics.mean(means['pinned_graph'][TIMING_IDS[i]] for i in sample)/
                           statistics.mean(means[baseline][TIMING_IDS[i]] for i in sample)-1) for sample in samples)
        comparisons['pinned_graph_minus_'+baseline]={'paired_mean_ms':statistics.mean(delta),
            'ci95_ms':[diffs[49],diffs[1949]],'relative_percent':100*(statistics.mean(means['pinned_graph'].values())/
                statistics.mean(means[baseline].values())-1),'relative_percent_ci95':[ratios[49],ratios[1949]],
            'bootstrap_replicates':2000,'request_count':5}
    return {'methods':methods,'comparisons':comparisons,'ordered_graph_pinned_ids_equal':True,
        'statistics':'Five requests equally weighted after averaging three matched rotations; 2000 request bootstrap samples.',
        'accuracy_scope':'Formal expert IDs checked after timing vs frozen LocalFirst; paired ordinary/pinned Graph ordered IDs also compared. Candidate/state evidence is separate 80k replay.',
        'residency':'All three methods, including Pure, retain the same GPU index, independent GateBank, 25 Graph arenas and one pinned ID slot.',
        'timing_scope':'Synchronous E0 through CPU-readable expert IDs, complete GPU model stream and decoded text. Fixed CPU ID/time buffer is written in both prediction methods; no separate asynchronous deadline claim.'}


def release_request(predictor,graphs,torch):
    """Verify request-local owners disappear; shared history/graphs remain."""
    import gc,weakref
    torch.cuda.current_stream().synchronize()
    if predictor is None:return None
    if predictor.inner is None:raise ValueError('Prediction request was never initialized')
    wrapper=predictor.inner;underlying=wrapper.inner
    refs=(weakref.ref(predictor),weakref.ref(wrapper),weakref.ref(underlying))
    # Clear the owning reference after obtaining only weak references. Caller
    # clears its own predictor before checking the outer reference separately.
    predictor.inner=None
    del wrapper,underlying
    gc.collect()
    info={'model_stream_synchronized':True,'request_released':refs[1]() is None,
          'underlying_released':refs[2]() is None,
          'graph_state_idle':all(g.schedule.step is None and not g.current for g in graphs.values())}
    validate_request_cleanup(info)
    return info


def _run(job):
    if (job.get('stage')!=STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()):
        raise ValueError('Expected an independently guarded serial Graph benchmark')
    config=read_json(job['run_config_path'])
    if config.get('identity')!=job.get('identity') or not REQUIRED_SOURCES.issubset(config['sources']):
        raise ValueError('Serial Graph benchmark source identity incomplete')
    require_clear_failures(ROOT/STAGE,config['identity'])
    attempt_id=uuid.uuid4().hex;base=ROOT/STAGE;attempt=base/'attempts'/attempt_id
    if attempt.exists() or attempt.is_symlink():raise ValueError('Attempt identity collision')
    attempt.mkdir(parents=True,exist_ok=False);job['_local_attempt']=str(attempt)
    atomic_json(attempt/'started.json',{'attempt_id':attempt_id,'identity':config['identity'],'started_at':now()})
    verify(config,ROOT)
    _,execution,_,_=validate_config(config['config']);check_lease(job['lease_path']);budget(128<<20,execution=execution)
    prior=validate_priors(config)
    from .local_single_incremental_async import configure_private_cache,cache_inventory
    cache,cache_before=configure_private_cache(ROOT)
    import gc,torch
    from .history_capture_v2 import validate_architecture,GateBank
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .history_live_b import _device_map
    from .five_core_live import assemble_input,run_trial
    from . import five_core_live as live
    from .local_single_benchmark import RequestInsideTimer
    from .local_single_final_adapter import FinalHistory
    from .local_single_graph_serial_pinned import SharedPinnedIds
    from .local_single_pinned_delivery import _host_pinned_stats
    from .local_single_graph_serial_pinned_smoke import memlock_observation
    from .local_single_graph_serial import SerialOrigin,bind_graphs_to_model_stream,origin_observer_class
    from .local_single_graph_live_smoke import memory
    from .local_single_no_clone_v2 import audit_model_v2
    started=time.perf_counter_ns();records,gate,manifest,prompts,items,binding,precision,settings=_inputs(dict(job,stage='benchmark'))
    model,tokenizer,_,proof=load_native({'model_key':'deepseek','model_path':job['model_path'],
                                         'revision':REVISION,'lease_path':job['lease_path']})
    if proof!=manifest['model_proof']:raise ValueError('Checkpoint proof differs')
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    source_review,_=audit_model_v2(model,spec,modules,revision=REVISION,torch=torch)
    load_ms=(time.perf_counter_ns()-started)/1e6
    # _inputs supplied a temporary GateBank; drop it for an honest baseline.
    gate=None;gc.collect();torch.cuda.synchronize();model_only=memory(torch)
    build_start=time.perf_counter_ns();gate=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    torch.cuda.synchronize();after_gate=memory(torch)
    model_stream=torch.cuda.current_stream(device=gate.device);capture_stream=torch.cuda.Stream(device=gate.device)
    capture_stream.wait_stream(model_stream);graphs={};captures=[];live_observer=live.SerialMethodObserver
    outputs=[attempt/'started.json'];rows=[];all_events=[];warmups=[];delivery=None
    try:
        with torch.cuda.stream(capture_stream):
            history=FinalHistory(records,gate,layers=LAYERS,capacity=64,lease_path=job['lease_path'],backend='triton')
            ready=torch.cuda.Event(enable_timing=False);ready.record(capture_stream)
        capture_stream.synchronize();after_history=memory(torch)
        byid={str(x['id']):x for x in records}
        if len(byid)!=50 or any(rid not in byid or byid[rid]['n_decode']!=64 for rid in TIMING_IDS):
            raise ValueError('Frozen 5-request timing panel differs')
        first=byid[TIMING_IDS[0]]
        pinned_before=_host_pinned_stats(torch);memlock_before=memlock_observation();before_pinned=memory(torch)
        delivery=SharedPinnedIds(torch,model_stream)
        pinned_after=_host_pinned_stats(torch);memlock_after=memlock_observation();after_pinned=memory(torch)
        with torch.inference_mode():
            for layer in LAYERS:
                check_lease(job['lease_path']);budget(2<<20,execution=execution)
                if torch.cuda.mem_get_info(0)[0]<(1<<30):raise RuntimeError('Graph GPU safety reserve reached')
                graph=DualDeliveryLayerGraph(history.index,gate,layer,stream=capture_stream,setup_ready=ready,capacity=64,delivery=delivery)
                graph.reset_request(str(first['id']),str(first['document_group']))
                captures.append({'layer':layer,**graph.capture()});graphs[layer]=graph
        transfer=bind_graphs_to_model_stream(graphs,capture_stream,model_stream)
        model_stream.synchronize();after_graphs=memory(torch);build_ms=(time.perf_counter_ns()-build_start)/1e6
        validate_switch(graphs,delivery)
        residency={'graph_count':25,'history_count':1,'pinned_slots':1,'slot_payload_bytes':48,
            'shared_all_methods':True,'slot_is_pinned':delivery.slot.is_pinned(),'cache_cleared':False,
            'pinned_before':pinned_before,'pinned_after':pinned_after,
            'memory_before':before_pinned,'memory_after':after_pinned,
            'memlock_before':memlock_before,'memlock_after':memlock_after}
        validate_residency(residency)
        origin=SerialOrigin();live.SerialMethodObserver=origin_observer_class(live_observer,origin)
        setup={'passed':True,'attempt_id':attempt_id,'model_proof':proof,'source':binding,
            'source_review':source_review,'model_device_map':_device_map(model),'model_and_inputs_load_ms':load_ms,
            'model_only':model_only,'after_gate':after_gate,'after_history':after_history,'after_graphs':after_graphs,
            'immutable_history_bytes':history.offline_bytes,'graph_arena_unique_bytes':sum(x['arena_unique_storage_bytes'] for x in captures),
            'capture_metrics':captures,'capture_to_model_stream':transfer,'history_and_capture_ms':build_ms,
            'precision':precision,'precision_settings':settings,'prior':prior,'cache_before':cache_before,
            'shared_pinned_residency':residency,
            'cache_after_capture':cache_inventory(cache,with_sha=True),'allocator_cache_cleared':False,
            'capture_peak_scope':'Per-layer graph capture resets peak counters; captures are individual intervals.',
            'residency':'All methods including pure use one persistent GateBank/index, 25 graph arenas and one pinned ID slot.',
            'capture':'Fixed 64×25 CPU ID/timestamp buffer allocated outside wall timer for all groups; prediction groups write it inside E0.',
            'order':[{'request_id':r,'method':m,'round':n} for r,m,n in design()]}
        setup_path=attempt/'setup.json';atomic_json(setup_path,setup);outputs.append(setup_path)
        setup_sha=sha_file(setup_path)
        # Do not mix timing records from interrupted workers. Each retry has a
        # fresh attempt and redoes all 45 measurements in one process.
        warmed=set()
        for rid,method,rnd in design():
            check_lease(job['lease_path']);budget(4<<20,execution=execution)
            validate_switch(graphs,delivery)
            for graph in graphs.values():graph.mode='pinned' if method=='pinned_graph' else 'ordinary'
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            descriptor=byid[rid];prompt=prompts[rid]['prompt']
            if (rid,method) not in warmed:
                before_delivered=delivery.delivered
                buffer=IdBuffer();factory=CaptureHistory(history,graphs,origin,method,buffer,torch,model_stream)
                predictor=RequestInsideTimer(factory,descriptor) if method!='pure' else None
                tick=time.perf_counter_ns()
                warm,te,_=run_trial(model,tokenizer,spec,modules,predictor,plain,prompt,meta,
                    'pure' if method=='pure' else 'local_first',job['lease_path'],maximum=9,round_index=-1)
                if warm['real_decode_forwards']!=8 or not warm['token_ids_equal']:
                    raise ValueError('Warmup generated sequence differs')
                if delivery.delivered-before_delivered!=(200 if method=='pinned_graph' else 0):
                    raise ValueError('Warmup used incorrect pinned delivery mode')
                if method!='pure':
                    seal_events(buffer,rid,method,-1,8,te)
                    release_request(predictor,graphs,torch)
                warmups.append({'request_id':rid,'method':method,'decode_tokens':8,
                                'outside_request_wall_ms':(time.perf_counter_ns()-tick)/1e6,
                                'reference_checked':method!='pure','attempt_id':attempt_id})
                del predictor,factory,buffer;gc.collect();warmed.add((rid,method))
            buffer=IdBuffer();factory=CaptureHistory(history,graphs,origin,method,buffer,torch,model_stream)
            predictor=RequestInsideTimer(factory,descriptor) if method!='pure' else None
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();before=memory(torch)
            before_delivered=delivery.delivered
            summary,timing,tokens=run_trial(model,tokenizer,spec,modules,predictor,plain,prompt,meta,
                'pure' if method=='pure' else 'local_first',job['lease_path'],maximum=65,round_index=rnd)
            if summary['real_decode_forwards']!=64:raise ValueError('Frozen timing request did not consume 64 decode tokens')
            if delivery.delivered-before_delivered!=(1600 if method=='pinned_graph' else 0):
                raise ValueError('Trial used incorrect pinned delivery mode')
            cleanup=release_request(predictor,graphs,torch)
            del predictor;gc.collect();after=memory(torch)
            events,reference_sha=seal_events(buffer,rid,method,rnd,64,timing) if method!='pure' else ([],None)
            if method=='pure' and buffer.count:raise ValueError('Pure unexpectedly captured predictions')
            summary.update({'method':method,'attempt_id':attempt_id,'attempt_setup_sha256':setup_sha,
                'request_cleanup':cleanup,'memory_before':before,'memory_after':after,
                'pinned_id_deliveries':delivery.delivered-before_delivered,
                'cpu_id_buffer_bytes':buffer.bytes_owned(),'reference_events_sha256':reference_sha,
                'id_capture_scope':'Fixed CPU buffer initialized outside request timing; ID+timestamp storage is inside predictor wall.'})
            validate_result(summary,events)
            token=hashlib.sha256(json.dumps([rid,method,rnd],separators=(',',':')).encode()).hexdigest()[:24]
            folder=attempt/'trials'/token;folder.mkdir(parents=True,exist_ok=False)
            atomic_json(folder/'request.json',summary);atomic_json(folder/'events.json',events);atomic_json(folder/'tokens.json',tokens)
            files=('request.json','events.json','tokens.json')
            marker={'passed':True,'attempt_id':attempt_id,'request_id':rid,'method':method,'round':rnd,
                    'outputs':{name:sha_file(folder/name) for name in files}}
            atomic_json(folder/'complete.json',marker)
            outputs.extend([folder/'complete.json']+[folder/name for name in files])
            rows.append(summary);all_events.extend(events);del factory,buffer
        if len(warmed)!=15 or len(warmups)!=15:raise ValueError('Per-request per-method warmups incomplete')
        validate_switch(graphs,delivery);delivery.close()
        report=summarize(rows,all_events)
        report.update({'passed':True,'attempt_id':attempt_id,'attempt_setup_sha256':setup_sha,
            'warmups':warmups,'trials':45,'request_count':5,'rounds':3,'prior':prior,
            'one_worker_policy':'All 45 trials are from this attempt; interrupted attempts are retained but never mixed.',
            'cache_after':cache_inventory(cache,with_sha=True),'final_memory':memory(torch),
            'pinned_delivery_closed':delivery.closed,'pinned_delivery_completed':delivery.delivered,
            'pinned_allocator_final':_host_pinned_stats(torch),
            'prefill_and_decode':'Per-trial request.json contains separate prefill, decode and full request timings.'})
        path=attempt/'summary.json';atomic_json(path,report);outputs.append(path)
        return _stage_receipt(job,outputs,trials=45,requests=5,rounds=3,attempt_id=attempt_id)
    except BaseException as original:
        errors=collect_cleanup_errors(graphs,(model_stream,capture_stream),delivery)
        job['_local_recorded_trials']=len(rows)
        job['_local_cleanup_errors']=[repr(e) for e in errors]
        if errors:raise original from errors[0]
        raise
    finally:live.SerialMethodObserver=live_observer


def run(job):
    try:return _run(job)
    except BaseException as original:
        cleanup_errors=list(job.get('_local_cleanup_errors',[]));drain_error=None
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            try:torch.cuda.synchronize()
            except BaseException as drain:
                drain_error=drain;cleanup_errors.append(repr(drain))
                original.add_note('CUDA initialization cleanup could not synchronize: '+repr(drain))
        attempt_path=job.get('_local_attempt')
        if attempt_path:
            attempt=Path(attempt_path);failure=attempt/'failure.json'
            if not failure.exists():
                try:atomic_json(failure,{'attempt_id':attempt.name,'exception_type':type(original).__name__,
                    'message':str(original)[:1000],'preserved':True,
                    'recorded_trials':job.get('_local_recorded_trials',0),'cleanup_errors':cleanup_errors,
                    'requires_reaudit':not isinstance(original,BusinessBusy) or bool(cleanup_errors),
                    'note':'Incomplete attempts are excluded; failures or incomplete cleanup require independent diagnosis.'})
                except BaseException as write_error:original.add_note('Could not write early failure: '+repr(write_error))
        if drain_error is not None:raise original from drain_error
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    job=read_json(parser.parse_args().job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'serial_graph_pinned_benchmark_error.json',{'stage':job.get('stage'),
            'identity':job.get('identity'),'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise

if __name__=='__main__':main()
