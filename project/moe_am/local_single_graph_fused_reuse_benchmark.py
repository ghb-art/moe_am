"""Same-worker pure/fused-Graph/E0-event-reuse benchmark with fixed residency.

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

ROOT=Path('/opt/moe/data/results/local_single_graph_fused_reuse_v1')
STAGE='fused_reuse_benchmark'
PROBE=Path('/opt/moe/data/results/local_single_fused_stage_probe_v1')
AUDIT_FUSED=Path('/opt/moe/data/results/local_single_graph_fused_stage_80k_v1')
FUSED_BASE=Path('/opt/moe/data/results/local_single_graph_fused_stage_v1')
METHODS=('pure','fused_stage_graph','fused_reuse_graph')
LAYERS=tuple(range(2,27))
EXTRA=frozenset({'moe_am/local_single_graph_fused_stage.py','moe_am/local_single_graph_fused_stage_smoke.py',
 'moe_am/local_single_graph_fused_stage_benchmark.py','moe_am/local_single_fused_stage.py',
 'tests/test_local_single_graph_fused_stage.py','tests/test_local_single_graph_fused_stage_benchmark.py',
 'moe_am/local_single_graph_fused_reuse.py','moe_am/local_single_graph_fused_reuse_smoke.py',
 'moe_am/local_single_graph_fused_reuse_benchmark.py','tests/test_local_single_graph_fused_reuse.py',
 'tests/test_local_single_graph_fused_reuse_benchmark.py'})
REQUIRED_SOURCES=PRIOR_SOURCES|EXTRA


def design():
    methods=list(METHODS);random.Random(17).shuffle(methods);result=[]
    for rnd in range(3):
        for i,rid in enumerate(TIMING_IDS):
            shift=(rnd+i)%3
            result.extend((rid,m,rnd) for m in methods[shift:]+methods[:shift])
    return result


def _validate_original_priors(config):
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
    result=_validate_original_priors(config);old=read_json(PROBE/'run_config.json');verify(old,PROBE)
    receipt=check_worker_receipt(PROBE,'fused_stage_probe',old['identity'])
    path=PROBE/'fused_stage_probe/summary.json';data=read_json(path)
    for p in (PROBE/'run_config.json',receipt,path):
        if p.is_symlink() or config.get('inputs',{}).get(str(p))!=sha_file(p):
            raise ValueError('Fused-stage probe evidence SHA differs')
    for name,digest in old['sources'].items():
        if config.get('sources',{}).get(name)!=digest:raise ValueError('Fused-stage probe source changed: '+name)
    cases=data.get('adversarial_slot_cases',[])
    if (data.get('passed') is not True or data.get('events')!=75 or data.get('prediction_mismatch_events')!=0
            or data.get('staged_row_mismatches')!=[] or
            {x.get('case') for x in cases}!={'finite','nonfinite','noncontiguous'} or
            any(x.get('mismatched_fields')!=[] for x in cases)):
        raise ValueError('Required fused-stage GPU probe incomplete')
    result['fused_stage_probe']={'identity':old['identity'],'receipt_sha256':sha_file(receipt),
                                 'summary_sha256':sha_file(path)}
    old=read_json(AUDIT_FUSED/'run_config.json');verify(old,AUDIT_FUSED)
    receipt=check_worker_receipt(AUDIT_FUSED,'graph_fused_stage_80k',old['identity'])
    path=AUDIT_FUSED/'graph_fused_stage_80k/summary.json';data=read_json(path)
    for p in (AUDIT_FUSED/'run_config.json',receipt,path):
        if p.is_symlink() or config.get('inputs',{}).get(str(p))!=sha_file(p):
            raise ValueError('Graph fused-stage 80k evidence SHA differs')
    for name,digest in old['sources'].items():
        if config.get('sources',{}).get(name)!=digest:raise ValueError('Graph fused-stage 80k source changed: '+name)
    if (data.get('passed') is not True or data.get('requests')!=50 or data.get('events')!=80000
            or data.get('mismatches')!=0 or data.get('slot_bit_checks')!=80000
            or data.get('slot_mismatches')!=0 or data.get('cutoff_checks')!=80000):
        raise ValueError('Graph fused-stage 80k bitwise/causality audit incomplete')
    result['graph_fused_stage_80k']={'identity':old['identity'],'receipt_sha256':sha_file(receipt),
                                     'summary_sha256':sha_file(path)}
    old=read_json(FUSED_BASE/'run_config.json');verify(old,FUSED_BASE)
    receipt=check_worker_receipt(FUSED_BASE,'fused_stage_benchmark',old['identity']);r=read_json(receipt)
    attempt=r.get('attempt_id','')
    if not isinstance(attempt,str) or len(attempt)!=32 or any(c not in '0123456789abcdef' for c in attempt):
        raise ValueError('Original fused benchmark attempt invalid')
    path=FUSED_BASE/'fused_stage_benchmark'/'attempts'/attempt/'summary.json';data=read_json(path)
    for p in (FUSED_BASE/'run_config.json',receipt,path):
        if p.is_symlink() or config.get('inputs',{}).get(str(p))!=sha_file(p):
            raise ValueError('Original fused benchmark evidence SHA differs')
    for name,digest in old['sources'].items():
        if config.get('sources',{}).get(name)!=digest:raise ValueError('Prior fused benchmark source changed: '+name)
    if (data.get('passed') is not True or data.get('trials')!=45 or data.get('request_count')!=5
            or data.get('rounds')!=3 or data.get('ordered_original_fused_ids_equal') is not True):
        raise ValueError('Original fused benchmark incomplete')
    result['fused_stage_benchmark']={'identity':old['identity'],'receipt_sha256':sha_file(receipt),
                                     'summary_sha256':sha_file(path)}
    return result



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
        if self.method in ('fused_stage_graph','fused_reuse_graph'):
            from .local_single_graph_serial import SerialGraphRequest
            from .local_single_graph_fused_reuse import ReusableE0SerialGraphRequest
            cls=ReusableE0SerialGraphRequest if self.method=='fused_reuse_graph' else SerialGraphRequest
            inner=cls(self.graphs,self.history.index.coordinates,record,self.torch,self.stream,self.origin)
        else:raise ValueError('Pure must not construct a predictor')
        return IdCaptureRequest(inner,self.buffer)


def validate_request_cleanup(info):
    if (info.get('model_stream_synchronized') is not True or info.get('request_released') is not True
            or info.get('underlying_released') is not True or info.get('graph_state_idle') is not True):
        raise ValueError('Request state or stream did not fully release')
    return True


def validate_smoke(smoke):
    reports=smoke.get('reports')
    if (smoke.get('passed') is not True or smoke.get('requests')!=2 or
            smoke.get('events_per_mode')!=400 or smoke.get('slot_field_rows_compared_bitwise')!=3200 or
            smoke.get('slot_mismatches')!=0 or not isinstance(reports,list) or len(reports)!=4 or
            {(r.get('request_id'),r.get('mode')) for r in reports}!=
                {(rid,mode) for rid in TIMING_IDS[:2] for mode in ('fused_original_event','fused_reuse_e0')}):
        raise ValueError('Real Graph stage smoke coverage incomplete')
    wanted={k:8*(27 if k in ('a','ffn') else 26) for k in ('a','ffn','residual','logits','weights','ids')}
    for row in reports:
        if (row.get('decode_steps')!=8 or row.get('events')!=200 or row.get('mismatches')!=0 or
                row.get('token_ids_equal') is not True or row.get('native_checks')!=wanted or
                row.get('stage_call_delta')!={'original':0,'fused':200}):
            raise ValueError('Native Graph stage smoke result differs')
        if (row['mode']=='fused_reuse_e0' and row.get('marker_evidence')!=
                {'e0_event_objects':1,'e0_records':200,'root_records':8,'e0_inflight':False}):
            raise ValueError('Real smoke did not reuse the same E0 event correctly')
    return True


def stage_counts(graphs):
    if set(graphs)!=set(LAYERS):raise ValueError('All 25 graph layers required')
    return {key:sum(g.stage_counts[key] for g in graphs.values()) for key in ('original','fused')}


def stage_count_delta(before,after):
    return {key:after[key]-before[key] for key in ('original','fused')}


def check_stage_counts(before,after,method,steps):
    if method not in METHODS or type(steps) is not int or not 0<=steps<=64:raise ValueError('Stage count identity invalid')
    want={'original':0,'fused':steps*25 if method!='pure' else 0}
    if stage_count_delta(before,after)!=want:raise ValueError('Graph did not execute the declared stage mode')
    return True


def marker_evidence(predictor,method,steps):
    from .local_single_graph_serial import SerialGraphRequest
    from .local_single_graph_fused_reuse import ReusableE0SerialGraphRequest
    if method=='pure':
        if predictor is not None:raise ValueError('Pure request unexpectedly has predictor')
        return None
    if predictor is None or predictor.inner is None:raise ValueError('Missing per-request predictor')
    actual=predictor.inner.inner
    if method=='fused_stage_graph':
        if type(actual) is not SerialGraphRequest:raise ValueError('Ordinary marker path was not executed')
        return None
    if type(actual) is not ReusableE0SerialGraphRequest:
        raise ValueError('Reusable marker path was not executed')
    out={'e0_event_objects':1,'e0_records':actual.e0_records,'root_records':actual.root_records,
         'e0_inflight':actual._event_inflight}
    if out!={'e0_event_objects':1,'e0_records':steps*25,'root_records':steps,'e0_inflight':False}:
        raise ValueError('Reusable marker event count/lifecycle differs')
    return out


def validate_result(row,events):
    if (row.get('request_id') not in TIMING_IDS or row.get('method') not in METHODS
            or type(row.get('round')) is not int or not 0<=row['round']<3
            or row.get('token_ids_equal') is not True or row.get('stop_reason_equal') is not True
            or type(row.get('real_decode_forwards')) is not int or not 0<=row['real_decode_forwards']<=64):
        raise ValueError('Formal request identity, token sequence or stop reason differs')
    steps=row['real_decode_forwards']
    expected_counts={'original':0,'fused':steps*25 if row['method']!='pure' else 0}
    if row.get('stage_call_delta')!=expected_counts:raise ValueError('Staging mode/count mismatch')
    expected_marker={'e0_event_objects':1,'e0_records':steps*25,'root_records':steps,'e0_inflight':False}
    if row.get('marker_evidence')!=(expected_marker if row['method']=='fused_reuse_graph' else None):
        raise ValueError('Reusable E0 marker evidence missing or incorrect')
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
             'predicted_ids':ids,'reference_top6_equal':ids==old['predicted_experts'],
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
            a={(x['decode_step'],x['target_layer']):x['predicted_ids'] for x in grouped[(rid,'fused_stage_graph',rnd)]}
            b={(x['decode_step'],x['target_layer']):x['predicted_ids'] for x in grouped[(rid,'fused_reuse_graph',rnd)]}
            if a!=b:
                key=next(k for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k))
                raise ValueError('Final and Graph ordered Top6 differ: '+json.dumps(
                    {'request_id':rid,'round':rnd,'step':key[0],'layer':key[1],
                     'graph_ids':a.get(key),'fused_ids':b.get(key)}))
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
    for baseline in ('pure','fused_stage_graph'):
        delta=[means['fused_reuse_graph'][rid]-means[baseline][rid] for rid in TIMING_IDS];indices=range(len(TIMING_IDS))
        samples=[[rng.choice(indices) for _ in TIMING_IDS] for _ in range(2000)]
        diffs=sorted(statistics.mean(delta[i] for i in sample) for sample in samples)
        ratios=sorted(100*(statistics.mean(means['fused_reuse_graph'][TIMING_IDS[i]] for i in sample)/
                           statistics.mean(means[baseline][TIMING_IDS[i]] for i in sample)-1) for sample in samples)
        comparisons['fused_reuse_graph_minus_'+baseline]={'paired_mean_ms':statistics.mean(delta),
            'ci95_ms':[diffs[49],diffs[1949]],'relative_percent':100*(statistics.mean(means['fused_reuse_graph'].values())/
                statistics.mean(means[baseline].values())-1),'relative_percent_ci95':[ratios[49],ratios[1949]],
            'bootstrap_replicates':2000,'request_count':5}
    return {'methods':methods,'comparisons':comparisons,'ordered_fused_reuse_ids_equal':True,
        'statistics':'Five requests equally weighted after averaging three matched rotations; 2000 request bootstrap samples.',
        'accuracy_scope':'All formal ordered IDs checked after timing vs frozen LocalFirst; E0 marker reuse has 2×8 real-forward/slot diagnostics, not an 80k marker-reuse audit.',
        'residency':'All three methods, including Pure, retain the same GPU index, independent GateBank and 25 Graph arenas.',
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
    from .local_single_graph_fused_stage import SwitchFusedStageGraph
    from .local_single_graph_fused_reuse_smoke import run_smoke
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
    outputs=[attempt/'started.json'];rows=[];all_events=[];warmups=[]
    try:
        with torch.cuda.stream(capture_stream):
            history=FinalHistory(records,gate,layers=LAYERS,capacity=64,lease_path=job['lease_path'],backend='triton')
            ready=torch.cuda.Event(enable_timing=False);ready.record(capture_stream)
        capture_stream.synchronize();after_history=memory(torch)
        byid={str(x['id']):x for x in records}
        if len(byid)!=50 or any(rid not in byid or byid[rid]['n_decode']!=64 for rid in TIMING_IDS):
            raise ValueError('Frozen 5-request timing panel differs')
        first=byid[TIMING_IDS[0]]
        with torch.inference_mode():
            for layer in LAYERS:
                check_lease(job['lease_path']);budget(2<<20,execution=execution)
                if torch.cuda.mem_get_info(0)[0]<(1<<30):raise RuntimeError('Graph GPU safety reserve reached')
                graph=SwitchFusedStageGraph(history.index,gate,layer,stream=capture_stream,setup_ready=ready,capacity=64)
                graph.reset_request(str(first['id']),str(first['document_group']))
                captures.append({'layer':layer,**graph.capture()});graphs[layer]=graph
        transfer=bind_graphs_to_model_stream(graphs,capture_stream,model_stream)
        model_stream.synchronize();after_graphs=memory(torch);build_ms=(time.perf_counter_ns()-build_start)/1e6
        smoke=run_smoke(model,tokenizer,spec,modules,graphs,history.index.coordinates,byid,prompts,items,
                        model_stream,job['lease_path'])
        validate_smoke(smoke)
        after_smoke=memory(torch)
        smoke_path=attempt/'smoke.json';atomic_json(smoke_path,smoke);outputs.append(smoke_path)
        origin=SerialOrigin();live.SerialMethodObserver=origin_observer_class(live_observer,origin)
        setup={'passed':True,'attempt_id':attempt_id,'model_proof':proof,'source':binding,
            'source_review':source_review,'model_device_map':_device_map(model),'model_and_inputs_load_ms':load_ms,
            'model_only':model_only,'after_gate':after_gate,'after_history':after_history,'after_graphs':after_graphs,
            'after_diagnostic_smoke':after_smoke,
            'immutable_history_bytes':history.offline_bytes,'graph_arena_unique_bytes':sum(x['arena_unique_storage_bytes'] for x in captures),
            'capture_metrics':captures,'capture_to_model_stream':transfer,'history_and_capture_ms':build_ms,
            'precision':precision,'precision_settings':settings,'prior':prior,'cache_before':cache_before,
            'fused_stage_smoke_sha256':sha_file(smoke_path),'fused_stage_smoke':smoke,
            'cache_after_capture':cache_inventory(cache,with_sha=True),'allocator_cache_cleared':False,
            'capture_peak_scope':'Per-layer graph capture resets peak counters; captures are individual intervals.',
            'residency':'All methods including pure use one persistent GateBank/index and all 25 graph arenas.',
            'capture':'Fixed 64×25 CPU ID/timestamp buffer allocated outside wall timer for all groups; prediction groups write it inside E0.',
            'order':[{'request_id':r,'method':m,'round':n} for r,m,n in design()]}
        setup_path=attempt/'setup.json';atomic_json(setup_path,setup);outputs.append(setup_path)
        setup_sha=sha_file(setup_path)
        # Do not mix timing records from interrupted workers. Each retry has a
        # fresh attempt and redoes all 45 measurements in one process.
        warmed=set()
        for rid,method,rnd in design():
            check_lease(job['lease_path']);budget(4<<20,execution=execution)
            if any(g.schedule.step is not None or g.current or g.poisoned or g.schedule.poisoned for g in graphs.values()):
                raise RuntimeError('Cannot switch mode on active or poisoned graph')
            for graph in graphs.values():graph.mode='fused'
            meta=read_json(items[rid]['metadata_path']);plain=assemble_input(prompts[rid],items[rid],meta)
            descriptor=byid[rid];prompt=prompts[rid]['prompt']
            if (rid,method) not in warmed:
                count_before=stage_counts(graphs)
                buffer=IdBuffer();factory=CaptureHistory(history,graphs,origin,method,buffer,torch,model_stream)
                predictor=RequestInsideTimer(factory,descriptor) if method!='pure' else None
                tick=time.perf_counter_ns()
                warm,te,_=run_trial(model,tokenizer,spec,modules,predictor,plain,prompt,meta,
                    'pure' if method=='pure' else 'local_first',job['lease_path'],maximum=9,round_index=-1)
                if warm['real_decode_forwards']!=8 or not warm['token_ids_equal']:
                    raise ValueError('Warmup generated sequence differs')
                check_stage_counts(count_before,stage_counts(graphs),method,8)
                marker_evidence(predictor,method,8)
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
            count_before=stage_counts(graphs)
            summary,timing,tokens=run_trial(model,tokenizer,spec,modules,predictor,plain,prompt,meta,
                'pure' if method=='pure' else 'local_first',job['lease_path'],maximum=65,round_index=rnd)
            if summary['real_decode_forwards']!=64:raise ValueError('Frozen timing request did not consume 64 decode tokens')
            check_stage_counts(count_before,stage_counts(graphs),method,64)
            marker=marker_evidence(predictor,method,64)
            cleanup=release_request(predictor,graphs,torch)
            del predictor;gc.collect();after=memory(torch)
            events,reference_sha=seal_events(buffer,rid,method,rnd,64,timing) if method!='pure' else ([],None)
            if method=='pure' and buffer.count:raise ValueError('Pure unexpectedly captured predictions')
            summary.update({'method':method,'attempt_id':attempt_id,'attempt_setup_sha256':setup_sha,
                'request_cleanup':cleanup,'memory_before':before,'memory_after':after,
                'stage_call_delta':stage_count_delta(count_before,stage_counts(graphs)),
                'marker_evidence':marker,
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
        report=summarize(rows,all_events)
        report.update({'passed':True,'attempt_id':attempt_id,'attempt_setup_sha256':setup_sha,
            'warmups':warmups,'trials':45,'request_count':5,'rounds':3,'prior':prior,
            'fused_stage_smoke_sha256':sha_file(smoke_path),'fused_stage_smoke':smoke,
            'one_worker_policy':'All 45 trials are from this attempt; interrupted attempts are retained but never mixed.',
            'cache_after':cache_inventory(cache,with_sha=True),'final_memory':memory(torch),
            'prefill_and_decode':'Per-trial request.json contains separate prefill, decode and full request timings.'})
        path=attempt/'summary.json';atomic_json(path,report);outputs.append(path)
        return _stage_receipt(job,outputs,trials=45,requests=5,rounds=3,attempt_id=attempt_id)
    except BaseException as original:
        errors=list(getattr(original,'cleanup_errors',[]))
        for graph in graphs.values():
            try:graph.poisoned=True;graph.schedule.poison()
            except BaseException as exc:errors.append(repr(exc))
        for stream in (model_stream,capture_stream):
            try:stream.synchronize()
            except BaseException as exc:errors.append(repr(exc))
        job['_local_recorded_trials']=len(rows);job['_local_cleanup_errors']=errors
        if errors:original.add_note('Cleanup errors: '+repr(errors))
        raise
    finally:live.SerialMethodObserver=live_observer


def run(job):
    try:return _run(job)
    except BaseException as original:
        errors=list(job.get('_local_cleanup_errors',[]));drain_error=None
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            try:torch.cuda.synchronize()
            except BaseException as drain:
                drain_error=drain;errors.append(repr(drain));original.add_note('CUDA drain failed: '+repr(drain))
        attempt_path=job.get('_local_attempt')
        if attempt_path:
            attempt=Path(attempt_path);failure=attempt/'failure.json'
            if not failure.exists():
                try:atomic_json(failure,{'attempt_id':attempt.name,'exception_type':type(original).__name__,
                    'message':str(original)[:1000],'preserved':True,'recorded_trials':job.get('_local_recorded_trials',0),
                    'cleanup_errors':errors,'requires_reaudit':not isinstance(original,BusinessBusy) or bool(errors),
                    'note':'Incomplete attempts excluded; failure or incomplete cleanup requires diagnosis.'})
                except BaseException as write_error:original.add_note('Could not write attempt failure: '+repr(write_error))
        if drain_error is not None:raise original from drain_error
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True)
    job=read_json(parser.parse_args().job)
    try:run(job)
    except BusinessBusy:raise SystemExit(75)
    except Exception as exc:
        atomic_json(Path(job['output_dir'])/'fused_reuse_benchmark_error.json',{'stage':job.get('stage'),
            'identity':job.get('identity'),'error_type':type(exc).__name__,'error':str(exc),'time':now()})
        raise

if __name__=='__main__':main()
