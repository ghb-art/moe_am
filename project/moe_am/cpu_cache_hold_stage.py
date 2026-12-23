"""Explicit CPU-only protocol evidence for the optional cache-hold core.

The alternating hold pattern below is mechanical forcing for validation. It is
not an adaptive cache decision, an accuracy experiment, or a performance win.
No worker, native build, experiment or CUDA operation starts on import.
"""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import resource
import statistics
import time
import unittest
import weakref

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_cache_hold_cpu_v1')
EX=Path('/opt/moe/data/execution/deepseek_cache_hold_cpu_v1')
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
TARGETS=tuple(range(2,27))
FILES=('moe_am/cpu_cache_hold.py','moe_am/cpu_cache_hold_stage.py',
       'tests/test_cpu_cache_hold.py','tests/test_cpu_cache_hold_stage.py')


def require(value,message):
    if not value:raise ValueError(message)


def forced_targets(step):
    require(type(step) is int and 0<=step<64,'Expected a real decode step0..63')
    return tuple(target for target in TARGETS if step>0 and (step+target)%2==0)


def snapshot(current,step):
    """Evaluator reveals prior native IDs only after that Token committed."""
    from .cpu_cache_hold import HoldSnapshot
    targets=forced_targets(step)
    if not targets:return None
    return HoldSnapshot(str(current['id']),step-1,
        {target:current['expert_ids'][step-1,target-1].tolist() for target in targets})


def _bytes_sha(value):
    import torch
    view=value.detach().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(view)).hexdigest()


def _history_sha(base):
    result={}
    for rid,record in sorted(base.records.items()):
        for name in ('a','ffn','embeddings'):result[f'{rid}:{name}']=_bytes_sha(record[name])
    return result


class NativeAudit:
    """Counts actual dispatch; holds only scalar evidence, never requests."""
    def __init__(self,module,base):
        self.module,self.base=module,base;self.calls=Counter();self.registrations=Counter()
        self.active=Counter();self.maximum=Counter();self.key_views=Counter();self.parameters=set()
    def Matcher(self,*args):return AuditedMatcher(self,self.module.Matcher(*args))
    def retire(self,kind):self.active[kind]-=1


class AuditedMatcher:
    def __init__(self,audit,native):self.audit,self.native=audit,native;self.kind=None
    def add_layer(self,target,gamma,weight,offline,online):
        kind='key_only' if len(offline[0])==0 else 'full'
        if self.kind is None:
            self.kind=kind;self.audit.active[kind]+=1
            self.audit.maximum[kind]=max(self.audit.maximum[kind],self.audit.active[kind])
            weakref.finalize(self,self.audit.retire,kind)
        require(kind==self.kind,'A native matcher mixed key-only and full history areas')
        original=self.audit.base.keys[target]
        for tensor,expected in zip((gamma,weight),self.audit.base.gate.layers[target]):
            require(tensor.untyped_storage().data_ptr()==expected.untyped_storage().data_ptr(),
                    'Key-only matcher copied a parameter storage')
            self.audit.parameters.add((tensor.untyped_storage().data_ptr(),tensor.untyped_storage().nbytes()))
        if kind=='key_only':
            require(offline is online and all(len(value)==0 for value in offline),
                    'Key-only native areas have nonzero capacity')
            sources=(original['a'][0],original['old'][0],original['a'][1],original['old'][1],
                     original['value_a'],original['value_m'])
            for view,source in zip(offline[:6],sources):
                require(view.__array_interface__['data'][0]==source.__array_interface__['data'][0]
                    and view.dtype==source.dtype and view.nbytes==0,'Key-only area did not use an original zero-length view')
            require(offline[6].nbytes==0,'Key-only allowed mask has payload')
            self.audit.key_views['original_zero_length_area_views']+=14
        self.audit.registrations[kind]+=1
        return self.native.add_layer(target,gamma,weight,offline,online)
    def match(self,*args):
        if self.kind=='key_only':require(args[3]==0,'Key-only matched a nonzero online prefix')
        self.audit.calls[self.kind+'_match']+=1
        result=self.native.match(*args)
        if self.kind=='key_only':
            require(result.valid_candidates==0 and all(w.index<0 for w in result.winners),
                    'Key-only native matcher found historical candidates')
        return result
    def route(self,*args):
        require(self.kind=='full','Key-only matcher executed a Gate')
        self.audit.calls['full_route']+=1;return self.native.route(*args)


def _search_evidence():
    from .cpu_projection_compact import SOURCE,verify_source,BASE_SOURCE,BASE_SHA256
    verify_source();text=SOURCE.read_text()
    start=text.index('Winner search(');stop=text.index('\npublic:',start) if '\npublic:' in text[start:] else text.index('\n    Matcher(',start)
    body=text[start:stop]
    require(body.count('if (!n) return result;')==1 and body.index('if (!n) return result;')<body.index('gemv_('),
            'Zero-capacity native search no longer returns before SGEMV')
    return dict(source=str(SOURCE),source_sha256=sha_file(SOURCE),sealed_base_sha256=BASE_SHA256,
        base_source_sha256=sha_file(BASE_SOURCE),zero_area_search_returns_before_SGEMV=True,
        scope='Compiled source and actual registered0-row/step0 contract; not an operator profiler measurement')


def _expected_hold(old,current,step,target,z_sha):
    return dict(old,candidate=None,fallback=None,state=z_sha,
        ids=sorted(current['expert_ids'][step-1,target-1].tolist()),valid=None,values=[])


def _check_hold(value,old,current,step,target,actual):
    from .five_core_evaluation import _tensor_sha
    expected=_expected_hold(old,current,step,target,_tensor_sha(current['router_residual'][step,target-2]))
    require(actual==expected,'Held IDs/query keys/masks/source state differ from the mechanical prior-native contract')
    require(value['mode']=='cache_hold' and value['cache_hold'] is True
        and value['matching_performed'] is False and value['route_performed'] is False
        and value['previous_native_step']==step-1 and value['candidate'] is None
        and value['fallback_reason'] is None,'Held route was mislabeled as local matching or fallback')


def _protocol_request(history,current,lease,old_events,old_commits):
    from .cpu_direct_lookahead_stage import _fingerprint,_publication_sha,encode
    request=history.for_request(current,audit=True);counts=Counter();chain=hashlib.sha256()
    try:
        for step in range(64):
            check_lease(lease);request.begin_token(step,snapshot(current,step));held=set(forced_targets(step))
            for target in TARGETS:
                request.reveal('m',target-2,current['ffn'][step,target-2])
                request.reveal('a',target-1,current['a'][step,target-1])
                value=request.first(target,current['router_residual'][step,target-2]);actual=_fingerprint(request,target,value)
                old=old_events[step,target]
                if target in held:
                    counts['hold_requested']+=1
                    if value.get('cache_hold'):
                        _check_hold(value,old,current,step,target,actual);counts['hold_delivered']+=1
                    else:
                        require(actual==old and value.get('cache_hold_rejected')=='invalid_query_or_source',
                                'Invalid held query did not preserve the original fallback')
                        counts['hold_rejected']+=1
                else:
                    require(actual==old,'Active local forecast differs from old candidate/mask/value/state/ranked6')
                    counts['ordinary']+=1
                counts['actual_fallback']+=int(value['fallback_reason'] is not None)
                chain.update(encode(dict(step=step,target=target,held=target in held,actual=actual)))
            request.reveal('m',25,current['ffn'][step,25]);request.reveal('a',26,current['a'][step,26]);request.finish_token()
            require(_publication_sha(request,step)==old_commits[step],
                    f'Mixed cache hold changed committed online keys/masks at {current["id"]}/{step}')
            require(not request.hold_ids and request.hold_source_step is None,'Commit retained stale hold metadata')
        request.end_request()
        require(request.key_only.closed and request.key_only.native is None,'Key-only metadata remained live after retirement')
    finally:
        request.current.clear();request.completed.clear()
    require(counts['hold_requested']==787 and counts['ordinary']==813,'Mechanical test pattern coverage changed')
    return dict(counts=counts,chain=chain.hexdigest())


def _native_contracts(history,records,lease):
    """Small real-CPU invalid-query/verifier cases, outside replay evidence."""
    import torch
    from .cpu_cache_hold import KeyOnly,make_history,HoldSnapshot
    from .cpu_klook_core import KLookOneAheadRequest
    from .five_core_evaluation import load_request_record
    current=load_request_record(records[0]);source=current['router_residual'][0,0]
    cases=[]
    # Exactly the same actual Matcher projection is exercised both with a
    # real bank and with zero views, including zero and nonfinite keys.
    reference=KLookOneAheadRequest(history.base,current,audit=True)
    zero=KeyOnly(history,reference.allowed)
    qa,qm=current['a'][0,1],current['ffn'][0,0]
    for name,a,m in (('finite',qa,qm),('zero',torch.zeros_like(qa),qm),
                     ('nonfinite',qa,torch.full_like(qm,float('nan')))):
        check_lease(lease);full=reference.native.match(2,a,m,0);small=zero.match(2,a,m)
        require(torch.equal(full.keys.view(torch.int32),small.keys.view(torch.int32))
            and tuple(full.valid)==tuple(small.valid) and tuple(full.zero)==tuple(small.zero),
            'Actual zero-area query keys or finite flags differ from the original matcher')
        cases.append(name)
    zero.close();reference.end_request();del reference,zero
    # Independent boundary episode: synthetic invalid query vectors and a
    # runtime rejection must all take the original path, not held IDs. This
    # episode is not part of the unchanged-real80k protocol proof.
    rejected=make_history(history.base,verify_hold=lambda step,target,ids:target!=4).for_request(current)
    rejected.begin_token(0)
    for target in TARGETS:
        rejected.reveal('m',target-2,current['ffn'][0,target-2]);rejected.reveal('a',target-1,current['a'][0,target-1])
        rejected.first(target,current['router_residual'][0,target-2])
    rejected.reveal('m',25,current['ffn'][0,25]);rejected.reveal('a',26,current['a'][0,26]);rejected.finish_token()
    prior=HoldSnapshot(current['id'],0,{target:current['expert_ids'][0,target-1].tolist() for target in (2,3,4)})
    rejected.begin_token(1,prior)
    for target in TARGETS:
        m=current['ffn'][1,target-2];a=current['a'][1,target-1]
        if target==2:a=torch.zeros_like(a)
        if target==3:m=torch.full_like(m,float('nan'))
        rejected.reveal('m',target-2,m);rejected.reveal('a',target-1,a)
        value=rejected.first(target,current['router_residual'][1,target-2])
        if target in (2,3):
            reason='zero_query' if target==2 else 'nonfinite_query'
            require(value.get('cache_hold_rejected')=='invalid_query_or_source'
                and value['fallback_reason']==reason and not value['cache_hold'] and value['candidate'] is None,
                'Actual invalid held query did not preserve original native fallback')
        if target==4:
            require(value.get('cache_hold_rejected')=='residency_changed' and not value['cache_hold'],
                    'Actual residency rejection did not run original prediction')
    rejected.reveal('m',25,current['ffn'][1,25]);rejected.reveal('a',26,current['a'][1,26]);rejected.finish_token()
    rejected.end_request();del rejected,current
    return dict(passed=True,key_cases=cases,runtime_verifier_false=True,
                synthetic_invalid_query_fallbacks=['zero_query','nonfinite_query'],
                scope='Independent small CPU numerical contracts, not adaptive-policy accuracy')


def run_cpu_cache_hold(lease,*,root=ROOT,execution=EX,budget,reference=None,benchmark_ids=None):
    import torch
    from . import cpu_cache_hold as hold
    from .cpu_background_inputs import load_inputs
    from .cpu_borrowed_inputs import verify_sources
    from .cpu_klook_core import history_type
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .prefetch_stable_cpu import compact_evidence,FiniteCallAudit
    from .cpu_direct_lookahead_stage import (_default_finite,_inputs,_storage,_bank_sha,
        _reference_evidence,_old_request_audit,_truth_audit,_ledger_reference)
    from .cpu_finite_commit import installed
    from .five_core_evaluation import load_request_record
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1 and not torch.cuda.is_initialized(),
            'Fixed one-thread CPU-only runtime required')
    root,execution=Path(root),Path(execution);root.mkdir(parents=True,exist_ok=True);check_lease(lease);budget(2<<20)
    started=time.perf_counter();verify_sources()
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(
        ('tests.test_cpu_cache_hold','tests.test_cpu_cache_hold_stage')))
    require(tests.wasSuccessful() and not tests.skipped and tests.testsRun==19,'Actual19 cache-hold CPU contracts failed')
    records,_,binding,precision,prior=load_inputs(dict(model_path=str(MODEL),lease_path=lease))
    require(len(records)==50 and all(r['n_decode']==64 for r in records),'Unchanged full50 histories required')
    if benchmark_ids is not None:
        benchmark_ids=tuple(benchmark_ids)
        require(len(benchmark_ids)==len(set(benchmark_ids))==5 and set(benchmark_ids)<={r['id'] for r in records},
                'Freeze five known CPU timing IDs')
    sidecars=_inputs(records);matcher,projection=compact_evidence(True);finite,finite_receipt=_default_finite()
    gate=CpuGateBank.from_checkpoint(MODEL);before=time.perf_counter()
    base=history_type(1,6,native_module=matcher)(records,CpuGammaGate(gate),lease_path=lease)
    setup_ms=(time.perf_counter()-before)*1000;raw_before=_history_sha(base);storage_before=_storage(base);keys_before=_bank_sha(base)
    audit=NativeAudit(base.native_module,base);base.native_module=audit;history=hold.make_history(base)
    project=Path(__file__).resolve().parent.parent;sources={str(project/name):sha_file(project/name) for name in FILES}
    frozen=_reference_evidence(records);search=_search_evidence()
    support={str(project/'moe_am'/name):sha_file(project/'moe_am'/name) for name in
        ('cpu_direct_lookahead_stage.py','cpu_klook_core.py','cpu_borrowed_inputs.py','cpu_native_core.py',
         'cpu_prefetch_core.py','gamma_async_cpu_index.py','cpu_projection_compact.py','cpu_finite_commit.py')}
    cfg=dict(sources=sources,revision='604d5664dddd88a0433dbae533b7fe9472482de0',source_binding=binding,
        sidecars=sidecars,projection=projection,finite=finite_receipt,precision=precision,prior=prior,
        frozen_oneahead=frozen,native_zero_search=search,support_sources=support,requests=50,events=80000,
        forcing='step>0 and (step+target)%2==0; prior actual native6 from completedToken only',
        benchmark_ids=list(benchmark_ids) if benchmark_ids is not None else None,
        scope='Mechanical CPU protocol forcing only; NOT adaptive cache-policy accuracy or real prefetch performance')
    cfg['identity']=digest(cfg);config_path=root/'config.json'
    if config_path.exists():require(read_json(config_path)==cfg,'Frozen cache-hold CPU configuration changed')
    else:atomic_json(config_path,cfg)
    finite_audit=FiniteCallAudit(finite);reference=reference or _ledger_reference
    proof_by_request={};counts=Counter();fingerprints=[]
    with torch.inference_mode(),installed(module=finite_audit,first_layer=False):
        for descriptor in sorted(records,key=lambda r:r['id']):
            check_lease(lease);budget(64<<10);rid=descriptor['id'];current=load_request_record(descriptor)
            native_truth=_truth_audit(current)
            old_events,old_commits=_old_request_audit(base,current,lease,reference(rid))
            # The old request has returned/drained before the mixed request
            # allocates its own existing-capacity online region.
            require(audit.active['full']==0,'Baseline full request/native area was retained across episodes')
            result=_protocol_request(history,current,lease,old_events,old_commits)
            require(audit.active['full']==audit.active['key_only']==0,'Retired CPU matcher metadata remained live')
            marker=root/'requests'/(rid.replace(':','_')+'.json')
            proof=dict(passed=True,identity=cfg['identity'],request_id=rid,events=1600,
                counts=dict(result['counts']),fingerprint_sha256=result['chain'],true_source_audit=native_truth,
                ordinary_old_candidate_mask_value_BF16state_ranked6_exact=True,
                hold_query_keys_validity_mask_priorIDs_sourceState_exact=True,all64_true_commits_exact=True)
            atomic_json(marker,proof);proof_by_request[rid]=sha_file(marker);counts.update(result['counts'])
            fingerprints.append(result['chain']);del current,old_events,old_commits
            print(json.dumps(dict(stage='cache_hold_protocol',requests=len(proof_by_request),total=50)),flush=True)
        full_calls=dict(audit.calls);full_finite_calls=finite_audit.calls;full_finite_batches=dict(finite_audit.vector_counts)
        contracts=_native_contracts(history,records,lease)
    require(counts['hold_requested']==39350 and counts['ordinary']==40650
        and counts['hold_delivered']+counts['hold_rejected']==39350,'Incomplete forced hold grid')
    require(full_calls.get('key_only_match')==39350
        and full_calls.get('full_match')==80000+40650+counts['hold_rejected']
        and full_calls.get('full_route')==80000+40650+counts['hold_rejected'],
        'Actual native full/key-only matching/routing call counts differ')
    require(full_finite_calls==6300 and full_finite_batches=={50:6300},
            'Baseline/mixed true publication did not use every required batched50 finite check')
    require(finite_audit.calls==6301 and dict(finite_audit.vector_counts)=={50:6301},
            'Independent real two-token verifier contract did not drain/commit')
    require(_storage(base)==storage_before and _bank_sha(base)==keys_before and _history_sha(base)==raw_before,
            'Cache hold changed shared key/value contents, storage addresses or capacity')
    require(all(sha_file(path)==wanted for path,wanted in {**sources,**support}.items()) and not torch.cuda.is_initialized(),
            'Cache-hold CPU source/runtime changed')
    result=dict(passed=True,identity=cfg['identity'],tests=tests.testsRun,events=80000,baseline_events=80000,
        counts=dict(counts),request_receipts=proof_by_request,proof_sha256=digest(fingerprints),
        native_calls_full50=full_calls,native_actual_zero_row_registrations=dict(audit.registrations),
        native_maximum_simultaneous_matchers=dict(audit.maximum),zero_view_counts=dict(audit.key_views),
        shared_parameter_storage_count=len(audit.parameters),finite_calls_full50=full_finite_calls,
        finite_masks_full50=50*full_finite_calls,finite_calls_including_contracts=finite_audit.calls,actual_native_contracts=contracts,
        raw_history_SHA256=raw_before,shared_key_SHA256=keys_before,shared_storage_unchanged=True,
        history_setup_ms=setup_ms,config_sha256=sha_file(config_path),cuda_initialized=False,
        adaptive_policy_evaluated=False,accuracy_claimed=False,real_model_timing_measured=False,
        quiet_benchmark=None,wall_seconds=time.perf_counter()-started,
        max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,at=now())
    atomic_json(root/'protocol_complete.json',result);budget()
    if benchmark_ids is not None:result['quiet_benchmark']=quiet_benchmark(base,records,finite,lease,root,budget,benchmark_ids)
    require(all(sha_file(path)==wanted for path,wanted in {**sources,**support}.items()) and not torch.cuda.is_initialized(),
            'Cache-hold CPU source/runtime changed at final seal')
    base.native_module=audit.module;audit.base=None
    atomic_json(root/'complete.json',result);budget();return result


def quiet_benchmark(base,records,finite,lease,root,budget,request_ids):
    """Optional quiet CPU-only compare; caller must keep GPU formal idle."""
    from .cpu_cache_hold import make_history
    from .cpu_klook_core import KLookOneAheadRequest
    from .cpu_finite_commit import installed
    from .five_core_evaluation import load_request_record
    from .cpu_direct_lookahead_stage import _write_csv,_quantile
    original=base.native_module;base.native_module=original.module if isinstance(original,NativeAudit) else original
    by_id={r['id']:r for r in records};history=make_history(base);rows=[]
    try:
        with installed(module=finite,first_layer=False):
            for repeat in range(3):
                for rid in request_ids:
                    current=load_request_record(by_id[rid])
                    methods=('ordinary','forced_hold') if repeat%2==0 else ('forced_hold','ordinary')
                    for method in methods:
                        check_lease(lease);budget(32<<10)
                        for warmup in (True,False):
                            request=KLookOneAheadRequest(base,current) if method=='ordinary' else history.for_request(current)
                            events=[];tokens=[];start=time.perf_counter_ns();limit=8 if warmup else 64
                            for step in range(limit):
                                token_start=time.perf_counter_ns()
                                if method=='ordinary':request.begin_token(step)
                                else:request.begin_token(step,snapshot(current,step))
                                for target in TARGETS:
                                    request.reveal('m',target-2,current['ffn'][step,target-2])
                                    request.reveal('a',target-1,current['a'][step,target-1])
                                    z=current['router_residual'][step,target-2];available=time.perf_counter_ns()
                                    value=request.first(target,z);events.append(time.perf_counter_ns()-available)
                                request.reveal('m',25,current['ffn'][step,25]);request.reveal('a',26,current['a'][step,26])
                                request.finish_token();tokens.append(time.perf_counter_ns()-token_start)
                            request.end_request();wall=time.perf_counter_ns()-start
                            if not warmup:
                                rows.append(dict(request_id=rid,round=repeat,method=method,events=len(events),
                                    cpu_ready_mean_us=statistics.mean(events)/1000,cpu_ready_p50_us=_quantile(events,.5)/1000,
                                    cpu_ready_p95_us=_quantile(events,.95)/1000,token_mean_ms=statistics.mean(tokens)/1e6,
                                    predictor_request_wall_ms=wall/1e6))
                            del request
                    del current
    finally:base.native_module=original
    require(len(rows)==30,'Quiet CPU5-request x3-round x2-method grid incomplete')
    path=Path(root)/'quiet.csv';_write_csv(path,rows)
    return dict(passed=True,rows=30,csv_sha256=sha_file(path),request_ids=list(request_ids),rounds=3,
        warmup_tokens_each=8,scope='CPU-only forced pattern replay; not real/adaptive cache performance or model decode latency')
