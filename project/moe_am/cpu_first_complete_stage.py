"""Explicit CPU proof for the optional single-native-call first predictor.

Importing this module starts no build, worker, replay or CUDA work. The caller
must admit a CPU-only two-CPU/four-GiB worker after GPU formal work has ended.
One immutable history is shared; baseline and candidate online regions are
created sequentially. Quality checks and quiet timing are separate paths.
"""
from pathlib import Path
from unittest.mock import patch
import gzip
import hashlib
import json
import resource
import statistics
import time
import unittest
import weakref

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_first_complete_cpu_v1')
EX=Path('/opt/moe/data/execution/deepseek_first_complete_cpu_v1')
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
TARGETS=tuple(range(2,27));METHODS=('reference','first_complete')
FILES=('moe_am/cpu_first_complete.py','moe_am/cpu_first_complete.cpp',
       'moe_am/cpu_first_complete_stage.py','tests/test_cpu_first_complete.py',
       'tests/test_cpu_first_complete_torch.py','tests/test_cpu_first_complete_stage.py')


def require(value,message):
    if not value:raise ValueError(message)


def encode(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


class CallAudit:
    """Actual native entry counts, enabled in correctness episodes only."""
    def __init__(self,native):self.native=native;self.calls=dict(match=0,route=0,first_complete=0)
    def __getattr__(self,name):return getattr(self.native,name)
    def match(self,*args):self.calls['match']+=1;return self.native.match(*args)
    def route(self,*args):self.calls['route']+=1;return self.native.route(*args)
    def first_complete(self,*args):
        self.calls['first_complete']+=1;return self.native.first_complete(*args)


def _event_fingerprint(request,target,value,*,candidate):
    from .cpu_direct_lookahead_stage import _fingerprint
    from .five_core_evaluation import _tensor_sha
    result=_fingerprint(request,target,value)
    result['score_hex']=None if value['score'] is None else float(value['score']).hex()
    if candidate:
        # Read ACTUAL native outputs rather than inferring a correct pair from
        # the chosen coordinate. No diagnostic tensors are requested in quiet.
        selected=value['selected_values']
        require(isinstance(selected,(tuple,list)) and len(selected) in (0,2),
                'Candidate audit must expose its actual native selected m/a')
        require([_tensor_sha(v) for v in selected]==result['values'],
                'Actual native returned m/a differ from the selected original history row')
    return result


def _ledger_check(value,want):
    from .five_core_evaluation import _tensor_sha
    require(value['candidate']==want['candidate'] and value['fallback_reason']==want['fallback_reason']
        and _tensor_sha(value['state'])==want['predicted_state_sha256']
        and set(value['ids'])==set(want['predicted_experts']),
        'Reference no longer reproduces the original candidate/fallback/BF16 state/Top6 ledger')


def _episode(factory,current,lease,*,candidate,expected=None,expected_commits=None,ledger=None,emit=None):
    from .cpu_direct_lookahead_stage import _publication_sha
    request=factory(current,audit=True);ref=weakref.ref(request)
    audit=CallAudit(request.native);request.native=audit
    native_metadata=dict(before=request.metadata_summary()) if candidate else None
    fingerprints={};commits=[];chain=hashlib.sha256()
    identity=digest(dict(coordinates=request.bank.coordinates,allowed_sha256=hashlib.sha256(request.allowed.tobytes()).hexdigest(),
                         request_id=request.ref['id'],group=request.ref['document_group']))
    try:
        for step in range(64):
            check_lease(lease);request.begin_token(step)
            for target in TARGETS:
                request.reveal('m',target-2,current['ffn'][step,target-2])
                request.reveal('a',target-1,current['a'][step,target-1])
                value=request.first(target,current['router_residual'][step,target-2])
                if ledger is not None:_ledger_check(value,ledger[step,target])
                actual=_event_fingerprint(request,target,value,candidate=candidate)
                if expected is not None:
                    require(actual==expected[step,target],
                            f'First-complete differs from baseline at {current["id"]}/{step}/{target}')
                row=dict(step=step,target=target,identity_sha256=identity,actual=actual)
                encoded=encode(row);chain.update(encoded)
                if emit is not None:emit(encoded)
                fingerprints[step,target]=actual
            request.reveal('m',25,current['ffn'][step,25]);request.reveal('a',26,current['a'][step,26])
            request.finish_token();publication=_publication_sha(request,step)
            if expected_commits is not None:
                require(publication==expected_commits[step],
                        f'True online publication changed at {current["id"]}/{step}')
            commits.append(publication)
        if candidate:
            native_metadata['before_retirement']=request.metadata_summary()
            require(native_metadata['before_retirement']['published_tokens']==64
                and native_metadata['before_retirement']['online_tensor_handles']==64*52,
                'Native true online value handles do not cover the64 committed Tokens')
        request.end_request();require(request.closed,'CPU request did not retire')
        if candidate:
            native_metadata['after_retirement']=request.metadata_summary()
            require(native_metadata['after_retirement']['online_tensor_handles']==0
                and native_metadata['after_retirement']['offline_tensor_handles']==0,
                'Retired native metadata retained historical value Tensor handles')
    finally:
        request.current.clear();request.completed.clear();del request
    wanted=dict(match=0,route=0,first_complete=1600) if candidate else dict(match=1600,route=1600,first_complete=0)
    require(audit.calls==wanted,'Actual native entry counts differ from one legal prediction per target')
    require(ref() is None,'A retired CPU request kept its online region alive')
    return fingerprints,commits,dict(events=1600,identity_sha256=identity,fingerprint_sha256=chain.hexdigest(),
        commit_sha256=digest(commits),native_calls=audit.calls,online_region_retired=True,
        candidate_native_metadata=native_metadata)


def _quiet_request(factory,current,lease,*,limit=64):
    """No correctness hashes, audit proxies or per-event serialization."""
    request=factory(current,audit=False);events=[];tokens=[];started=time.perf_counter_ns()
    try:
        for step in range(limit):
            check_lease(lease);before_token=time.perf_counter_ns();request.begin_token(step)
            for target in TARGETS:
                request.reveal('m',target-2,current['ffn'][step,target-2])
                request.reveal('a',target-1,current['a'][step,target-1])
                z=current['router_residual'][step,target-2];before=time.perf_counter_ns()
                request.first(target,z);events.append(time.perf_counter_ns()-before)
            request.reveal('m',25,current['ffn'][step,25]);request.reveal('a',26,current['a'][step,26])
            request.finish_token();tokens.append(time.perf_counter_ns()-before_token)
        request.end_request();wall=time.perf_counter_ns()-started
    finally:
        request.current.clear();request.completed.clear();del request
    require(len(events)==limit*25,'Quiet replay omitted a prediction')
    return events,tokens,wall


def _quiet(factories,records,lease,root,budget,request_ids):
    from .cpu_direct_lookahead_stage import _write_csv,_quantile
    from .prefetch_multihop_report import paired_interval
    from .five_core_evaluation import load_request_record
    by_id={row['id']:row for row in records};rows=[]
    for repeat in range(3):
        for index,rid in enumerate(request_ids):
            check_lease(lease);budget(256<<10);before=time.perf_counter_ns()
            current=load_request_record(by_id[rid]);load_ns=time.perf_counter_ns()-before
            order=METHODS if (repeat+index)%2==0 else tuple(reversed(METHODS))
            for method in order:
                _quiet_request(factories[method],current,lease,limit=8)
                events,tokens,wall=_quiet_request(factories[method],current,lease)
                rows.append(dict(request_id=rid,round=repeat,method=method,events=len(events),
                    trajectory_load_ms=load_ns/1e6,cpu_ready_mean_us=statistics.mean(events)/1000,
                    cpu_ready_p50_us=_quantile(events,.5)/1000,cpu_ready_p95_us=_quantile(events,.95)/1000,
                    token_wall_mean_ms=statistics.mean(tokens)/1e6,predictor_request_wall_ms=wall/1e6))
            del current
    require(len(rows)==30,'Expected five requests, three rounds and two methods')
    path=Path(root)/'quiet.csv';_write_csv(path,rows);panels={};paired={}
    metrics=('cpu_ready_mean_us','token_wall_mean_ms','predictor_request_wall_ms')
    for method in METHODS:
        panels[method]={metric:statistics.mean(statistics.mean(row[metric] for row in rows
            if row['method']==method and row['request_id']==rid) for rid in request_ids) for metric in metrics}
    for metric in metrics:
        differences=[statistics.mean(row[metric] for row in rows if row['method']=='first_complete' and row['request_id']==rid)
            -statistics.mean(row[metric] for row in rows if row['method']=='reference' and row['request_id']==rid) for rid in request_ids]
        mean,low,high=paired_interval(differences,seed=17,repeats=2000)
        paired[metric]=dict(mean=mean,low=low,high=high,requests=5,bootstrap_repeats=2000,seed=17)
    return dict(passed=True,request_ids=list(request_ids),rounds=3,rows=30,csv_sha256=sha_file(path),
        panels=panels,first_complete_minus_reference=paired,
        warmup_tokens_per_method_request_round=8,
        scope='CPU-only serial predictor replay; includes actual true online publication and CPU ID delivery. Not model decode or prefetch latency.')


def run_cpu_first_complete(lease,*,root=ROOT,execution=EX,budget,reference=None,benchmark_ids=None):
    """Called explicitly by an admitted worker; nothing runs on import."""
    import torch
    from . import cpu_first_complete as complete
    from .cpu_background_inputs import load_inputs
    from .cpu_borrowed_inputs import verify_sources
    from .cpu_klook_core import history_type,KLookOneAheadRequest
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .prefetch_stable_cpu import compact_evidence,FiniteCallAudit
    from .cpu_finite_commit import installed
    from .cpu_cache_hold_stage import _history_sha
    from .cpu_direct_lookahead_stage import (_default_finite,_inputs,_storage,_bank_sha,
        _reference_evidence,_truth_audit,_ledger_reference)
    from .five_core_evaluation import load_request_record
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1 and not torch.cuda.is_initialized(),
            'Fixed one-thread CPU-only runtime required')
    check_lease(lease);root,execution=Path(root),Path(execution);budget(2<<20)
    root.mkdir(parents=True,exist_ok=True);started=time.perf_counter();verify_sources();build=execution/'native'
    if not (build/'build.json').exists():complete.build(build)
    module=complete.load(build)
    with patch.object(complete,'load',return_value=module):
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(
            ('tests.test_cpu_first_complete','tests.test_cpu_first_complete_torch','tests.test_cpu_first_complete_stage')))
    require(tests.wasSuccessful() and not tests.skipped and tests.testsRun>0,'First-complete CPU contracts failed')
    records,_,binding,precision,prior=load_inputs(dict(model_path=str(MODEL),lease_path=lease))
    require(len(records)==50 and all(row['n_decode']==64 for row in records),'Expected original full50 histories')
    if benchmark_ids is not None:
        benchmark_ids=tuple(benchmark_ids)
        require(len(benchmark_ids)==len(set(benchmark_ids))==5 and set(benchmark_ids)<={row['id'] for row in records},
                'Freeze five existing request IDs before equivalence')
    sidecars=_inputs(records);matcher,projection=compact_evidence(True);finite,finite_proof=_default_finite()
    gate=CpuGateBank.from_checkpoint(MODEL);before=time.perf_counter()
    base=history_type(1,6,native_module=matcher)(records,CpuGammaGate(gate),lease_path=lease)
    setup_ms=(time.perf_counter()-before)*1000
    storage_before=_storage(base);raw_before=_history_sha(base);keys_before=_bank_sha(base)
    history=complete.make_history(base,module=module)
    require(history.base is base and history.keys is base.keys and history.records is base.records
        and history.gate is base.gate,'First-complete preparation must share the actual original bank')
    require(_storage(base)==storage_before and _bank_sha(base)==keys_before,'Preparation replaced/copied shared keys')
    metadata=history.inventory()
    project=Path(__file__).resolve().parent.parent;sources={str(project/name):sha_file(project/name) for name in FILES}
    support={str(project/'moe_am'/name):sha_file(project/'moe_am'/name) for name in
        ('cpu_klook_core.py','cpu_borrowed_inputs.py','cpu_prefetch_core.py','cpu_native_core.py',
         'cpu_projection_compact.py','cpu_projection_compact.cpp','cpu_finite_commit.py',
         'cpu_finite_commit.cpp','cpu_direct_lookahead_stage.py','cpu_cache_hold_stage.py',
         'prefetch_stable_cpu.py','prefetch_multihop_report.py','gamma_async_cpu_index.py',
         'local_single_cpu_core.py')}
    old=_reference_evidence(records)
    cfg=dict(sources=sources,support_sources=support,source_binding=binding,sidecars=sidecars,
        revision='604d5664dddd88a0433dbae533b7fe9472482de0',precision=precision,prior=prior,
        projection=projection,finite=finite_proof,frozen_oneahead=old,build_sha256=sha_file(build/'build.json'),
        candidate_metadata_inventory=metadata,
        requests=50,events=80000,targets=list(TARGETS),benchmark_ids=benchmark_ids,
        scope='Same first-only local joint prediction; Python/native call-boundary optimization only',
        history='One shared immutable original bank; per-request online regions sequential, never duplicated')
    cfg['identity']=digest(cfg);config=root/'config.json'
    if config.exists():require(read_json(config)==json.loads(encode(cfg)),'Frozen first-complete configuration changed')
    else:atomic_json(config,cfg)
    reference=reference or _ledger_reference;proofs={};chain=hashlib.sha256();totals=dict(match=0,route=0,first_complete=0)
    factories=dict(reference=lambda record,audit=False:KLookOneAheadRequest(base,record,audit=audit),
                   first_complete=history.for_request)
    finite_audit=FiniteCallAudit(finite)
    with torch.inference_mode(),installed(module=finite_audit,first_layer=False):
        for descriptor in sorted(records,key=lambda row:row['id']):
            check_lease(lease);budget(256<<10);rid=descriptor['id'];current=load_request_record(descriptor)
            truth=_truth_audit(current)
            expected,commits,baseline=_episode(factories['reference'],current,lease,candidate=False,ledger=reference(rid))
            folder=root/'requests';folder.mkdir(parents=True,exist_ok=True)
            events=folder/(rid.replace(':','_')+'.jsonl.gz');partial=events.with_suffix('.gz.partial')
            with partial.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=6) as stream:
                _,_,actual=_episode(factories['first_complete'],current,lease,candidate=True,expected=expected,
                    expected_commits=commits,emit=lambda row:stream.write(row+b'\n'))
            require(actual['identity_sha256']==baseline['identity_sha256']
                and actual['fingerprint_sha256']==baseline['fingerprint_sha256']
                and actual['commit_sha256']==baseline['commit_sha256'],'Candidate identity/events/commits changed')
            partial.replace(events)
            proof=dict(passed=True,identity=cfg['identity'],request_id=rid,events=1600,baseline=baseline,
                candidate=actual,events_sha256=sha_file(events),true_source_audit=truth,
                candidate_mask_query_keys_returned_values_state_ranked6_exact=True,all64_true_commits_exact=True)
            marker=folder/(rid.replace(':','_')+'.json');atomic_json(marker,proof);proofs[rid]=sha_file(marker)
            for arm in (baseline,actual):
                for key,value in arm['native_calls'].items():totals[key]+=value
            chain.update(actual['fingerprint_sha256'].encode());del current,expected,commits
            print(json.dumps(dict(stage='first_complete_equivalence',requests=len(proofs),total=50)),flush=True)
        require(totals==dict(match=80000,route=80000,first_complete=80000),'Incomplete actual native entry proof')
        require(finite_audit.calls==6300 and dict(finite_audit.vector_counts)=={50:6300},
                'Baseline and candidate did not use every actual batched50 finite publication check')
        require(_storage(base)==storage_before and _bank_sha(base)==keys_before and _history_sha(base)==raw_before,
                'Shared key/raw value content, address or storage capacity changed')
        result=dict(passed=True,identity=cfg['identity'],config_sha256=sha_file(config),tests=tests.testsRun,
            requests=50,events=80000,main_events=78750,cold_events=1250,request_receipts=proofs,
            actual_native_calls=totals,source_state_event_sha256=chain.hexdigest(),unique_storage_inventory=storage_before,
            original_raw_sha256=raw_before,original_keys_sha256=keys_before,storage_unchanged=True,
            sequential_online_regions=True,history_setup_ms=setup_ms,benchmark=None,cuda_initialized=False,
            actual_finite_calls=finite_audit.calls,actual_finite_vectors=dict(finite_audit.vector_counts),
            candidate_metadata_inventory=metadata,
            scope='CPU numerical and ownership proof only; no model generation or GPU prefetch timing')
        atomic_json(root/'equivalence_complete.json',result);budget()
        if benchmark_ids is not None:
            with installed(module=finite,first_layer=False):
                result['benchmark']=_quiet(factories,records,lease,root,budget,benchmark_ids)
    require(not torch.cuda.is_initialized() and all(sha_file(path)==wanted for path,wanted in (sources|support).items()),
            'Source identity or CPU-only contract changed')
    result.update(wall_seconds=time.perf_counter()-started,max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,at=now())
    atomic_json(root/'complete.json',result);budget();return result
