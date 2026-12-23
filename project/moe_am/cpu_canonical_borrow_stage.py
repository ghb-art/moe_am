"""Explicit CPU-only proof/quiet stage for optional canonical input borrowing.

Both arms use the already validated single-entry FirstComplete predictor and
one shared immutable history. No compilation, CUDA or work happens on import.
The caller must admit the fixed-image2CPU/4GiB worker after GPU formal work.
"""
from contextlib import nullcontext
from pathlib import Path
import gzip,hashlib,json,resource,statistics,time,unittest

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_canonical_borrow_cpu_v1')
EX=Path('/opt/moe/data/execution/deepseek_canonical_borrow_cpu_v1')
PRIOR=ROOT.parent/'deepseek_first_complete_cpu_v1'
PRIOR_EX=EX.parent/'deepseek_first_complete_cpu_v1'
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
METHODS=('first_complete','canonical')
FILES=('moe_am/cpu_canonical_borrow.py','moe_am/cpu_canonical_borrow_stage.py',
       'tests/test_cpu_canonical_borrow.py','tests/test_cpu_canonical_borrow_torch.py',
       'tests/test_cpu_canonical_borrow_stage.py')
TEST_MODULES=('tests.test_cpu_canonical_borrow','tests.test_cpu_canonical_borrow_torch',
              'tests.test_cpu_canonical_borrow_stage')


def require(value,message):
    if not value:raise ValueError(message)


def _scope(canonical,torch):
    from .cpu_canonical_borrow import installed
    return installed(torch_module=torch) if canonical else nullcontext(None)


def audit_factory(history,canonical,collector,torch):
    """Diagnostic class wrapper; no bound-self closure or quiet-path probes."""
    from .cpu_first_complete import FirstCompleteRequest
    class Audited(FirstCompleteRequest):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.borrow_audit=dict(reveal=0,residual=0,canonical_inputs=0,same_objects=0,same_storage=0)
        def _borrow(self,value,kind):
            result=super()._borrow(value,kind)
            valid=(isinstance(value,torch.Tensor) and value.device.type=='cpu' and value.dtype==torch.bfloat16
                   and tuple(value.shape)==(2048,) and not value.requires_grad and value.is_contiguous()
                   and not value.is_neg() and not value.is_conj())
            require(valid,'Actual replay input is not a canonical true CPU BF16 row')
            key='reveal' if kind=='reveal' else 'residual';self.borrow_audit[key]+=1
            self.borrow_audit['canonical_inputs']+=1
            same=result is value;self.borrow_audit['same_objects']+=int(same)
            require(same is canonical,'Actual _borrow object identity does not match selected arm')
            storage=(result.untyped_storage().data_ptr()==value.untyped_storage().data_ptr()
                     and result.storage_offset()==value.storage_offset())
            self.borrow_audit['same_storage']+=int(storage)
            require(storage and result.shape==value.shape and result.dtype==value.dtype,
                    'Borrow fast path changed raw storage/view geometry')
            return result
        def end_request(self):
            row=dict(actual=self.borrow_audit.copy(),input_stats=self.input_stats.copy())
            super().end_request();collector.append(row)
    return lambda record,audit=False:Audited(history,record,audit=audit)


def verify_borrow_counts(row,canonical):
    actual=row['actual'];wanted=dict(reveal=64*52,residual=64*25,canonical_inputs=64*77,
        same_objects=64*77 if canonical else 0,same_storage=64*77)
    require(actual==wanted,'Actual canonical _borrow calls/identity/storage do not cover77 perToken')
    stats=row['input_stats']
    require(stats==dict(borrowed_reveal_vectors=64*52,borrowed_residual_vectors=64*25,
        noncontiguous_reveal_copies=0,noncontiguous_residual_copies=0,
        logical_view_reveal_copies=0,logical_view_residual_copies=0),
        'Original input counter semantics changed')


def _quiet(history,records,lease,root,budget,ids,torch):
    from .cpu_first_complete_stage import _quiet_request
    from .cpu_direct_lookahead_stage import _write_csv,_quantile
    from .five_core_evaluation import load_request_record
    from .prefetch_multihop_report import paired_interval
    by_id={row['id']:row for row in records};rows=[]
    for repeat in range(3):
        for index,rid in enumerate(ids):
            check_lease(lease);budget(256<<10);before=time.perf_counter_ns()
            current=load_request_record(by_id[rid]);load_ms=(time.perf_counter_ns()-before)/1e6
            order=METHODS if (repeat+index)%2==0 else tuple(reversed(METHODS))
            for method in order:
                started=time.perf_counter_ns()
                with _scope(method=='canonical',torch):
                    binding_setup_us=(time.perf_counter_ns()-started)/1000
                    request_setup=[]
                    def plain_factory(*args,**kwargs):
                        before=time.perf_counter_ns();request=history.for_request(*args,**kwargs)
                        request_setup.append((time.perf_counter_ns()-before)/1000);return request
                    before=time.perf_counter_ns();_quiet_request(plain_factory,current,lease,limit=8)
                    warmup_wall_ms=(time.perf_counter_ns()-before)/1e6
                    events,tokens,wall=_quiet_request(plain_factory,current,lease)
                rows.append(dict(request_id=rid,round=repeat,method=method,events=len(events),
                    trajectory_load_ms=load_ms,scope_binding_setup_us=binding_setup_us,
                    warmup_wall_ms=warmup_wall_ms,warmup_request_setup_us=request_setup[0],
                    measured_request_setup_us=request_setup[1],
                    cpu_ready_mean_us=statistics.mean(events)/1000,cpu_ready_p50_us=_quantile(events,.5)/1000,
                    cpu_ready_p95_us=_quantile(events,.95)/1000,token_wall_mean_ms=statistics.mean(tokens)/1e6,
                    predictor_request_wall_ms=wall/1e6))
            del current
    require(len(rows)==30,'Expected fixed5×3×2 quiet runs')
    path=Path(root)/'quiet.csv';_write_csv(path,rows);panels={};paired={}
    metrics=('cpu_ready_mean_us','token_wall_mean_ms','predictor_request_wall_ms')
    for method in METHODS:
        panels[method]={key:statistics.mean(statistics.mean(row[key] for row in rows
            if row['method']==method and row['request_id']==rid) for rid in ids) for key in metrics}
    for key in metrics:
        differences=[statistics.mean(row[key] for row in rows if row['method']=='canonical' and row['request_id']==rid)
            -statistics.mean(row[key] for row in rows if row['method']=='first_complete' and row['request_id']==rid) for rid in ids]
        mean,low,high=paired_interval(differences,seed=17,repeats=2000)
        paired[key]=dict(mean=mean,low=low,high=high,requests=5,bootstrap_repeats=2000,seed=17)
    return dict(passed=True,request_ids=list(ids),rounds=3,rows=30,csv_sha256=sha_file(path),panels=panels,
        canonical_minus_first_complete=paired,warmup_tokens_per_method_request_round=8,
        scope='Actual CPU-ready replay and complete Token maintenance; not model or prefetch timing. Binding setup/load/warmup are outside main quiet windows.')


def run_cpu_canonical_borrow(lease,*,root=ROOT,execution=EX,budget,benchmark_ids):
    import torch
    from .cpu_first_complete import load,make_history
    from .cpu_first_complete_stage import _episode
    from .cpu_background_inputs import load_inputs
    from .cpu_borrowed_inputs import verify_sources
    from .cpu_klook_core import history_type
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .prefetch_stable_cpu import compact_evidence,FiniteCallAudit
    from .cpu_finite_commit import installed
    from .cpu_cache_hold_stage import _history_sha,_bytes_sha
    from .cpu_direct_lookahead_stage import _default_finite,_inputs,_storage,_bank_sha,_truth_audit,_ledger_reference
    from .five_core_evaluation import load_request_record
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1 and not torch.cuda.is_initialized(),
            'Fixed one-thread, admittedCPU2/4GiB, noCUDA runtime required')
    root,execution=Path(root),Path(execution);check_lease(lease);budget(2<<20)
    root.mkdir(parents=True,exist_ok=True);started=time.perf_counter();verify_sources()
    prior=read_json(PRIOR/'complete.json');released=read_json(PRIOR/'release_receipt.json')
    require(released['passed'] and released['output_sha256']==sha_file(PRIOR/'complete.json')
        and prior['passed'] and prior['events']==80000,'Completed native FirstComplete reference changed')
    before=time.perf_counter();module=load(PRIOR_EX/'native')  # Reuse validated artifact; never compile here.
    native_load_ms=(time.perf_counter()-before)*1000;before=time.perf_counter()
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TEST_MODULES))
    require(tests.wasSuccessful() and not tests.skipped and tests.testsRun>0,'Canonical CPU contracts failed')
    contract_ms=(time.perf_counter()-before)*1000;before=time.perf_counter()
    records,_,binding,precision,source_prior=load_inputs(dict(model_path=str(MODEL),lease_path=lease))
    require(len(records)==50 and all(row['n_decode']==64 for row in records),'Expected original fixed50/64 true traces')
    sidecars=_inputs(records);input_setup_ms=(time.perf_counter()-before)*1000
    ids=tuple(benchmark_ids)
    require(len(ids)==len(set(ids))==5 and set(ids)<={row['id'] for row in records},'Invalid original fixed5 quiet IDs')
    matcher,projection=compact_evidence(True);finite,finite_proof=_default_finite()
    gate=CpuGateBank.from_checkpoint(MODEL);before=time.perf_counter()
    base=history_type(1,6,native_module=matcher)(records,CpuGammaGate(gate),lease_path=lease)
    setup_ms=(time.perf_counter()-before)*1000
    storage_before=_storage(base);raw_before=_history_sha(base);keys_before=_bank_sha(base)
    history=make_history(base,module=module)
    require(history.base is base and history.records is base.records and history.keys is base.keys
        and history.gate is base.gate,'Both arms must share the same one-entry predictor/history')
    project=Path(__file__).resolve().parent.parent;sources={str(project/name):sha_file(project/name) for name in FILES}
    cfg=dict(sources=sources,baseline='validated_first_complete',source_binding=binding,precision=precision,sidecars=sidecars,
        prior=source_prior,projection=projection,finite=finite_proof,benchmark_ids=ids,
        native_build_sha256=sha_file(PRIOR_EX/'native/build.json'),
        first_complete_release_sha256=sha_file(PRIOR/'release_receipt.json'),
        targets=list(range(2,27)),events=80000,requests=50,
        scope='Only canonical _borrow detach/view elision; same actual one-entry C++ predictor, native values and finite commit')
    cfg['identity']=digest(cfg);config=root/'config.json'
    if config.exists():require(read_json(config)==json.loads(json.dumps(cfg)),'Canonical CPU science config changed')
    else:atomic_json(config,cfg)
    proofs={};chain=hashlib.sha256();totals=dict(match=0,route=0,first_complete=0);finite_audit=FiniteCallAudit(finite)
    with torch.inference_mode(),installed(module=finite_audit,first_layer=False):
        for descriptor in sorted(records,key=lambda row:row['id']):
            check_lease(lease);budget(256<<10);rid=descriptor['id'];current=load_request_record(descriptor)
            truth=_truth_audit(current);left=[];right=[]
            input_before={name:_bytes_sha(current[name]) for name in ('a','ffn','router_residual','embeddings')}
            baseline_factory=audit_factory(history,False,left,torch)
            expected,commits,baseline=_episode(baseline_factory,current,lease,candidate=True,ledger=_ledger_reference(rid))
            require(len(left)==1,'Baseline request did not seal input audit');verify_borrow_counts(left[0],False)
            folder=root/'requests';folder.mkdir(parents=True,exist_ok=True)
            events=folder/(rid.replace(':','_')+'.jsonl.gz');partial=events.with_suffix('.gz.partial')
            with _scope(True,torch),partial.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=6) as stream:
                _,_,actual=_episode(audit_factory(history,True,right,torch),current,lease,candidate=True,
                    expected=expected,expected_commits=commits,emit=lambda row:stream.write(row+b'\n'))
            require(len(right)==1,'Candidate request did not seal input audit');verify_borrow_counts(right[0],True)
            require(left[0]['input_stats']==right[0]['input_stats'],'Original input counters differ')
            require(actual['identity_sha256']==baseline['identity_sha256']
                and actual['fingerprint_sha256']==baseline['fingerprint_sha256']
                and actual['commit_sha256']==baseline['commit_sha256'],'Candidate events/masks/keys/value/state/IDs/commits changed')
            require({name:_bytes_sha(current[name]) for name in input_before}==input_before,
                    'Original true replay input vectors were modified')
            partial.replace(events)
            proof=dict(passed=True,identity=cfg['identity'],request_id=rid,events=1600,baseline=baseline,candidate=actual,
                baseline_borrow=left[0],canonical_borrow=right[0],events_sha256=sha_file(events),true_source_audit=truth,true_input_sha256=input_before,
                candidate_mask_keys_values_BF16state_ranked6_exact=True,all64_true_commits_exact=True)
            marker=folder/(rid.replace(':','_')+'.json');atomic_json(marker,proof);proofs[rid]=sha_file(marker)
            for arm in (baseline,actual):
                for key,value in arm['native_calls'].items():totals[key]+=value
            chain.update(actual['fingerprint_sha256'].encode());del current,expected,commits
            print(json.dumps(dict(stage='canonical_borrow_equivalence',requests=len(proofs),total=50)),flush=True)
        require(totals==dict(match=0,route=0,first_complete=160000),'Both arms must use one native entry for every event')
        require(finite_audit.calls==6300 and dict(finite_audit.vector_counts)=={50:6300},'Original true publication checks changed')
        require(_storage(base)==storage_before and _bank_sha(base)==keys_before and _history_sha(base)==raw_before,
                'Shared raw/key content, storage capacity or addresses changed')
        result=dict(passed=True,identity=cfg['identity'],config_sha256=sha_file(config),tests=tests.testsRun,
            requests=50,events=80000,main_events=78750,cold_events=1250,request_receipts=proofs,
            actual_native_calls=totals,actual_borrow_calls_per_arm=50*64*77,
            candidate_same_object_returns=50*64*77,original_input_stats_equal=True,true_input_vectors_unchanged=True,
            source_state_event_sha256=chain.hexdigest(),unique_storage_inventory=storage_before,
            original_raw_sha256=raw_before,original_keys_sha256=keys_before,storage_unchanged=True,
            sequential_online_regions=True,history_setup_ms=setup_ms,benchmark=None,cuda_initialized=False,
            setup=dict(native_load_ms=native_load_ms,contract_tests_ms=contract_ms,input_and_sidecar_setup_ms=input_setup_ms,
                history_index_ms=setup_ms,native_compilation_ms=None,native_compilation_reason='Validated prior artifact reused'),
            actual_finite_calls=finite_audit.calls,actual_finite_vectors=dict(finite_audit.vector_counts),
            no_native_compilation=True,scope='CPU proof only; no model generation or GPU timing')
        atomic_json(root/'equivalence_complete.json',result);budget()
        with installed(module=finite,first_layer=False):result['benchmark']=_quiet(history,records,lease,root,budget,ids,torch)
    require(not torch.cuda.is_initialized() and all(sha_file(path)==wanted for path,wanted in sources.items()),
            'Frozen source identity or CPU-only contract changed')
    result.update(wall_seconds=time.perf_counter()-started,max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,at=now())
    atomic_json(root/'complete.json',result);budget();return result
