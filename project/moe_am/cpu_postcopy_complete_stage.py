"""Admitted CPU-only comparison of FirstComplete and the postcopy core.

The one pageable CPU store models the original pinned geometry, not DMA.
Only a packet's newly legal53-per-Token sources are copied into it. The
production pinned factory, GPU copier, actor, sink and model are NOT tested
by this stage. Import starts no work and imports no Torch.
"""
from pathlib import Path
from unittest.mock import patch
import gzip,hashlib,json,resource,statistics,time,unittest,weakref

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_postcopy_complete_cpu_v1')
EX=Path('/opt/moe/data/execution/deepseek_postcopy_complete_cpu_v1')
PRIOR=ROOT.parent/'deepseek_first_complete_cpu_v1'
PRIOR_EX=EX.parent/'deepseek_first_complete_cpu_v1'
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
TARGETS=tuple(range(2,27));METHODS=('first_complete','postcopy')
FILES=('moe_am/cpu_postcopy_complete.py','moe_am/cpu_postcopy_complete.cpp','moe_am/cpu_postcopy_complete_stage.py',
       'tests/test_cpu_postcopy_complete.py','tests/test_cpu_postcopy_complete_torch.py','tests/test_cpu_postcopy_complete_stage.py')
TESTS=('tests.test_cpu_postcopy_complete','tests.test_cpu_postcopy_complete_torch','tests.test_cpu_postcopy_complete_stage')


def require(ok,message):
    if not ok:raise ValueError(message)


def encode(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


class NativeAudit:
    """Actual external calls only; no inference about hidden math counts."""
    NAMES=('first_complete','postcopy_predict','finish_token','publish_completed','close_values','begin_token','end_request')
    def __init__(self,native):self.native=native;self.calls={name:0 for name in self.NAMES}
    def __getattr__(self,name):return getattr(self.native,name)
    def _call(self,name,*args):self.calls[name]+=1;return getattr(self.native,name)(*args)
    def first_complete(self,*args):return self._call('first_complete',*args)
    def postcopy_predict(self,*args):return self._call('postcopy_predict',*args)
    def finish_token(self,*args):return self._call('finish_token',*args)
    def publish_completed(self,*args):return self._call('publish_completed',*args)
    def close_values(self,*args):return self._call('close_values',*args)
    def begin_token(self,*args):return self._call('begin_token',*args)
    def end_request(self,*args):return self._call('end_request',*args)


class NativeCommitted:
    """Audit-only read access to actual completed native handles, no copy bank."""
    def __init__(self,native):self.native=native;self.count=0
    def __len__(self):return self.count
    def __getitem__(self,step):
        if type(step) is not int or not 0<=step<self.count:raise IndexError('Uncommitted native Token')
        values=self.native.true_values(step)
        require(len(values)==52,'Native completion did not return52 actual handles')
        return {(branch,layer):values[2*i+j] for i in range(26)
                for j,(branch,layer) in enumerate((('a',i+1),('ffn',i)))}
    def clear(self):self.count=0


class Replay:
    """Numerical driver, deliberately separate from the pinned live adapter."""
    def __init__(self,history,current,store,*,candidate,audit):
        from .cpu_first_complete import FirstCompleteRequest
        from .cpu_incremental_actor import RealResidual
        self.request=FirstCompleteRequest(history,current,audit=audit)
        self.candidate,self.audit,self.store=candidate,audit,store
        self.residual=None if candidate else RealResidual()
        self.residual_calls=0
        if audit:self.request.native=NativeAudit(self.request.native)
        if candidate:
            self.request.native.bind_input_store(store)
            self.request.completed=NativeCommitted(self.request.native)
    def __getattr__(self,name):return getattr(self.request,name)
    def begin_token(self,step):
        self.request.begin_token(step)
        if self.candidate:self.request.native.begin_token(step)
        else:self.residual.begin_token(step)
    def predict(self,target):
        step=self.request.step;offset=3*(target-2)
        if self.candidate:
            value=self.request.native.postcopy_predict(step,target,self.audit)
            self.request.predicted.add(target)
            if self.audit:
                import numpy as np
                value['query_keys']=value['query_keys'].numpy().copy()
                value['query_valid']=np.asarray(value['query_valid'],bool);value['query_zero']=np.asarray(value['query_zero'],bool)
            return value
        m,a=self.store[step,offset],self.store[step,offset+1]
        z=self.residual.accept(target,m,a,self.store[step,offset+2] if target==2 else None,
                               out=self.store[step,offset+2])
        if self.audit:self.residual_calls+=1
        self.request.reveal('m',target-2,m);self.request.reveal('a',target-1,a)
        value=self.request.first(target,z)
        if self.audit:value['real_state']=z
        return value
    def finish_token(self):
        step=self.request.step
        if self.candidate:
            check_lease(self.bank.lease_path)
            flags=self.request.native.finish_token(step,self.audit)
            self.request.completed.count+=1;self.request.version+=1
            self.request.step,self.request.current=None,{}
            return flags
        self.request.reveal('m',25,self.store[step,75]);self.request.reveal('a',26,self.store[step,76])
        self.residual.finish_token();return self.request.finish_token()
    def end_request(self):
        if self.candidate:
            from .cpu_prefetch_core import CpuRequest
            self.request.native.end_request();return CpuRequest.end_request(self.request)
        return self.request.end_request()


def expose(store,current,step,target):
    """Populate only the current legal packet; no whole-trace store binding."""
    if target==27:
        store[step,75].copy_(current['ffn'][step,25]);store[step,76].copy_(current['a'][step,26]);return 2
    offset=3*(target-2)
    store[step,offset].copy_(current['ffn'][step,target-2]);store[step,offset+1].copy_(current['a'][step,target-1])
    if target==2:store[step,2].copy_(current['router_residual'][step,0]);return 3
    return 2


def _source_rows(store,step):
    for i in range(25):yield store[step,3*i];yield store[step,3*i+1]
    yield store[step,2];yield store[step,75];yield store[step,76]


def source_sha(store,current,step):
    from .five_core_evaluation import _tensor_sha
    actual=list(_source_rows(store,step));wanted=[]
    for i in range(25):wanted.extend((current['ffn'][step,i],current['a'][step,i+1]))
    wanted.extend((current['router_residual'][step,0],current['ffn'][step,25],current['a'][step,26]))
    require(len(actual)==len(wanted)==53,'Source geometry no longer contains53 real vectors')
    shas=[_tensor_sha(v) for v in actual]
    require(shas==[_tensor_sha(v) for v in wanted],'Postcopy changed a true source or the first z seed')
    return digest(shas)


def _sealed(rid):
    summary=read_json(PRIOR/'complete.json');stem=rid.replace(':','_');folder=PRIOR/'requests'
    marker=folder/(stem+'.json');path=folder/(stem+'.jsonl.gz');receipt=read_json(marker)
    require(summary['passed'] and summary['request_receipts'][rid]==sha_file(marker)
        and receipt['passed'] and receipt['events']==1600 and receipt['request_id']==rid
        and receipt['events_sha256']==sha_file(path),'Sealed FirstComplete request proof changed')
    with gzip.open(path,'rt') as stream:rows=[json.loads(line) for line in stream]
    result={(row['step'],row['target']):row['actual'] for row in rows}
    require(len(result)==1600 and set(result)=={(t,l) for t in range(64) for l in TARGETS},'Sealed FirstComplete grid incomplete')
    return result,receipt


def _state(value):
    return (value.untyped_storage().data_ptr(),value.untyped_storage().nbytes(),value.storage_offset(),tuple(value.shape),str(value.dtype))


def validate_selected(request,target,value):
    """Check actual native values AND their source storage, including online."""
    from .five_core_evaluation import _tensor_sha
    candidate=value['candidate'];values=value['selected_values']
    if candidate is None:require(not values,'Fallback returned a fabricated retrieved pair');return
    rid,u=candidate['request_id'],candidate['decode_step']
    require(type(u) is int and 1<=u<64,'Native winner escaped actual original Token positions')
    if rid==request.ref['id']:
        require(u<request.step,'Native winner used current or future true Token');row=request.completed[u]
        wanted=row['ffn',target-1],row['a',target]
    else:
        row=request.bank.records[rid]
        require(row['document_group']!=request.ref['document_group'],'Native winner crossed same-document exclusion')
        wanted=row['ffn'][u,target-1],row['a'][u,target]
    require([_tensor_sha(v) for v in values]==[_tensor_sha(v) for v in wanted]
        and [_state(v) for v in values]==[_state(v) for v in wanted],
        'Actual selected values did not borrow the matched original storage')


def _episode(history,current,store,lease,*,candidate,sealed,expected=None):
    import torch
    from .cpu_first_complete_stage import _event_fingerprint,_ledger_check
    from .cpu_direct_lookahead_stage import _publication_sha,_ledger_reference
    from .five_core_evaluation import _tensor_sha
    store.fill_(123);request=Replay(history,current,store,candidate=candidate,audit=True);reference=weakref.ref(request)
    original_ledger=_ledger_reference(current['id']) if not candidate else None
    metadata=dict(before=request.metadata_summary());chain=hashlib.sha256();source_chain=hashlib.sha256();real_chain=hashlib.sha256()
    commits=[];inputs=0
    try:
        for step in range(64):
            check_lease(lease)
            require(bool((store[step]==123).all()),'An unready future input-store Token was overwritten')
            request.begin_token(step)
            for target in TARGETS:
                inputs+=expose(store,current,step,target);value=request.predict(target)
                require(_tensor_sha(value['real_state'])==_tensor_sha(current['router_residual'][step,target-2]),
                        'Reconstructed real residual differs from the original native trace')
                real_chain.update(_tensor_sha(value['real_state']).encode());validate_selected(request,target,value)
                actual=_event_fingerprint(request,target,value,candidate=True)
                require(actual==sealed[step,target],f'CPU packet path differs from sealed FirstComplete at {current["id"]}/{step}/{target}')
                if original_ledger is not None:_ledger_check(value,original_ledger[step,target])
                chain.update(encode(dict(step=step,target=target,actual=actual)))
            inputs+=expose(store,current,step,27);flags=request.finish_token()
            source_chain.update(source_sha(store,current,step).encode());committed=_publication_sha(request,step)
            if expected is not None:require(committed==expected['commits'][step],'Postcopy changed actual key/value masks or commit ordering')
            commits.append(committed)
            if candidate:
                values=request.native.true_values(step)
                require(len(values)==52,'Postcopy did not publish52 actual true handles')
                wanted=[v for i in range(26) for v in (store[step,3*i+1 if i<25 else 76],store[step,3*i if i<25 else 75])]
                require([_state(v) for v in values]==[_state(v) for v in wanted], 'Native committed handle does not borrow the legal completed input slot')
                if step:
                    wanted_flags=[bool(torch.isfinite(v).all()) for target in TARGETS for v in (values[2*(target-1)],values[2*(target-1)+1])]
                    require(flags==wanted_flags,'Postcopy actual batched finite flags differ from independent ATen')
                else:require(flags==[],'Decode0 must not publish finite value masks')
        metadata['before_retirement']=request.metadata_summary();request.end_request();metadata['after_retirement']=request.metadata_summary()
        require(metadata['after_retirement']['online_tensor_handles']==metadata['after_retirement']['offline_tensor_handles']==0,
                'CPU request retained raw or completed values after retirement')
        if candidate:require(not metadata['after_retirement']['input_store_bound'],'Postcopy retained input-store ownership after end_request')
        calls=dict(request.native.calls);residual_calls=request.residual_calls
    finally:
        request.current.clear();request.completed.clear();del request
    require(reference() is None,'Postcopy replay created a reverse request reference cycle')
    require(inputs==53*64,'Actual ready input exposure count changed')
    wanted_calls=dict.fromkeys(NativeAudit.NAMES,0)
    if candidate:wanted_calls.update(postcopy_predict=1600,finish_token=64,begin_token=64,end_request=1)
    else:wanted_calls.update(first_complete=1600,publish_completed=64,close_values=1)
    require(calls==wanted_calls and residual_calls==(0 if candidate else 1600),'Actual postcopy/reference native entry boundary changed')
    if candidate:
        inside=metadata['before_retirement']
        wanted=dict(actual_audit_postcopy_calls=1600,actual_audit_residual_calls=1600,actual_audit_first_complete_calls=1600,
            actual_audit_finish_calls=64,actual_audit_finite_batches=63,actual_audit_finite_vectors=3150,actual_audit_real_input_vectors=53*64)
        require(all(inside[k]==v for k,v in wanted.items()),'Actual native postcopy/finite/source counters are incomplete')
    result=dict(events=1600,fingerprint_sha256=chain.hexdigest(),real_state_sha256=real_chain.hexdigest(),source_sha256=source_chain.hexdigest(),
        commits=commits,commit_sha256=digest(commits),input_vectors=inputs,actual_native_calls=calls,
        actual_external_residual_calls=residual_calls,native_metadata=metadata,online_region_retired=True)
    if expected is not None:
        for key in ('fingerprint_sha256','real_state_sha256','source_sha256','commit_sha256','input_vectors'):
            require(result[key]==expected[key],'Postcopy aggregate proof changed: '+key)
    return result


def _quiet_request(history,current,store,lease,*,candidate,limit=64):
    """No audit/SHA wrappers. Store filling is setup; all packet copies count."""
    before=time.perf_counter_ns();store.fill_(123);reset_us=(time.perf_counter_ns()-before)/1000
    before=time.perf_counter_ns();request=Replay(history,current,store,candidate=candidate,audit=False);setup_us=(time.perf_counter_ns()-before)/1000
    events=[];tokens=[];started=time.perf_counter_ns()
    try:
        for step in range(limit):
            check_lease(lease);token_start=time.perf_counter_ns();request.begin_token(step)
            for target in TARGETS:
                expose(store,current,step,target);before=time.perf_counter_ns();request.predict(target);events.append(time.perf_counter_ns()-before)
            expose(store,current,step,27);request.finish_token();tokens.append(time.perf_counter_ns()-token_start)
        request.end_request()
    finally:
        request.current.clear();request.completed.clear();del request
    wall=time.perf_counter_ns()-started
    require(len(events)==25*limit,'Quiet CPU replay omitted legitimate target predictions')
    return events,tokens,wall,setup_us,reset_us


def _quiet(histories,records,store,lease,root,budget,ids):
    from .five_core_evaluation import load_request_record
    from .cpu_direct_lookahead_stage import _write_csv,_quantile
    from .prefetch_multihop_report import paired_interval
    by_id={r['id']:r for r in records};rows=[]
    for repeat in range(3):
        for index,rid in enumerate(ids):
            check_lease(lease);budget(256<<10);before=time.perf_counter_ns();current=load_request_record(by_id[rid]);load_ms=(time.perf_counter_ns()-before)/1e6
            for method in (METHODS if (repeat+index)%2==0 else tuple(reversed(METHODS))):
                candidate=method=='postcopy';before=time.perf_counter_ns();_quiet_request(histories[method],current,store,lease,candidate=candidate,limit=8)
                warm_ms=(time.perf_counter_ns()-before)/1e6
                events,tokens,wall,setup_us,reset_us=_quiet_request(histories[method],current,store,lease,candidate=candidate)
                rows.append(dict(request_id=rid,round=repeat,method=method,events=len(events),trajectory_load_ms=load_ms,
                    warmup_wall_ms=warm_ms,input_store_reset_us=reset_us,request_initialization_us=setup_us,
                    cpu_ready_mean_us=statistics.mean(events)/1000,cpu_ready_p50_us=_quantile(events,.5)/1000,cpu_ready_p95_us=_quantile(events,.95)/1000,
                    token_wall_mean_ms=statistics.mean(tokens)/1e6,predictor_request_wall_ms=wall/1e6,
                    request_with_initialization_ms=(wall+setup_us*1000)/1e6))
            del current
    require(len(rows)==30,'Expected fixed5×3×2 CPU quiet runs');path=Path(root)/'quiet.csv';_write_csv(path,rows)
    metrics=('cpu_ready_mean_us','token_wall_mean_ms','predictor_request_wall_ms','request_with_initialization_ms');panels={};paired={}
    for method in METHODS:
        panels[method]={key:statistics.mean(statistics.mean(r[key] for r in rows if r['method']==method and r['request_id']==rid) for rid in ids) for key in metrics}
    for key in metrics:
        values=[statistics.mean(r[key] for r in rows if r['method']=='postcopy' and r['request_id']==rid)
            -statistics.mean(r[key] for r in rows if r['method']=='first_complete' and r['request_id']==rid) for rid in ids]
        mean,low,high=paired_interval(values,seed=17,repeats=2000);paired[key]=dict(mean=mean,low=low,high=high,requests=5,bootstrap_repeats=2000,seed=17)
    return dict(passed=True,rows=30,rounds=3,request_ids=list(ids),panels=panels,postcopy_minus_first_complete=paired,csv_sha256=sha_file(path),
        scope='CPU-only post-input-ready ID delivery; Token includes actual common CPU input copies, real reconstruction and online commit. Whole CPU wall includes final request cleanup. No pinned/D2H/actor/model benefit is measured.')


def run_cpu_postcopy_complete(lease,*,root=ROOT,execution=EX,budget,benchmark_ids):
    import torch
    from . import cpu_postcopy_complete as complete
    from .cpu_first_complete import load as old_load,FirstCompleteHistory
    from .cpu_background_inputs import load_inputs
    from .cpu_klook_core import history_type
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .prefetch_stable_cpu import compact_evidence,FiniteCallAudit
    from .cpu_finite_commit import installed
    from .prefetch_residual_native import load as residual_load,installed as residual_installed,DEFAULT_BUILD as residual_build
    from .cpu_direct_lookahead_stage import _default_finite,_inputs,_storage,_bank_sha,_truth_audit
    from .cpu_cache_hold_stage import _history_sha,_bytes_sha
    from .five_core_evaluation import load_request_record
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1 and not torch.cuda.is_initialized(),'Fixed one-thread2CPU4GiB noCUDA runtime required')
    root,execution=Path(root),Path(execution);check_lease(lease);budget(4<<20);root.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    before=time.perf_counter();complete.build(execution/'native');compile_s=time.perf_counter()-before;module=complete.load(execution/'native')
    with patch.object(complete,'load',return_value=module):tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    require(tests.wasSuccessful() and not tests.skipped and tests.testsRun>0,'Actual postcopy contracts failed')
    original=old_load(PRIOR_EX/'native');residual=residual_load();records,_,binding,precision,prior=load_inputs(dict(model_path=str(MODEL),lease_path=lease))
    require(len(records)==50 and all(r['n_decode']==64 for r in records),'Expected original full50/64 true traces')
    sidecars=_inputs(records);ids=tuple(benchmark_ids)
    require(len(ids)==len(set(ids))==5 and set(ids)<={r['id'] for r in records},'Invalid fixed5 CPU quiet IDs')
    matcher,projection=compact_evidence(True);finite,finite_proof=_default_finite();gate=CpuGateBank.from_checkpoint(MODEL)
    before=time.perf_counter();base=history_type(1,6,native_module=matcher)(records,CpuGammaGate(gate),lease_path=lease)
    histories=dict(first_complete=FirstCompleteHistory(base,original),postcopy=FirstCompleteHistory(base,module));setup_ms=(time.perf_counter()-before)*1000
    # One common stand-in for the pre-existing live pinned store; no GPU/DMA.
    store=torch.empty((64,77,2048),dtype=torch.bfloat16);store_inventory=_state(store)
    before_storage=_storage(base);before_raw=_history_sha(base);before_keys=_bank_sha(base)
    before_gate={f'{l}:{n}':(_state(v),_bytes_sha(v)) for l,(g,w) in base.gate.layers.items() for n,v in (('gamma',g),('weight',w))}
    project=Path(__file__).resolve().parent.parent;sources={str(project/name):sha_file(project/name) for name in FILES}
    cfg=dict(sources=sources,source_binding=binding,precision=precision,prior=prior,sidecars=sidecars,projection=projection,finite=finite_proof,
        native_build_sha256=sha_file(execution/'native/build.json'),FirstComplete_build_sha256=sha_file(PRIOR_EX/'native/build.json'),
        residual_build_sha256=sha_file(residual_build/'build.json'),benchmark_ids=ids,common_input_store=dict(shape=[64,77,2048],bytes=store.untyped_storage().nbytes(),
        storage='one shared pageable CPU geometry; never claimed pinned or actual D2H'),
        metadata='New native400-byte flag pointers plus existing-store Tensor references and bounded control fields; no new historical payload.',
        scope='Original FirstComplete all50 must reproduce sealed D1/ranked ledgers before new all50. No model, DMA, pinned or actor integration proof.')
    cfg['identity']=digest(cfg);path=root/'config.json'
    if path.exists():require(read_json(path)==json.loads(encode(cfg)),'Postcopy CPU configuration changed')
    else:atomic_json(path,cfg)
    checker=FiniteCallAudit(finite);proofs={};totals={}
    with torch.inference_mode(),installed(module=checker,first_layer=False),residual_installed(module=residual):
        for method in METHODS:
            candidate=method=='postcopy';folder=root/method;folder.mkdir(parents=True,exist_ok=True);calls={};internal={};metadata_deltas=[];input_count=0;chain=hashlib.sha256()
            for descriptor in sorted(records,key=lambda r:r['id']):
                check_lease(lease);budget(128<<10);rid=descriptor['id'];current=load_request_record(descriptor);_truth_audit(current)
                before={k:_bytes_sha(current[k]) for k in ('a','ffn','router_residual','embeddings')};sealed,prior_receipt=_sealed(rid)
                baseline_path=root/'first_complete'/(rid.replace(':','_')+'.json');baseline=read_json(baseline_path) if candidate else None
                if candidate:require(baseline['passed'] and baseline['identity']==cfg['identity'],'Actual all50 baseline must complete before candidate')
                result=_episode(histories[method],current,store,lease,candidate=candidate,sealed=sealed,expected=None if baseline is None else baseline['result'])
                require(result['commit_sha256']==prior_receipt['candidate']['commit_sha256'],'Current true online commits no longer reproduce sealed FirstComplete')
                require(before=={k:_bytes_sha(current[k]) for k in before},'True original trace was changed')
                marker=folder/(rid.replace(':','_')+'.json');atomic_json(marker,dict(passed=True,identity=cfg['identity'],request_id=rid,result=result,true_input_sha256=before))
                proofs[method+':'+rid]=sha_file(marker);chain.update(result['fingerprint_sha256'].encode())
                for k,v in result['actual_native_calls'].items():calls[k]=calls.get(k,0)+v
                input_count+=result['input_vectors']
                if candidate:
                    meta=result['native_metadata']['before_retirement']
                    for k,v in meta.items():
                        if k.startswith('actual_audit_'):internal[k]=internal.get(k,0)+v
                    old=baseline['result']['native_metadata']['before']
                    metadata_deltas.append(result['native_metadata']['before']['postcopy_native_metadata_bytes_estimate']-old['native_metadata_capacity_bytes'])
                del current,sealed;print(json.dumps(dict(stage=method,requests=sum(k.startswith(method+':') for k in proofs),total=50)),flush=True)
            totals[method]=dict(events=80000,actual_native_calls=calls,actual_audit_internal_calls=internal,
                actual_ready_input_vectors=input_count,additional_native_metadata_bytes_estimate_range=None if not metadata_deltas else [min(metadata_deltas),max(metadata_deltas)],
                event_sha256=chain.hexdigest())
            atomic_json(root/(method+'_complete.json'),dict(passed=True,identity=cfg['identity'],result=totals[method]));budget()
        require(checker.calls==3150 and dict(checker.vector_counts)=={50:3150},'Original actual finite50 commit path was not fully exercised')
        require(_storage(base)==before_storage and _history_sha(base)==before_raw and _bank_sha(base)==before_keys and _state(store)==store_inventory,'Shared raw/key/input-store storage or content changed')
        require(before_gate=={f'{l}:{n}':(_state(v),_bytes_sha(v)) for l,(g,w) in base.gate.layers.items() for n,v in (('gamma',g),('weight',w))},'Shared Gate/gamma changed')
        result=dict(passed=True,identity=cfg['identity'],config_sha256=sha_file(path),tests=tests.testsRun,requests=50,events=80000,main_events=78750,cold_events=1250,
            request_receipts=proofs,actual_calls=totals,actual_reference_finite_batches=checker.calls,actual_reference_finite_vectors=dict(checker.vector_counts),
            baseline_verified_before_candidate=True,true_sources_unchanged=True,storage_unchanged=True,sequential_online_regions=True,
            common_input_store_bytes=store.untyped_storage().nbytes(),common_input_store_geometry_only=True,pinned_D2H_actor_model_verified=False,
            original_unique_storage_inventory=before_storage,original_raw_sha256=before_raw,original_keys_sha256=before_keys,
            history_setup_ms=setup_ms,compile_seconds=compile_s,benchmark=None,cuda_initialized=False)
        atomic_json(root/'equivalence_complete.json',result)
        with installed(module=finite,first_layer=False):result['benchmark']=_quiet(histories,records,store,lease,root,budget,ids)
    require(not torch.cuda.is_initialized() and all(sha_file(p)==v for p,v in sources.items()),'Postcopy source/noCUDA identity changed')
    from .prefetch_residual_gpu import cpu_memory_after_request
    result.update(wall_seconds=time.perf_counter()-started,max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        final_cpu_memory=cpu_memory_after_request(),GPU_memory=None,GPU_memory_reason='CUDA never initialized; CPU geometry proof only',at=now())
    atomic_json(root/'complete.json',result);budget();return result
