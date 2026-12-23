"""CPU proof and paired replay for the fused, unchanged direct algorithm.

This module is inert on import. The admitted worker supplies the CPU lease,
resource budget and compiled extension. Old full-data predictions are read
from their sealed ledgers, never recalculated. Quiet replay is a separate path
and is not model decode, D2H or expert-prefetch performance.
"""
from collections import Counter
from pathlib import Path
import gzip
import hashlib
import json
import resource
import statistics
import time
import weakref

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_direct_complete_cpu_v1')
EX=Path('/opt/moe/data/execution/deepseek_direct_complete_cpu_v1')
REFERENCE=Path('/opt/moe/data/results/deepseek_direct_lookahead_cpu_v1')
OLD_BUILD=Path('/opt/moe/data/execution/deepseek_direct_lookahead_cpu_v1/native')
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
LEADS=(1,2,3);TARGETS=tuple(range(2,27));METHODS=('reference','direct_complete')
SAMPLE_STEPS=(0,1,32,63)
FILES=('moe_am/cpu_direct_complete.py','moe_am/cpu_direct_complete.cpp',
       'moe_am/cpu_direct_complete_stage.py','tests/test_cpu_direct_complete.py',
       'tests/test_cpu_direct_complete_torch.py','tests/test_cpu_direct_complete_stage.py')


def require(value,message):
    if not value:raise ValueError(message)


def encode(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


class CallAudit:
    """Measure actual native entries only during correctness replay."""
    def __init__(self,native):
        self.native=native;self.calls=dict(direct_complete=0,publish_completed=0,close_values=0)
        self.last_publication=None;self.published_true_vectors=0
    def __getattr__(self,name):
        if name in ('match','route','compose','first_complete'):
            raise AssertionError('The new predictor must use one direct_complete native entry')
        return getattr(self.native,name)
    def direct_complete(self,*args,**kwargs):
        self.calls['direct_complete']+=1;return self.native.direct_complete(*args,**kwargs)
    def publish_completed(self,*args,**kwargs):
        from .five_core_evaluation import _tensor_sha
        step,attention,ffn=args[:3]
        require(type(step) is int and len(attention)==len(ffn)==26,'Expected52 completed true Tensor handles')
        # Correctness only: hash the ACTUAL registered arguments, retain no
        # new reference table and never hand a future current trace to native.
        self.last_publication=dict(step=step,attention=[_tensor_sha(v) for v in attention],
                                   ffn=[_tensor_sha(v) for v in ffn])
        self.published_true_vectors+=len(attention)+len(ffn)
        self.calls['publish_completed']+=1;return self.native.publish_completed(*args,**kwargs)
    def close_values(self,*args,**kwargs):
        self.calls['close_values']+=1;return self.native.close_values(*args,**kwargs)


def compare_row(actual,wanted):
    """Rank, score bits and every canonical direct field are contractual."""
    require(actual==wanted,'New direct-complete event differs from the sealed direct ledger')
    left,right=actual['score'],wanted['score']
    require((left is None and right is None) or
            (left is not None and right is not None and float(left).hex()==float(right).hex()),
            'Direct winning score bits changed')


def selected_values(request,target,candidate):
    """Independent row lookup; these are existing Tensor views, not a bank."""
    from .cpu_direct_lookahead import path_for
    if candidate is None:return ()
    rid,u=candidate['request_id'],candidate['decode_step']
    if rid==request.ref['id']:
        require(1<=u<request.step,'Selected online output crossed its completed-Token cutoff')
        return tuple(request.completed[u][key] for key in path_for(target,request.bank.lead))
    row=request.bank.records[rid]
    require(row['document_group']!=request.ref['document_group'] and 1<=u<len(row['a']),
            'Selected offline output crossed request/group isolation')
    return tuple(row[branch][u,layer] for branch,layer in path_for(target,request.bank.lead))


def audit_values(request,target,value):
    from .five_core_evaluation import _tensor_sha
    expected=selected_values(request,target,value['candidate']);actual=value['selected_values']
    require(isinstance(actual,(tuple,list)) and len(actual)==len(expected),
            'Native direct audit omitted/added a selected path increment')
    left=[_tensor_sha(v) for v in actual];right=[_tensor_sha(v) for v in expected]
    require(left==right,'Actual native selected m/a do not match the same historical row')
    return left


def audit_query(request,target,value,key_only):
    """Small original zero-area Matcher reference; no historical search."""
    import numpy as np
    from .cpu_direct_lookahead import source_for
    source=source_for(target,request.bank.lead)
    qa=request.current['a',source]
    qm=request.current[('e',0) if source==0 else ('ffn',source-1)]
    wanted=key_only.match(target,qa,qm)
    actual=value['query_keys'];reference=wanted.keys.numpy()
    require(actual.dtype==reference.dtype and actual.shape==reference.shape
            and actual.tobytes()==reference.tobytes(),
            'Native direct query-key bits differ from the original projection')
    require(np.array_equal(value['query_valid'],np.asarray(wanted.valid,bool))
            and np.array_equal(value['query_zero'],np.asarray(wanted.zero,bool)),
            'Native direct query validity/zero masks differ')
    return dict(key_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
                valid=value['query_valid'].tolist(),zero=value['query_zero'].tolist(),
                maximum_absolute_key_error=0.0)


def audit_publication(request,target,value):
    """The actual returned real-query keys occupy only this unpublished row."""
    if request.step==0:return
    for name,index in (('a',0),('old',1)):
        part=request.online[target][name]
        require(part[0][request.step].tobytes()==value['query_keys'][index].tobytes()
                and bool(part[1][request.step])==bool(value['query_valid'][index])
                and bool(part[2][request.step])==bool(value['query_zero'][index]),
                'The unpublished online row differs from the actual real query')


def audit_commit(request,step,publication=None):
    """Independent original finite_batch flags, applied to the entire path."""
    from .cpu_direct_lookahead import source_for
    from .cpu_direct_lookahead_stage import _publication_sha
    require(request.step is None and request.version==step+1 and len(request.completed)==step+1,
            'A real Token was not committed exactly once')
    if publication is not None:
        from .five_core_evaluation import _tensor_sha
        true=request.completed[step]
        expected=dict(step=step,attention=[_tensor_sha(true['a',l]) for l in range(1,27)],
                      ffn=[_tensor_sha(true['ffn',l]) for l in range(26)])
        require(publication==expected,'Native registered values differ from the52 fully completed real branches')
    if step>=1:
        source=source_for(2,request.bank.lead)
        names=tuple(key for layer in range(source,26) for key in (('ffn',layer),('a',layer+1)))
        true=request.completed[step]
        flags=request.bank.finite.finite_batch([true[key] for key in names])
        require(len(flags)==len(names) and all(type(v) is bool for v in flags),'Reference finite flags differ')
        valid=dict(zip(names,flags))
        for target in TARGETS:
            source=source_for(target,request.bank.lead)
            require(bool(request.online[target]['value_a'][step])==all(valid['a',l] for l in range(source+1,target+1))
                    and bool(request.online[target]['value_m'][step])==all(valid['ffn',l] for l in range(source,target)),
                    'Online path validity omitted an intermediate m/a value')
    else:
        require(all(not request.online[t]['a'][1][0] and not request.online[t]['old'][1][0]
                    and not request.online[t]['value_a'][0] and not request.online[t]['value_m'][0]
                    for t in TARGETS),'Decode0 was published as eligible history')
    return _publication_sha(request,step)


def _paths(lead,rid,reference=REFERENCE):
    stem=rid.replace(':','_');folder=Path(reference)/'quality'/f'd{lead}'
    return folder/'requests'/(stem+'.json'),folder/'events'/(stem+'.jsonl.gz')


def reference_evidence(reference=REFERENCE):
    root=Path(reference);paths=('complete.json','quality_complete.json','control_config.json',
                              'config.json','release_receipt.json','worker_complete.json')
    proof={name:dict(path=str(root/name),sha256=sha_file(root/name)) for name in paths}
    done=read_json(root/'complete.json');release=read_json(root/'release_receipt.json')
    require(done['passed'] and done['cuda_initialized'] is False and release['passed'],
            'Original direct CPU proof/release is incomplete')
    require(all(done['quality'][str(lead)]['events']==80000 for lead in LEADS),
            'Original direct ledgers do not cover three full50 arms')
    return done,proof


def storage_inventory(base):
    """Address/capacity metadata only; no Tensor or history copy is created."""
    from .cpu_direct_lookahead_stage import _storage
    value=_storage(base);value['gate']={};value['key_backing']={}
    for layer,pair in base.gate.layers.items():
        for name,tensor in zip(('gamma','FP32_weight'),pair):
            storage=tensor.untyped_storage()
            value['gate'][f'{layer}:{name}']=(storage.data_ptr(),storage.nbytes(),str(tensor.dtype),tuple(tensor.shape))
    for layer in TARGETS:
        for name,part in base.keys[layer].items():
            for index,array in enumerate(part if isinstance(part,tuple) else (part,)):
                owner=array
                while getattr(owner,'base',None) is not None:owner=owner.base
                if hasattr(owner,'untyped_storage'):
                    storage=owner.untyped_storage();address,capacity=storage.data_ptr(),storage.nbytes()
                else:address,capacity=int(owner.__array_interface__['data'][0]),owner.nbytes
                value['key_backing'][f'{layer}:{name}:{index}']=(address,capacity)
    unique={}
    for group in ('tensors','gate','key_backing'):
        for entry in value[group].values():
            address,capacity=entry[:2]
            require(address not in unique or unique[address]==capacity,'One CPU backing address has inconsistent capacity')
            unique[address]=capacity
    value['unique_backing_storages']=len(unique);value['unique_backing_bytes']=sum(unique.values())
    value['scope']='Only original CPU raw history/embeddings, gamma/FP32 Gate and key/mask backing storage. Native metadata, temporary outputs and allocator/RSS peaks are separate.'
    return value


def _episode(history,current,lease,ledger_path,marker,*,key_only=None):
    """Run only the new request; stream the sealed reference once."""
    from .cpu_direct_lookahead_stage import replay_token,decorate,validate_event,_mask_sha
    from .five_core_evaluation import _tensor_sha
    request=history.for_request(current,audit=True);ref=weakref.ref(request)
    native=CallAudit(request.native);request.native=native
    before=request.metadata_summary();chain=hashlib.sha256();audit_chain=hashlib.sha256();commits=[]
    samples=Counter();quality={};events=0;metadata=None;registrations=[]
    records={r:dict(document_group=v['document_group'],n_decode=len(v['a'])) for r,v in history.records.items()}
    with gzip.open(ledger_path,'rt') as stream:
        try:
            for step in range(64):
                check_lease(lease);target=2
                for value in replay_token(request,current,step):
                    require(value['target_layer']==target,'Direct targets omitted or reordered')
                    line=stream.readline();require(bool(line),'Sealed ledger ended before its last event')
                    wanted=json.loads(line)
                    truth=current['expert_ids'][step,target-1].tolist()
                    row=decorate(value,current['id'],step,truth,_tensor_sha(value['state']))
                    validate_event(row,records);compare_row(row,wanted);chain.update(encode(row))
                    actual_values=audit_values(request,target,value);audit_publication(request,target,value)
                    query=None
                    if key_only is not None and step in SAMPLE_STEPS:
                        query=audit_query(request,target,value,key_only);samples['query_oracle_events']+=1
                    audit_chain.update(encode(dict(step=step,target=target,values=actual_values,
                        eligibility_sha256=_mask_sha(request,target),query=query)))
                    scope='cold_start' if step==0 else 'main';bucket=quality.setdefault((scope,target),Counter())
                    bucket['events']+=1;bucket['overlap']+=len(set(row['predicted_experts'])&set(truth))
                    bucket['exact']+=set(row['predicted_experts'])==set(truth)
                    bucket['fallback']+=row['fallback_reason'] is not None
                    samples['selected_increment_checks']+=len(actual_values)
                    events+=1;target+=1
                require(target==27,'Incomplete direct Token')
                commits.append(audit_commit(request,step,native.last_publication))
                registrations.append(digest(native.last_publication))
            require(not stream.readline(),'Sealed ledger contains extra events')
            require(events==1600 and chain.hexdigest()==marker['event_sha256'],
                    'New event-chain SHA differs from the original direct request')
            metadata=dict(before=before,before_retirement=request.metadata_summary())
            require(metadata['before_retirement']['published_tokens']==64
                    and metadata['before_retirement']['online_tensor_handles']==64*52,
                    'Native committed handles do not cover all true m/a outputs')
            request.end_request();require(request.closed,'New direct request did not retire')
            metadata['after_retirement']=request.metadata_summary()
            require(metadata['after_retirement']['online_tensor_handles']==0
                    and metadata['after_retirement']['offline_tensor_handles']==0,
                    'Native direct request retained historical handles after close')
            counted=metadata['after_retirement']
            require(counted['actual_audit_direct_calls']==events and counted['actual_audit_match_calls']==events
                    and counted['actual_audit_route_calls']==events and counted['actual_audit_publish_calls']==64
                    and counted['actual_audit_close_calls']==1,
                    'Actual native internal audit counters disagree with external entries')
        finally:
            request.current.clear();request.completed.clear();del request
    require(ref() is None,'A retired direct request/online region is still referenced')
    require(native.calls==dict(direct_complete=1600,publish_completed=64,close_values=1)
            and native.published_true_vectors==64*52,
            'Actual direct/publish/close counts differ from one causal request')
    rows=[dict(request_id=current['id'],lead=history.lead,scope=scope,target_layer=target,
        events=b['events'],recall_at_6=b['overlap']/(6*b['events']),exact_match=b['exact']/b['events'],
        fallback_rate=b['fallback']/b['events']) for (scope,target),b in sorted(quality.items())]
    return dict(passed=True,events=events,event_sha256=chain.hexdigest(),audit_sha256=audit_chain.hexdigest(),
        commit_sha256=digest(commits),commit_tokens=len(commits),native_calls=native.calls,
        actual_published_true_vectors=native.published_true_vectors,registered_true_values_sha256=digest(registrations),
        native_metadata=metadata,online_region_retired=True,**samples),rows


def _quality(history,records,lease,root,budget,old):
    from .five_core_evaluation import load_request_record
    from .cpu_cache_hold import KeyOnly
    from .cpu_direct_lookahead_stage import _truth_audit
    receipts={};rows=[];calls=Counter();samples=Counter();ordered=sorted(records,key=lambda r:r['id'])
    query=KeyOnly(history.base,history.keys[2]['a'][1])
    try:
        for index,descriptor in enumerate(ordered):
            check_lease(lease);budget(128<<10);rid=descriptor['id']
            marker_path,ledger_path=_paths(history.lead,rid);marker=read_json(marker_path)
            require(sha_file(marker_path)==old['quality'][str(history.lead)]['request_receipts'][rid]
                    and sha_file(ledger_path)==marker['events_sha256'] and marker['events']==1600
                    and marker['passed'] and marker['lead']==history.lead and marker['request_id']==rid,
                    'Original direct event ledger/marker identity changed')
            current=load_request_record(descriptor);truth=_truth_audit(current)
            proof,part=_episode(history,current,lease,ledger_path,marker,key_only=query if index<2 else None)
            proof.update(request_id=rid,lead=history.lead,reference_marker_path=str(marker_path),
                reference_marker_sha256=sha_file(marker_path),reference_events_path=str(ledger_path),
                reference_events_sha256=marker['events_sha256'],true_source_audit=truth)
            path=Path(root)/'quality'/f'd{history.lead}'/(rid.replace(':','_')+'.json')
            atomic_json(path,proof);receipts[rid]=sha_file(path);calls.update(proof['native_calls'])
            for name in ('query_oracle_events','selected_increment_checks'):samples[name]+=proof.get(name,0)
            rows.extend(part);del current
            print(json.dumps(dict(stage='direct_complete_equivalence',lead=history.lead,
                complete=index+1,total=50,request_id=rid)),flush=True)
    finally:query.close()
    require(len(receipts)==50 and calls['direct_complete']==80000 and calls['publish_completed']==3200
            and calls['close_values']==50 and samples['query_oracle_events']==200,'Incomplete direct regression grid')
    return dict(passed=True,events=80000,requests=50,main_events=78750,cold_events=1250,
        old_full50_replayed=False,request_receipts=receipts,native_calls=dict(calls),
        exact_stored_fields='all canonical fields including candidate/fallback/score bits/state SHA/ranked6/source/distance/counts',
        independent_query_oracle=dict(events=samples['query_oracle_events'],requests=2,steps=list(SAMPLE_STEPS),
            method='original compact Matcher with zero-area views; no historical search',maximum_absolute_key_error=0.0),
        selected_increment_checks=samples['selected_increment_checks']),rows


def paired_summary(rows,request_ids):
    from .prefetch_multihop_report import paired_interval
    metrics=('cpu_ready_mean_us','token_wall_mean_ms','predictor_request_wall_ms')
    ids=tuple(request_ids);expected={(lead,method,rid,repeat) for lead in LEADS for method in METHODS for rid in ids for repeat in range(3)}
    actual=[(r['lead'],r['method'],r['request_id'],r['round']) for r in rows]
    require(len(actual)==len(set(actual)) and set(actual)==expected,'Missing/duplicate paired CPU timing')
    summary=[];paired={};request_rows=[]
    for lead in LEADS:
        for method in METHODS:
            for rid in ids:
                part=[r for r in rows if r['lead']==lead and r['method']==method and r['request_id']==rid]
                request_rows.append(dict(lead=lead,method=method,request_id=rid,
                    **{name:statistics.mean(r[name] for r in part) for name in metrics}))
            summary.append(dict(lead=lead,method=method,requests=5,rounds=3,
                **{name:statistics.mean(r[name] for r in request_rows if r['lead']==lead and r['method']==method) for name in metrics}))
        paired[str(lead)]={}
        for name in metrics:
            differences=[]
            for rid in ids:
                pair={r['method']:r[name] for r in request_rows if r['lead']==lead and r['request_id']==rid}
                differences.append(pair['direct_complete']-pair['reference'])
            mean,low,high=paired_interval(differences,seed=17,repeats=2000)
            paired[str(lead)][name]=dict(mean=mean,low=low,high=high,request_differences=differences,
                requests=5,bootstrap_repeats=2000,seed=17,weighting='three rounds within request, then equal requests')
    return summary,paired,request_rows


def _quiet(base,records,old_module,new_module,finite,lease,root,budget,request_ids):
    from . import cpu_direct_lookahead as direct
    from . import cpu_direct_complete as complete
    from .cpu_direct_lookahead_stage import _quiet_request,_quantile,_write_csv
    from .five_core_evaluation import load_request_record
    ids=tuple(request_ids);by_id={r['id']:r for r in records}
    require(len(ids)==len(set(ids))==5 and set(ids)<=set(by_id),'Exactly five frozen original timing requests required')
    rows=[];setup=[]
    for repeat in range(3):
        for lead in LEADS[repeat:]+LEADS[:repeat]:
            before=time.perf_counter_ns()
            old=direct.make_history(base,lead,composer=old_module,finite=finite)
            new=complete.make_history(base,lead,module=new_module,finite=finite)
            setup.append(dict(round=repeat,lead=lead,rekey_and_view_setup_ms=(time.perf_counter_ns()-before)/1e6))
            for index,rid in enumerate(ids):
                check_lease(lease);budget(256<<10);before=time.perf_counter_ns()
                current=load_request_record(by_id[rid]);load_ns=time.perf_counter_ns()-before
                methods=METHODS if (repeat+index)%2==0 else tuple(reversed(METHODS))
                for method in methods:
                    history=old if method=='reference' else new
                    before=time.perf_counter_ns();_quiet_request(history,current,lease,limit=8)
                    warm_ns=time.perf_counter_ns()-before
                    events,tokens,wall=_quiet_request(history,current,lease)
                    ready=[v for _,_,v in events];token=[v for _,v in tokens]
                    rows.append(dict(lead=lead,method=method,request_id=rid,round=repeat,events=len(ready),tokens=len(token),
                        trajectory_load_ms=load_ns/1e6,warmup_ms=warm_ns/1e6,cpu_ready_mean_us=statistics.mean(ready)/1000,
                        cpu_ready_p50_us=_quantile(ready,.5)/1000,cpu_ready_p95_us=_quantile(ready,.95)/1000,
                        token_wall_mean_ms=statistics.mean(token)/1e6,predictor_request_wall_ms=wall/1e6))
                del current
    summary,paired,request_rows=paired_summary(rows,ids);folder=Path(root)/'benchmark'
    _write_csv(folder/'trials.csv',rows);_write_csv(folder/'by_request.csv',request_rows)
    _write_csv(folder/'summary.csv',summary);_write_csv(folder/'setup.csv',setup);atomic_json(folder/'paired.json',paired)
    return dict(passed=True,rows=len(rows),events=144000,request_ids=list(ids),rounds=3,leads=list(LEADS),
        warmup_tokens_before_each_method_request=8,online_reset_after_warmup=True,summary=summary,new_minus_reference=paired,
        files={p.name:sha_file(p) for p in folder.iterdir() if p.is_file()},
        endpoint='CPU ordered Top6 ready; all true online history maintenance/commit in Token/request walls',
        source0_policy='All targets at source0 share availability timestamp; later target includes serial queue delay',
        scope='CPU-only causal predictor replay; no model decode, D2H, GPU or expert-prefetch claim',
        probes='quiet uses original _quiet_request clocks/list appends only; no hashes, masks, proxies or result formatting')


def run(lease,*,root=ROOT,execution=EX,budget,benchmark_ids=None,module_build_dir=None,loaded_module=None):
    """Explicit worker entry. Actual contracts are run once by the caller."""
    import torch
    from . import cpu_direct_lookahead as direct
    from . import cpu_direct_complete as complete
    from . import cpu_direct_lookahead_stage as original
    from .cpu_background_inputs import load_inputs
    from .cpu_borrowed_inputs import verify_sources
    from .cpu_klook_core import history_type
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .prefetch_stable_cpu import compact_evidence
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1 and not torch.cuda.is_initialized(),
            'Fixed one-thread CPU-only runtime required')
    root,execution=Path(root),Path(execution);started=time.perf_counter();check_lease(lease);budget(4<<20)
    root.mkdir(parents=True,exist_ok=True);verify_sources();project=Path(__file__).resolve().parent.parent
    sources={str(project/name):sha_file(project/name) for name in FILES}
    old,reference=reference_evidence();build=Path(module_build_dir or execution/'native')
    module=loaded_module if loaded_module is not None else complete.load(build)
    composer=direct.load(OLD_BUILD)
    records,_,binding,precision,prior=load_inputs(dict(model_path=str(MODEL),lease_path=lease))
    require(len(records)==50 and all(r['n_decode']==64 for r in records),'Original full50/64-decode histories required')
    if benchmark_ids is None:benchmark_ids=old['benchmark']['request_ids']
    benchmark_ids=tuple(benchmark_ids)
    require(len(benchmark_ids)==len(set(benchmark_ids))==5 and set(benchmark_ids)<={r['id'] for r in records},
            'Freeze exactly five original timing requests before regression')
    sidecars=original._inputs(records);matcher,projection=compact_evidence(True);finite,finite_proof=original._default_finite()
    before=time.perf_counter();gate=CpuGateBank.from_checkpoint(MODEL)
    base=history_type(1,6,native_module=matcher)(records,CpuGammaGate(gate),lease_path=lease)
    setup_ms=(time.perf_counter()-before)*1000;storage=original._storage(base);keys=original._bank_sha(base)
    storage_before=storage_inventory(base)
    control_path=root/'control_config.json';control=read_json(control_path) if control_path.exists() else None
    cfg=dict(mechanism='unchanged direct same-row one-search algorithm; fused native execution only',
        sources=sources,reference=reference,sidecars=sidecars,source_binding=binding,precision=precision,prior=prior,
        projection=projection,finite=finite_proof,build_sha256=sha_file(build/'build.json'),
        old_composer_build_sha256=sha_file(OLD_BUILD/'build.json'),leads=list(LEADS),requests=50,
        benchmark_ids=list(benchmark_ids),bootstrap_seed=17,bootstrap_repeats=2000,
        control_identity=None if control is None else control['identity'],control_config_sha256=None if control is None else sha_file(control_path),
        scope='new240k only versus stored ledgers; old Direct runs only quiet5x3; no model/GPU execution')
    cfg['identity']=digest(cfg);config_path=root/'stage_config.json'
    if config_path.exists():require(read_json(config_path)==cfg,'Frozen stage configuration changed')
    else:atomic_json(config_path,cfg)
    lead_results={};all_rows=[];key_audits=[]
    with torch.inference_mode():
        for lead in LEADS:
            before=time.perf_counter();history=complete.make_history(base,lead,module=module,finite=finite)
            require(history.base is base and history.keys is base.keys and history.records is base.records
                    and original._storage(base)==storage,'New direct view copied/replaced original history storage')
            actual_keys=original._bank_sha(base);old_keys=old['key_storage_audit'][lead-1]
            require(old_keys['lead']==lead and actual_keys==old_keys['keys_sha256'],
                    'Direct key bits differ from the already audited old key plan')
            key_audits.append(dict(lead=lead,setup_ms=(time.perf_counter()-before)*1000,
                keys_sha256=actual_keys,storage_unchanged=True,old_path_mask_sha256=old_keys['path_mask_sha256'],
                inventory=history.inventory()))
            proof,rows=_quality(history,records,lease,root,budget,old)
            lead_results[str(lead)]=proof;all_rows.extend(rows);del history
        recovered=direct.make_history(base,1,composer=composer,finite=finite)
        require(original._storage(base)==storage and original._bank_sha(base)==keys,
                'D1 key bits/storage did not recover after D1/D2/D3 rekeying')
        del recovered
        original._write_csv(root/'quality/by_request_layer.csv',all_rows)
        panels={}
        for lead in LEADS:
            panels[str(lead)]={}
            for scope in ('main','cold_start'):
                part=[row for row in all_rows if row['lead']==lead and row['scope']==scope]
                require(len(part)==50*25,'Request/layer quality grid is incomplete')
                metrics={name:statistics.mean(row[name] for row in part)
                         for name in ('recall_at_6','exact_match','fallback_rate')}
                for name,actual in metrics.items():
                    require(abs(actual-old['panels'][str(lead)][scope]['metrics'][name]['mean'])<1e-13,
                            'The new request/layer-equal quality differs from old direct quality')
                panels[str(lead)][scope]=dict(events=sum(row['events'] for row in part),requests=50,
                    target_layers=25,metrics=metrics,weighting='positions within target, targets within request, equal requests')
        result=dict(passed=True,identity=cfg['identity'],control_identity=cfg['control_identity'],
            stage_config_sha256=sha_file(config_path),events=240000,requests=50,old_full50_replayed=False,
            quality=lead_results,lead_results=lead_results,panels=panels,key_storage_audit=key_audits,
            storage_before=storage_before,storage_before_sha256=digest(storage_before),
            d1_recovered_key_sha256=keys,history_setup_ms=setup_ms,
            old_quality_and_errors=dict(recomputed=False,source=reference['complete.json'],panels=old['panels'],
                interpretation='same algorithm: existing raw branch/final-state errors, not signed Gate contribution errors'),
            source_hashes_after={path:sha_file(path) for path in sources},
            benchmark=None,cuda_initialized=False,physical_GPU_work=False,
            storage_scope='original raw/history/FP32 Gate/two key matrices shared; native borrowed handles are metadata, not zero memory',at=now())
        require(result['source_hashes_after']==sources,'Stage/core source changed during regression')
        atomic_json(root/'quality_complete.json',result);budget()
        result['benchmark']=_quiet(base,records,composer,module,finite,lease,root,budget,benchmark_ids)
    require(original._storage(base)==storage and all(sha_file(path)==want for path,want in sources.items())
            and not torch.cuda.is_initialized(),'History storage/source/CUDA state changed during CPU stage')
    storage_after=storage_inventory(base)
    require(storage_before==storage_after,'CPU history/Gate/key backing capacity or address changed')
    result.update(wall_seconds=time.perf_counter()-started,max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        storage_after=storage_after,storage_after_sha256=digest(storage_after),
        cuda_initialized=False,source_hashes_after={path:sha_file(path) for path in sources})
    atomic_json(root/'complete.json',result);budget();return result
