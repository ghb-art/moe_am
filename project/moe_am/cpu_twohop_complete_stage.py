"""Admitted CPU-only validation of the original rolling-D2 native entry.

Import is inert. Baseline all50 must first reproduce the sealed D2 ledger;
only then does the candidate replay all50 against those actual fingerprints.
Original two banks remain shared. No generation or GPU performance work.
"""
from contextlib import contextmanager
from pathlib import Path
from functools import partial
from unittest.mock import patch
import gzip,hashlib,json,resource,statistics,time,unittest,weakref

from .common import atomic_json,check_lease,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_twohop_complete_cpu_v1')
EX=Path('/opt/moe/data/execution/deepseek_twohop_complete_cpu_v1')
QUALITY=ROOT.parent/'deepseek_prefetch_multihop_quality_v1'
MODEL=Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
TARGETS=tuple(range(2,27));METHODS=('rolling_python','rolling_native')
FILES=('moe_am/cpu_twohop_complete.py','moe_am/cpu_twohop_complete.cpp','moe_am/cpu_twohop_complete_stage.py',
       'tests/test_cpu_twohop_complete.py','tests/test_cpu_twohop_complete_torch.py','tests/test_cpu_twohop_complete_stage.py')
TESTS=('tests.test_cpu_twohop_complete','tests.test_cpu_twohop_complete_torch','tests.test_cpu_twohop_complete_stage')


def require(ok,message):
    if not ok:raise ValueError(message)


def encode(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def query_fingerprint(layer,keys,valid,zero,total):
    return dict(layer=layer,keys_sha256=hashlib.sha256(keys.numpy().tobytes()).hexdigest(),
                valid=list(valid),zero=list(zero),valid_candidates=total)


class PacketAudit:
    def __init__(self):
        self.matches=[];self.pairs=[];self.calls=dict(match=0,route=0,chain_complete=0,maintain_real=0)
    def reset(self):self.matches.clear();self.pairs.clear()
    def pair(self,layer,value,m,a):
        from .five_core_evaluation import _tensor_sha
        values=() if m is None or a is None else (m,a)
        self.pairs.append(dict(layer=layer,values=[_tensor_sha(v) for v in values],storages=[_tensor_storage(v) for v in values]))


class OriginalMathAudit:
    def __init__(self,native,record):self.native,self.record=native,record
    def __getattr__(self,name):return getattr(self.native,name)
    def match(self,layer,*args):
        value=self.native.match(layer,*args);self.record.calls['match']+=1
        self.record.matches.append(query_fingerprint(layer,value.keys,value.valid,value.zero,value.valid_candidates));return value
    def route(self,*args):
        value=self.native.route(*args);self.record.calls['route']+=1;return value


class ChainCallAudit:
    def __init__(self,native,record):self.native,self.record=native,record
    def __getattr__(self,name):return getattr(self.native,name)
    def chain_complete(self,*args):self.record.calls['chain_complete']+=1;return self.native.chain_complete(*args)
    def maintain_real(self,*args):self.record.calls['maintain_real']+=1;return self.native.maintain_real(*args)


@contextmanager
def original_audit(request,record):
    """Capture actual returned m/a, without a self->bound-method->self cycle."""
    from . import prefetch_multihop_core as core
    inner,first=request.inner,request.first_layer
    native_inner,native_first=inner.native,first.native
    original_pair=type(inner).match_pair;first_hop=core.first_hop
    require('match_pair' not in vars(inner),'Unexpected original request pair override')
    def pair(owner,layer,*args,**kwargs):
        value,m,a=original_pair(owner,layer,*args,**kwargs);record.pair(layer,value,m,a);return value,m,a
    def hop(owner,*args):
        value,m,a=first_hop(owner,*args);record.pair(1,value,m,a);return value,m,a
    inner.native=OriginalMathAudit(native_inner,record);first.native=OriginalMathAudit(native_first,record)
    inner.match_pair=partial(pair,weakref.proxy(inner))
    try:
        with patch.object(core,'first_hop',hop):yield
    finally:
        delattr(inner,'match_pair');inner.native,first.native=native_inner,native_first


def _tensor_storage(value):
    return (value.untyped_storage().data_ptr(),value.untyped_storage().nbytes(),value.storage_offset(),tuple(value.shape),str(value.dtype))


def _pair_references(request,layer,candidate):
    if candidate is None:return ()
    rid,u=candidate['request_id'],candidate['decode_step']
    if rid!=request.ref['id']:
        source=request.bank.records[rid];values=source['ffn'][u,layer-1],source['a'][u,layer]
    elif layer==1:values=request.first_layer.completed[u]['m0'],request.first_layer.completed[u]['a1']
    else:values=request.inner.completed[u]['ffn',layer-1],request.inner.completed[u]['a',layer]
    return values



def unpublished_rows_sha(request,packet):
    """Actual per-packet writes: never hash np.empty rows not yet published."""
    chain=hashlib.sha256();step=request.inner.step
    for layer in range(1,27):
        part=request.first_layer.online if layer==1 else request.inner.online[layer]
        for name in ('a','old'):
            for i,array in enumerate(part[name]):
                if i==0 and (step==0 or layer>packet):chain.update(b'unpublished_key_data')
                else:chain.update(array[step:step+1].tobytes())
        for name in ('value_a','value_m'):chain.update(part[name][step:step+1].tobytes())
    return chain.hexdigest()



def validate_candidates(request,path):
    step=request.inner.step
    for hop in path:
        choice=hop['candidate']
        if choice is None:continue
        rid,u=choice['request_id'],choice['decode_step']
        require(rid in request.bank.records and type(u) is int and 1<=u<request.bank.records[rid]['a'].shape[0],
                'Rolling candidate escaped original nonzero-Token coordinates')
        if rid==request.ref['id']:require(u<step,'Rolling candidate used uncommitted/current/future true Token')
        else:require(request.bank.records[rid]['document_group']!=request.ref['document_group'],
                     'Rolling candidate violated request/document-group exclusion')


def event_fingerprint(request,value,record,*,candidate):
    from .five_core_evaluation import _tensor_sha
    from .cpu_direct_lookahead_stage import _mask_sha
    path=[dict(hop) for hop in value['hop_records']];validate_candidates(request,path)
    states=list(value['intermediate_states'])+[value['state']]
    require(len(path)==len(states)==2,'D2 must retain both actual hop states')
    matches=record.matches if not candidate else [query_fingerprint(hop['layer'],keys,valid,zero,hop['valid_candidates'])
        for hop,keys,valid,zero in zip(path,value['hop_query_keys'],value['hop_query_valid'],value['hop_query_zero']) if hop['matched']]
    pairs=record.pairs if not candidate else [dict(layer=hop['layer'],values=[_tensor_sha(v) for v in values],storages=[_tensor_storage(v) for v in values])
        for hop,values in zip(path,value['hop_selected_values']) if hop['matched']]
    require([q['layer'] for q in matches]==[hop['layer'] for hop in path if hop['matched']],
            'Actual native query sequence differs from recorded rolling hops')
    require([p['layer'] for p in pairs]==[hop['layer'] for hop in path if hop['matched']],
            'Actual returned pair sequence differs from recorded rolling hops')
    actual_pairs={pair['layer']:pair for pair in pairs}
    for hop in path:
        if hop['matched']:
            wanted=_pair_references(request,hop['layer'],hop['candidate']);actual_pair=actual_pairs[hop['layer']]
            require(actual_pair['values']==[_tensor_sha(v) for v in wanted]
                and actual_pair['storages']==[_tensor_storage(v) for v in wanted],
                'Actual returned m/a differ from original paired historical source or borrowed storage')
    pairs=[{key:value for key,value in pair.items() if key!='storages'} for pair in pairs]
    masks=dict(normal=_mask_sha(request.inner,value['target_layer']))
    first=request.first_layer;part=first.online;limit=first.step
    digest_first=hashlib.sha256()
    for name in ('a','old'):
        for flag in part[name][1:]:digest_first.update(flag[:limit].tobytes())
    for name in ('value_a','value_m'):digest_first.update(part[name][:limit].tobytes())
    masks['source0_flags_sha256']=digest_first.hexdigest()
    return dict(target=value['target_layer'],source=value['source_layer'],distance=value['distance'],
        final_state=_tensor_sha(value['state']),ids=list(value['ids']),candidate=value['candidate'],
        fallback=value['fallback_reason'],intermediate_candidate=value['intermediate_candidate'],
        intermediate_fallback=value['intermediate_fallback_reason'],failed_hop=value['failed_hop'],
        hops=[dict(hop,score_hex=None if hop['score'] is None else float(hop['score']).hex()) for hop in path],
        hop_states=[_tensor_sha(v) for v in states],queries=matches,actual_pairs=pairs,masks=masks,
        current_online_rows_sha256=unpublished_rows_sha(request,value['source_layer']+1))


def compare_ledger(value,fingerprint,want):
    require(fingerprint['target']==want['target_layer'] and fingerprint['source']==want['source_layer']
        and fingerprint['distance']==want['distance'] and value['max_lead']==want['max_lead']==2
        and fingerprint['candidate']==want['candidate'] and fingerprint['fallback']==want['fallback_reason']
        and fingerprint['final_state']==want['predicted_state_sha256'] and fingerprint['ids']==want['predicted_experts']
        and fingerprint['intermediate_candidate']==want['intermediate_candidate']
        and fingerprint['intermediate_fallback']==want['intermediate_fallback_reason']
        and fingerprint['hop_states']==want['hop_state_sha256'] and fingerprint['failed_hop']==want['failed_hop']
        and [dict(h) for h in value['hop_records']]==want['hops'],
        'Actual original D2 no longer reproduces sealed per-hop candidates/scores/BF16states/ranked6')


def publication_sha(request,step):
    from .cpu_direct_lookahead_stage import _publication_sha
    first=request.first_layer;chain=hashlib.sha256();chain.update(_publication_sha(request.inner,step).encode())
    for name in ('a','old'):
        for i,value in enumerate(first.online[name]):
            chain.update(b'unpublished_decode0' if step==0 and i==0 else value[step:step+1].tobytes())
    for name in ('value_a','value_m'):chain.update(first.online[name][step:step+1].tobytes())
    chain.update(encode(dict(step=first.step,completed=len(first.completed),predicted=first.predicted)))
    return chain.hexdigest()


def _episode(history,current,lease,*,candidate,ledger=None,expected=None,expected_commits=None,emit=None):
    request=history.for_request(current,audit=True);reference=weakref.ref(request);audit=PacketAudit()
    native=None;metadata=None
    if candidate:
        native=request.native;wrapped=ChainCallAudit(native,audit)
        request.native=request.inner.native=request.first_layer.native=wrapped
        metadata=dict(before=request.metadata_summary())
    chain=hashlib.sha256();commits=[];count=0
    identity=digest(dict(coordinates=request.bank.coordinates,allowed=request.inner.allowed.tolist(),
                         first_allowed=request.first_layer.allowed.tolist(),id=request.ref['id']))
    manager=original_audit(request,audit) if not candidate else __import__('contextlib').nullcontext()
    try:
        with manager:
            for step in range(64):
                check_lease(lease);request.begin_token(step)
                for packet in range(1,27):
                    audit.reset()
                    if packet==1:
                        request.reveal('e',0,current['embeddings'][step]);request.reveal('a',0,current['a'][step,0])
                        z=current['embeddings'][step]+current['a'][step,0]
                    else:
                        request.reveal('ffn',packet-2,current['ffn'][step,packet-2]);request.reveal('a',packet-1,current['a'][step,packet-1])
                        z=current['router_residual'][step,packet-2]
                    values=list(request.advance(packet,z))
                    require(len(values)==(0 if packet==26 else 1),'D2 source delivery cardinality changed')
                    for value in values:
                        target=value['target_layer'];actual=event_fingerprint(request,value,audit,candidate=candidate)
                        if ledger is not None:compare_ledger(value,actual,ledger[step,target])
                        if expected is not None:require(actual==expected[step,target],f'Native D2 differs at {current["id"]}/{step}/{target}')
                        encoded=encode(dict(step=step,target=target,fingerprint=actual));chain.update(encoded)
                        if emit is not None:emit(encoded)
                        count+=1
                request.reveal('ffn',25,current['ffn'][step,25]);request.reveal('a',26,current['a'][step,26]);request.finish_token()
                committed=publication_sha(request,step)
                if expected_commits is not None:require(committed==expected_commits[step],'Native D2 changed actual two-bank true publication')
                commits.append(committed)
            if candidate:
                metadata['before_retirement']=request.metadata_summary()
                require(metadata['before_retirement']['rolling_total_published_handles']==64*54,
                        'Native rolling source registration must preserve54 true handles perToken')
            request.end_request()
            if candidate:
                metadata['after_retirement']=request.metadata_summary()
                require(metadata['after_retirement']['rolling_total_published_handles']==0
                    and metadata['after_retirement']['offline_tensor_handles']==0,'Retired native D2 kept raw true-value handles')
    finally:
        request.inner.current.clear();request.inner.completed.clear();request.first_layer.current.clear();request.first_layer.completed.clear()
        del request
    require(reference() is None,'CPU D2 request retained a reverse reference cycle')
    require(count==1600,'D2 episode did not cover every source0/ordinary target')
    actual=dict(audit.calls)
    if candidate:
        require(actual==dict(match=0,route=0,chain_complete=1600,maintain_real=64),'Actual D2 external entry counts differ')
        inside=metadata['before_retirement']
        actual.update(internal_match=inside['actual_audit_match_calls'],internal_route=inside['actual_audit_route_calls'])
        require(inside['actual_audit_chain_calls']==1600 and inside['actual_audit_maintenance_calls']==64,
                'Native actual call-site counters do not cover all chain/maintenance entries')
    return dict(events=count,identity_sha256=identity,fingerprint_sha256=chain.hexdigest(),commits=commits,
        commit_sha256=digest(commits),actual_calls=actual,native_metadata=metadata,request_references_retired=True)


def _ledger(rid):
    folder=QUALITY/'quality/d2';stem=rid.replace(':','_');marker=folder/'requests'/(stem+'.json')
    events=folder/'events'/(stem+'.jsonl.gz');summary=read_json(QUALITY/'quality/summary.json');receipt=read_json(marker)
    config=read_json(QUALITY/'quality/config.json')
    require(summary['passed'] and summary['request_receipts']['d2:'+rid]==sha_file(marker)
        and receipt['identity']==config['identity'] and receipt['request_id']==rid and receipt['max_lead']==2
        and receipt['passed'] and receipt['events']==1600 and receipt['d2_reference_checks']==1600
        and receipt['events_sha256']==sha_file(events),'Sealed original rolling D2 request ledger changed')
    with gzip.open(events,'rt') as stream:rows=[json.loads(line) for line in stream]
    result={(row['decode_step'],row['target_layer']):row for row in rows}
    require(len(result)==1600 and set(result)=={(t,l) for t in range(64) for l in TARGETS},'Old D2 ledger grid incomplete')
    return result


def _load_fingerprints(path):
    with gzip.open(path,'rt') as stream:rows=[json.loads(line) for line in stream]
    result={(row['step'],row['target']):row['fingerprint'] for row in rows}
    require(len(result)==1600,'Baseline D2 fingerprint grid incomplete');return result


def _quiet_request(history,current,lease,*,limit=64):
    before=time.perf_counter_ns();request=history.for_request(current,audit=False);setup_us=(time.perf_counter_ns()-before)/1000
    events=[];tokens=[];start=time.perf_counter_ns()
    try:
        for step in range(limit):
            check_lease(lease);t0=time.perf_counter_ns();request.begin_token(step)
            for packet in range(1,27):
                if packet==1:
                    request.reveal('e',0,current['embeddings'][step]);request.reveal('a',0,current['a'][step,0])
                    z=current['embeddings'][step]+current['a'][step,0]
                else:
                    request.reveal('ffn',packet-2,current['ffn'][step,packet-2]);request.reveal('a',packet-1,current['a'][step,packet-1])
                    z=current['router_residual'][step,packet-2]
                t1=time.perf_counter_ns();values=list(request.advance(packet,z))
                if values:events.append(time.perf_counter_ns()-t1)
            request.reveal('ffn',25,current['ffn'][step,25]);request.reveal('a',26,current['a'][step,26]);request.finish_token()
            tokens.append(time.perf_counter_ns()-t0)
        request.end_request();wall=time.perf_counter_ns()-start
    finally:
        request.inner.current.clear();request.inner.completed.clear();request.first_layer.current.clear();request.first_layer.completed.clear();del request
    require(len(events)==25*limit,'Quiet D2 omitted delivered predictions')
    return events,tokens,wall,setup_us


def _quiet(histories,records,lease,root,budget,ids):
    from .five_core_evaluation import load_request_record
    from .cpu_direct_lookahead_stage import _write_csv,_quantile
    from .prefetch_multihop_report import paired_interval
    by_id={r['id']:r for r in records};rows=[]
    for repeat in range(3):
        for index,rid in enumerate(ids):
            check_lease(lease);budget(256<<10);before=time.perf_counter_ns();current=load_request_record(by_id[rid]);load_ms=(time.perf_counter_ns()-before)/1e6
            order=METHODS if (repeat+index)%2==0 else tuple(reversed(METHODS))
            for method in order:
                before=time.perf_counter_ns();_quiet_request(histories[method],current,lease,limit=8);warmup_ms=(time.perf_counter_ns()-before)/1e6
                events,tokens,wall,setup_us=_quiet_request(histories[method],current,lease)
                rows.append(dict(request_id=rid,round=repeat,method=method,events=len(events),trajectory_load_ms=load_ms,
                    warmup_wall_ms=warmup_ms,request_initialization_us=setup_us,cpu_ready_mean_us=statistics.mean(events)/1000,
                    cpu_ready_p50_us=_quantile(events,.5)/1000,cpu_ready_p95_us=_quantile(events,.95)/1000,
                    token_wall_mean_ms=statistics.mean(tokens)/1e6,predictor_request_wall_ms=wall/1e6,
                    predictor_request_with_initialization_ms=wall/1e6+setup_us/1000))
            del current
    require(len(rows)==30,'D2 quiet requires fixed5×3×2 actual runs');path=Path(root)/'quiet.csv';_write_csv(path,rows)
    panels={};paired={};metrics=('cpu_ready_mean_us','token_wall_mean_ms','predictor_request_wall_ms','predictor_request_with_initialization_ms')
    for method in METHODS:
        panels[method]={key:statistics.mean(statistics.mean(row[key] for row in rows if row['method']==method and row['request_id']==rid) for rid in ids) for key in metrics}
    for key in metrics:
        values=[statistics.mean(row[key] for row in rows if row['method']=='rolling_native' and row['request_id']==rid)
            -statistics.mean(row[key] for row in rows if row['method']=='rolling_python' and row['request_id']==rid) for rid in ids]
        mean,low,high=paired_interval(values,seed=17,repeats=2000);paired[key]=dict(mean=mean,low=low,high=high,requests=5,bootstrap_repeats=2000,seed=17)
    return dict(passed=True,rows=30,rounds=3,request_ids=list(ids),panels=panels,native_minus_python=paired,
        csv_sha256=sha_file(path),scope='CPU-ready D2 replay only. Includes actual two-bank online maintenance; not model or prefetch latency.')


def run_cpu_twohop_complete(lease,*,root=ROOT,execution=EX,budget,benchmark_ids):
    import torch
    from . import cpu_twohop_complete as complete
    from .cpu_background_inputs import load_inputs
    from .cpu_klook_core import history_type
    from .first_layer_prefetch_core import FirstLayerHistory
    from .prefetch_multihop_core import MultiHopHistory
    from .prefetch_stable_cpu import compact_evidence,FiniteCallAudit
    from .cpu_finite_commit import installed
    from .cpu_direct_lookahead_stage import _default_finite,_inputs,_storage,_bank_sha,_truth_audit
    from .cpu_cache_hold_stage import _history_sha,_bytes_sha
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .five_core_evaluation import load_request_record
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1 and not torch.cuda.is_initialized(),
            'Fixed one-thread CPU2/4GiB CUDA-hidden runtime required')
    root,execution=Path(root),Path(execution);check_lease(lease);budget(4<<20);root.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();build=execution/'native';complete.verify_source()
    before=time.perf_counter();compiled=complete.build(build);compile_seconds=time.perf_counter()-before;module=complete.load(build)
    with patch.object(complete,'load',return_value=module):
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    require(tests.wasSuccessful() and not tests.skipped and tests.testsRun>0,'Actual D2 CPU contracts failed')
    records,_,binding,precision,prior=load_inputs(dict(model_path=str(MODEL),lease_path=lease));sidecars=_inputs(records)
    require(len(records)==50 and all(r['n_decode']==64 for r in records),'Expected original full50/64-token source traces')
    ids=tuple(benchmark_ids);require(len(ids)==len(set(ids))==5 and set(ids)<={r['id'] for r in records},'Invalid fixed5 quiet IDs')
    matcher,projection=compact_evidence(True);finite,finite_proof=_default_finite();gate=CpuGateBank.from_checkpoint(MODEL)
    before=time.perf_counter();base=history_type(1,6,native_module=matcher)(records,CpuGammaGate(gate),lease_path=lease)
    first=FirstLayerHistory(base);old=MultiHopHistory(base,first,max_lead=2);new=complete.make_history(old,module=module)
    setup_ms=(time.perf_counter()-before)*1000
    storage_before=_storage(base);raw_before=_history_sha(base);keys_before=_bank_sha(base)
    gate_before={f'{layer}:{name}':(_tensor_storage(value),_bytes_sha(value))
        for layer,(gamma,weight) in base.gate.layers.items() for name,value in (('gamma',gamma),('weight',weight))}
    first_arrays={f'{name}:{i}':(int(v.__array_interface__['data'][0]),v.nbytes,hashlib.sha256(v.tobytes()).hexdigest())
        for name,part in first.keys.items() for i,v in enumerate(part if isinstance(part,tuple) else (part,))}
    project=Path(__file__).resolve().parent.parent;sources={str(project/name):sha_file(project/name) for name in FILES}
    cfg=dict(sources=sources,source_binding=binding,precision=precision,prior=prior,sidecars=sidecars,projection=projection,
        finite=finite_proof,native_build_sha256=sha_file(build/'build.json'),benchmark_ids=ids,
        original_quality_config_sha256=sha_file(QUALITY/'quality/config.json'),new_history_inventory=new.inventory(),
        protocol='First all50 original rolling D2 against sealed ledger, then all50 native against actual baseline; no generation recollection')
    cfg['identity']=digest(cfg);config=root/'config.json'
    if config.exists():require(read_json(config)==json.loads(json.dumps(cfg)),'Frozen D2 CPU science configuration changed')
    else:atomic_json(config,cfg)
    finite_audit=FiniteCallAudit(finite);proofs={};totals={};bank_refs=dict(old=old.base,new=new.base)
    require(bank_refs['old'] is bank_refs['new'] and new.first is first,'Native D2 copied/replaced original banks')
    with torch.inference_mode(),installed(module=finite_audit,first_layer=True):
        for candidate,history in ((False,old),(True,new)):
            method=METHODS[int(candidate)];folder=root/method;folder.mkdir(parents=True,exist_ok=True);calls={};chain=hashlib.sha256()
            for descriptor in sorted(records,key=lambda row:row['id']):
                check_lease(lease);budget(256<<10);rid=descriptor['id'];stem=rid.replace(':','_');current=load_request_record(descriptor)
                _truth_audit(current);input_before={k:_bytes_sha(current[k]) for k in ('a','ffn','router_residual','embeddings')}
                baseline_path=root/METHODS[0]/(stem+'.jsonl.gz');marker=folder/(stem+'.json')
                if not candidate:
                    temporary=baseline_path.with_suffix('.gz.partial')
                    with temporary.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=6) as stream:
                        result=_episode(history,current,lease,candidate=False,ledger=_ledger(rid),emit=lambda row:stream.write(row+b'\n'))
                    temporary.replace(baseline_path)
                else:
                    expected=_load_fingerprints(baseline_path);baseline=read_json(root/METHODS[0]/(stem+'.json'))
                    require(baseline['passed'] and baseline['events_sha256']==sha_file(baseline_path),'Actual baseline event proof changed')
                    result=_episode(history,current,lease,candidate=True,expected=expected,expected_commits=baseline['result']['commits'])
                    require(result['fingerprint_sha256']==baseline['result']['fingerprint_sha256'],
                            'Native D2 aggregate event proof differs despite pairwise comparison')
                    require(result['actual_calls']['internal_match']==baseline['result']['actual_calls']['match']
                        and result['actual_calls']['internal_route']==baseline['result']['actual_calls']['route'],
                        'Actual native internal math call counts changed, including fallback paths')
                    del expected
                require({k:_bytes_sha(current[k]) for k in input_before}==input_before,'True replay input was overwritten')
                proof=dict(passed=True,identity=cfg['identity'],request_id=rid,result=result,true_input_sha256=input_before,
                    events_sha256=sha_file(baseline_path));atomic_json(marker,proof);proofs[f'{method}:{rid}']=sha_file(marker)
                for key,value in result['actual_calls'].items():calls[key]=calls.get(key,0)+value
                chain.update(result['fingerprint_sha256'].encode());del current
                print(json.dumps(dict(stage=method,requests=sum(k.startswith(method+':') for k in proofs),total=50)),flush=True)
            totals[method]=dict(actual_calls=calls,events=80000,source_state_sha256=chain.hexdigest())
            atomic_json(root/(method+'_complete.json'),dict(passed=True,identity=cfg['identity'],result=totals[method]))
        require(_storage(base)==storage_before and _history_sha(base)==raw_before and _bank_sha(base)==keys_before,
                'Original normal key/value content/storage changed')
        require(gate_before=={f'{layer}:{name}':(_tensor_storage(value),_bytes_sha(value))
            for layer,(gamma,weight) in base.gate.layers.items() for name,value in (('gamma',gamma),('weight',weight))},
            'Original shared Gate/gamma storage or bytes changed')
        require(first_arrays=={f'{name}:{i}':(int(v.__array_interface__['data'][0]),v.nbytes,hashlib.sha256(v.tobytes()).hexdigest())
            for name,part in first.keys.items() for i,v in enumerate(part if isinstance(part,tuple) else (part,))},
            'Original source0 key content/storage changed')
        require(finite_audit.calls==12600 and dict(finite_audit.vector_counts)=={50:6300,2:6300},
                'Both original two-bank finite commit paths were not actually exercised')
        result=dict(passed=True,identity=cfg['identity'],config_sha256=sha_file(config),tests=tests.testsRun,requests=50,
            events=80000,main_events=78750,cold_events=1250,request_receipts=proofs,actual_calls=totals,
            normal_and_source0_storage_unchanged=True,true_inputs_unchanged=True,sequential_requests=True,
            original_unique_storage_inventory=storage_before,original_first_bank_inventory=first_arrays,
            original_gate_inventory=gate_before,original_raw_sha256=raw_before,original_normal_keys_sha256=keys_before,
            actual_finite_calls=finite_audit.calls,actual_finite_vectors=dict(finite_audit.vector_counts),
            compile_seconds=compile_seconds,history_setup_ms=setup_ms,native_metadata=new.inventory(),
            baseline_verified_before_candidate=True,benchmark=None,cuda_initialized=False)
        atomic_json(root/'equivalence_complete.json',result);budget()
        with installed(module=finite,first_layer=True):result['benchmark']=_quiet(dict(zip(METHODS,(old,new))),records,lease,root,budget,ids)
    require(not torch.cuda.is_initialized() and all(sha_file(path)==wanted for path,wanted in sources.items()),
            'CPU D2 source identity or noCUDA contract changed')
    from .prefetch_residual_gpu import cpu_memory_after_request
    result.update(wall_seconds=time.perf_counter()-started,max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        final_cpu_memory=cpu_memory_after_request(),GPU_memory=None,GPU_memory_reason='CPU-only stage; CUDA never initialized',at=now())
    atomic_json(root/'complete.json',result);budget();return result
