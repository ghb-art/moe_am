"""CPU-only ranked-quality supplement, reusing sealed two-hop match decisions.

No matching is rerun. For every event the two saved candidate pairs reconstruct
its BF16 state, then the SAME current ranked native CPU gamma router is called.
The saved state SHA, full Top6 and native label must agree before statistics.
"""
from pathlib import Path
import collections,csv,gzip,io,json,math,random,statistics,time
from .common import atomic_json,check_lease,digest,now,read_json,sha_file

REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
OLD=Path('/opt/moe/data/results/deepseek_cpu_twoahead_v1')
RESIDENT=Path('/opt/moe/data/results/deepseek_twoahead_resident_v1')
FIELDS=('recall_at_6','exact_match','selected_top3_precision','selected_top3_recall_at_6',
        'selected_top3_all_correct','fallback_rate')


def require(value,message):
    if not value:raise ValueError(message)


def source_location(target):
    require(type(target) is int and 2<=target<=26,'Target must be physical2..26')
    return target-2, None if target==2 else target-3


def candidate_coordinate(records,rid,step,candidate):
    require(rid in records and type(step) is int and 0<=step<64,'Invalid current event')
    require(isinstance(candidate,dict) and set(candidate)=={'request_id','decode_step'},'Invalid historical coordinate')
    other,u=candidate['request_id'],candidate['decode_step']
    require(other in records and type(u) is int and 1<=u<records[other]['n_decode'],'Invalid candidate token')
    if other==rid:require(u<step,'Online candidate reads current/future Token')
    else:require(records[other]['document_group']!=records[rid]['document_group'],'Same-source offline candidate')
    return other,u


def ledger_contract(row):
    source,_=source_location(row['target_layer'])
    require(row['source_layer']==source and row['distance']==2,'Old event is not a genuine two-hop event')
    middle,reason=row['intermediate_candidate'],row['intermediate_fallback_reason']
    final,fallback=row['cpu_candidate'],row['cpu_fallback']
    if middle is None:
        require(reason is not None and final is None and fallback=='first_hop_'+str(reason),'First-hop fallback ledger differs')
    else:
        require(reason is None,'Successful first hop records a fallback')
        require((final is None)==(fallback is not None),'Second-hop candidate/fallback ledger differs')


def quality_metrics(ranked,truth,fallback):
    require(len(ranked)==6 and len(set(ranked))==6 and len(truth)==6 and len(set(truth))==6,'Expected full Top6 sets')
    t=set(truth);n6=len(set(ranked)&t);n3=len(set(ranked[:3])&t)
    return dict(recall_at_6=n6/6,exact_match=float(set(ranked)==t),selected_top3_precision=n3/3,
        selected_top3_recall_at_6=n3/6,selected_top3_all_correct=float(n3==3),fallback_rate=float(fallback is not None))


def reconstruct_state(records,current,row):
    """Only legal true source z plus historical paired values enter the state."""
    import torch
    ledger_contract(row)
    rid,t,ell=row['request_id'],row['decode_step'],row['target_layer']
    require(current['id']==rid and type(t) is int and 0<=t<64,'Current trajectory identity differs')
    _,index=source_location(ell)
    seed=(current['embeddings'][t]+current['a'][t,0] if index is None else current['router_residual'][t,index])
    require(seed.device.type=='cpu' and seed.dtype==torch.bfloat16 and seed.numel()==2048,'Expected native CPU BF16 source residual')
    def hop(z,candidate,target):
        if candidate is None:return z
        other,u=candidate_coordinate(records,rid,t,candidate);source=records[other]
        m,a=source['ffn'][u,target-1],source['a'][u,target]
        require(m.device.type==a.device.type=='cpu' and m.dtype==a.dtype==torch.bfloat16
            and m.numel()==a.numel()==2048,'Expected paired native BF16 historical values')
        # Separate BF16 updates, no reassociation or cast through FP32.
        result=(z+m)+a
        require(bool(torch.isfinite(result).all()),'Successful saved candidate now composes nonfinite state')
        return result
    middle=hop(seed,row['intermediate_candidate'],ell-1)
    return hop(middle,row['cpu_candidate'],ell)


def _ranked_router(bank):
    import numpy as np
    from .cpu_native_core import numpy_blas_provider
    from .oneahead_top3_policy import load
    module=load();router=module.Matcher(*numpy_blas_provider(),6)
    # Route-only construction: zero candidate rows, no GEMV/matching calls.
    keys=np.empty((0,64),dtype=np.float32);mask=np.empty(0,dtype=np.bool_)
    area=(keys,keys,mask,mask,mask,mask,mask)
    for ell in range(2,27):
        gamma,weight=bank.layers[ell];router.add_layer(ell,gamma,weight,area,area)
    return router


def _rows(rid,old_summary,inputs):
    from .gamma_async_accuracy import request_key
    from .cpu_twoahead_accuracy import _read_rows
    folder=OLD/'accuracy/requests'/request_key(rid);marker=folder/'complete.json'
    require(sha_file(marker)==old_summary['request_receipts'][rid],'Old request receipt differs')
    rows=_read_rows(folder,old_summary['identity'],rid);require(rows is not None,'Old two-hop events missing')
    replacement=RESIDENT/'accuracy/new_layer2'/(rid.replace(':','_')+'.json.gz')
    with gzip.open(replacement,'rt') as f:new=json.load(f)
    require(len(new)==64 and {r['decode_step'] for r in new}==set(range(64)),'New source0 target2 grid missing')
    repl={r['decode_step']:r for r in new};combined=[]
    for row in rows:
        if row['target_layer']==2:
            updated=repl[row['decode_step']]
            require(updated['request_id']==rid and updated['target_layer']==2 and set(updated['truth_ids'])==set(row['truth_ids']),
                'Source0 target2 replacement identity differs')
            row=updated
        combined.append(row)
    require(len(combined)==1600 and {(r['decode_step'],r['target_layer']) for r in combined}=={(t,l) for t in range(64) for l in range(2,27)},'Combined source event grid differs')
    for p in (marker,folder/'events.jsonl.gz',replacement):inputs[str(p)]=sha_file(p)
    return sorted(combined,key=lambda r:(r['decode_step'],r['target_layer']))


def _write(path,rows):
    require(bool(rows),'Missing quality rows')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def _event_writer(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=path.open('wb');compressed=gzip.GzipFile(filename='',fileobj=raw,mode='wb',compresslevel=6,mtime=0)
    return raw,io.TextIOWrapper(compressed,encoding='utf-8')


def _summarize(request_layers,scope,layers):
    selected=[r for r in request_layers if r['scope']==scope and r['target_layer'] in layers]
    ids=sorted({r['request_id'] for r in selected});require(len(ids)==50,'Missing request in quality summary')
    per_request={rid:{name:statistics.mean(r[name] for r in selected if r['request_id']==rid) for name in FIELDS} for rid in ids}
    rng=random.Random(17);draws=[[rng.randrange(50) for _ in range(50)] for _ in range(2000)]
    result=dict(scope=scope,target_layers=list(layers),requests=50,events=sum(r['events'] for r in selected),
        weighting='within-request layer equal, then request equal',bootstrap_seed=17,bootstrap_repeats=2000)
    for name in FIELDS:
        values=[per_request[rid][name] for rid in ids]
        boot=sorted(statistics.mean(values[i] for i in draw) for draw in draws)
        result[name]=statistics.mean(values);result[name+'_95ci']=[boot[49],boot[1949]]
    return result


def run(lease):
    from .prefetch_twohop_bench import ROOT,MODEL,budget,config
    import torch
    from .cpu_background_inputs import load_inputs
    from .five_core_evaluation import load_request_record,_tensor_sha
    from .local_single_cpu_core import CpuGateBank
    from .noextra_precision import settings
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1 and not torch.cuda.is_initialized(),
        'Quality requires fixed CPU-only one-thread runtime')
    started=time.monotonic();check_lease(lease);budget(16<<20);frozen=config();out=ROOT/'quality'
    old_summary=read_json(OLD/'accuracy/summary.json');resident_summary=read_json(RESIDENT/'accuracy/summary.json')
    require(old_summary['passed'] and old_summary['events']==80000 and old_summary['requests']==50,'Old full two-hop ledger incomplete')
    require(resident_summary['passed'] and resident_summary['new_target2_events']==3200
        and resident_summary['reused_layers3_26_events']==76800,'Genuine source0 target2 ledger incomplete')
    records,_,binding,precision,prior=load_inputs(dict(model_path=str(MODEL),lease_path=lease))
    require(len(records)==50 and all(r['n_decode']==64 for r in records),'Expected one copy of50 complete histories')
    records_by_id={r['id']:r for r in records};bank=CpuGateBank.from_checkpoint(MODEL);router=_ranked_router(bank)
    inputs={};references={}
    for p in (OLD/'accuracy/summary.json',OLD/'accuracy/config.json',RESIDENT/'accuracy/summary.json',RESIDENT/'config.json',RESIDENT/'final_complete.json'):
        inputs[str(p)]=sha_file(p)
    for r in records:
        references[r['id']]=_rows(r['id'],old_summary,inputs)
        inputs[r['trace_file']]=r['trace_sha256'];inputs[r['sidecar_file']]=sha_file(r['sidecar_file'])
    src={str(Path(__file__).with_name(name)):sha_file(Path(__file__).with_name(name)) for name in
        ('prefetch_twohop_quality.py','cpu_twoahead_core.py','twoahead_resident_core.py','cpu_klook_kernel.cpp',
         'oneahead_top3_kernel.cpp','oneahead_top3_policy.py','local_single_cpu_core.py','cpu_background_inputs.py')}
    from .oneahead_top3_policy import BUILD as RANKED_BUILD
    ranked_build=read_json(RANKED_BUILD/'build.json')
    cfg=dict(parent_identity=frozen['identity'],ranked_router_build_sha256=sha_file(RANKED_BUILD/'build.json'),
        ranked_router_extension_sha256=ranked_build['sha256'],model_revision=REVISION,model_path=str(MODEL),source_hashes=src,
        source_inputs=inputs,model_input_binding=binding,precision=precision,precision_settings=settings(),
        queries_replayed=False,matching_calls=0,history_copies=1,router='current ranked native CPU C++ gamma-only, final single-event shape',
        events=80000,main_events=78750,cold_events=1250,seed=17)
    cfg['identity']=digest(cfg);path=out/'config.json'
    if path.exists():require(read_json(path)==cfg,'Frozen quality inputs/config differ')
    else:atomic_json(path,cfg)
    request_layers=[];event_receipts={};state_checks=top6_checks=truth_checks=0
    with torch.inference_mode():
        for rid in sorted(records_by_id):
            check_lease(lease);budget(128<<10)
            marker=out/'requests'/(rid.replace(':','_')+'.json');events=out/'events'/(rid.replace(':','_')+'.jsonl.gz')
            if marker.exists():
                receipt=read_json(marker)
                require(receipt['passed'] and receipt['identity']==cfg['identity'] and receipt['events']==1600
                    and receipt['request_id']==rid and receipt['events_sha256']==sha_file(events)
                    and all(receipt[k]==1600 for k in ('state_sha_checks','top6_set_checks','native_truth_checks')),
                    'Resumed quality request differs')
                require(len(receipt['request_layer_rows'])==50 and
                    {(r['scope'],r['target_layer'],r['events']) for r in receipt['request_layer_rows']}==
                    {(scope,l,n) for scope,n in (('main',63),('cold_start',1)) for l in range(2,27)},
                    'Resumed quality layer coverage differs')
                request_layers.extend(receipt['request_layer_rows']);state_checks+=1600;top6_checks+=1600;truth_checks+=1600
                event_receipts[rid]=sha_file(marker);continue
            current=load_request_record(records_by_id[rid]);z0=current['embeddings']+current['a'][:,0]
            require(torch.equal(((z0+current['ffn'][:,0])+current['a'][:,1]).view(torch.int16),
                current['router_residual'][:,0].view(torch.int16)),'Dense0 native BF16 residual identity differs')
            buckets=collections.defaultdict(list);partial=events.with_suffix(events.suffix+'.partial');raw,text=_event_writer(partial)
            try:
                for count,row in enumerate(references[rid]):
                    if count%128==0:check_lease(lease)
                    state=reconstruct_state(records_by_id,current,row);state_sha=_tensor_sha(state)
                    require(state_sha==row['cpu_state_sha256'],'Reconstructed two-hop BF16 state differs from sealed event')
                    ell,t=row['target_layer'],row['decode_step'];routed,ranked,finite=router.route(ell,state,state,state,False)
                    ids=ranked.tolist();require(finite and _tensor_sha(routed)==state_sha,'Native ranked router altered the supplied state')
                    require(set(ids)==set(row['cpu_ids']),'FullTop6 differs from old CPU two-hop reference')
                    truth=current['expert_ids'][t,ell-1].tolist();require(set(truth)==set(row['truth_ids']),'True native label differs')
                    scope='cold_start' if t==0 else 'main';metrics=quality_metrics(ids,truth,row['cpu_fallback'])
                    buckets[scope,ell].append(metrics);state_checks+=1;top6_checks+=1;truth_checks+=1
                    value=dict(request_id=rid,decode_step=t,target_layer=ell,scope=scope,
                        predicted_experts=ids,selected_top3=ids[:3],truth_ids=truth,predicted_state_sha256=state_sha,
                        candidate=row['cpu_candidate'],fallback_reason=row['cpu_fallback'],
                        intermediate_candidate=row['intermediate_candidate'],intermediate_fallback_reason=row['intermediate_fallback_reason'])
                    text.write(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n')
            finally:text.close();raw.close()
            partial.replace(events)
            own=[]
            for (scope,ell),values in sorted(buckets.items()):
                own.append(dict(request_id=rid,scope=scope,target_layer=ell,events=len(values),
                    **{name:statistics.mean(v[name] for v in values) for name in FIELDS}))
            require(len(own)==50,'Missing cold/main layer panel')
            request_layers.extend(own)
            atomic_json(marker,dict(passed=True,identity=cfg['identity'],request_id=rid,events=1600,
                state_sha_checks=1600,top6_set_checks=1600,native_truth_checks=1600,events_sha256=sha_file(events),request_layer_rows=own))
            event_receipts[rid]=sha_file(marker);del current
            print(json.dumps(dict(stage='twohop_ranked_quality',requests=len(event_receipts),total=50)),flush=True)
    require(state_checks==top6_checks==truth_checks==80000 and len(event_receipts)==50,'Quality reconstruction incomplete')
    panels={name:_summarize(request_layers,scope,list(layers)) for name,scope,layers in
        [('main','main',range(2,27)),('cold','cold_start',range(2,27)),('main_layer2','main',[2]),('main_layers3_26','main',range(3,27))]}
    for name,old_name in (('main','main'),('cold','cold'),('main_layer2','main_layer2'),('main_layers3_26','main_layers3_26')):
        require(abs(panels[name]['recall_at_6']-resident_summary['results'][old_name]['twoahead_recall'])<1e-13
            and abs(panels[name]['exact_match']-resident_summary['results'][old_name]['twoahead_exact'])<1e-13,'Old two-hop full6 quality summary did not reproduce')
    layers=[];requests=[]
    for scope in ('main','cold_start'):
        for ell in range(2,27):
            part=[r for r in request_layers if r['scope']==scope and r['target_layer']==ell]
            require(len(part)==50,'Per-layer request coverage differs')
            layers.append(dict(scope=scope,target_layer=ell,requests=50,events=sum(r['events'] for r in part),
                **{name:statistics.mean(r[name] for r in part) for name in FIELDS}))
        for rid in sorted(records_by_id):
            part=[r for r in request_layers if r['scope']==scope and r['request_id']==rid]
            requests.append(dict(request_id=rid,scope=scope,target_layers=25,events=sum(r['events'] for r in part),
                **{name:statistics.mean(r[name] for r in part) for name in FIELDS}))
    _write(out/'by_request_layer.csv',request_layers);_write(out/'by_layer.csv',layers);_write(out/'by_request.csv',requests)
    require(not torch.cuda.is_initialized(),'CPU quality initialized CUDA')
    result=dict(passed=True,identity=cfg['identity'],events=80000,main_events=78750,cold_events=1250,
        state_sha_checks=state_checks,full_top6_set_checks=top6_checks,native_truth_checks=truth_checks,
        request_receipts=event_receipts,panels=panels,matching_calls=0,cuda_initialized=False,
        config_sha256=sha_file(out/'config.json'),wall_seconds=time.monotonic()-started,
        scope='Ranked-quality CPU supplement only; saved matching ledger is reused, not newly selected; no system timing or prefetch measured')
    atomic_json(out/'summary.json',result);return result
