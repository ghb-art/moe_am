"""Read-only layout-aware grid selection and request-equal system reporting."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import hashlib
import math
import statistics
import struct

from .common import atomic_json,read_json,sha_file
from . import prefetch_multihop_report as old

CHECKPOINTS=('gate_pre_cpu_cutoff','native_ids_ready_before_demand')
STATUSES=('cached_ready','transfer_inflight','queued_or_missing','evicted_after_completed','unknown','nopred')
COPY_STATUSES=('ready','incomplete','lost','unknown')
EXTRA=('cpu_rss_bytes','cpu_pss_bytes','prefill_copies','all_physical_copies','all_copy_bytes')
QUALITY=Path('/opt/moe/data/results/deepseek_prefetch_multihop_v1/report/quality_reference.csv')
QUALITY_SHA256='9e7f99899107abd999dcfd3425bfe42d0dc4505c08c20c27baf670bf83684e08'
require=old.require


def validate_request(r,*,steps,method,depth,reference,truth,audit):
    """Actual routes/generation and forecast semantics, with truthful N slots."""
    from .prefetch_fused_grid_cache import slots
    from .prefetch_fused_grid_gpu import validate_forecasts
    lead,k=method['lead'],method['k']
    require(r['method']==method['name'] and r['decode_steps']==steps
        and r['resident_depth']==depth and r['resident_layers']==list(range(1,depth+1))
        and r['expert_slots']==slots(depth) and r['resident_layer1'] is True
        and r['cache_fast_enabled'] and r['demand_diagnostics_enabled'] is False
        and r['candidate_enabled'] is method['candidate'],'Actual layout/method identity differs')
    require(r['native_h2d_enabled'] and r['idempotent_transfer_finish']
        and r['native_residual_enabled'] is bool(lead),'Native H2D/fused real residual not installed')
    h2d=r['native_h2d']
    require(h2d['enabled'] and h2d['submissions']==len(r['transfers']) and h2d['copier_handles']==1
        and h2d['completion_event_count']==2 and h2d['new_GPU_or_pinned_storage_bytes']==0,
        'Actual physical H2D coverage differs')
    require(r['generated_token_ids']==truth['generated'][:steps+1]
        and r['stop_reason']==(truth['stop'] if steps==64 else 'max_new_tokens'),
        'Greedy generation or natural stopping changed')
    ids=r['native_expert_ids']
    require(len(ids)==steps and all(len(token)==26 and all(len(layer)==len(set(layer))==6
        and all(type(e) is int and 0<=e<64 for e in layer) for layer in token) for token in ids),
        'Actual native Top6 geometry differs')
    flat=[e for token in ids for layer in token for e in layer]
    raw=struct.pack('<'+'q'*len(flat),*flat)
    require(raw==truth['ids_bytes'][:steps*26*6*8] and hashlib.sha256(raw).hexdigest()==r['native_expert_sha256'],
        'Actual native I64 route bytes/SHA changed')
    visits=defaultdict(list)
    for row in r['demand_events']:
        require(row['phase']=='decode' and row.get('source')=='actual_native_gate_after_timing'
            and all(row.get(key) is None for key in ('state_before_acquire','acquire_wall_ns','prefetch_origin')),
            'Unmeasured demand/cache telemetry was fabricated')
        visits[row['step'],row['layer']].append(row['expert'])
    require(set(visits)=={(t,l) for t in range(steps) for l in range(1,27)}
        and all(len(v)==6 and set(v)==set(ids[t][l-1]) for (t,l),v in visits.items()),
        'Exported routed visits differ from actual native IDs')
    shared=r['shared_copy']
    require(shared['prepared_batches']==steps*26 and shared['prepared_leases']==steps*156
        and all(shared[key] for key in ('shared_computed_once','original_expert_order','original_final_addition')),
        'Native expert traversal or shared-branch arithmetic changed')
    copies=defaultdict(list)
    for row in r['transfers']:
        require(depth<row['layer']<=26 and row['kind'] in ('demand','prefetch')
            and row['phase'] in ('prefill','decode') and row['completion_event_count']==2
            and math.isfinite(row['gpu_stream_ms']) and row['gpu_stream_ms']>=0,
            'A resident expert was reloaded or physical-copy identity differs')
        if row['kind']=='prefetch':
            require(row['phase']=='decode','Prefill cannot prefetch')
            copies[row['step'],row['layer']].append(row)
        elif row['phase']=='decode':
            require(row['expert'] in ids[row['step']][row['layer']-1],'Demand copy outside native Top6')
    validate_forecasts(r,method,reference)
    expected=25*steps if audit and lead else 0
    require(r['audit_checks']==expected and r['native_residual_audit_calls']==(expected if expected else None),
        'Smoke did not execute/check native CPU residual and predicted states')
    if not lead:
        require(not copies,'LRU executed speculative copies');return 0
    inputs=r['queue']['inputs']
    require(inputs['d2h_packets']==26*steps and inputs['d2h_logical_vectors']==53*steps
        and inputs['d2h_input_bytes']==217088*steps,'Incremental real D2H changed')
    source_checks=(r['queue'].get('source_residual_checks') if lead>=2 else r['queue'].get('residual_audit_events'))
    require(source_checks==((26 if lead>=2 else 25)*steps if audit else 0),
        'Real source-state audit coverage differs')
    require(r['actual_input_D2H_stream']==r['stream_identities']['prediction_P']
        and r['light_producer_enabled'] is (lead==1),'Actual D2H/producer binding differs')
    prefill=r['serial_prefill']
    require(prefill['requests']==prefill['decode_transitions']==1
        and prefill['new_GPU_or_pinned_storage_bytes']==0 and prefill['native_cache_callbacks_unchanged'],
        'Existing predictor-free prefill specialization did not run')
    if lead>=2:
        first=r['queue']['first_inputs']
        require(first['packets']==steps and first['bytes']==12288*steps
            and r['source0_direct_inputs']['vectors_per_token']==56,'Genuine source0 coverage differs')
    predictions={(p['step'],p['layer']):p for p in r['prediction_events']}
    gates={(g['step'],g['target']):g for g in r['gate_events']}
    for key,value in predictions.items():
        require(value['enqueued_ns']<=value['worker_started_ns']<=value['cpu_result_ready_ns'],
            'Noncausal predictor timestamp')
        gate=gates[key]
        actual=[c['expert'] for c in sorted(copies.get(key,()),key=lambda c:c['submit_ns'])]
        started={int(e) for e,action in gate['actions'].items() if action=='started'}
        require(actual==[e for e in value['ids'] if e in started]
            and len(actual)==len(started)<=k and started<=set(value['ids'][:k]),
            'Physical copies changed score order or ranked-prefix membership')
        require(not actual if key[1]<=depth else True,'Resident prefix issued a prefetch')
    return len(predictions)


def aggregate(rows,methods,ids,rounds):
    requests,summary=old.aggregate_trials(rows,methods,ids,rounds)
    for target in requests:
        part=[r for r in rows if (r['id'],r['method'])==(target['id'],target['method'])]
        target.update({key:old._mean([r[key] for r in part]) for key in EXTRA})
    for target in summary:
        part=[r for r in requests if r['method']==target['method']]
        target.update({key:old._mean([r[key] for r in part]) for key in EXTRA})
    return requests,summary


def paired_results(requests,ids,methods,rounds,*,candidate_pairs=None):
    index={(r['id'],r['method']):r for r in requests}
    pairs=candidate_pairs if candidate_pairs is not None else [(m,'demand') for m in methods if m!='demand']
    rows=[]
    for candidate,reference in pairs:
        for metric in old.PAIRED_METRICS:
            mean,low,high=old.paired_interval([index[rid,candidate][metric]-index[rid,reference][metric] for rid in ids])
            rows.append(dict(candidate=candidate,reference=reference,metric=metric,difference=mean,
                low=low,high=high,requests=len(ids),repeats_within_request=rounds,bootstrap_repeats=2000,seed=17))
    return rows


def select_configuration(summaries):
    candidates=[r for r in summaries if r['lead']]
    require(len(candidates)==9 and {(r['lead'],r['k']) for r in candidates}==
        {(d,k) for d in (1,2,3) for k in (3,4,6)},'Selection needs all nine fused grid cells')
    ranking=sorted(candidates,key=lambda r:(r['request_ms'],r['decode_ms_per_token'],r['lead'],r['k']))
    chosen=ranking[0]
    return dict(depth=chosen['resident_depth'],lead=chosen['lead'],k=chosen['k'],method=chosen['method']),ranking


def _row(raw,method):
    row=old._trial_row(raw,method);memory=raw['cpu_memory_after_request']
    require(memory['scope']=='after_request_outside_timing','CPU memory sample boundary differs')
    for key in ('rss_bytes','pss_bytes'):
        require(memory[key] is None or type(memory[key]) is int and memory[key]>=0,'Invalid CPU memory sample')
    row.update(cpu_rss_bytes=memory['rss_bytes'],cpu_pss_bytes=memory['pss_bytes'],
        prefill_copies=sum(c['phase']=='prefill' for c in raw['transfers']),all_physical_copies=len(raw['transfers']),
        all_copy_bytes=len(raw['transfers'])*old.EXPERT_BYTES)
    return row


def _phase(root,phase,identity,inputs):
    from .speculating_experts import usable
    proof=old._read(root/'receipts'/(phase+'.json'),inputs)
    path=root/'phases'/(phase+'.json');stage=old._read(path,inputs)
    require(proof['passed'] and stage['passed'] and proof['identity']==stage['identity']==identity
        and proof['output_sha256']==sha_file(path) and usable(Path(proof['attempt']),phase.startswith('layout')
            or phase.startswith('profile') or phase=='candidate' and not stage['result'].get('skipped',False)),
        'Stage identity/normal exit/release is unverified: '+phase)
    return stage['result']


def _setup(root,phase,depth,inputs):
    from .prefetch_fused_grid_cache import memory_plan,slots,SLOT_BYTES
    setup=old._read(root/phase/'setup.json',inputs)
    initial=setup['resident_initialization']
    require(setup['resident_depth']==depth and setup['actual_slot_count']==slots(depth)
        and setup['actual_memory_plan']==vars(memory_plan(depth))
        and initial['experts']==64*depth and initial['bytes']==64*depth*SLOT_BYTES
        and initial['resident_layers']==list(range(1,depth+1)), 'Actual memory/resident initialization differs')
    require({(r['layer'],r['expert']) for r in initial['transfers']}==
        {(l,e) for l in range(1,depth+1) for e in range(64)} and len(initial['transfers'])==64*depth,
        'Resident experts were not initialized exactly once')
    memory=old._read(root/phase/'memory.json',inputs)
    require(memory['sampled_peak']<13_000_000_000,'Sampled GPU target exceeded')
    return dict(setup=setup,memory=memory)


def readiness_summary(raw,depth,k):
    """All targets and nonresident-only panels, without real-Top6 filtering."""
    observation=raw['prefetch_readiness'];steps=raw['decode_steps']
    require(observation['request_id']==raw['id'] and observation['steps']==steps and observation['k']==k
        and observation['synchronization_used'] is False and observation['actual_selection_used_for_classification'] is False,
        'Prefix readiness identity/wait/filter differs')
    checks={(c['checkpoint'],c['step'],c['layer']):c for c in observation['checkpoints']}
    expected={(cp,t,l) for cp in CHECKPOINTS for t in range(steps) for l in range(2,27)}
    require(len(checks)==len(observation['checkpoints']) and set(checks)==expected,'Incomplete/duplicate Gate checkpoints')
    predictions=defaultdict(list)
    for row in observation['predictions']:
        marker=row['checkpoint'],row['step'],row['layer']
        require(marker in expected and row['status'] in STATUSES and row['request_id']==raw['id'],'Invalid prefix expert state')
        predictions[marker].append(row)
    transfers={i:r for i,r in enumerate(raw['transfers']) if r['kind']=='prefetch'}
    require(len(transfers)==observation['actual_prefetch_copies'],'Physical prefetch denominator differs')
    copy_rows=defaultdict(list);seen=set()
    for row in observation['copies']:
        cp,index=row['checkpoint'],row['physical_copy_id'];marker=cp,row['step'],row['layer']
        require(marker in expected and (cp,index) not in seen and index in transfers
            and row['status'] in COPY_STATUSES,'Duplicate/foreign physical-copy snapshot')
        seen.add((cp,index));source=transfers[index]
        require(all(row[key]==source[key] for key in ('step','layer','expert','submit_ns')),
            'Physical-copy identity changed')
        copy_rows[marker].append(row)
    require(seen=={(cp,index) for cp in CHECKPOINTS for index in transfers},'Missing actual-copy checkpoint state')
    gates={(g['step'],g['target']):g for g in raw['gate_events']};events=[]
    for marker,check in checks.items():
        cp,step,layer=marker;rows=predictions[marker];counts=Counter(r['status'] for r in rows)
        require(len(rows)==k and sorted(r['rank'] for r in rows)==list(range(1,k+1))
            and check['k']==k and check['started_ns']<=check['finished_ns'],'Incomplete ranked-prefix snapshot')
        if check['prediction_present']:
            require(counts['nopred']==0 and [r['expert'] for r in sorted(rows,key=lambda r:r['rank'])]==
                gates[step,layer]['ranked_prediction_ids'][:k],'Snapshot changed forecast prefix or read future IDs')
        else:
            require(counts['nopred']==k and all(r['expert'] is None for r in rows),'Absent prediction was retroactively filled')
        require(check['all_prefix_ready'] is (counts['cached_ready']==k),'All-prefix-ready flag disagrees with states')
        require((set(check['actual_ids'])==set(raw['native_expert_ids'][step][layer-1])) if cp==CHECKPOINTS[1]
            else check['actual_ids'] is None,'Checkpoint does not match actual native-ID boundary')
        copy_counts=Counter(r['status'] for r in copy_rows[marker])
        events.append(dict(step=step,layer=layer,checkpoint=cp,all_ready=counts['cached_ready']==k,
            **{name:counts[name] for name in STATUSES},**{'copy_'+name:copy_counts[name] for name in COPY_STATUSES},
            snapshot_us=(check['finished_ns']-check['started_ns'])/1000))
    summaries=[]
    for cp in CHECKPOINTS:
        for scope in ('all_targets','nonresident_targets'):
            part=[r for r in events if r['checkpoint']==cp and (scope=='all_targets' or r['layer']>depth)]
            for segment in ('all','decode0','decode1plus'):
                own=[r for r in part if segment=='all' or (r['step']==0 if segment=='decode0' else r['step']>=1)]
                count=len(own)
                summaries.append(dict(request_id=raw['id'],resident_depth=depth,method=raw['method'],k=k,
                    checkpoint=cp,scope=scope,segment=segment,events=count,
                    all_prefix_ready=sum(r['all_ready'] for r in own),
                    all_prefix_ready_fraction=sum(r['all_ready'] for r in own)/count if count else None,
                    **{name:sum(r[name] for r in own) for name in STATUSES},
                    **{'copy_'+name:sum(r['copy_'+name] for r in own) for name in COPY_STATUSES},
                    snapshot_us_mean=old._mean([r['snapshot_us'] for r in own]),
                    snapshot_us_p95=old.quantile([r['snapshot_us'] for r in own],.95),
                    snapshot_us_max=max((r['snapshot_us'] for r in own),default=None),
                    diagnostic_requests=1,formal_performance=False))
    return summaries


def profile_rows(raw,phase,depth):
    """Reconcile bounded instrumented intervals; never add concurrent costs."""
    p=raw['profiling']
    require(p['passed'] and p['diagnostic_only'] and p['formal_performance'] is False
        and p['decode_steps']==8 and p['prediction_events']==200 and p['new_GPU_tensor_bytes']==0
        and p['added_diagnostic_CUDA_events']==16 and p['additive_cost_claim'] is False,
        'Independent profile boundary or resource scope differs')
    operations=p['operations'];summary=p['operation_summary'];rows=[]
    require(len({r['operation'] for r in summary})==len(summary),'Duplicate profile operation summary')
    for row in summary:
        own=[r for r in operations if r['operation']==row['operation']]
        values=[r['wall_ns']/1000 for r in own]
        require(own and row['calls']==len(own) and all(math.isfinite(v) and v>=0 for v in values)
            and math.isclose(row['mean_us'],statistics.mean(values),rel_tol=1e-10,abs_tol=1e-9)
            and math.isclose(row['sum_ms'],sum(values)/1000,rel_tol=1e-10,abs_tol=1e-9),
            'Profile summary differs from actual measured scalar intervals')
        rows.append(dict(phase=phase,resident_depth=depth,method=raw['method'],round=raw['round'],
            operation=row['operation'],calls=row['calls'],mean_us=row['mean_us'],p50_us=row['p50_us'],
            p95_us=row['p95_us'],max_us=row['max_us'],sum_ms=row['sum_ms'],
            exclusive_sum_ms=row['exclusive_sum_ms'],errors=row['errors'],
            inclusive_ms_per_decode_token=row['sum_ms']/8,
            formal_performance=False,can_add_to_critical_path=False))
    require({r['operation'] for r in operations}=={r['operation'] for r in summary},'Unreported profile operation')
    for operation in ('native_true_BF16_residual_accept_cpu','predicted_state_gamma_gate_top6_cpu',
                      'prediction_input_to_CPU_ID_ready_actual_actor'):
        require(next(r for r in rows if r['operation']==operation)['calls']==200,
            'Actual residual/predictor profiling interception was incomplete')
    brackets=p['model_stream_brackets']
    require(len(brackets)==8 and all(math.isfinite(r['elapsed_ms']) and r['elapsed_ms']>=0 for r in brackets),
        'Model stream bracket coverage is incomplete')
    return rows


def aggregate_profiles(rows):
    result=[]
    for depth,method,operation in sorted({(r['resident_depth'],r['method'],r['operation']) for r in rows}):
        own=[r for r in rows if (r['resident_depth'],r['method'],r['operation'])==(depth,method,operation)]
        require(len({r['round'] for r in own})==len(own),'Duplicate profile repeat')
        result.append(dict(resident_depth=depth,method=method,operation=operation,profile_rounds=len(own),
            mean_calls=statistics.mean(r['calls'] for r in own),
            mean_us=statistics.mean(r['mean_us'] for r in own),
            mean_event_p95_us=statistics.mean(r['p95_us'] for r in own),
            maximum_us=max(r['max_us'] for r in own),
            mean_inclusive_ms_per_decode_token=statistics.mean(r['inclusive_ms_per_decode_token'] for r in own),
            formal_performance=False,can_add_to_critical_path=False))
    return result


def _collect(root,phase,cfg,items,inputs,reference):
    stage=_phase(root,phase,cfg['identity'],inputs)
    if stage.get('skipped'):
        return dict(stage=stage,rows=[],requests=[],summary=[],paired=[],readiness=[],checks=0,resources=None)
    depth=stage['resident_depth'];methods=stage['methods'];names=[m['name'] for m in methods]
    parameters={m['name']:m for m in methods};ids=[r['id'] for r in items]
    truths={r['id']:old._truth(r,inputs) for r in items};refs={rid:reference(depth,rid) for rid in ids}
    resources=_setup(root,phase,depth,inputs)
    rows=[];readiness=[];profiles=[];seen=set();kinds=Counter();checks=0;prefill={}
    components=old._read(root/'candidate_plan.json',inputs) if phase=='candidate' else None
    for proof in stage['outputs']:
        path=Path(proof['path']);require(path.is_relative_to(root/phase) and sha_file(path)==proof['sha256'],
            'Committed request path or SHA changed')
        raw=old._zipped(path,inputs);rid,name,kind=raw['id'],raw['method'],raw['grid_kind']
        require(rid in truths and name in parameters and raw['grid_identity']==cfg['identity']
            and proof['id']==rid and proof['method']==name and proof['kind']==kind,
            'Foreign committed request')
        marker=kind,rid,name,raw['round'];require(marker not in seen,'Duplicate request record');seen.add(marker)
        steps=raw['decode_steps'];require(steps==(64 if kind in ('timing','diagnose') else 8),'Unexpected actual decode length')
        audit=kind in ('smoke','warmup')
        checks+=validate_request(raw,steps=steps,method=parameters[name],depth=depth,
            reference=refs[rid] if parameters[name]['lead'] else {},truth=truths[rid],audit=audit)
        require(raw['performance_comparison'] is (kind=='timing') and (raw['prefetch_readiness'] is None)==(kind!='diagnose'),
            'Profiling/readiness was mixed into formal performance')
        if components is not None:
            actual=raw['candidate_optimization']
            if parameters[name]['candidate']:
                require(isinstance(actual,dict) and actual['compact_projection'] is components['compact_projection']
                    and actual['additional_GPU_history_storage_bytes']==0,'Actual compact candidate component differs')
                light=actual['light_source0']
                require((isinstance(light,dict) and light['enabled'] is True and light['vectors_per_token']==56
                    and light['new_tensor_storage_bytes']==0) if components['light_source0'] else light is None,
                    'Actual source0 publication component differs')
            else:require(actual is None,'Candidate optimization leaked into the reference method')
        sequence=[(c['layer'],c['expert']) for c in raw['transfers'] if c['phase']=='prefill']
        if rid in prefill:require(prefill[rid]==sequence,'Same-layout cold prefill physical-copy sequence changed')
        else:prefill[rid]=sequence
        kinds[kind]+=1
        if kind=='timing':rows.append(_row(raw,parameters[name]))
        elif kind=='diagnose':readiness.extend(readiness_summary(raw,depth,parameters[name]['k']))
        elif kind=='profile':profiles.extend(profile_rows(raw,phase,depth))
    require(kinds['timing']==stage['formal_requests'],'Formal request count differs from committed plan')
    requests,summary=aggregate(rows,names,ids,stage['rounds']) if rows else ([],[])
    if phase.startswith('layout'):
        require(kinds==Counter(smoke=8,warmup=4,timing=80,diagnose=3) and stage['rounds']==4
            and len(names)==4,'Grid did not execute the complete paired layout scope')
        for rid in ids:
            positions=defaultdict(list)
            for repeat in range(4):
                own=sorted((r for r in rows if r['id']==rid and r['round']==repeat),key=lambda r:r['first_copy_submit_ns'])
                require(len(own)==4,'Incomplete four-arm repeat')
                for position,r in enumerate(own):positions[r['method']].append(position)
            require(all(sorted(v)==list(range(4)) for v in positions.values()),'Actual four-arm execution order is not balanced')
    elif phase.startswith('profile'):
        require(kinds==Counter(smoke=4,warmup=2,profile=6) and stage['rounds']==3,
            'Independent profile did not complete both methods and three8-decode repeats')
    for collection in (rows,requests,summary):
        for row in collection:
            method=parameters[row['method']]
            row.update(resident_depth=depth,expert_slots=resources['setup']['actual_slot_count'],
                lead=method['lead'],k=method['k'],sampled_phase_peak_bytes=resources['memory']['sampled_peak'])
    pairs=paired_results(requests,ids,names,stage['rounds']) if rows else []
    for row in pairs:row['resident_depth']=depth
    return dict(stage=stage,rows=rows,requests=requests,summary=summary,paired=pairs,
                readiness=readiness,profiles=profiles,checks=checks,resources=resources)


def _quality(inputs):
    require(sha_file(QUALITY)==QUALITY_SHA256,'Sealed50-request quality reference changed')
    inputs[str(QUALITY)]=QUALITY_SHA256
    with QUALITY.open(newline='') as stream:rows=list(csv.DictReader(stream))
    result={int(r['lead']):r for r in rows if int(r['lead']) in (1,2,3)}
    require(set(result)=={1,2,3} and all(r['scope']=='main_all_layers' and int(r['requests'])==50
        and int(r['events'])==78750 for r in result.values()),'Quality reference scope differs')
    return {lead:dict(recall_at_6=float(r['recall_at_6']),exact_match=float(r['exact_match']),
        selected_top3_precision=float(r['selected_top3_precision']) if r['selected_top3_precision'] else None,
        selected_top4_precision=float(r['selected_top4_precision']) if r['selected_top4_precision'] else None,
        scope='Reused sealed50-request main set, targets2..26; actual new smokes preserve the forecast') for lead,r in result.items()}


def _inputs(root,cfg,inputs):
    from .prefetch_fused_grid import CONFIRMATION
    fresh=old._read(CONFIRMATION,inputs)
    require(sha_file(CONFIRMATION)==cfg['confirmation_sha256'],'Frozen final-five manifest changed')
    ids=[r['id'] for r in fresh['requests']]
    require(ids==cfg['confirmation_request_ids'] and len(ids)==len(set(ids))==5,'The same final five requests are required')
    return fresh['requests']


def _write(path,rows):
    if rows:old._write(path,rows)


def select_grid():
    from .prefetch_fused_grid import ROOT,budget,prediction_reference
    inputs={};cfg=old._configuration(ROOT,inputs);items=_inputs(ROOT,cfg,inputs)
    results=[_collect(ROOT,f'layout{d}',cfg,items,inputs,prediction_reference) for d in (1,2,3)]
    summary=[row for result in results for row in result['summary']]
    selected,ranking=select_configuration(summary)
    value=dict(passed=True,identity=cfg['identity'],selected=selected,ranking=ranking,
        rule='Min request-equal complete request mean; exact tie min decode; exact tie smaller lead; exact tie smaller K',
        scope='Exploratory choice on the same fixed five requests; not independent confirmation',
        cache_and_lead_coupled=True,inputs=inputs,reference_checks=sum(r['checks'] for r in results))
    path=ROOT/'selection.json'
    if path.exists():require(read_json(path)==value,'Frozen grid selection changed')
    else:budget(128<<10);atomic_json(path,value)
    return value


selection=select_grid


def report():
    from .prefetch_fused_grid import ROOT,budget,prediction_reference
    inputs={};cfg=old._configuration(ROOT,inputs);items=_inputs(ROOT,cfg,inputs);ids=[r['id'] for r in items]
    chosen=old._read(ROOT/'selection.json',inputs)
    require(chosen['passed'] and chosen['identity']==cfg['identity'],'Grid selection is unsealed')
    results=[_collect(ROOT,f'layout{d}',cfg,items,inputs,prediction_reference) for d in (1,2,3)]
    all_rows=[row for r in results for row in r['rows']]
    requests=[row for r in results for row in r['requests']]
    summary=[row for r in results for row in r['summary']]
    paired=[row for r in results for row in r['paired']]
    readiness=[row for r in results for row in r['readiness']]
    selected,_=select_configuration(summary);require(selected==chosen['selected'],'Report changed the exploratory choice')
    quality=_quality(inputs)
    for row in summary:
        q=quality.get(row['lead'])
        row.update(recall_at_6=None if q is None else q['recall_at_6'],
            exact_match=None if q is None else q['exact_match'])
    cpu_path=ROOT/'cpu/complete.json';cpu=old._read(cpu_path,inputs)
    require(cpu['passed'] and cpu['cuda_initialized'] is False,'CPU optimization evidence failed')
    candidate_plan=old._read(ROOT/'candidate_plan.json',inputs)
    require(candidate_plan['passed'] and candidate_plan['identity']==cfg['identity']
        and candidate_plan['selection_sha256']==sha_file(ROOT/'selection.json')
        and candidate_plan['cpu_complete_sha256']==sha_file(cpu_path)
        and candidate_plan['depth']==selected['depth'],'Candidate plan is not bound to selection/CPU proof')
    candidate=_collect(ROOT,'candidate',cfg,items,inputs,prediction_reference)
    actual_candidate_components={k:candidate_plan[k] for k in ('compact_projection','light_source0')}
    require(all(type(v) is bool for v in actual_candidate_components.values()),'Candidate component flags must be explicit')
    candidate_pairs=[];adopt=False;candidate_reason=None
    if candidate_plan['enabled']:
        require(not candidate['stage'].get('skipped') and len(candidate['rows'])==45
            and candidate['stage']['rounds']==3 and {r['method'] for r in candidate['summary']}=={'demand','base','optimized'},
            'Enabled candidate did not complete all45 real timing requests')
        candidate_pairs=paired_results(candidate['requests'],ids,['demand','base','optimized'],3,
            candidate_pairs=[('optimized','base'),('optimized','demand'),('base','demand')])
        gains=[r for r in candidate_pairs if r['candidate']=='optimized' and r['reference']=='base'
               and r['metric'] in ('request_ms','decode_ms_per_token')]
        adopt=all(r['difference']<0 and r['high']<0 for r in gains) and len(gains)==2
        candidate_reason='Both complete-request and decode paired95%interval upper bounds below0' if adopt else 'No confirmed complete-request/decode benefit; retain the fused reference'
    else:
        require(candidate['stage'].get('skipped') is True,'Disabled optimization must be explicitly marked unmeasured')
        candidate_reason=candidate['stage'].get('reason') or 'CPU correctness or isolated benefit gate did not pass; no new system timing'
    profiles={};profile_events=[]
    for proof in sorted((ROOT/'receipts').glob('profile*.json')):
        phase=proof.stem;result=_collect(ROOT,phase,cfg,items,inputs,prediction_reference)
        profiles[phase]=dict(stage=result['stage'],resources=result['resources'],
                             reference_checks=result['checks'],performance_comparison=False)
        profile_events.extend(result['profiles'])
    profile_summary=aggregate_profiles(profile_events)
    destination=ROOT/'report';budget(1<<20)
    for name,data in (('grid_trials.csv',all_rows),('grid_by_request.csv',requests),('grid_summary.csv',summary),
                      ('grid_paired.csv',paired),('readiness_diagnostic.csv',readiness),
                      ('candidate_trials.csv',candidate['rows']),('candidate_by_request.csv',candidate['requests']),
                      ('candidate_summary.csv',candidate['summary']),('candidate_paired.csv',candidate_pairs)):
        _write(destination/name,data)
    _write(destination/'profile_events.csv',profile_events)
    _write(destination/'profile_summary.csv',profile_summary)
    atomic_json(destination/'setup_and_memory.json',dict(layouts={str(d):r['resources'] for d,r in zip((1,2,3),results)},
        candidate=candidate['resources'],profiles=profiles,
        CPU_RAM='Actual RSS/PSS sampled after requests; not online CPU peaks',
        GPU='Actual allocated/reserved trial fields and sampled per-worker peaks;13GB sampling is not instantaneous isolation',
        readiness='Separate one-request diagnostics only; resident-prefix and nonresident panels are separated'))
    payload=dict(passed=True,identity=cfg['identity'],selection=selected,quality_reference=quality,
        summary=summary,paired=paired,readiness=readiness,cpu_optimization=cpu,
        candidate_enabled=candidate_plan['enabled'],candidate_adopt=adopt,candidate_reason=candidate_reason,
        actual_candidate_components=actual_candidate_components,
        candidate_summary=candidate['summary'],candidate_paired=candidate_pairs,
        profile_phases=list(profiles),profile_operation_summary=profile_summary,
        original_generation_and_native_route_unchanged=True,
        actual_reference_checks=sum(r['checks'] for r in results)+candidate['checks']+
            sum(r['reference_checks'] for r in profiles.values()),
        scope='Same fixed5 GSM8K and overlapping50-history; no independent confirmation or cross-domain generalization',
        cache_and_lead_coupled=True)
    atomic_json(destination/'summary.json',payload)
    fmt=lambda v:'未测/不适用' if v is None else f'{v:.3f}'
    lines=['DeepSeek：CPU真实残差融合后的提前层数×Top-K与前层常驻对照','',
        '三种布局分别将前1/2/3个物理MoE层全部常驻，其余层保留原10/9槽：总310/364/418槽。物理第0层dense始终驻留。',
        '真实模型仍执行原生BF16 Gate和Top-6；预测Top6不变，K只控制分数前缀最多参与预取的专家数，不向后补位。',
        '各布局独立加载；同布局LRU与3个预测配置共用实际槽数、非专家权重、历史和原生H2D执行优化。全部预测组采用CPU真实残差融合。',
        '沿用最终6.243秒那一轮的同5题、每组4轮、4组轮换位置；旧6.243秒仅作历史参考，不混入本轮均值。',
        '提前层数和常驻前层数在本设计中同时变化，因此跨布局差值不能解释为纯提前层数或纯容量收益。', '',
        '常驻层数 | 方法 | 槽数 | Recall@6 | 完整集合命中 | 完整请求ms | decode ms/Token | 按需复制 | 预取复制 | 总复制 | CPU预测就绪ms | CPU排队ms']
    for r in summary:
        percent=lambda v:'不适用' if v is None else f'{100*v:.4f}%'
        lines.append(f"{r['resident_depth']} | {r['method']} | {r['expert_slots']} | {percent(r['recall_at_6'])} | {percent(r['exact_match'])} | {fmt(r['request_ms'])} | {fmt(r['decode_ms_per_token'])} | {fmt(r['demand'])} | {fmt(r['prefetch'])} | {fmt(r['copies'])} | {fmt(r['cpu_ready_ms_mean'])} | {fmt(r['cpu_queue_ms_mean'])}")
    lines+=['','Recall与完整命中率引用已封存50题、目标2–26主集；新真实smoke逐事件核对相同候选、回退、BF16预测状态和Top6，正式运行核对所有候选/回退/Top6及原生路由与生成。',
        'CPU-ready包含队列、真实输入完成等待/D2H和预测计算；各并发事件不可相加作为decode因果开销。',
        '',f"探索选择：{selected['method']}，前{selected['depth']}个MoE层常驻。按完整请求均值、decode、较小提前层数、较小K顺序处理严格并列。选择仍来自同一5题，不是独立确认。", '',
        '各配置相对同布局LRU的请求级配对差值（先每题平均4轮，再对5题等权；2000次bootstrap）：']
    for r in paired:
        if r['metric'] in ('request_ms','decode_ms_per_token'):
            lines.append(f"常驻{r['resident_depth']}层 {r['candidate']}−LRU {r['metric']}: {r['difference']:+.6f}，95%CI[{r['low']:+.6f},{r['high']:+.6f}]")
    lines+=['','独立就绪诊断：每个配置只使用固定首题425、64次decode；这些比例不是5题总体，也不混入正式性能。',
        '两时点分别为CPU提交Gate前钩子、真实Top6已交付CPU且首次按需加载之前。仅非阻塞查询完成事件，含已缓存专家，不按真实Top6选中情况过滤。',
        'readiness_diagnostic.csv分别给全25个目标层与非驻留目标层，避免前层全常驻的必然就绪掩盖后层搬运问题；缺预测和未知保留在分母。']
    for r in readiness:
        if r['scope']=='nonresident_targets' and r['segment']=='all':
            lines.append(f"{r['method']} {r['checkpoint']} 非驻留目标Top{r['k']}全就绪 {r['all_prefix_ready']}/{r['events']} = {r['all_prefix_ready_fraction']:.4%}")
    lines+=['','进一步CPU优化：'+candidate_reason,
        '候选实际组成：'+str(actual_candidate_components)+'；compact_projection表示查询投影临时对象准备优化，light_source0表示减少早期source0发布包装。两者分别启用，不因一个CPU候选失败而自动放弃另一个。',
        'CPU独立投影测试、逐事件一致性、算子/分配profile和是否进入真实系统比较的证据在cpu/complete.json；微基准不能替代完整请求时延。',
        '候选系统结果：'+('已在同布局LRU/原融合版本/新候选之间完成5题×3轮实际对照。' if candidate_plan['enabled'] else '未运行，不能填零或称已改善。')]
    for r in candidate_pairs:
        if r['metric'] in ('request_ms','decode_ms_per_token'):
            lines.append(f"{r['candidate']}−{r['reference']} {r['metric']}: {r['difference']:+.6f}，95%CI[{r['low']:+.6f},{r['high']:+.6f}]")
    lines+=['','独立短程耗时分解：提前2/3层、固定425题、每组3轮各8次decode，base与light交错。以下是带探针的CPU区间与计数，不能替代正式延迟。',
        '方法 | 提前层数 | 操作 | 平均调用数/8Token | 单次均值μs | 逐轮事件P95均值μs | 每Token累计包容时长ms']
    relevant=('source0_input_D2H_prepare_cpu','source0_D2H_submit','source0_D2H_wait',
        'input_D2H_prepare_cpu','native_D2H_submit','native_D2H_wait',
        'query_projection_normalization_search_select_cpu','predicted_state_gamma_gate_top6_cpu',
        'native_true_BF16_residual_accept_cpu','online_real_history_commit_cpu','source0_history_commit_cpu',
        'producer_packet_publish_cpu','prefetch_result_queue_publish_cpu','actual_expert_H2D_submit_cpu',
        'actual_expert_H2D_completion_wait_cpu','prefetch_worker_inflight_wait_cpu',
        'prediction_queue_wait_from_actual_actor','prediction_input_to_CPU_ID_ready_actual_actor')
    for r in profile_summary:
        if r['operation'] in relevant:
            lines.append(f"{r['method']} | {r['resident_depth']} | {r['operation']} | {r['mean_calls']:.2f} | {r['mean_us']:.3f} | {r['mean_event_p95_us']:.3f} | {r['mean_inclusive_ms_per_decode_token']:.6f}")
    for depth in (2,3):
        own=[r for r in profile_summary if r['resident_depth']==depth and r['method']=='base'
            and r['operation'] in relevant and r['operation'] not in
            ('prediction_input_to_CPU_ID_ready_actual_actor','prediction_queue_wait_from_actual_actor')]
        if own:
            top=sorted(own,key=lambda r:r['mean_inclusive_ms_per_decode_token'],reverse=True)[:3]
            lines.append(f"提前{depth}层base中较大的已测区间："+'；'.join(
                f"{r['operation']}={r['mean_inclusive_ms_per_decode_token']:.3f}ms/Token" for r in top)+'。这是重叠包容区间的排序，不是可相加的因果瓶颈占比。')
    lines+=['source0/native D2H计数区间会包含在prepare区间中；CPU worker和模型提交线程的区间也可能重叠，不能将分项相加冒充额外decode开销。',
        '模型CUDA Event括号覆盖真实流推进，也含CPU提交间隙与等待，不能解释为纯kernel计算时间。未校准CPU/GPU跨时钟重叠比例，不据此声称完全重叠。']
    lines+=['','内存和初始化：各布局实际MemoryPlan、唯一槽载荷、初始常驻专家搬运、建库/加载/预热、GPU采样峰值以及每请求allocated/reserved/CPU RSS/PSS在setup_and_memory.json和CSV保留。',
        '重新规划保留11GB allocator与2GB外部分配预留；KV按模型几何和最多512输入+65新Token计算，workspace是有历史实测依据的实验预留，并非任意输入的形式化上界。',
        '本轮只评价本机固定5题条件下的预测、搬运与完整请求效果，不扩展为任务准确率、全局最优或跨数据集泛化。']
    (destination/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    (ROOT/'REPRODUCE.txt').write_text('cd /opt/moe/project\npython3 -m moe_am.prefetch_fused_grid run\npython3 -m moe_am.prefetch_fused_grid status\n')
    outputs={str(p):sha_file(p) for p in destination.iterdir() if p.is_file()}
    outputs[str(ROOT/'REPRODUCE.txt')]=sha_file(ROOT/'REPRODUCE.txt')
    proof=dict(passed=True,identity=cfg['identity'],inputs=inputs,outputs=outputs,
        selection=selected,reference_checks=payload['actual_reference_checks'],candidate_adopt=adopt,
        native_generation_routes_unchanged=True,grid_formal_requests=240,candidate_formal_requests=len(candidate['rows']),
        profiles_separate=True,readiness_separate=True,cache_and_lead_coupled=True,resources=budget())
    atomic_json(ROOT/'independent_verification.json',proof)
    return dict(passed=True,verification_sha256=sha_file(ROOT/'independent_verification.json'),
        selected=selected,candidate_adopt=adopt,reference_checks=payload['actual_reference_checks'])
