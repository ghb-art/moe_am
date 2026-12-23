"""Fresh canonical-borrow test; common Event/native route/cost boundaries."""
from collections import Counter
from pathlib import Path

from .common import atomic_json,sha_file
from . import prefetch_multihop_report as old
from .prefetch_stable_report import aggregate,paired_results,_phase
from .prefetch_fair_report import service_values
from .prefetch_lossless_log import decode,SCHEMA
from .prefetch_first_complete_report import metadata_proof,quality

require=old.require
INPUT_METRICS=('d2h_native_submit_ms_per_token','d2h_native_wait_ms_per_token','d2h_prepare_ms_per_token',
               'event_setup_us','event_teardown_us')


def input_proof(raw,*,enabled):
    require(raw['method'] in ('event','canonical'),'D2H validation requires a predictor')
    inputs=raw['queue']['inputs'];steps=raw['decode_steps']
    require(inputs['d2h_packets']==26*steps and inputs['d2h_copy_calls']==inputs['d2h_logical_vectors']==53*steps
        and inputs['d2h_input_bytes']==217088*steps and inputs['d2h_direct_sources']
        and inputs['gpu_D2D_snapshot_copies']==0,'Original53-vector native source path changed')
    event=raw['candidate_optimization']['input_event']
    if not enabled:
        require(event is None and inputs.get('d2h_completion_wait') is None,'Event path leaked into stream baseline')
        return dict(event_setup_us=None,event_teardown_us=None)
    require(event['enabled'] and event['successful_wait']=='blocking_event' and event['CPU_ready_wait_preserved']
        and event['completion_blocking'] and not event['completion_timing'] and event['completion_events']==1
        and event['event_slot_capacity']==64*27 and event['new_tensor_payload_bytes']==event['new_streams']==0
        and event['setup_and_teardown_in_service_wall'] and event['actual_completion_handle']>0
        and event['one_initialization_per_worker'] and event['persistent_pool_completion']
        and event['actual_input_stream']==raw['actual_input_D2H_stream']
        and event['prepare_binding_verified'] and event['copier_type_verified'] and event['drained']
        and event['original_event_restored'] and event['original_copier_restored'],
        'Actual Event Copier/stream/handle/retirement proof is incomplete')
    require(inputs['d2h_completion_wait']=='blocking_event' and inputs['d2h_completion_events']==1
        and inputs['d2h_new_tensor_payload_bytes']==inputs['d2h_new_streams']==0
        and inputs['d2h_real_cpu_ready_wait'],'Actual actor did not retain required Event CPU-ready wait')
    return dict(event_setup_us=event['setup_wall_us'],event_teardown_us=event['teardown_wall_us'])


def canonical_proof(value,*,enabled,steps,audit):
    if not enabled:
        require(value is None,'Canonical borrowing leaked into the same-round Event reference');return
    require(value['enabled'] and value['changes_only']=='_borrow' and value['actual_binding_verified']
        and value['new_tensor_payload_bytes']==value['new_GPU_history_bytes']==0
        and value['new_history_keys'] is False and value['new_queue'] is False
        and value['drained'] and value['original_binding_restored'] and value['audit_only_probe'] is audit,
        'Actual canonical inherited binding or lifecycle differs')
    if audit:
        expected=dict(borrowed_reveal_vectors=52*steps,borrowed_residual_vectors=25*steps,
            noncontiguous_reveal_copies=0,noncontiguous_residual_copies=0,
            logical_view_reveal_copies=0,logical_view_residual_copies=0)
        require(value['audit_calls']==value['same_object_returns']==77*steps and value['input_counters']==expected,
                'Actual pinned inputs/real residual identity and original six counters failed')
    else:require(value['audit_calls'] is value['same_object_returns'] is value['input_counters'] is None,
                 'Per-borrow audit probe leaked into formal performance')


def collect(root,cfg,inputs,reference):
    from .prefetch_canonical_borrow import plan_for
    from .prefetch_canonical_borrow_runtime import default_modes
    from .prefetch_fused_grid_report import validate_request,_setup,_row
    from .prefetch_fair_runtime import request_plan
    fresh=old._read(cfg['pilot_manifest'],inputs);items=fresh['requests'];ids=fresh['request_ids'];plan=plan_for()
    require(sha_file(cfg['pilot_manifest'])==cfg['pilot_manifest_sha256'] and len(ids)==len(set(ids))==5
        and ids==[r['id'] for r in items],'Original five input manifest changed')
    methods={m['name']:m for m in plan['methods']};modes=default_modes(plan);stage=_phase(root,'pilot',cfg,inputs)
    require(stage['methods']==plan['methods'] and stage['request_ids']==ids and stage['rounds']==3
        and stage['slots']==310 and stage['resident_depth']==1,'Actual plan, residency or repeat scope differs')
    truth={r['id']:old._truth(r,inputs) for r in items};refs={rid:reference(1,rid) for rid in ids}
    resources=_setup(root,'pilot',1,inputs);rows=[];quality_rows=[];proofs=[];seen=set();order=[];kinds=Counter();prefill={};checks=0;events=[]
    for item in stage['outputs']:
        path=Path(item['path']);require(path.is_relative_to(root/'pilot') and sha_file(path)==item['sha256'],'Actual raw archive changed')
        packed=old._zipped(path,inputs);require(packed.get('schema')==SCHEMA,'Full lossless actual raw is required')
        raw=decode(packed);rid,name,kind=raw['id'],raw['method'],raw['grid_kind']
        require(rid in truth and name in methods and raw['grid_identity']==cfg['identity']
            and item['id']==rid and item['method']==name and item['kind']==kind,'Foreign/reused raw identity')
        marker=(kind,rid,name,raw['round']);require(marker not in seen,'Duplicate real request');seen.add(marker);order.append(marker)
        require(kind in ('smoke','warmup','timing') and raw['decode_steps']==(64 if kind=='timing' else 8)
            and raw['performance_comparison'] is (kind=='timing') and raw['profiling'] is None
            and raw['prefetch_readiness'] is None,'Diagnostic or partial output replaced formal timing')
        actual=raw['candidate_optimization'];extra={key:None for key in INPUT_METRICS}
        if name=='demand':require(actual is None,'Input prediction optimization changed demand LRU')
        else:
            require(actual['compact_projection'] and actual['finite_commit'] and actual['additional_GPU_history_storage_bytes']==0,
                    'Common exact CPU implementation differs')
            metadata_proof(actual['first_complete'],steps=raw['decode_steps'],audit=kind!='timing')
            ranked=actual['ranked_gate_smoke']
            if kind=='timing':require(ranked is None,'Ranked diagnostic computation leaked into formal runs')
            else:require(ranked['enabled'] and ranked['coverage_passed'] and ranked['calls']==25*raw['decode_steps']
                and ranked['additional_history_key_value_or_weight_storage_bytes']==0,'Exact original ranked full6 smoke failed')
            extra.update(input_proof(raw,enabled=True));copies=raw['queue']['inputs']
            canonical_proof(actual['canonical_borrow'],enabled=name=='canonical',steps=raw['decode_steps'],audit=kind!='timing')
            events.append(dict(kind=kind,proof=actual['input_event']))
            for name_in,key in (('d2h_native_inner_submit_ns','d2h_native_submit_ms_per_token'),
                    ('d2h_native_inner_wait_ns','d2h_native_wait_ms_per_token'),('d2h_prepare_wall_ns','d2h_prepare_ms_per_token')):
                extra[key]=copies[name_in]/raw['decode_steps']/1e6
            if kind!='timing':proofs.append(dict(id=rid,method=name,kind=kind,
                input_event=actual['input_event'],native_entry=actual['first_complete'],canonical_borrow=actual['canonical_borrow']))
        checks+=validate_request(raw,steps=raw['decode_steps'],method=methods[name],depth=1,
            reference=refs[rid] if name!='demand' else {},truth=truth[rid],audit=kind!='timing')
        sequence=[(r['layer'],r['expert']) for r in raw['transfers'] if r['phase']=='prefill']
        require(rid not in prefill or prefill[rid]==sequence,'Identical logical-cold prefill copy sequence changed');prefill[rid]=sequence
        policy=raw['cpu_memory_after_request']['gc_policy']
        require(policy['name']=='original_auto_all' and policy['automatic_gc_enabled'] is True
            and policy['forced_collection_per_request'] is False and policy['natural_gc_cost_included_in_wall']
            and policy['natural_gc_time_ms'] is None,'Old managed-GC raw is not comparable here')
        kinds[kind]+=1
        if kind=='timing':
            row=_row(raw,methods[name]);row.update(service_values(raw,managed=False));row.update(extra)
            rows.append(row)
            if name!='demand':quality_rows.extend(quality(raw))
    require(kinds==Counter(smoke=6,warmup=3,timing=45) and stage['formal_requests']==45,'All54 real requests are required')
    require(len(events)==36 and len({r['proof']['actual_completion_handle'] for r in events})==1
        and sum(r['proof']['initialization_this_scope'] for r in events)==1
        and events[0]['kind']=='smoke' and events[0]['proof']['initialization_this_scope'],
        'The same pool-owned Event must initialize once in smoke and persist across this worker')
    require(order==[(r['kind'],r['item']['id'],r['method']['name'],r['repeat']) for r in request_plan(plan,items)],
            'Frozen method/request/round rotation differs')
    maintenance=[]
    for path in sorted((root/'pilot/maintenance').glob('*.json')):
        value=old._read(path,inputs);gc=value['gc']
        require(value['passed'] and value['identity']==cfg['identity'] and value['gc_policy']=='original_auto_all'
            and gc['managed_by_method']==modes and gc['original_gc_enabled'] and gc['gc_state_restored']
            and not gc['diagnostic_only'] and gc['tail_maintenance'] is None and gc['request_maintenance_wall_ms_sum']==0
            and gc['initial_maintenance']['reason']=='common_post_warmup_initial_full_gc','Automatic-GC lifecycle changed')
        maintenance.append(value)
    require(maintenance,'Actual continuous/setup accounting missing')
    requests,summary=aggregate(rows,list(methods),ids,3)
    for record in requests:
        own=[r for r in rows if (r['id'],r['method'])==(record['id'],record['method'])]
        record.update({key:old._mean([r[key] for r in own]) for key in INPUT_METRICS})
    for record in summary:
        own=[r for r in requests if r['method']==record['method']]
        record.update({key:old._mean([r[key] for r in own]) for key in INPUT_METRICS})
    return dict(rows=rows,requests=requests,summary=summary,quality=quality_rows,proofs=proofs,
        resources=resources,maintenance=maintenance,ids=ids,reference_checks=checks)


def report():
    from .prefetch_canonical_borrow import ROOT,CANONICAL_CPU,budget,prediction_reference
    inputs={};cfg=old._configuration(ROOT,inputs)
    old._read(CANONICAL_CPU/'complete.json',inputs)
    require(inputs[str(CANONICAL_CPU/'complete.json')]==cfg['Canonical_CPU_complete_sha256'],'Canonical CPU equivalence/quiet proof changed')
    result=collect(ROOT,cfg,inputs,prediction_reference)
    pairs=[r for candidate,reference in (('event','demand'),('canonical','demand'),('canonical','event'))
        for r in paired_results(result['requests'],result['ids'],phase='pilot',candidate=candidate,reference=reference)]
    value=dict(passed=True,pilot_complete=True,objective_complete=False,stable_two_percent_achieved=False,
        identity=cfg['identity'],CPU_admission=cfg['Canonical_CPU_evidence'],performance=result['summary'],paired=pairs,resources=result['resources'],
        metadata_and_input_smokes=result['proofs'],maintenance=result['maintenance'],inputs=inputs,
        reference_checks=result['reference_checks'],
        caveats=['Every model timing is fresh; no old Event/system timing is used as a comparator.',
            'A successful Event path still waits for the same required input bytes before CPU use; no wait is dropped.',
            'One Event initializes in the first smoke and remains pool-owned throughout the worker. That initialization is retained in worker accounting; per-request scope setup and final synchronization remain in service costs.',
            'Both predictors use the same Event and native first_complete math. Only inherited _borrow returns the same canonical CPU object; payload/storage/values stay equal.',
            'D2H, CPU queues and model work overlap: do not sum included components to explain an end-to-end delta.',
            'All arms preserve original automatic GC. Explicit maintenance zero does not mean no natural GC pause.',
            'Event resources are not Tensor payload; GPU allocator and sampled process memory are retained separately.',
            'Canonical CPU admission uses Token/request intervals only. CPU-ready gain was unconfirmed, and CPU gains are not model gains.',
            'Borrow identity/count/counter probes run only in smoke; formal has no added per-borrow spy.',
            'Fixed5x3 is exploratory; no automatic confirmation and no stable2% claim.'])
    dest=ROOT/'report';budget(3<<20);dest.mkdir(parents=True,exist_ok=True)
    for filename,key in (('trials.csv','rows'),('by_request.csv','requests'),('summary.csv','summary'),('quality.csv','quality')):
        old._write(dest/filename,result[key])
    old._write(dest/'paired.csv',pairs);atomic_json(dest/'summary.json',value)
    lines=['DeepSeek canonical CPU借用：同轮真实系统小试','',
        '三组同自动GC/310槽/full50/提前一层/Top4；两预测组共用first_complete和同一blocking Event。','',
        '方法 | 请求ms | decode ms/Token | 服务ms | CPU-ready mean/P95 ms | 按需/预取复制',
        '--- | ---: | ---: | ---: | ---: | ---:']
    for r in result['summary']:
        ready='NA' if r['cpu_ready_ms_mean'] is None else '%.4f / %.4f'%(r['cpu_ready_ms_mean'],r['cpu_ready_ms_p95'])
        lines.append('%s | %.3f | %.6f | %.3f | %s | %.1f / %.1f'%(r['method'],r['request_ms'],
            r['decode_ms_per_token'],r['service_wall_ms'],ready,r['demand'],r['prefetch']))
    lines+=['','canonical−event仅对比CPU canonical借用；所有主差值使用请求内三轮均值、五请求等权和2000次请求bootstrap。',
        'D2H submit/wait/prepare包含关系及Event初始化/收尾见CSV，不能简单相加当作主模型额外时间。',
        '原候选、BF16预测状态、完整Top6、真实路由、生成和停止原因仍逐事件核验；预测完成终点仍为CPU拿到ID。',
        '这不是纯传输带宽基准，也没有从API调用数量直接推断争用原因。']
    (dest/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True,pilot_complete=True,objective_complete=False,automatic_confirmation=False,
                summary_sha256=sha_file(dest/'summary.json'))
