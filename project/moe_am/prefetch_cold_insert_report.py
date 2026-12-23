"""Speculative cold insertion: same Event predictor, real request costs and cache retirement."""
from collections import Counter
from pathlib import Path

from .common import atomic_json,sha_file
from . import prefetch_multihop_report as old
from .prefetch_stable_report import aggregate,paired_results,_phase
from .prefetch_fair_report import service_values
from .prefetch_lossless_log import decode,SCHEMA
from .prefetch_first_complete_report import metadata_proof,quality
from .prefetch_input_event_report import input_proof as event_input_proof

require=old.require
INPUT_METRICS=('d2h_native_submit_ms_per_token','d2h_native_wait_ms_per_token','d2h_prepare_ms_per_token',
               'event_setup_us','event_teardown_us','cold_setup_us','cold_teardown_us')


def cold_proof(raw,*,enabled):
    proof=raw['candidate_optimization']['cold_insert']
    if not enabled:
        require(proof is None,'Cold insertion leaked into original Event baseline')
        return dict(cold_setup_us=None,cold_teardown_us=None)
    require(proof['policy']=='inherit_physical_slot_stamp_until_real_demand'
        and proof['metadata_lifetime']=='request' and proof['physical_slot_lifetime']=='engine'
        and proof['cache_metadata_instances_created']==1 and proof['retired_and_drained']
        and proof['original_exact_cache_type'] and proof['physical_slot_count']==310
        and proof['physical_slot_tuple_unchanged'] and proof['new_GPU_pinned_history_queue_bytes']==0
        and proof['setup_and_teardown_in_service_wall'] and not proof['formal_per_copy_diagnostic_probe']
        and proof['actual_engine_begin_alias_verified'] and proof['engine_begin_restored'],
        'Actual one-request cold insertion/physical-slot retirement is incomplete')
    cache=proof['cache_proof']
    require(cache['policy']==proof['policy'] and cache['layer_only']
        and cache['submission_AST_changed_conditions']==1 and cache['full_six_protection_unchanged']
        and cache['new_per_slot_metadata_bytes']==cache['new_GPU_pinned_history_queue_bytes']==0
        and cache['original_cache_type_and_slots_reused'] and cache['closed_at_exit']
        and cache['engine_request_retirement_verified'],
        'Cold replacement differs from the declared single speculative promotion condition')
    return dict(cold_setup_us=proof['setup_wall_us'],cold_teardown_us=proof['teardown_wall_us'])


def input_proof(raw):
    require(raw['method'] in ('event','cold'),'Cold trial requires actual Event predictors')
    # Role-only validation alias. The same sealed Event checks inspect every
    # actual handle/stream/byte/lifetime field; raw identity remains event/cold.
    return event_input_proof(dict(raw,method='event'),enabled=True)


def collect(root,cfg,inputs,reference):
    from .prefetch_cold_insert_bench import plan_for
    from .prefetch_cold_insert_runtime import default_modes
    from .prefetch_fused_grid_report import validate_request,_setup,_row
    from .prefetch_fair_runtime import request_plan
    fresh=old._read(cfg['pilot_manifest'],inputs);items=fresh['requests'];ids=fresh['request_ids'];plan=plan_for()
    require(sha_file(cfg['pilot_manifest'])==cfg['pilot_manifest_sha256'] and len(ids)==len(set(ids))==5
        and ids==[r['id'] for r in items],'Original five input manifest changed')
    methods={m['name']:m for m in plan['methods']};modes=default_modes(plan);stage=_phase(root,'pilot',cfg,inputs)
    require(stage['methods']==plan['methods'] and stage['request_ids']==ids and stage['rounds']==3
        and stage['slots']==310 and stage['resident_depth']==1 and stage['cold_prepare_calls']==1
        and stage['cold_prepare_wall_ms']>=0,'Actual plan, residency or one-time cold preparation differs')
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
            extra.update(input_proof(raw));extra.update(cold_proof(raw,enabled=name=='cold'));copies=raw['queue']['inputs']
            events.append(dict(kind=kind,proof=actual['input_event']))
            for name_in,key in (('d2h_native_inner_submit_ns','d2h_native_submit_ms_per_token'),
                    ('d2h_native_inner_wait_ns','d2h_native_wait_ms_per_token'),('d2h_prepare_wall_ns','d2h_prepare_ms_per_token')):
                extra[key]=copies[name_in]/raw['decode_steps']/1e6
            if kind!='timing':proofs.append(dict(id=rid,method=name,kind=kind,
                input_event=actual['input_event'],native_entry=actual['first_complete'],cold_insert=actual['cold_insert']))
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
    require(checks==49200,'Both actual predictors must reproduce all49200 smoke/warmup/formal CPU forecast references')
    requests,summary=aggregate(rows,list(methods),ids,3)
    for record in requests:
        own=[r for r in rows if (r['id'],r['method'])==(record['id'],record['method'])]
        record.update({key:old._mean([r[key] for r in own]) for key in INPUT_METRICS})
    for record in summary:
        own=[r for r in requests if r['method']==record['method']]
        record.update({key:old._mean([r[key] for r in own]) for key in INPUT_METRICS})
    return dict(rows=rows,requests=requests,summary=summary,quality=quality_rows,proofs=proofs,
        resources=resources,maintenance=maintenance,ids=ids,reference_checks=checks,
        cold_prepare_calls=stage['cold_prepare_calls'],cold_prepare_wall_ms=stage['cold_prepare_wall_ms'])


def report():
    from .prefetch_cold_insert_bench import ROOT,EVENT_CPU,budget,prediction_reference
    inputs={};cfg=old._configuration(ROOT,inputs)
    old._read(EVENT_CPU/'complete.json',inputs)
    require(inputs[str(EVENT_CPU/'complete.json')]==cfg['Event_CPU_complete_sha256'],'CPU extension/contracts proof changed')
    result=collect(ROOT,cfg,inputs,prediction_reference)
    pairs=[r for candidate,reference in (('event','demand'),('cold','demand'),('cold','event'))
        for r in paired_results(result['requests'],result['ids'],phase='pilot',candidate=candidate,reference=reference)]
    value=dict(passed=True,pilot_complete=True,objective_complete=False,stable_two_percent_achieved=False,
        identity=cfg['identity'],performance=result['summary'],paired=pairs,resources=result['resources'],
        metadata_and_input_smokes=result['proofs'],maintenance=result['maintenance'],inputs=inputs,
        reference_checks=result['reference_checks'],cold_prepare_calls=result['cold_prepare_calls'],
        cold_prepare_wall_ms=result['cold_prepare_wall_ms'],
        caveats=['Every timing is fresh; previous Event or LRU times are not this trial comparators.',
            'Cold insertion changes replacement-policy recency only. It cannot undo the immediate eviction needed to admit a new speculative expert.',
            'A speculative insertion inherits the destination slot touch stamp; actual demand keeps original promotion and full-six protection.',
            'One prepared function is built per worker; each cold request creates and retires exactly one original metadata instance over the same physical slots.',
            'Both predictors use the identical single-entry CPU mathematical path and mandatory blocking Event CPU-ready wait. Canonical borrow is not installed.',
            'One Event initializes once in smoke and is shared across36 actual Event/cold requests. Request setup/restoration and all native waits remain charged.',
            'Automatic GC is preserved in every arm; explicit request-maintenance zero is not evidence of no natural GC pauses.',
            'CPU-ready, D2H waits and model work overlap; do not sum them as attributable main-model delay.',
            'Fixed5x3 is exploratory. Candidate method quality/latency must be judged against same-run fair LRU, without automatic stable2% claim.'])
    dest=ROOT/'report';budget(3<<20);dest.mkdir(parents=True,exist_ok=True)
    for filename,key in (('trials.csv','rows'),('by_request.csv','requests'),('summary.csv','summary'),('quality.csv','quality')):
        old._write(dest/filename,result[key])
    old._write(dest/'paired.csv',pairs);atomic_json(dest/'summary.json',value)
    lines=['DeepSeek：原Event预取与推测冷插入小试','',
        '三组同默认自动GC/310槽/第1层常驻/full50/提前一层/Top4；两个预取组统一Event与first_complete。','',
        '方法 | 请求ms | decode ms/Token | 服务ms | CPU-ready mean/P95 ms | 按需/预取复制',
        '--- | ---: | ---: | ---: | ---: | ---:']
    for r in result['summary']:
        ready='NA' if r['cpu_ready_ms_mean'] is None else '%.4f / %.4f'%(r['cpu_ready_ms_mean'],r['cpu_ready_ms_p95'])
        lines.append('%s | %.3f | %.6f | %.3f | %s | %.1f / %.1f'%(r['method'],r['request_ms'],
            r['decode_ms_per_token'],r['service_wall_ms'],ready,r['demand'],r['prefetch']))
    lines+=['','cold−event只比较推测入槽时是否提升LRU时间戳；所有主差值使用请求内三轮均值、五请求等权和2000次请求bootstrap。',
        'D2H submit/wait/prepare及冷策略安装/退休均计入对应边界；不能简单相加当作主模型额外时间。',
        '原候选、BF16预测状态、完整Top6、真实路由、生成和停止原因仍逐事件核验；预测完成终点仍为CPU拿到ID。',
        '推测冷插入不会取消准入本身已发生的驱逐；仅改变之后的相对热度。没有预设它一定减少复制或提速。']
    (dest/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True,pilot_complete=True,objective_complete=False,automatic_confirmation=False,
                summary_sha256=sha_file(dest/'summary.json'))
