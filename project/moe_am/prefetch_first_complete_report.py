"""Read back fresh automatic-GC raw outputs; never infer GPU gain from CPU."""
from collections import Counter,defaultdict
from pathlib import Path
import statistics

from .common import atomic_json,sha_file
from . import prefetch_multihop_report as old
from .prefetch_stable_report import aggregate,paired_results,_phase
from .prefetch_fair_report import service_values
from .prefetch_lossless_log import decode,SCHEMA

require=old.require


def metadata_proof(actual,*,steps,audit):
    require(actual['enabled'] and actual['prediction_ids']==6 and actual['prefetch_prefix']==4
        and actual['requests']==actual['retired_requests']==1 and actual['drained']
        and actual['additional_GPU_history_storage_bytes']==actual['additional_tensor_payload_bytes']==0,
        'Genuine one-entry full6 predictor/drain differs')
    inv=actual['inventory']
    require(inv['history_shared'] and inv['original_records']==50 and inv['layers']==25
        and inv['online_capacity']==64 and inv['online_handle_capacity']==3328
        and inv['added_tensor_payload_bytes']==inv['added_gpu_storage_bytes']==0
        and inv['no_current_future_value_registration'],'Complete-first changed history or exposed future values')
    if not audit:
        require(actual['actual_native_calls'] is None and actual['metadata'] is None,
                'Correctness counters/metadata sampler leaked into formal timing');return
    require(actual['actual_native_calls']==25*steps,'Actual native call coverage differs')
    data=actual['metadata'];before=data['before'];full=data['before_retirement'];retired=data['after_retirement']
    require(before['published_tokens']==before['online_tensor_handles']==0
        and full['published_tokens']==steps and full['online_tensor_handles']==steps*52
        and retired['online_tensor_handles']==retired['offline_tensor_handles']==0,
        'Real completed-token handles or final native retirement differ')
    for value in (before,full,retired):
        require(value['new_tensor_payload_bytes']==value['new_gpu_storage_bytes']==0
            and value['online_handle_capacity']==3328 and value['native_metadata_capacity_bytes']>0
            and value['metadata_bytes_are_estimate_not_rss_peak'],
            'Native CPU metadata or payload inventory is missing')


def quality(raw):
    """Current actual native labels are read for post-timing scoring only."""
    result=[]
    for scope in ('main','first_decode'):
        layers=[]
        for layer in range(2,27):
            rows=[e for e in raw['prediction_events'] if e['layer']==layer
                  and (e['step']>0 if scope=='main' else e['step']==0)]
            if not rows:continue
            values=[(set(e['ids']),set(raw['native_expert_ids'][e['step']][layer-1])) for e in rows]
            layers.append((statistics.mean(len(p&t)/6 for p,t in values),statistics.mean(p==t for p,t in values),len(values)))
        if layers:
            require(len(layers)==25,'Quality must retain all target layers')
            result.append(dict(id=raw['id'],method=raw['method'],round=raw['round'],scope=scope,
                events=sum(n for _,_,n in layers),recall_at_6=statistics.mean(v[0] for v in layers),
                exact_match=statistics.mean(v[1] for v in layers)))
    return result


def collect(root,cfg,inputs,reference):
    from .prefetch_first_complete import plan_for
    from .prefetch_first_complete_runtime import default_modes
    from .prefetch_fused_grid_report import validate_request,_setup,_row
    from .prefetch_fair_runtime import request_plan
    fresh=old._read(cfg['pilot_manifest'],inputs);items=fresh['requests'];ids=fresh['request_ids']
    require(sha_file(cfg['pilot_manifest'])==cfg['pilot_manifest_sha256'] and len(items)==5
        and ids==[r['id'] for r in items] and len(set(ids))==5,'Frozen original five inputs differ')
    plan=plan_for();methods={m['name']:m for m in plan['methods']};modes=default_modes(plan)
    stage=_phase(root,'pilot',cfg,inputs)
    require(stage['methods']==plan['methods'] and stage['request_ids']==ids and stage['rounds']==3
        and stage['slots']==310 and stage['resident_depth']==1,'Actual plan/layout/rounds differ')
    truth={r['id']:old._truth(r,inputs) for r in items};refs={rid:reference(1,rid) for rid in ids}
    resources=_setup(root,'pilot',1,inputs);rows=[];quality_rows=[];native=[];seen=set();kinds=Counter();order=[];prefill={};checks=0
    for proof in stage['outputs']:
        path=Path(proof['path']);require(path.is_relative_to(root/'pilot') and sha_file(path)==proof['sha256'],'Committed raw archive changed')
        packed=old._zipped(path,inputs);require(packed.get('schema')==SCHEMA,'Full actual lossless raw missing')
        raw=decode(packed);rid,name,kind=raw['id'],raw['method'],raw['grid_kind']
        require(rid in truth and name in methods and proof['id']==rid and proof['method']==name
            and proof['kind']==kind and raw['grid_identity']==cfg['identity'],'Foreign raw result or reused old identity')
        marker=(kind,rid,name,raw['round']);require(marker not in seen,'Duplicate actual request');seen.add(marker);order.append(marker)
        require(kind in ('smoke','warmup','timing') and raw['decode_steps']==(64 if kind=='timing' else 8)
            and raw['performance_comparison'] is (kind=='timing') and raw['prefetch_readiness'] is None
            and raw['profiling'] is None,'Diagnostic or shortened run replaced formal timing')
        actual=raw['candidate_optimization']
        if name=='demand':require(actual is None,'Predictor modified demand LRU')
        else:
            require(actual['compact_projection'] and actual['finite_commit'] and actual['additional_GPU_history_storage_bytes']==0,
                    'Shared exact CPU helpers missing')
            ranked=actual['ranked_gate_smoke']
            if kind=='timing':require(ranked is None,'Ranked diagnostic Gate ran in formal timing')
            else:require(ranked['enabled'] and ranked['coverage_passed'] and ranked['calls']==25*raw['decode_steps']
                and ranked['additional_history_key_value_or_weight_storage_bytes']==0,'Original ranked full6 smoke incomplete')
            complete=actual['first_complete']
            if name=='base':require(complete is None,'New CPU fusion leaked into reference base')
            else:
                metadata_proof(complete,steps=raw['decode_steps'],audit=kind!='timing')
                if kind!='timing':
                    native.append(dict(id=rid,kind=kind,actual_native_calls=complete['actual_native_calls'],
                        before=complete['metadata']['before'],before_retirement=complete['metadata']['before_retirement'],
                        after_retirement=complete['metadata']['after_retirement']))
        checks+=validate_request(raw,steps=raw['decode_steps'],method=methods[name],depth=1,
            reference=refs[rid] if name!='demand' else {},truth=truth[rid],audit=kind!='timing')
        seq=[(r['layer'],r['expert']) for r in raw['transfers'] if r['phase']=='prefill']
        require(rid not in prefill or prefill[rid]==seq,'Logical-cold prefill physical copy sequence changed');prefill[rid]=seq
        policy=raw['cpu_memory_after_request']['gc_policy']
        require(policy['name']=='original_auto_all' and policy['automatic_gc_enabled'] is True
            and policy['forced_collection_per_request'] is False and policy['natural_gc_cost_included_in_wall'] is True
            and policy['natural_gc_time_ms'] is None,'Raw is not the new actual automatic-GC policy')
        kinds[kind]+=1
        if kind=='timing':
            row=_row(raw,methods[name]);row.update(service_values(raw,managed=False))
            row.update(phase='pilot',resident_depth=1,expert_slots=310,decode_steps=raw['decode_steps'])
            rows.append(row)
            if name!='demand':quality_rows.extend(quality(raw))
    require(kinds==Counter(smoke=6,warmup=3,timing=45) and stage['formal_requests']==45,'All54 fresh requests are required')
    require(order==[(r['kind'],r['item']['id'],r['method']['name'],r['repeat']) for r in request_plan(plan,items)],
            'Actual order differs from frozen seed17 rotation')
    maintenance=[]
    for path in sorted((root/'pilot/maintenance').glob('*.json')):
        value=old._read(path,inputs);gc=value['gc']
        require(value['passed'] and value['identity']==cfg['identity'] and value['gc_policy']=='original_auto_all'
            and gc['managed_by_method']==modes and gc['original_gc_enabled'] is True and gc['gc_state_restored']
            and not gc['diagnostic_only'] and gc['tail_maintenance'] is None and gc['request_maintenance_wall_ms_sum']==0
            and gc['initial_maintenance']['reason']=='common_post_warmup_initial_full_gc',
            'Forced collection, old managed policy or incomplete maintenance record')
        maintenance.append(value)
    require(maintenance,'Actual continuous/initial-collection receipt missing')
    requests,summary=aggregate(rows,list(methods),ids,3)
    for item in summary:
        own=[r for r in requests if r['method']==item['method']]
        for metric in ('request_ms','decode_ms_per_token','service_wall_ms'):
            item[metric+'_p95_over_request_means']=old.quantile([r[metric] for r in own],.95)
    return dict(rows=rows,requests=requests,summary=summary,quality=quality_rows,
        metadata=native,resources=resources,maintenance=maintenance,ids=ids,reference_checks=checks)


def report():
    from .prefetch_first_complete import ROOT,CPU,budget,prediction_reference
    inputs={};cfg=old._configuration(ROOT,inputs)
    cpu=old._read(CPU/'complete.json',inputs)
    require(inputs[str(CPU/'complete.json')]==cfg['CPU_complete_sha256'],'CPU admission proof changed')
    result=collect(ROOT,cfg,inputs,prediction_reference)
    pairs=[r for candidate,reference in (('base','demand'),('first_complete','demand'),('first_complete','base'))
           for r in paired_results(result['requests'],result['ids'],phase='pilot',candidate=candidate,reference=reference)]
    quality_summary=[]
    for name,scope in sorted({(r['method'],r['scope']) for r in result['quality']}):
        own=[r for r in result['quality'] if (r['method'],r['scope'])==(name,scope)]
        by_id={rid:[r for r in own if r['id']==rid] for rid in result['ids']}
        require(all(len(v)==3 for v in by_id.values()),'Actual quality repeats incomplete')
        quality_summary.append(dict(method=name,scope=scope,requests=5,repeats_per_request=3,
            recall_at_6=statistics.mean(statistics.mean(r['recall_at_6'] for r in group) for group in by_id.values()),
            exact_match=statistics.mean(statistics.mean(r['exact_match'] for r in group) for group in by_id.values())))
    value=dict(passed=True,pilot_complete=True,objective_complete=False,stable_two_percent_achieved=False,
        identity=cfg['identity'],CPU_admission=cfg['CPU_evidence'],performance=result['summary'],paired=pairs,
        actual_fixed5_quality=quality_summary,actual_native_smoke_metadata=result['metadata'],
        resources=result['resources'],maintenance=result['maintenance'],reference_checks=result['reference_checks'],inputs=inputs,
        caveats=['All three methods retain default automatic GC and original thresholds. No per-request or tail forced collection.',
            'Explicit maintenance zero does not mean natural GC zero: any natural pause remains inside actual CPU-ready/request/service wall.',
            'Initial common post-warmup full collection and helper/model/history setup are separate from request walls and retained in whole-worker accounting.',
            'CPU quiet proof is admission only; actual GPU end-to-end benefit must come from these fresh paired requests.',
            'Native CPU spans/borrowed handles have real metadata capacity; zero extra Tensor payload is not zero extra CPU memory.',
            'CPU RSS/PSS is after-request sampling, not peak. GPU allocator metrics and sampled NVML peak are separate.',
            'Five selected requests and three rounds are exploratory; no stable2% or cross-workload generalization claim.'])
    dest=ROOT/'report';budget(3<<20);dest.mkdir(parents=True,exist_ok=True)
    for name,key in (('trials.csv','rows'),('by_request.csv','requests'),('summary.csv','summary'),('quality.csv','quality')):
        old._write(dest/name,result[key])
    old._write(dest/'paired.csv',pairs);old._write(dest/'quality_summary.csv',quality_summary)
    atomic_json(dest/'summary.json',value)
    lines=['DeepSeek CPU单调用预测：同轮自动GC小试','',
        '三组保持原自动GC、同310槽/full50/提前一层/预取Top4；无每请求强制完整回收。','',
        '方法 | 请求ms | decode ms/Token | 服务ms | CPU-ready mean/P95 ms | 按需/预取复制',
        '--- | ---: | ---: | ---: | ---: | ---:']
    for row in result['summary']:
        ready='NA' if row['cpu_ready_ms_mean'] is None else '%.4f / %.4f'%(row['cpu_ready_ms_mean'],row['cpu_ready_ms_p95'])
        lines.append('%s | %.3f | %.6f | %.3f | %s | %.1f / %.1f'%(row['method'],row['request_ms'],
            row['decode_ms_per_token'],row['service_wall_ms'],ready,row['demand'],row['prefetch']))
    lines+=['','CPU-ready边界为合法输入可用至CPU收到专家ID，包含实际排队；P95先请求内三轮均值，再五请求等权。',
        'first_complete−base隔离CPU调用合并；与demand的比较保持同容量公平LRU。配对请求2000次bootstrap见paired.csv。',
        '零显式维护不代表零自然GC。模型、历史、原生路由和真实分支校验保持原实现。',
        '本轮完成不等于稳定快2%目标通过；不自动启动确认。']
    (dest/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True,pilot_complete=True,objective_complete=False,
                summary_sha256=sha_file(dest/'summary.json'),automatic_confirmation=False)
