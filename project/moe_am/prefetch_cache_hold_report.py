"""Actual hybrid quality and fair default-LRU small-pilot reporting only."""
from collections import Counter,defaultdict
import statistics
from pathlib import Path

from .common import atomic_json,read_json,sha_file
from . import prefetch_multihop_report as old
from .prefetch_stable_report import aggregate,paired_results,_phase
from .prefetch_fair_report import service_values
from .prefetch_lossless_log import decode,SCHEMA
from .prefetch_cache_hold_runtime import hybrid_validation
from .prefetch_cache_hold_live import validate_prediction_event

require=old.require


def quality_rows(raw,reference):
    """Score actual returned IDs; current native truth is read only afterward."""
    rows=[];native=raw['native_expert_ids'];predictions=raw['prediction_events']
    for layer in range(2,27):
        for scope in ('main','first_decode'):
            events=[p for p in predictions if p['layer']==layer and (p['step']>0 if scope=='main' else p['step']==0)]
            if not events:continue
            data=defaultdict(float)
            for event in events:
                step=event['step'];actual=set(native[step][layer-1]);prediction=set(event['ids'])
                held=event.get('cache_hold') is True
                recall=len(actual&prediction)/6;exact=int(actual==prediction)
                data['events']+=1;data['recall_sum']+=recall;data['exact_sum']+=exact
                if held:
                    data['held_events']+=1;data['held_recall_sum']+=recall;data['held_exact_sum']+=exact
                    wanted=set(reference[step,layer]['predicted_experts'])
                    data['old_reference_on_held_recall_sum']+=len(actual&wanted)/6
                    data['old_reference_on_held_exact_sum']+=int(actual==wanted)
                else:
                    data['normal_events']+=1;data['normal_recall_sum']+=recall;data['normal_exact_sum']+=exact
                if step>0:
                    past=set(native[step-1][layer-1]);data['previous_native_events']+=1
                    data['previous_native_recall_sum']+=len(actual&past)/6
                    data['previous_native_exact_sum']+=int(actual==past)
            for key in ('held_events','held_recall_sum','held_exact_sum','old_reference_on_held_recall_sum',
                        'old_reference_on_held_exact_sum','normal_events','normal_recall_sum','normal_exact_sum',
                        'previous_native_events','previous_native_recall_sum','previous_native_exact_sum'):
                data.setdefault(key,0)
            row=dict(id=raw['id'],method=raw['method'],round=raw['round'],layer=layer,scope=scope,**data)
            row.update(recall_at_6=data['recall_sum']/data['events'],exact_match=data['exact_sum']/data['events'],
                held_fraction=data['held_events']/data['events'])
            rows.append(row)
    return rows


def aggregate_quality(rows):
    """Main/first split; conditional held means retain their actual coverage."""
    requests=[]
    groups=defaultdict(list)
    for row in rows:groups[row['id'],row['method'],row['scope']].append(row)
    for (rid,method,scope),own in sorted(groups.items()):
        require(len(own)==75 and {r['round'] for r in own}=={0,1,2},'Quality needs all25layers x3rounds')
        total=sum(r['events'] for r in own);held=sum(r['held_events'] for r in own)
        normal=sum(r['normal_events'] for r in own);past=sum(r['previous_native_events'] for r in own)
        requests.append(dict(id=rid,method=method,scope=scope,events=total,held_events=held,normal_events=normal,
            recall_at_6=statistics.mean(r['recall_at_6'] for r in own),
            exact_match=statistics.mean(r['exact_match'] for r in own),held_fraction=held/total,
            held_recall_at_6=sum(r['held_recall_sum'] for r in own)/held if held else None,
            held_exact_match=sum(r['held_exact_sum'] for r in own)/held if held else None,
            old_reference_on_held_recall_at_6=sum(r['old_reference_on_held_recall_sum'] for r in own)/held if held else None,
            old_reference_on_held_exact_match=sum(r['old_reference_on_held_exact_sum'] for r in own)/held if held else None,
            normal_recall_at_6=sum(r['normal_recall_sum'] for r in own)/normal if normal else None,
            previous_native_all_events_recall_at_6=sum(r['previous_native_recall_sum'] for r in own)/past if past else None,
            previous_native_all_events_exact_match=sum(r['previous_native_exact_sum'] for r in own)/past if past else None))
    summary=[]
    for method,scope in sorted({(r['method'],r['scope']) for r in requests}):
        own=[r for r in requests if (r['method'],r['scope'])==(method,scope)]
        conditional=[r for r in own if r['held_events']]
        summary.append(dict(method=method,scope=scope,requests=len(own),events=sum(r['events'] for r in own),
            held_events=sum(r['held_events'] for r in own),requests_with_held=len(conditional),
            recall_at_6=statistics.mean(r['recall_at_6'] for r in own),exact_match=statistics.mean(r['exact_match'] for r in own),
            held_fraction=statistics.mean(r['held_fraction'] for r in own),
            held_recall_at_6=statistics.mean(r['held_recall_at_6'] for r in conditional) if conditional else None,
            held_exact_match=statistics.mean(r['held_exact_match'] for r in conditional) if conditional else None,
            old_reference_on_held_recall_at_6=statistics.mean(r['old_reference_on_held_recall_at_6'] for r in conditional) if conditional else None,
            old_reference_on_held_exact_match=statistics.mean(r['old_reference_on_held_exact_match'] for r in conditional) if conditional else None,
            previous_native_all_events_recall_at_6=old._mean([r['previous_native_all_events_recall_at_6'] for r in own]),
            previous_native_all_events_exact_match=old._mean([r['previous_native_all_events_exact_match'] for r in own])))
    return requests,summary


def select_pilot(requests,summaries):
    ids=sorted({r['id'] for r in requests});require(len(ids)==5,'Need the fixed five pilot requests')
    ranking=[]
    for method in ('base','hold'):
        rows=paired_results(requests,ids,phase='pilot',candidate=method,reference='demand')
        gains={r['metric']:r['request_equal_relative_speedup'] for r in rows}
        summary=next(r for r in summaries if r['method']==method)
        ranking.append(dict(method=method,mean_relative_gains=gains,weakest_mean_relative_gain=min(gains.values()),
            request_ms=summary['request_ms'],decode_ms_per_token=summary['decode_ms_per_token'],service_wall_ms=summary['service_wall_ms']))
    ranking.sort(key=lambda r:(-r['weakest_mean_relative_gain'],r['service_wall_ms'],r['method']))
    return dict(selected=dict(method=ranking[0]['method'],depth=1,lead=1,k=4),ranking=ranking,
        pilot_only=True,objective_complete=False,automatic_confirmation=False)


def collect(root,cfg,inputs,reference):
    from .prefetch_cache_hold import plan_for
    from .prefetch_fused_grid_report import validate_request,_setup,_row
    manifest=old._read(cfg['pilot_manifest'],inputs)
    require(sha_file(cfg['pilot_manifest'])==cfg['pilot_manifest_sha256'] and len(manifest['requests'])==5,
        'Frozen five-request list differs')
    items=manifest['requests'];ids=[r['id'] for r in items];plan=plan_for();parameters={m['name']:m for m in plan['methods']}
    require(ids==manifest['request_ids'] and len(set(ids))==5,'Pilot IDs incomplete')
    stage=_phase(root,'pilot',cfg,inputs)
    require(stage['methods']==plan['methods'] and stage['request_ids']==ids and stage['rounds']==3
        and stage['slots']==310 and stage['resident_depth']==1,'Actual pilot plan differs')
    refs={rid:reference(1,rid) for rid in ids};truths={r['id']:old._truth(r,inputs) for r in items}
    resources=_setup(root,'pilot',1,inputs);rows=[];quality=[];board=[];seen=set();counts=Counter();order=[];checks=0;prefill={}
    with hybrid_validation():
        for proof in stage['outputs']:
            path=Path(proof['path']);require(path.is_relative_to(root/'pilot') and sha_file(path)==proof['sha256'],'Raw archive changed')
            packed=old._zipped(path,inputs);require(packed.get('schema')==SCHEMA,'Full actual lossless raw missing')
            raw=decode(packed);rid,name,kind=raw['id'],raw['method'],raw['grid_kind']
            require(rid in truths and name in parameters and proof['id']==rid and proof['method']==name
                and proof['kind']==kind and raw['grid_identity']==cfg['identity'],'Foreign cache-hold raw')
            marker=kind,rid,name,raw['round'];require(marker not in seen,'Duplicate raw');seen.add(marker);order.append(marker)
            require(kind in ('smoke','warmup','timing') and raw['decode_steps']==(64 if kind=='timing' else 8)
                and raw['performance_comparison'] is (kind=='timing') and raw['prefetch_readiness'] is None
                and raw['profiling'] is None,'Incomplete or diagnostic-contaminated formal run')
            actual=raw['candidate_optimization'];held_count=sum(p.get('cache_hold') is True for p in raw['prediction_events'])
            if name=='demand':require(actual is None,'Predictor changed default demand LRU')
            else:
                require(actual['compact_projection'] and actual['finite_commit'] and actual['additional_GPU_history_storage_bytes']==0,'Existing CPU helpers missing')
                hold=actual['cache_hold'];ranked=actual['hybrid_ranked_smoke']
                if name=='hold':
                    require(hold['enabled'] and hold['drained'] and hold['cleared'] and hold['completed_tokens']==raw['decode_steps']
                        and hold['observed_batches']==25*raw['decode_steps'] and hold['new_GPU_or_pinned_storage_bytes']==0
                        and hold['new_history_key_or_value_storage_bytes']==0 and hold['new_queues']==0
                        and hold['residency_verified']>=held_count and hold['held_smoke_checks']==(held_count if kind!='timing' else 0),
                        'Actual cache-hold lifecycle, real smoke or residency verification differs')
                else:require(hold is None and held_count==0,'Cache hold leaked into full-match base')
                if kind=='timing':require(ranked is None,'Ranked diagnostic Gate in formal path')
                else:
                    require(ranked['enabled'] and ranked['coverage_passed'] and ranked['held_skipped_calls']==held_count
                        and ranked['normal_ranked_calls']+held_count==25*raw['decode_steps'],
                        'Normal ranked/hybrid held smoke coverage differs')
            checks+=validate_request(raw,steps=raw['decode_steps'],method=parameters[name],depth=1,
                reference=refs[rid] if name!='demand' else {},truth=truths[rid],audit=kind!='timing')
            if name=='hold':
                for event in raw['prediction_events']:validate_prediction_event(event,rid,raw['native_expert_ids'],refs[rid])
            seq=[(c['layer'],c['expert']) for c in raw['transfers'] if c['phase']=='prefill']
            require(rid not in prefill or prefill[rid]==seq,'Same cold prefill changed');prefill[rid]=seq;counts[kind]+=1
            if kind=='timing':
                row=_row(raw,parameters[name]);row.update(service_values(raw,managed=name!='demand'))
                row.update(phase='pilot',resident_depth=1,expert_slots=310);rows.append(row)
                if name!='demand':quality.extend(quality_rows(raw,refs[rid]))
                if name=='hold':
                    board.append(dict(id=rid,round=raw['round'],held_events=held_count,
                        **{key:actual['cache_hold'][key] for key in ('eligible_targets','verify_calls','residency_verified','residency_rejected','observed_batches','completed_tokens')}))
    require(counts==Counter(smoke=6,warmup=3,timing=45) and stage['formal_requests']==45,'Full small pilot not completed')
    from .prefetch_fair_runtime import request_plan
    require(order==[(r['kind'],r['item']['id'],r['method']['name'],r['repeat']) for r in request_plan(plan,items)],'Frozen method rotation differs')
    requests,summary=aggregate(rows,list(parameters),ids,3)
    for collection in (requests,summary):
        for row in collection:row.update(phase='pilot',resident_depth=1,expert_slots=310)
    maintenance=[]
    for path in sorted((root/'pilot/maintenance').glob('*.json')):
        value=old._read(path,inputs);gc=value['gc']
        require(value['identity']==cfg['identity'] and gc['managed_by_method']=={'demand':False,'base':True,'hold':True}
            and gc['gc_state_restored'] and not gc['diagnostic_only'] and gc['tail_maintenance'] is None
            and gc['initial_maintenance']['reason']=='common_post_warmup_initial_full_gc',
            'Original default-GC baseline or GC restoration changed')
        maintenance.append(value)
    require(maintenance,'Actual service/continuous maintenance record missing')
    quality_requests,quality_summary=aggregate_quality(quality)
    return dict(rows=rows,requests=requests,summary=summary,quality=quality,quality_requests=quality_requests,
        quality_summary=quality_summary,board=board,resources=resources,maintenance=maintenance,reference_checks=checks,ids=ids)


def select():
    from .prefetch_cache_hold import ROOT,budget,prediction_reference
    inputs={};cfg=old._configuration(ROOT,inputs);result=collect(ROOT,cfg,inputs,prediction_reference)
    value=dict(passed=True,identity=cfg['identity'],**select_pilot(result['requests'],result['summary']),inputs=inputs)
    path=ROOT/'selection.json'
    if path.exists():require(read_json(path)==value,'Frozen cache-hold pilot choice changed')
    else:budget(128<<10);atomic_json(path,value)
    return value


def report():
    from .prefetch_cache_hold import ROOT,budget,prediction_reference
    inputs={};cfg=old._configuration(ROOT,inputs);result=collect(ROOT,cfg,inputs,prediction_reference)
    selected=old._read(ROOT/'selection.json',inputs);expected=select_pilot(result['requests'],result['summary'])
    require(all(selected[key]==value for key,value in expected.items()),'Pilot selection changed')
    paired=[row for candidate,reference in (('base','demand'),('hold','demand'),('hold','base'))
        for row in paired_results(result['requests'],result['ids'],phase='pilot',candidate=candidate,reference=reference)]
    summary=dict(passed=True,pilot_complete=True,objective_complete=False,stable_two_percent_achieved=False,
        identity=cfg['identity'],selected=selected['selected'],performance=result['summary'],paired=paired,
        actual_quality=result['quality_summary'],reference_checks=result['reference_checks'],inputs=inputs,
        resources=result['resources'],continuous_maintenance=result['maintenance'],
        caveats=['Held IDs are a NEW previous-native-route heuristic, not the gamma-only predictor result or proof of zero-copy opportunity.',
            'Main accuracy excludes decode0; all25 target layers have equal weight, then requests equal. Three actual rounds are retained.',
            'Held conditional Recall averages only requests with held events; requests_with_held and event counts are explicit.',
            'Old-reference-on-held quality is read-only scoring of the frozen M1 result on the same event subset, not an executed shadow predictor.',
            'Previous-native comparison reads this same raw run previous labels; current truth is used only after the forecast is sealed.',
            'Default LRU has original automatic GC and no forced per-request collection. Managed prediction service includes its own fullGC.',
            'Mixed methods share one interpreter; a preceding managed collection may help the next default request. This is not independent-worker confirmation.',
            'This five-request pilot does not establish stable2% gain. No confirmation or automatic next experiment is launched.'])
    dest=ROOT/'report';budget(3<<20);dest.mkdir(parents=True,exist_ok=True)
    for filename,key in (('trials.csv','rows'),('by_request.csv','requests'),('summary.csv','summary'),
        ('quality_by_layer_round.csv','quality'),('quality_by_request.csv','quality_requests'),('quality_summary.csv','quality_summary'),('hold_board.csv','board')):
        old._write(dest/filename,result[key])
    old._write(dest/'paired.csv',paired);atomic_json(dest/'summary.json',summary)
    lines=['DeepSeek cache-hold新机制：小规模真实GPU试点','',
        '完成试点不等于稳定2%目标通过。held输出是过去真实路由的复用，新机制准确率单独报告。','',
        '方法 | 核心请求ms | decode ms/Token | 含维护服务ms | 按需/预取复制','--- | ---: | ---: | ---: | ---:']
    for row in result['summary']:
        lines.append('%s | %.3f | %.6f | %.3f | %.1f / %.1f' %(row['method'],row['request_ms'],row['decode_ms_per_token'],row['service_wall_ms'],row['demand'],row['prefetch']))
    lines+=['','方法 | 主集Recall@6 | 完整集合命中率 | held覆盖 | held条件Recall | 有held请求数','--- | ---: | ---: | ---: | ---: | ---:']
    for row in result['quality_summary']:
        if row['scope']!='main':continue
        held='未触发' if row['held_recall_at_6'] is None else '%.4f%%'%(row['held_recall_at_6']*100)
        lines.append('%s | %.4f%% | %.4f%% | %.4f%% | %s | %d'%(row['method'],100*row['recall_at_6'],100*row['exact_match'],100*row['held_fraction'],held,row['requests_with_held']))
    lines+=['','同一实际round的前一Token原生Top6及旧M1在held子集上的质量见quality CSV。',
        '不把held的过去真实ID写成旧gamma预测，也不为通过验证改写参考；不把CPU微基准节省直接当作模型收益。',
        'CPU RSS/PSS为请求后采样；GPU allocated/reserved与NVML采样峰值分别保留，均非瞬时硬隔离。']
    (dest/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True,pilot_complete=True,objective_complete=False,automatic_confirmation=False,
        summary_sha256=sha_file(dest/'summary.json'),selected=selected['selected'])
